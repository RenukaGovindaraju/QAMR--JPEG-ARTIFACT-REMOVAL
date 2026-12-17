"""
dataset_bitstream_libjpeg.py — Thread-safe JPEG bitstream dataset using jpegio.
Applies correct 8x8 raster coefficient reordering (0..63), OpenCV Y-mode,
vectorized precomputed orthonormal DCT matrix, and symlink filtering.
"""
import os
import glob
import random
import uuid
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import jpegio


def _make_dct_matrix():
    n = 8
    D = np.zeros((n, n), dtype=np.float32)
    for k in range(n):
        for i in range(n):
            D[k, i] = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    D[0] *= 1.0 / np.sqrt(2.0)
    D *= np.sqrt(2.0 / n)
    return D

_DCT_MATRIX = _make_dct_matrix()


def _reorder_y_to_coef(Y):
    """
    Reorders 2D block spatial coefficient layout into raster [64, H/8, W/8].
    """
    H8 = Y.shape[0] // 8
    W8 = Y.shape[1] // 8
    return Y.reshape(H8, 8, W8, 8).transpose(0, 2, 1, 3).reshape(H8, W8, 64).transpose(2, 0, 1)


def read_jpeg_bitstream(jpeg_path):
    img = jpegio.read(jpeg_path)
    qts = img.quant_tables
    coefs = img.coef_arrays

    ql = np.asarray(qts[0], dtype=np.float32)
    qc = np.asarray(qts[1], dtype=np.float32) if len(qts) > 1 else ql.copy()

    y_q = _reorder_y_to_coef(np.asarray(coefs[0], dtype=np.float32))

    if len(coefs) >= 3:
        cb_q = _reorder_y_to_coef(np.asarray(coefs[1], dtype=np.float32))
        cr_q = _reorder_y_to_coef(np.asarray(coefs[2], dtype=np.float32))
        norm_c = np.concatenate([cb_q, cr_q], axis=0)
    else:
        H16, W16 = y_q.shape[1] // 2, y_q.shape[2] // 2
        norm_c = np.zeros((128, H16, W16), dtype=np.float32)

    return ql, qc, y_q, norm_c


class RealBitstreamJPEGDataset(Dataset):
    def __init__(
        self,
        root_dir,
        crop_size=128,
        train=True,
        qf_list=(10, 20, 30, 40),
        qf_override=None,
        y_mode="cv2",
        tmp_dir="/tmp/jpeg_scratch",
        crop_seed=None,
        preserve_full=False,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.crop_size = crop_size
        self.train = train
        self.qf_list = list(qf_list)
        self.qf_override = qf_override
        self.y_mode = y_mode
        self.tmp_dir = os.path.join(tmp_dir, f"worker_{os.getpid()}_{uuid.uuid4().hex[:6]}")
        os.makedirs(self.tmp_dir, exist_ok=True)

        exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.PNG", "*.JPG")
        raw_files = []
        for ext in exts:
            raw_files.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))

        # Filter out broken symlinks
        self.files = sorted(f for f in raw_files if os.path.exists(f))
        self.crop_seed = crop_seed
        self.preserve_full = preserve_full
        if len(raw_files) != len(self.files):
            print(f"[Dataset] Filtered {len(raw_files)} -> {len(self.files)} files (removed broken symlinks)")

        if len(self.files) == 0:
            raise RuntimeError(f"No valid images found in {root_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(
                f"OpenCV cannot decode dataset image: {path} "
                f"(index={idx}, dataset_size={len(self.files)})"
            )

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W, _ = rgb.shape

        if self.train:
            cs = self.crop_size
            if H < cs or W < cs:
                pad_h = max(0, cs - H)
                pad_w = max(0, cs - W)
                rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                H, W, _ = rgb.shape

            # Use an index-specific RNG for fixed validation crops.
            # Training keeps using the global RNG.
            rng = (
                random.Random(self.crop_seed + idx)
                if self.crop_seed is not None
                else random
            )

            y0 = rng.randint(0, H - cs)
            x0 = rng.randint(0, W - cs)

            # Ensure crop alignment to 16 pixels for chroma subsampling.
            y0 = (y0 // 16) * 16
            x0 = (x0 // 16) * 16

            gt_crop = rgb[y0:y0 + cs, x0:x0 + cs]

            qf = (
                self.qf_override
                if self.qf_override is not None
                else rng.choice(self.qf_list)
            )
        else:
            qf = (
                self.qf_override
                if self.qf_override is not None
                else self.qf_list[0]
            )

            if self.preserve_full:
                # Preserve the complete source image for final evaluation.
                gt_crop = rgb
                orig_shape = (H, W)

                # Pad only the image used to construct JPEG/network inputs.
                H_pad = ((H + 15) // 16) * 16
                W_pad = ((W + 15) // 16) * 16

                pad_h = H_pad - H
                pad_w = W_pad - W

                jpeg_source_rgb = np.pad(
                    rgb,
                    ((0, pad_h), (0, pad_w), (0, 0)),
                    mode="edge",
                )
            else:
                # Original validation behaviour, retained for compatibility.
                H16 = (H // 16) * 16
                W16 = (W // 16) * 16
                gt_crop = rgb[:H16, :W16]
                orig_shape = (H16, W16)
                jpeg_source_rgb = gt_crop

        if self.train:
            # Training crops are already fixed-size and aligned.
            jpeg_source_rgb = gt_crop
            orig_shape = (gt_crop.shape[0], gt_crop.shape[1])

        # Compress the aligned image to extract JPEG coefficient features.
        tmp_name = os.path.join(
            self.tmp_dir,
            f"sample_{idx}_{uuid.uuid4().hex[:6]}.jpg",
        )
        ok = cv2.imwrite(
            tmp_name,
            cv2.cvtColor(jpeg_source_rgb, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), int(qf)],
        )
        if not ok:
            raise RuntimeError(f"Failed to encode temporary JPEG: {tmp_name}")

        # Read back degraded RGB and raw bitstream
        jpeg_bgr = cv2.imread(tmp_name, cv2.IMREAD_COLOR)
        jpeg_rgb = cv2.cvtColor(jpeg_bgr, cv2.COLOR_BGR2RGB)
        ql, qc, y_q, norm_c = read_jpeg_bitstream(tmp_name)

        if os.path.exists(tmp_name):
            os.remove(tmp_name)

        # Convert to PyTorch tensors
        # Keep GT aligned with the inference tensor; export crops it to
        # orig_shape before saving or evaluating.
        if not self.train and self.preserve_full:
            gt_for_tensor = jpeg_source_rgb
        else:
            gt_for_tensor = gt_crop

        gt_t = torch.from_numpy(
            gt_for_tensor.transpose(2, 0, 1).copy()
        ).float() / 255.0

        jpeg_t = torch.from_numpy(
            jpeg_rgb.transpose(2, 0, 1).copy()
        ).float() / 255.0
        y_q_t = torch.from_numpy(y_q).float()
        norm_c_t = torch.from_numpy(norm_c).float()
        ql_t = torch.from_numpy(ql).float()
        qc_t = torch.from_numpy(qc).float()

        # Statistical descriptors for KAN FiLM conditioning
        stats = torch.zeros(10, dtype=torch.float32)
        stats[0] = float(qf) / 100.0
        stats[1] = torch.mean(torch.abs(y_q_t[:1])) / 1000.0
        stats[2] = torch.mean(torch.abs(y_q_t[1:])) / 50.0

        if self.train:
            orig_shape = (gt_crop.shape[0], gt_crop.shape[1])

        return jpeg_t, gt_t, y_q_t, norm_c_t, ql_t, qc_t, stats, qf, path, orig_shape

    def __del__(self):
        if hasattr(self, 'tmp_dir') and os.path.exists(self.tmp_dir):
            import shutil
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
