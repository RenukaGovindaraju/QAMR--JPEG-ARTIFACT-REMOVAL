import math
import numpy as np


def rgb2ycbcr(img, only_y=True):
    """Reproduce IJCN's MATLAB-style RGB-to-YCbCr conversion."""
    in_img_type = img.dtype

    if in_img_type != np.uint8:
        img = img.copy() * 255.0

    if only_y:
        result = np.dot(
            img, [65.481, 128.553, 24.966]
        ) / 255.0 + 16.0
    else:
        result = np.matmul(
            img,
            [
                [65.481, -37.797, 112.0],
                [128.553, -74.203, -93.786],
                [24.966, 112.0, -18.214],
            ],
        ) / 255.0 + [16, 128, 128]

    if in_img_type == np.uint8:
        result = result.round()
    else:
        result /= 255.0

    return result.astype(in_img_type)


def compute_bef(img):
    """Reproduce IJCN's compute_bef() implementation."""
    block = 8
    height, width = img.shape[:2]

    H = list(range(width - 1))
    H_B = list(range(block - 1, width - 1, block))
    H_BC = list(set(H) - set(H_B))

    V = list(range(height - 1))
    V_B = list(range(block - 1, height - 1, block))
    V_BC = list(set(V) - set(V_B))

    D_B = 0.0
    D_BC = 0.0

    for i in H_B:
        diff = img[:, i] - img[:, i + 1]
        D_B += np.sum(diff**2)

    for i in H_BC:
        diff = img[:, i] - img[:, i + 1]
        D_BC += np.sum(diff**2)

    for j in V_B:
        diff = img[j, :] - img[j + 1, :]
        D_B += np.sum(diff**2)

    for j in V_BC:
        diff = img[j, :] - img[j + 1, :]
        D_BC += np.sum(diff**2)

    N_HB = height * (width / block - 1)
    N_HBC = height * (width - 1) - N_HB
    N_VB = width * (height / block - 1)
    N_VBC = width * (height - 1) - N_VB

    D_B = D_B / (N_HB + N_VB)
    D_BC = D_BC / (N_HBC + N_VBC)

    eta = (
        math.log2(block) / math.log2(min(height, width))
        if D_B > D_BC else 0
    )

    return eta * (D_B - D_BC)


def calculate_psnrb(img1, img2, border=0):
    """Reproduce IJCN's calculate_psnrb() for uint8 RGB images."""
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same dimensions.")

    h, w = img1.shape[:2]
    img1 = img1[border:h-border, border:w-border]
    img2 = img2[border:h-border, border:w-border]

    img1 = img1.astype(np.float64)

    if img2.ndim == 3 and img2.shape[-1] == 3:
        img2_y = rgb2ycbcr(img2).astype(np.float64)
        bef = compute_bef(img2_y)
    else:
        img2 = img2.astype(np.float64)
        bef = compute_bef(img2)

    mse = np.mean((img1 - img2)**2)
    mse_b = mse + bef

    if mse_b == 0:
        return float("inf")

    return 20 * math.log10(255.0 / math.sqrt(mse_b))
