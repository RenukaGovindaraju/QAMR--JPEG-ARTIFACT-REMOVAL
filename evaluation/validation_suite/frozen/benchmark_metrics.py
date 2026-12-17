"""Metric functions copied without formula changes from the supplied recheck evaluator."""
import math
import numpy as np

def psnr(a, b):
    mse = np.mean(
        (a.astype(np.float64) - b.astype(np.float64)) ** 2
    )
    return 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)

def ycbcr(a):
    r, g, b = [
        a[..., i].astype(np.float64)
        for i in range(3)
    ]

    return (
        .299 * r + .587 * g + .114 * b,
        -.168736 * r - .331264 * g + .5 * b + 128,
        .5 * r - .418688 * g - .081312 * b + 128
    )

def ssim(a, b):
    """Match IJCN utils_image.py calculate_ssim for uint8 RGB images."""
    import cv2

    if a.shape != b.shape:
        raise ValueError("Input images must have the same dimensions.")

    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB images.")

    scores = []

    for c in range(3):
        img1 = a[..., c].astype(np.float64)
        img2 = b[..., c].astype(np.float64)

        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2

        kernel = cv2.getGaussianKernel(11, 1.5)
        window = np.outer(kernel, kernel.transpose())

        mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = (
            cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5]
            - mu1_sq
        )
        sigma2_sq = (
            cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5]
            - mu2_sq
        )
        sigma12 = (
            cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5]
            - mu1_mu2
        )

        ssim_map = (
            (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        ) / (
            (mu1_sq + mu2_sq + C1)
            * (sigma1_sq + sigma2_sq + C2)
        )

        scores.append(ssim_map.mean())

    return float(np.mean(scores))
