r"""Linear filtering from first principles.

Gaussian kernel  G_sigma(x) = exp(-x^2 / 2 sigma^2) / Z, truncated at 3 sigma.
The 2-D Gaussian is separable, G(x, y) = G(x) G(y), so an image is smoothed by
two 1-D convolutions: O(k) instead of O(k^2) work per pixel.

Derivative of Gaussian: d/dx (I * G) = I * dG/dx  with
dG/dx = -x / sigma^2 G(x)  -- smoothing and differentiation in one pass.

Sobel = (smoothing [1 2 1]) outer (central difference [-1 0 1]); a
discrete approximation of derivative-of-Gaussian at sigma ~ 1.

Motion blur: a ball moving with image velocity w during exposure time tau is
convolved with a line kernel of length |w| tau along w.  In the Fourier domain
a box of length L multiplies the spectrum by sinc(L omega / 2), suppressing
high spatial frequencies along the motion direction -- which is why fast
balls lose their edges and why detectors miss them.
"""
from __future__ import annotations

import numpy as np


def gaussian_kernel1d(sigma: float, truncate: float = 3.0, order: int = 0) -> np.ndarray:
    r = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-r, r + 1, dtype=float)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    if order == 1:
        g = -x / sigma ** 2 * g
        g /= -np.sum(x * g)  # unit response to a unit ramp: sum x g'(x) = -1
    return g


def convolve1d(img: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """'same' correlation-free convolution with reflect padding, vectorised over taps."""
    r = len(k) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img.astype(float), pad, mode="reflect")
    out = np.zeros(img.shape, float)
    n = img.shape[axis]
    kf = k[::-1]  # convolution flips the kernel
    for i, w in enumerate(kf):
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    g = gaussian_kernel1d(sigma)
    return convolve1d(convolve1d(img, g, 0), g, 1)


def sobel(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.array([1.0, 2.0, 1.0]) / 4
    d = np.array([1.0, 0.0, -1.0]) / 2  # flipped by convolve1d -> central difference
    gx = convolve1d(convolve1d(img, s, 0), d, 1)
    gy = convolve1d(convolve1d(img, d, 0), s, 1)
    return gx, gy


def motion_blur_kernel(length: float, angle: float, size: int | None = None) -> np.ndarray:
    """Normalised line kernel (anti-aliased by supersampling)."""
    size = size or int(np.ceil(length)) | 1
    size = max(size, 3)
    k = np.zeros((size, size))
    c = size // 2
    for s in np.linspace(-length / 2, length / 2, max(4 * int(length), 8)):
        x, y = c + s * np.cos(angle), c + s * np.sin(angle)
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < size and 0 <= y0 + dy < size:
                k[y0 + dy, x0 + dx] += w
    return k / k.sum()
