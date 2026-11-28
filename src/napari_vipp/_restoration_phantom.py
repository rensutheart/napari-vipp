"""Generate the cell-inspired fluorescence restoration demonstration.

This is synthetic scenery, not acquired microscopy or a biological model.
The image and the accompanying PSF use the same calibrated ZYX grid.
"""

import numpy as np
from scipy import ndimage as ndi

SHAPE = (16, 512, 512)
SPACING = (0.30, 0.10, 0.10)  # ZYX, micrometres
SEED = 639117


def _kernels():
    kernels = []
    for half_width, sigma in zip((4, 8, 8), (1.05, 2.10, 2.10), strict=True):
        offsets = np.arange(-half_width, half_width + 1, dtype=np.float64)
        weights = np.exp(-0.5 * (offsets / sigma) ** 2)
        kernels.append(weights / weights.sum())
    return kernels


def fluorescence_psf():
    """The exact finite, centred, unit-sum blur kernel (float32 storage)."""
    return np.einsum("i,j,k->ijk", *_kernels()).astype(np.float32)


def _stroke(image, z, y, x, strength):
    """Splat a subpixel curve trilinearly, weighting by path length."""
    coords = np.broadcast_arrays(z, y, x)
    length = np.sqrt(
        np.gradient(coords[2]) ** 2
        + np.gradient(coords[1]) ** 2
        + (0.7 * np.gradient(coords[0])) ** 2
    )
    base = [np.floor(v).astype(int) for v in coords]
    frac = [v - j for v, j in zip(coords, base, strict=True)]
    for offsets in np.ndindex(2, 2, 2):
        indices = tuple(j + o for j, o in zip(base, offsets, strict=True))
        weights = length * strength
        inside = np.ones(length.shape, dtype=bool)
        for f, o, i, n in zip(frac, offsets, indices, image.shape, strict=True):
            weights = weights * (f if o else 1 - f)
            inside &= (i >= 0) & (i < n)
        np.add.at(image, tuple(i[inside] for i in indices), weights[inside])


def _cell(tracks, glow, rng, xx, yy, *, cx, cy, angle, major, minor, cz, phase):
    ca, sa = np.cos(angle), np.sin(angle)
    tau = 2 * np.pi

    def rim(t):
        return (
            1
            + 0.13 * np.cos(3 * t + phase)
            + 0.07 * np.cos(5 * t - 0.8 * phase)
            + 0.045 * np.cos(7 * t + 1.5)
        )

    def world(u, v):
        return cy + u * sa + v * ca, cx + u * ca - v * sa

    def polar(t, r):
        return major * r * rim(t) * np.cos(t), minor * r * rim(t) * np.sin(t)

    def stroke(z, uv, brightness):
        _stroke(tracks, z, *world(*uv), brightness)

    u = (xx - cx) * ca + (yy - cy) * sa
    v = -(xx - cx) * sa + (yy - cy) * ca
    theta = np.arctan2(v / minor, u / major)
    r = np.sqrt((v / minor) ** 2 + (u / major) ** 2) / rim(theta)
    nucleus = np.hypot(
        (u + major * 0.09) / (major * 0.24), (v + minor * 0.055) / (minor * 0.325)
    )
    mask = 1 / (1 + np.exp(np.clip((r - 0.97) * 59, -75, 75)))
    hole = 0.1 + 0.9 / (1 + np.exp(np.clip((1 - nucleus) * 9, -75, 75)))
    thickness = 1.25 + 1.25 * np.exp(-2 * r * r)
    for z, plane in enumerate(glow):
        plane += (
            0.04 * mask * hole * np.exp(-0.5 * ((np.float32(z) - cz) / thickness) ** 2)
        ).astype(np.float32)

    # An irregular cortex, bright short edges and a faint nuclear envelope.
    t = np.linspace(0, tau, 1700)
    for delta, brightness in ((0, 0.45), (0.022, 0.17)):
        uv = polar(t, 0.97 - delta + 0.008 * np.sin(13 * t + phase))
        stroke(
            cz + 0.55 * np.sin(2 * t + phase),
            uv,
            brightness * (0.7 + 0.3 * np.sin(3 * t + phase)),
        )
    for _ in range(5):
        start = rng.uniform(0, tau)
        t = np.linspace(start, start + rng.uniform(0.20, 0.70), 400)
        uv = polar(t, rng.uniform(0.91, 0.97) + 0.014 * np.sin(9 * t + phase))
        stroke(cz + rng.uniform(-1.2, 1.2), uv, rng.uniform(0.33, 0.68))
    t = np.linspace(0, tau, 800)
    u = -0.09 * major + 0.235 * major * (1 + 0.04 * np.cos(3 * t + phase)) * np.cos(t)
    v = -0.055 * minor + 0.32 * minor * (1 + 0.05 * np.sin(2 * t)) * np.sin(t)
    stroke(
        cz + 1.1 + 0.5 * np.sin(t), (u, v), 0.59 * (0.8 + 0.2 * np.cos(4 * t + phase))
    )

    # Branching radial filaments, tangential arcs and distorted small rings.
    for k in range(45):
        theta = tau * (k + rng.uniform(-0.4, 0.4)) / 45
        r0, r1, turn = (
            rng.uniform(0.29, 0.49),
            rng.uniform(0.68, 0.97),
            rng.uniform(-0.8, 0.8),
        )
        lean = 0.25 * np.sin(theta + phase)
        h0, h1, bend = (
            rng.uniform(-1.6, 1.8),
            rng.uniform(-1.7, 1.7),
            rng.uniform(-0.12, 0.12),
        )
        brightness = rng.uniform(0.40, 1.45)
        for branch in range(1 + (k % 4 == 0)):
            if branch:
                s = np.linspace(0.55, 1, 150)
                fork = rng.choice([-1, 1]) * rng.uniform(0.45, 1.0)
                weight = brightness * 0.68
            else:
                s = np.linspace(0, 1, 350)
                fork = 0
                weight = brightness * (0.76 + 0.24 * np.sin(s * np.pi))
            t = (
                theta
                + lean * s
                + turn * (1 - s) ** 1.6
                + bend * np.sin(np.pi * s)
                + fork * np.maximum(s - 0.55, 0) ** 1.3
            )
            uv = polar(t, r0 + (r1 - r0) * s)
            stroke(cz + h0 * (1 - s) + h1 * s + 0.65 * np.sin(np.pi * s), uv, weight)
    for _ in range(13):
        s = np.linspace(0, 1, 500)
        t = rng.uniform(0, tau) + rng.choice([-1, 1]) * rng.uniform(0.7, 2.6) * s
        r0 = rng.uniform(0.35, 0.84)
        r1 = np.clip(r0 + rng.uniform(-0.18, 0.18), 0.34, 0.93)
        uv = polar(t, r0 + (r1 - r0) * s + 0.045 * np.sin(np.pi * s))
        stroke(
            cz + rng.uniform(-1.8, 1.4) + np.sin(np.pi * s), uv, rng.uniform(0.30, 0.81)
        )
    for _ in range(31):
        theta = rng.uniform(0, tau)
        u, v = polar(theta, rng.uniform(0.33, 0.87))
        ry = rng.uniform(2.4, 6.3)
        rx, twist = ry * rng.uniform(0.65, 1.7), rng.uniform(0, tau)
        t = np.linspace(0, tau, 190)
        wiggle = 1 + 0.14 * np.sin(3 * t + theta)
        ring_u, ring_v = rx * np.cos(t) * wiggle, ry * np.sin(t) * wiggle
        uv = (
            u + ring_u * np.cos(twist) - ring_v * np.sin(twist),
            v + ring_u * np.sin(twist) + ring_v * np.cos(twist),
        )
        stroke(
            cz + rng.uniform(-2.5, 2.4) + 0.35 * np.sin(t), uv, rng.uniform(0.65, 1.45)
        )


def fluorescence_observation():
    """Count intensities with PSF blur, uneven background and detector noise."""
    rng = np.random.default_rng(SEED)
    yy, xx = np.indices(SHAPE[1:])
    tracks = np.zeros(SHAPE, dtype=np.float32)
    glow = np.zeros_like(tracks)
    for cx, cy, angle, major, minor, cz, phase in (
        (156, 150, -0.34, 137, 74, 6.8, 0.8),
        (363, 222, 1.06, 139, 78, 7.7, 2.2),
        (190, 368, -0.24, 153, 85, 7.1, 4.3),
    ):
        _cell(
            tracks,
            glow,
            rng,
            xx,
            yy,
            cx=cx,
            cy=cy,
            angle=angle,
            major=major,
            minor=minor,
            cz=cz,
            phase=phase,
        )
    image = ndi.gaussian_filter(tracks, (0.86, 0.86, 0.86), mode="constant")
    image += glow
    del tracks, glow
    image /= image.max()
    for axis, kernel in enumerate(_kernels()):
        image = ndi.convolve1d(image, kernel, axis=axis, mode="constant", cval=0)

    # Generate plane by plane to keep peak memory bounded. Consume the Poisson
    # stream first, then read noise, as in the original fluorescence demo.
    background = (
        0.018
        + 0.033 * np.exp(-0.5 * ((xx - 110) / 103) ** 2 - 0.5 * ((yy - 340) / 170) ** 2)
        + 0.028 * np.exp(-0.5 * ((xx - 360) / 142) ** 2 - 0.5 * ((yy - 86) / 101) ** 2)
        + 0.018 * xx / 511
    )
    counts = 1500
    for z, plane in enumerate(image):
        bg = background * (1 + 0.08 * np.cos((np.float32(z) - 6) / 4))
        plane[:] = rng.poisson((plane + bg) * counts)
    for plane in image:
        exposure = plane.astype(np.float64) / counts + rng.normal(
            0, 0.0016, plane.shape
        )
        plane[:] = np.maximum(0, exposure)
        plane *= counts
    return image
