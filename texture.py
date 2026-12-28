"""Puts back the fine texture that the model smooths away. It sharpens edges, but takes grain and the texture of skin for
noise, above all in good photos, and then a face looks like plastic. The original still has the real texture."""
import numpy as np
from PIL import Image

BANDS = (0, 1, 2, 4)        # blur radii, in pixels of the result: the texture between each two is looked at by itself
FULL, NONE = 1.6, 2.6       # enlarged so many times or less it is all put back, and from the second on nothing: there the
                            # original has no texture at this scale, only the noise of its compression


def blur(a, r):
    """Gaussian, on decimals: Pillow's own only takes whole numbers."""
    if not r:
        return a
    n = int(3 * r + .5)
    k = np.exp(-.5 * (np.arange(-n, n + 1) / r) ** 2).astype(np.float32)
    k /= k.sum()
    for axis in (0, 1):
        wide = np.pad(a, [(n, n) if x == axis else (0, 0) for x in (0, 1)], 'edge')
        size, out = a.shape[axis], np.zeros_like(a)
        for i, w in enumerate(k):
            out += w * (wide[i:i + size] if axis == 0 else wide[:, i:i + size])
        a = out
    return a


def strength(a):
    """How much texture there is around each place, over some 12 pixels. Worked out at a quarter of the size: it changes slowly."""
    h, w = a.shape
    small = Image.fromarray(a * a).resize((max(1, w // 4), max(1, h // 4)), Image.BOX)
    return np.sqrt(np.maximum(np.asarray(Image.fromarray(blur(np.asarray(small, np.float32), 3)).resize((w, h), Image.BILINEAR)), 1e-6))


def back(made, before, much=0.85):
    """`made` with the texture of `before` where `made` has less of it. Colours and edges stay as the model made them."""
    times = made.width / before.width
    much = much * min(1, max(0, (NONE - times) / (NONE - FULL)))
    if much <= 0:
        return made
    y, cb, cr = made.convert('RGB').convert('YCbCr').split()
    new = np.asarray(y, np.float32)
    old = np.asarray(before.convert('RGB').convert('L').resize(made.size, Image.LANCZOS), np.float32)
    out = new.copy()
    for fine, coarse in zip(BANDS, BANDS[1:]):
        a, b = blur(new, fine) - blur(new, coarse), blur(old, fine) - blur(old, coarse)
        have, had = strength(a), strength(b)
        lost = np.sqrt(np.clip(1 - (have / had) ** 2, 0, 1))      # 0 where the model kept or added detail
        out += much * blur(lost, 4) * b
    return Image.merge('YCbCr', (Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8)), cb, cr)).convert('RGB')
