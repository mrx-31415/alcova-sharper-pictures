"""Keeps the model honest where the original knows better. It smooths the texture of skin and grain away, so that a face looks
like plastic, and it draws shadows and features harder than they are. Both show in the original, scale by scale."""
import numpy as np
from PIL import Image

BANDS = (0, 1, 2, 4, 8, 16)  # blur radii, in pixels of the result: what lies between each two is looked at by itself
FULL, NONE = 1.6, 2.6        # enlarged so many times or less, all texture is put back, and from the second on nothing: there
                             # the original has no texture at this scale, only the noise of its compression

LIGHT = np.array([.299, .587, .114], np.float32)


def most(size):
    """How much harder than the original something may be drawn, by its size in pixels of the original. The finest is what the
    model is for. From a few pixels on the original has it right."""
    return float(np.interp(size, (.5, .8, 1.6, 3.2, 5), (9, 1.6, 1.25, 1.08, 1)))


def blur(a, r):
    """Gaussian, on decimals: Pillow's own only takes whole numbers."""
    if not r:
        return a
    if r >= 8:                    # looks the same from a quarter of the size, and is many times faster
        h, w = a.shape
        small = np.asarray(Image.fromarray(a).resize((max(1, w // 4), max(1, h // 4)), Image.BOX), np.float32)
        return np.asarray(Image.fromarray(blur(small, r / 4)).resize((w, h), Image.BICUBIC), np.float32)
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


def settle(made, before, texture=0.85):
    """`made`, with as much texture as `before` has and no more contrast. Colours stay as the model made them."""
    times = made.width / before.width
    texture = texture * min(1, max(0, (NONE - times) / (NONE - FULL)))
    colours = np.asarray(made.convert('RGB'), np.float32)
    new = colours @ LIGHT
    old = np.asarray(before.convert('RGB').resize(made.size, Image.LANCZOS), np.float32) @ LIGHT
    news, olds = [blur(new, r) for r in BANDS], [blur(old, r) for r in BANDS]
    sure = float(np.interp(BANDS[-1] / times, (3, 6), (0, 1)))       # light and shade at large come from the original
    out = sure * olds[-1] + (1 - sure) * news[-1]
    for i, coarse in enumerate(BANDS[1:]):
        a, b = news[i] - news[i + 1], olds[i] - olds[i + 1]
        have, had = strength(a), strength(b)
        # A little more than the numbers ask for: neighbouring scales overlap, and put some of it back.
        out += a * np.minimum(1, most(coarse / times) * (had + .3) / have) ** 1.6
        if texture and coarse <= 4:
            out += texture * blur(np.sqrt(np.clip(1 - (have / had) ** 2, 0, 1)), 4) * b     # 0 where detail was kept or added
    # Only the light changes, in one go: every rounding on the way adds a little noise.
    return Image.fromarray(np.clip(colours + (out - new)[..., None], 0, 255).round().astype(np.uint8))
