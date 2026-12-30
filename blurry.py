"""For originals that are blurry themselves: a frame of an old video, enlarged and strongly compressed. They hold no texture to put
back, so `texture.settle` would only take away what the model draws. What they do have is bands and squares from the compression."""
import numpy as np
from PIL import Image

from texture import LIGHT, blur

FALLS = -2.1        # good photos lie between -1 and -1.6
VERY = -2.45        # from here on the crispest of the trained models was liked best, in a blind comparison
SMALL = 14          # a larger step than this, in levels, is an edge of the picture itself
GRAIN = 5           # levels. The model draws softer from a grainy picture, and harder from a clean one:
CLEAN = .65         # this much of the harder one looks best
REACH = 10          # pixels of the result. Colours are evened out over some of these


def light(im):
    return np.asarray(im.convert('RGB'), np.float32) @ LIGHT


def falls(im):
    """How fast the detail falls off from features to texture, in powers of two for each half octave."""
    y = light(im)
    f = np.fft.rfft2((y - y.mean()) * np.outer(np.hanning(y.shape[0]), np.hanning(y.shape[1])))
    r = np.hypot(np.fft.fftfreq(y.shape[0])[:, None], np.fft.rfftfreq(y.shape[1])[None])
    p = np.abs(f) ** 2
    coarse, fine = (np.log2(p[(r >= a) & (r < a * 2 ** .5)].mean() + 1e-6) for a in (.088, .25))
    return float((fine - coarse) / 3)


def far_gone(im):
    """So blurry, or so much compressed, that the finest detail is only what the compression made. Half as large, it shows."""
    half = im.resize((im.width // 2, im.height // 2), Image.BOX)
    return min(half.size) >= 160 and falls(im) >= FALLS and falls(half) < FALLS


def is_blurry(im):
    return min(im.size) >= 160 and (falls(im) < FALLS or far_gone(im))      # a tiny one is small, not blurry: the model is made for those


def training(im):
    """Which training suits a blurry picture. It was made with and liked on covers, which are wide. Faces keep the model as it is."""
    if im.width <= im.height:
        return None
    return 'very-soft' if falls(im) < VERY or far_gone(im) else 'soft'


def without_squares(im, n=4):
    """Evens out the small steps along the lines of a compression's blocks. Texture and edges stay."""
    a = np.asarray(im.convert('RGB'), np.float32).copy()
    for _ in range(4):                  # across, down, and both once more
        k = np.arange(n, a.shape[1] - 1, n)
        p1, p0, q0, q1 = a[:, k - 2], a[:, k - 1], a[:, k], a[:, k + 1]
        extra = np.where(np.abs(q0 - p0) < SMALL, (q0 - p0) - ((p0 - p1) + (q1 - q0)) / 2, 0)
        a[:, k - 1] += extra * .375
        a[:, k - 2] += extra * .125
        a[:, k] -= extra * .375
        a[:, k + 1] -= extra * .125
        a = a.swapaxes(0, 1)
    return whole(a)


def whole(a):
    return Image.fromarray(a.clip(0, 255).round().astype(np.uint8))


def follow(colour, guide, r, eps=30):
    """The colour as a slowly changing function of the light: it follows the edges there, and has no steps of its own."""
    def near(a):
        return blur(a, r / 1.7)
    g, c = near(guide), near(colour)
    k = (near(guide * colour) - g * c) / (near(guide * guide) - g * g + eps)
    return near(k) * guide + near(c - k * g)


def without_bands(a, keep=5, reach=12, most=4):
    """Strong compression leaves few levels in calm places, above all of colour, and the model draws their borders sharper."""
    y = a @ LIGHT
    soft, colours = blur(y, 1.5), []
    for x in ((a[..., 2] - y) * .564, (a[..., 0] - y) * .713):
        s = follow(x, soft, REACH)
        far = np.sqrt(np.maximum(blur((x - s) ** 2, REACH / 2), 0))
        w = np.clip((2 * keep - far) / keep, 0, 1)          # where a colour really changes and the light doesn't, it stays
        colours.append(x * (1 - w) + s * w)
    h, w = y.shape
    for far in (reach, reach // 2):
        d = round(far * .7)
        for i, j in ((0, far), (far, 0), (d, d), (d, -d)):
            wide = np.pad(y, far, 'edge')
            one, two = wide[far + i:far + i + h, far + j:far + j + w], wide[far - i:far - i + h, far - j:far - j + w]
            k = np.clip((most - np.maximum(abs(one - y), abs(two - y))) / (most * .4), 0, 1)
            y = y * (1 - k) + (one + two + 2 * y) / 4 * k
    r, b = y + colours[1] / .713, y + colours[0] / .564
    return np.stack([r, (y - LIGHT[0] * r - LIGHT[2] * b) / LIGHT[1], b], -1)


def make(sharpener, im, size, step):
    """Twice as long as another picture: the model draws it from a clean and from a grainy start."""
    dice = np.random.default_rng(7)     # the same picture always gives the same result
    if getattr(sharpener, 'draws', False):
        clean = np.asarray(sharpener.make(without_squares(im), size, lambda d: step(d * .45)), np.float32)
        start = np.asarray(im.convert('RGB').resize(size, Image.LANCZOS), np.float32)
        start = whole(start + dice.normal(0, GRAIN, start.shape[:2])[..., None])
        a = CLEAN * clean + (1 - CLEAN) * np.asarray(sharpener.make(start, size, lambda d: step(.45 + d * .45)), np.float32)
    else:
        a = np.asarray(sharpener.make(im, size, lambda d: step(d * .9)), np.float32)
    a = without_bands(a)
    return whole(a + dice.random(a.shape) + dice.random(a.shape) - 1)     # a little noise, or rounding makes new bands
