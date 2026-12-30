"""Makes the pictures of the README: what went in and what came out, with a line that goes over it, and still pairs.

python3 scripts/pictures.py FOLDER, with FOLDER/in/NAME.jpg and FOLDER/out/NAME.jpg. The photos are named in docs/PHOTOS.md.
"""
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs')
# Which part of each shows: left, top and width, as parts of the picture. The height follows from the shape.
SOFT = {'lavender-worn34': (.36, .1, .4), 'lake-worn26': (.24, .1, .34), 'rocks-worn34': (.3, .05, .34)}
SMALL = {'summer-tiny240': (.2, .1, .62), 'river-tiny240': (.2, .02, .62), 'blossom-tiny240': (.27, .54, .46)}


def part(folder, side, name, box, size):
    im = Image.open(os.path.join(folder, side, name + '.jpg')).convert('RGB')
    x, y, w = box
    px, h = w * im.width, w * im.width * size[1] / size[0]
    left, top = x * im.width, min(y * im.height, im.height - h)
    return im.resize(size, Image.BICUBIC, (left, top, left + px, top + h))


def label(im, x, text, right=False):
    d, f = ImageDraw.Draw(im), ImageFont.load_default(15)
    w = d.textlength(text, font=f)
    x = x - w - 26 if right else x + 10
    d.rounded_rectangle((x, 10, x + w + 16, 34), 7, fill=(0, 0, 0))
    d.text((x + 8, 13), text, font=f, fill='white')


def moving(folder, parts, to, size=(300, 380), gap=6):
    pairs = [[part(folder, s, n, b, size) for s in ('in', 'out')] for n, b in parts.items()]
    w = len(pairs) * (size[0] + gap) - gap
    frames, times = [], []

    def frame(at, ms):
        im = Image.new('RGB', (w, size[1]), 'white')
        for i, (before, after) in enumerate(pairs):
            one, x = before.copy(), round(at * size[0])
            one.paste(after.crop((0, 0, x, size[1])), (0, 0))
            if 0 < x < size[0]:
                ImageDraw.Draw(one).rectangle((x - 1, 0, x, size[1]), fill='white')
            im.paste(one, (i * (size[0] + gap), 0))
        if at in (0, 1):
            label(im, 0, 'After' if at else 'Before')
        frames.append(im)
        times.append(ms)
    steps = 22
    ease = [(1 - math.cos(math.pi * i / steps)) / 2 for i in range(1, steps)]
    frame(0, 1300)
    for a in ease:
        frame(a, 45)
    frame(1, 2200)
    for a in reversed(ease):
        frame(a, 30)
    path = os.path.join(HERE, to)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=times, loop=0, quality=82, method=6)
    print(to, os.path.getsize(path) >> 10, 'KB')


def pairs(folder, parts, to, size=(440, 330), gap=6):
    im = Image.new('RGB', (2 * size[0] + gap, len(parts) * (size[1] + gap) - gap), 'white')
    for i, (n, b) in enumerate(parts.items()):
        for j, s in enumerate(('in', 'out')):
            im.paste(part(folder, s, n, b, size), (j * (size[0] + gap), i * (size[1] + gap)))
    label(im, 0, 'Before')
    label(im, im.width, 'After', right=True)
    path = os.path.join(HERE, to)
    im.save(path, quality=88)
    print(to, os.path.getsize(path) >> 10, 'KB')


if __name__ == '__main__':
    moving(sys.argv[1], SOFT, 'soft.webp')
    moving(sys.argv[1], SMALL, 'small.webp')
    pairs(sys.argv[1], {'redhead-worn26': (.36, .1, .4), 'makeup-worn26': (.3, .06, .4), 'lake-worn34': (.26, .16, .26)}, 'close.jpg')
