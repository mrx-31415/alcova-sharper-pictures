"""Small faces, made once more by themselves. In a whole cover the model has only a few of its own pixels for them, and they come out
odd. Made larger with what is around them, and put back in their place, they look more like the person."""
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FINDER = os.path.join(HERE, 'weights', 'face_detection_yunet_2023mar.onnx')
LOOK = 1280         # the finder looks at the picture this large
SURE = .8
LEAST, MOST = 24, 80        # how wide a face is in the result. Below, there is nothing of it to draw from; above, it is fine as it is
AROUND = 5          # the part made again is this many faces wide
SIDE = 1024         # and is made this large
MANY = 12           # each takes about two seconds


def find(im, size):
    """The small faces of a picture: x, y, width and height in the result, the largest first."""
    if not os.path.exists(FINDER):
        return []
    import cv2
    times = LOOK / max(size)
    small = im.convert('RGB').resize([max(32, round(s * times)) for s in size], Image.BICUBIC)
    finder = cv2.FaceDetectorYN.create(FINDER, '', small.size, SURE)
    _, found = finder.detect(np.asarray(small)[..., ::-1].copy())
    faces = [[float(v / times) for v in f[:4]] for f in (found if found is not None else [])]
    return sorted((f for f in faces if LEAST <= f[2] < MOST), key=lambda f: -f[2])[:MANY]


def place(face, size):
    """The square around a face, inside the picture: left, top, side."""
    x, y, w, h = face
    side = int(min(max(AROUND * max(w, h), 192), *size, SIDE))
    left, top = (int(min(max(0, middle - side / 2), most - side)) for middle, most in ((x + w / 2, size[0]), (y + h / 2, size[1])))
    return left, top, side


def fade(side):
    """1 in the middle, and down to 0 at the edges, so that nobody sees where the part begins."""
    r = np.clip(np.minimum(np.arange(side), side - 1 - np.arange(side)) / max(8, side // 5), 0, 1)
    return (r[:, None] * r[None])[..., None].astype(np.float32)


def again(sharpener, before, made, faces, step=lambda done: None):
    a, times = np.asarray(made.convert('RGB'), np.float32).copy(), made.width / before.width
    solid = before.convert('RGB')
    for i, face in enumerate(faces):
        x, y, side = place(face, made.size)
        k = side / times / SIDE
        part = solid.transform((SIDE, SIDE), Image.AFFINE, (k, 0, x / times, 0, k, y / times), Image.BICUBIC)
        part = sharpener.make(part, (SIDE, SIDE), lambda d, i=i: step((i + d) / len(faces))).convert('RGB').resize((side, side), Image.LANCZOS)
        w = fade(side)
        a[y:y + side, x:x + side] = a[y:y + side, x:x + side] * (1 - w) + np.asarray(part, np.float32) * w
    return Image.fromarray(a.clip(0, 255).round().astype(np.uint8))
