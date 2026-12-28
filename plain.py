"""For a computer without a graphics card: a simpler model, in seconds instead of many minutes. It invents less, and is softer."""
import os

import numpy as np
import torch
from PIL import Image
from spandrel import ModelLoader

import seethrough

HERE = os.path.dirname(os.path.abspath(__file__))
PART, EDGE = 192, 16        # small parts, so a cancel is noticed soon


class Sharpener:
    def __init__(self):
        self.model = ModelLoader(device='cpu').load_from_file(os.path.join(HERE, 'weights', 'webphoto-realplksr.safetensors')).eval()

    def make(self, im, size, step=lambda done: None):
        im, alpha = seethrough.apart(im)
        x = torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)[None]
        s, (h, w) = self.model.scale, x.shape[2:]
        out = torch.zeros(3, h * s, w * s)
        parts = [(y, z) for y in range(0, h, PART) for z in range(0, w, PART)]
        with torch.inference_mode():
            for i, (y, z) in enumerate(parts):
                t, l, b, r = max(0, y - EDGE), max(0, z - EDGE), min(h, y + PART), min(w, z + PART)
                made = self.model(x[:, :, t:min(h, b + EDGE), l:min(w, r + EDGE)])[0]
                out[:, y * s:b * s, z * s:r * s] = made[:, (y - t) * s:(b - t) * s, (z - l) * s:(r - l) * s]
                step((i + 1) / len(parts))
        a = (out.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
        return seethrough.together(Image.fromarray(a).resize(size, Image.LANCZOS), alpha)
