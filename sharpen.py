"""SeedVR2 through ComfyUI's own parts, without its server. One picture in, a larger one out."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'engine'))
import torch  # noqa: E402
import comfy.model_management as cards  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import numpy as np  # noqa: E402
from comfy_extras import nodes_seedvr as sv  # noqa: E402
from PIL import Image  # noqa: E402

import seethrough  # noqa: E402
import trained  # noqa: E402

SEED = 7            # the same picture always gives the same result
SMALL_CARD = 11 * 2**30
WORKING = int(2.5 * 2**30)
TILE = 128          # 1024 pixels: the picture is made in parts this large on a small card


def keep_loaded():
    """On a card of 8 GB the engine moves each model off for the next one, a third of all the time. Both fit together
    when it is told what decoding in tiles really needs."""
    load = cards.load_models_gpu

    def fits(models, memory_required=0, **how):
        how.pop('minimum_memory_required', None)
        return load(models, memory_required=min(memory_required, WORKING), **how)
    cards.load_models_gpu = fits


def tensor(im):
    return torch.from_numpy(np.asarray(im.convert('RGB'), np.float32) / 255)[None]


class Sharpener:
    draws = True        # detail that isn't there, and how much depends on what it starts from

    def __init__(self):
        w = os.path.join(HERE, 'weights')
        self.small_card = torch.cuda.get_device_properties(0).total_memory < SMALL_CARD
        if self.small_card:
            keep_loaded()
        with torch.inference_mode():
            self.model = comfy.sd.load_diffusion_model(os.path.join(w, 'seedvr2_3b_int8_convrot.safetensors'))
            self.vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(os.path.join(w, 'seedvr2_ema_vae_fp16.safetensors')))

    def trained(self):
        """The model with what it learned from photos and covers, for as long as this is open. Gives False without the file."""
        return trained.wear(self.model, os.path.join(HERE, 'weights', 'trained.safetensors'))

    def make(self, im, size, step=lambda done: None):
        """The picture at `size`. See-through parts keep their shape: the model only knows solid pictures."""
        im, alpha = seethrough.apart(im)
        with torch.inference_mode():
            big = comfy.utils.common_upscale(tensor(im).movedim(-1, 1), *size, 'lanczos', 'disabled').movedim(1, -1)
            latent = {'samples': self.vae.encode(sv.SeedVR2Preprocess.execute(big).args[0])}
            step(0.35)
            yes, no = sv.SeedVR2Conditioning.execute(self.model, latent).args[:2]
            x = comfy.sample.fix_empty_latent_channels(self.model, latent['samples'])
            noise = comfy.sample.prepare_noise(x, SEED)
            x = comfy.sample.sample(self.model, noise, 1, 1.0, 'euler', 'simple', yes, no, x, denoise=1.0, disable_pbar=True, seed=SEED)
            step(0.65)
            out = self.vae.decode_tiled(x, tile_x=TILE, tile_y=TILE, overlap=8) if self.small_card else self.vae.decode(x)
            out = sv.SeedVR2PostProcessing.execute(out, big, 'lab').args[0]
        a = out.reshape(-1, *out.shape[-3:])[0].float().cpu().numpy()
        if not np.isfinite(a).all():
            raise RuntimeError('the graphics card gave no usable picture')
        return seethrough.together(Image.fromarray((a.clip(0, 1) * 255).round().astype(np.uint8)[..., :3]), alpha)
