"""SeedVR2 through ComfyUI's own parts, without its server. One picture in, a larger one out."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'engine'))
import torch  # noqa: E402
from comfy.cli_args import args  # noqa: E402

args.cpu = not torch.cuda.is_available()      # read when the next lines are loaded
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import numpy as np  # noqa: E402
from comfy_extras import nodes_seedvr as sv  # noqa: E402
from PIL import Image  # noqa: E402

SEED = 7            # the same picture always gives the same result


def tensor(im):
    return torch.from_numpy(np.asarray(im.convert('RGB'), np.float32) / 255)[None]


class Sharpener:
    def __init__(self):
        w = os.path.join(HERE, 'weights')
        with torch.inference_mode():
            self.model = comfy.sd.load_diffusion_model(os.path.join(w, 'seedvr2_3b_int8_convrot.safetensors'))
            self.vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(os.path.join(w, 'seedvr2_ema_vae_fp16.safetensors')))

    def make(self, im, size, step=lambda done: None):
        """The picture at `size`. See-through parts keep their shape: the model only knows solid pictures."""
        alpha = im.convert('RGBA').getchannel('A') if im.has_transparency_data else None
        if alpha is not None:
            im = Image.alpha_composite(Image.new('RGBA', im.size, (128, 128, 128, 255)), im.convert('RGBA'))
        with torch.inference_mode():
            big = comfy.utils.common_upscale(tensor(im).movedim(-1, 1), *size, 'lanczos', 'disabled').movedim(1, -1)
            latent = {'samples': self.vae.encode(sv.SeedVR2Preprocess.execute(big).args[0])}
            step(0.35)
            yes, no = sv.SeedVR2Conditioning.execute(self.model, latent).args[:2]
            x = comfy.sample.fix_empty_latent_channels(self.model, latent['samples'])
            noise = comfy.sample.prepare_noise(x, SEED)
            x = comfy.sample.sample(self.model, noise, 1, 1.0, 'euler', 'simple', yes, no, x, denoise=1.0, disable_pbar=True, seed=SEED)
            step(0.65)
            out = sv.SeedVR2PostProcessing.execute(self.vae.decode(x), big, 'lab').args[0]
        a = out.reshape(-1, *out.shape[-3:])[0].float().cpu().numpy()
        if not np.isfinite(a).all():
            raise RuntimeError('the graphics card gave no usable picture')
        made = Image.fromarray((a.clip(0, 1) * 255).round().astype(np.uint8)[..., :3])
        if alpha is not None:
            made.putalpha(alpha.resize(size, Image.LANCZOS))
        return made
