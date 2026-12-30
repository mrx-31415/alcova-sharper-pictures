"""Small additions to the model (LoRA, rank 16), trained on soft and strongly compressed pictures. Each lies beside a layer of the
transformer: its result is added to what the layer gives. Without the file the model works as it comes."""
import os
import types
from contextlib import contextmanager

import comfy.utils
import torch

TOP = 6e4       # half precision ends at 65504


def block(self, vid, txt, vid_shape, txt_shape, emb, cache):
    """The engine's own block, with the text part kept below the limit of half precision. It lies close to it as it is, and an
    addition can push it over: then the whole picture is lost. The norm that follows evens out what this cuts off."""
    arg = _arg(self)
    size = arg(cache('vid_len', lambda: vid_shape.prod(-1)), cache('txt_len', lambda: txt_shape.prod(-1)))
    ada = {'emb': emb, 'hid_len': size, 'cache': cache, 'branch_tag': arg('vid', 'txt')}

    def plus(a, b):
        return (a.float() + b.float()).clamp(-TOP, TOP).to(a.dtype)
    v, t = self._norm_ada_in(self.attn_norm, vid, txt, 'attn', ada)
    v, t = self.attn(v, t, vid_shape, txt_shape, cache)
    v, t = self.ada(v, t, layer='attn', mode='out', **ada)
    vid, txt = v + vid, plus(t, txt)
    v, t = self._norm_ada_in(self.mlp_norm, vid, txt, 'mlp', ada)
    v, t = self._chunked_mlp(v, t)
    v, t = self.ada(v, t, layer='mlp', mode='out', **ada)
    return v + vid, plus(t, txt), vid_shape, txt_shape


def _arg(b):
    import sys
    return sys.modules[type(b).__module__].MMArg


def beside(layer, a, b):
    own = layer.forward

    def forward(x, *more, **named):
        nonlocal a, b
        if a.device != x.device:
            a, b = a.to(x.device), b.to(x.device)
        return own(x, *more, **named) + ((x.float() @ a.t()) @ b.t()).to(x.dtype)
    return forward


@contextmanager
def wear(model, file):
    if not file or not os.path.exists(file):
        yield False
        return
    dit, changed = model.model.diffusion_model, []
    with torch.inference_mode():
        parts = {k: v.float() for k, v in comfy.utils.load_torch_file(file).items()}
    try:
        for name in sorted({k[:-2] for k in parts}):
            layer = dit.get_submodule(name)
            layer.forward = beside(layer, parts[name + '.a'], parts[name + '.b'])
            changed.append(layer)
        for b in dit.blocks:
            b.forward = types.MethodType(block, b)
            changed.append(b)
        yield True
    finally:
        for m in changed:
            m.__dict__.pop('forward', None)       # its class has the real one
