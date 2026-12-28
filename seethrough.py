"""Models only know solid pictures: what is see-through is taken off before, and put back after."""
from PIL import Image


def apart(im):
    if not im.has_transparency_data:
        return im.convert('RGB'), None
    im = im.convert('RGBA')
    return Image.alpha_composite(Image.new('RGBA', im.size, (128, 128, 128, 255)), im).convert('RGB'), im.getchannel('A')


def together(made, alpha):
    if alpha is not None:
        made.putalpha(alpha.resize(made.size, Image.LANCZOS))
    return made
