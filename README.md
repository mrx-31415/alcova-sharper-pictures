# Sharper pictures

A plugin for [Alcova](https://github.com/mrx-31415/alcova) that makes performers' photos and scenes' covers larger and sharper, with
[SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-3B). You compare the two and choose which to keep. The original is never touched.

- A small picture becomes up to four times larger, up to 1600 pixels on its longest side. A large one keeps its size and only becomes sharper.
- The model tends to smooth skin and to draw shadows too hard. The plugin compares its result with the original, puts the original's fine
  texture back and keeps the contrast close to it. How much texture is a setting.
- An original that is blurry itself, such as a frame of an old video, has no texture to put back. It is drawn twice instead, from a clean
  and from a grainy start, and the bands that compression left in its colours are evened out.
- It draws detail that a small picture doesn't have, so a face can come out a little different. That is why nothing is kept before you have looked.

## What it needs

- **A Linux computer with an NVIDIA card of 8 GB**, joined to Alcova as a worker, and about 12 GB of disk for the model and packages. Tried
  on an RTX 2070: 2 to 3 seconds for most pictures, up to 11 for the largest, and twice that for blurry ones. The first one takes about 10.
- **Without a card** it uses a simpler model, which takes from 10 seconds to more than a minute for a picture. The result is softer.
- Not tried on Windows, Mac or cards of other makes.

`setup.sh` fetches the packages, [ComfyUI](https://github.com/comfyanonymous/ComfyUI), used as a library, and the models, which are checked
against their hashes. After that nothing leaves your own computers.

## Working on it

- Tests: `uv run --no-project --with pytest --with pillow --with numpy python -m pytest tests`
- `python3 scripts/build.py` makes the package and the list for Alcova in `dist/`.
- A release: raise `version` in `plugin.toml`, then push a tag such as `v1.0.0`. GitHub runs the tests, builds and publishes it.

## Licences

The plugin is AGPL-3.0. What it fetches has its own: SeedVR2 by ByteDance Seed is Apache 2.0, ComfyUI is GPL-3.0, and
[4xNomosWebPhoto RealPLKSR](https://openmodeldb.info/models/4x-NomosWebPhoto-RealPLKSR) by Philip Hofmann, for computers without a card, is
CC BY 4.0.
