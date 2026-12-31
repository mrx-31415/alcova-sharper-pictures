# Sharper pictures

Makes the photos of performers and the covers of scenes in [Alcova](https://github.com/mrx-31415/alcova) larger and sharper, on your own computer.

![Three soft, compressed pictures become sharp as a line goes over them](docs/soft.webp)

*Blurry and full of compression, as covers of old videos can be.*

![Three small photos become larger and sharper](docs/small.webp)

*Small photos, 240 pixels wide.*

## What it does

- **Small pictures become large.** Up to four times larger, up to 1600 pixels on the longest side. A large one keeps its size and only
  becomes sharper.
- **Soft covers become clear.** The model was trained further for this plugin, on good, small, blurry and much compressed pictures of people.
  One model does them all, so there is nothing to choose.
- **Small faces are made once more, by themselves.** In a wide picture a face may be only a few dozen pixels wide, too small for the model to
  draw well along with the rest.
- **The original is always kept.** The sharper one is used as soon as it is made. Compare the two at any time, and go back with one press.

![Close by: three faces, before and after](docs/close.jpg)

It draws detail that a small picture doesn't have, so a face can come out a little different,
and small letters can turn into others. If that happens, go back to the original.

## How to use it

1. In Alcova, open **Settings → Plugins**, install **Sharper pictures** and choose the computer it runs on.
2. For one picture, open the performer or scene, press **Edit** and then **Improve photo** or **Improve cover**.
3. For many, use **Select several** in a list, or **Small photos and covers** in the plugin's settings for all that are small.

## What it needs

A Linux computer: the one Alcova runs on, or another that is joined to it as a worker.

| | With an NVIDIA card | Without one |
|---|---|---|
| **Needs** | 8 GB of graphics memory or more | Any processor |
| **Result** | The best, as on this page | Softer: a simpler model without this training |
| **A picture takes** | A few seconds | From 10 seconds to more than a minute |
| **Disk** | About 12 GB | Much less, as the large model isn't fetched |

Which of the two it uses is found out by itself. It hasn't been tried on Windows, Mac or cards of other makes.

`setup.sh` fetches the packages, [ComfyUI](https://github.com/comfyanonymous/ComfyUI), used as a library, and the models, which are checked
against their hashes. After that nothing leaves your own computers.

## The photos on this page

They are free of copyright (CC0), and were made small or soft for this page before the plugin got them. [Who took them](docs/PHOTOS.md).

## Working on it

- Tests: `uv run --no-project --with pytest --with pillow --with numpy python -m pytest tests`
- `scripts/pictures.py` makes the pictures on this page.
- `python3 scripts/build.py` makes the package and the list for Alcova in `dist/`.
- A release: raise `version` in `plugin.toml`, then push a tag such as `v1.0.0`. GitHub runs the tests, builds and publishes it.

## Licences

The plugin is AGPL-3.0. What it fetches has its own: SeedVR2 by ByteDance Seed and our
[addition to it](https://huggingface.co/mrx-31415/stash-models#sharper-pictures) are Apache 2.0, ComfyUI is GPL-3.0, YuNet, which finds the small
faces, is MIT, and
[4xNomosWebPhoto RealPLKSR](https://openmodeldb.info/models/4x-NomosWebPhoto-RealPLKSR) by Philip Hofmann, for computers without a card, is
CC BY 4.0.
