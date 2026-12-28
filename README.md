# Sharper pictures

A worker plugin for Alcova. It makes small portraits and covers up to four times larger, and sharper, with
[SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) (Apache 2.0). It returns a new picture and never touches the original.

- **Needs:** an NVIDIA card with 8 GB, and about 12 GB of disk for the model and packages. Tried on an RTX 2070.
- **Without a card:** it uses [4xNomosWebPhoto RealPLKSR](https://openmodeldb.info/models/4x-NomosWebPhoto-RealPLKSR) by Philip
  Hofmann (CC BY 4.0) instead, from 10 seconds to more than a minute for a picture. The result is softer. SeedVR2 needs many minutes there.
- **Setup:** `setup.sh` fetches the packages, the model (checked against its hash) and [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
  (GPL 3), which it uses as a library.
- **Tests:** `uv run --no-project --with pytest --with pillow python -m pytest tests`
