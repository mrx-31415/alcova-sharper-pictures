#!/bin/sh
# Makes the plugin runnable: its packages, the engine, and 4 GB of models, each checked against its hash.
# The models are kept outside the plugin, so a new version doesn't fetch them again.
set -eu
cd "$(dirname "$0")"
[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
# The engine is ComfyUI (GPL 3), fetched from its own site and used as a library: no server, no pages.
commit=4543fb7c0eaf3a23800dfc3c7f574fdc64bd4bff
if [ "$(cat engine/.commit 2>/dev/null)" != "$commit" ]; then
  rm -rf ./engine ./engine.part
  mkdir engine.part
  curl -fsSL "https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/$commit" | tar -xz --strip-components=1 -C engine.part
  echo "$commit" > engine.part/.commit
  mv engine.part engine
fi
models="${XDG_CACHE_HOME:-${HOME:?}/.cache}/alcova-sharper-pictures"
mkdir -p "$models"
grep -v '^#' models.txt | while read -r file sum url; do
  if [ ! -f "$models/$file" ]; then
    echo "fetching $file"
    curl -fsSL -C - --retry 5 -o "$models/$file.part" "$url"
    echo "$sum  $models/$file.part" | sha256sum -c --quiet || { rm -f "${models:?}/${file:?}.part"; echo "$file isn't what it should be"; exit 1; }
    mv "$models/$file.part" "$models/$file"
  fi
done
ln -sfn "$models" weights
echo ready
