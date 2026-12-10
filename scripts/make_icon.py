"""Turn the NeuronYard icon artwork into build/icon.png and build/icon.ico.

The artwork (build/icon-source.png) is a rounded tile on a black square.
This cuts the tile out with transparent corners, then saves:
  build/icon.png  256x256 (window and taskbar icon)
  build/icon.ico  16-256 px (Desktop shortcut)

Usage: .venv\\Scripts\\python.exe scripts\\make_icon.py [path\\to\\new-artwork.png]
Passing a path copies that image to build/icon-source.png first.
"""
import os
import shutil
import sys

from PIL import Image, ImageChops, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "build")
SRC = os.path.join(OUT, "icon-source.png")

if len(sys.argv) > 1:
    shutil.copyfile(sys.argv[1], SRC)

art = Image.open(SRC).convert("RGB")

# Find the tile: everything brighter than the pure-black surround.
lit = art.convert("L").point(lambda v: 255 if v > 2 else 0)
left, top, right, bottom = lit.getbbox()
side = max(right - left, bottom - top)
cx, cy = (left + right) / 2, (top + bottom) / 2
box = (round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2))
tile = art.crop(box).convert("RGBA")

# Rounded mask drawn 4x larger for smooth edges, inset a hair so no black rim shows.
S = tile.width
k = 4
big = Image.new("L", (S * k, S * k), 0)
inset = 3 * k
radius = round(S * 0.225) * k
ImageDraw.Draw(big).rounded_rectangle([inset, inset, S * k - inset, S * k - inset], radius=radius, fill=255)
mask = big.resize((S, S), Image.LANCZOS)
tile.putalpha(ImageChops.multiply(mask, tile.getchannel("A")))

# Pad slightly so the icon sits like other Windows icons.
pad = round(S * 0.03)
canvas = Image.new("RGBA", (S + 2 * pad, S + 2 * pad), (0, 0, 0, 0))
canvas.alpha_composite(tile, (pad, pad))

icon = canvas.resize((256, 256), Image.LANCZOS)
icon.save(os.path.join(OUT, "icon.png"))
canvas.resize((256, 256), Image.LANCZOS).save(
    os.path.join(OUT, "icon.ico"),
    sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
)
print(f"tile {box}, saved icon.png and icon.ico in {OUT}")
