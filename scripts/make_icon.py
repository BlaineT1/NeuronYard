"""Draw NeuronYard's icon (a small 3-4-2 network with a violet-to-cyan glow) as build/icon.png and build/icon.ico.

It matches the logo drawn in the app (LogoMark in src/renderer/src/components/ui.tsx).
Usage: .venv\\Scripts\\python.exe scripts\\make_icon.py
"""
import os

from PIL import Image, ImageDraw, ImageFilter

S = 1024  # draw big, scale down for smoothness
STOPS = [(0.0, (179, 157, 255)), (0.5, (109, 139, 255)), (1.0, (45, 212, 238))]


def grad(t: float) -> tuple[int, int, int]:
    """Colour along the brand gradient, t in 0..1."""
    for (t0, c0), (t1, c1) in zip(STOPS, STOPS[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))
    return STOPS[-1][1]


img = Image.new("RGBA", (S, S), (0, 0, 0, 0))

# Rounded tile with a soft top light.
tile = Image.new("RGBA", (S, S), (0, 0, 0, 0))
td = ImageDraw.Draw(tile)
td.rounded_rectangle([48, 48, S - 48, S - 48], radius=230, fill=(14, 15, 21, 255), outline=(52, 56, 74, 255), width=12)
img.alpha_composite(tile)
light = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ImageDraw.Draw(light).ellipse([150, -260, S - 150, 420], fill=(124, 100, 255, 70))
light = light.filter(ImageFilter.GaussianBlur(90))
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([54, 54, S - 54, S - 54], radius=224, fill=255)
img.paste(Image.alpha_composite(img, light), (0, 0), mask)

# Same layout as the in-app mark: a 32-unit grid scaled up.
scale, off = 22, 160
cols = [(7, [9, 16, 23]), (16, [5.5, 12, 20, 26.5]), (25, [12, 20])]
nodes = [[(off + x * scale, off + y * scale) for y in ys] for x, ys in cols]
tx = lambda x: (x - nodes[0][0][0]) / (nodes[-1][0][0] - nodes[0][0][0])

lines = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ld = ImageDraw.Draw(lines)
for a, b in zip(nodes, nodes[1:]):
    for p in a:
        for q in b:
            ld.line([p, q], fill=(*grad((tx(p[0]) + tx(q[0])) / 2), 120), width=11)
img.alpha_composite(lines)

glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
gd = ImageDraw.Draw(glow)
for layer in nodes:
    for x, y in layer:
        gd.ellipse([x - 78, y - 78, x + 78, y + 78], fill=(*grad(tx(x)), 140))
img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(30)))

d = ImageDraw.Draw(img)
for i, layer in enumerate(nodes):
    for x, y in layer:
        r = 62 if i == len(nodes) - 1 else 52
        d.ellipse([x - r, y - r, x + r, y + r], fill=(*grad(tx(x)), 255))
        d.ellipse([x - r * 0.5, y - r * 0.6, x + r * 0.1, y - r * 0.1], fill=(255, 255, 255, 90))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build")
os.makedirs(out, exist_ok=True)
icon = img.resize((256, 256), Image.LANCZOS)
icon.save(os.path.join(out, "icon.png"))
icon.save(os.path.join(out, "icon.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("wrote", os.path.abspath(out))
