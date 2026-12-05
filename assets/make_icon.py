"""Draws assets/icon.ico: a rounded tile with a three-part probability bar."""
from pathlib import Path

from PIL import Image, ImageDraw

S = 256
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle((8, 8, S - 8, S - 8), radius=56, fill="#1f2329")
# Three columns, like home / draw / away probabilities.
for x, h, color in ((52, 120, "#338ced"), (108, 64, "#6b7280"), (164, 92, "#e76624")):
    d.rounded_rectangle((x, 196 - h, x + 40, 196), radius=10, fill=color)
d.rounded_rectangle((44, 206, 212, 214), radius=4, fill="#efefef")
img.save(Path(__file__).with_name("icon.ico"), sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
img.save(Path(__file__).with_name("icon.png"))
