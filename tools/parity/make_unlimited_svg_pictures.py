"""Three license-free test pictures drawn from scratch (shapes, a bundled PIL font, Bezier strokes). 1024 px, white background."""
import math
from PIL import Image, ImageDraw, ImageFont, features

def bez(p0, p1, p2, p3, n=60):
    return [tuple((1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d for a, b, c, d in zip(p0, p1, p2, p3)) for t in (i/n for i in range(n+1))]

S = 1024
# 1. simple icon: a rounded blue badge with a white check mark and an orange dot
im = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(im)
d.rounded_rectangle((192, 192, 832, 832), 120, fill=(37, 99, 235))
d.line([(330, 520), (460, 650), (700, 380)], fill="white", width=70, joint="curve")
d.ellipse((690, 210, 790, 310), fill=(249, 115, 22))
im.save("icon.png")
# 2. logo with text: a circle mark and a word
im = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(im)
d.ellipse((152, 262, 472, 582), fill=(22, 163, 74))
d.polygon([(312, 322), (402, 502), (222, 502)], fill="white")
font = ImageFont.load_default(size=150) if features.check("freetype2") else ImageFont.load_default()
d.text((500, 330), "Nordic", fill=(30, 41, 59), font=font)
d.text((152, 640), "BAKERY & CAFE", fill=(100, 116, 139), font=ImageFont.load_default(size=70) if features.check("freetype2") else font)
im.save("logo.png")
# 3. drawing with curves: a leafy branch, a sun and a wave, as strokes
im = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(im)
d.ellipse((730, 110, 890, 270), fill=(250, 204, 21))
d.line(bez((100, 800), (300, 500), (500, 900), (900, 560)), fill=(120, 72, 30), width=16, joint="curve")
for (x, y, r) in ((300, 600, 0), (520, 760, 1), (700, 640, 0), (820, 600, 1)):
    sign = -1 if r == 0 else 1
    leaf = bez((x, y), (x + 40, y + sign * 120), (x + 150, y + sign * 120), (x + 190, y)) + bez((x + 190, y), (x + 150, y - sign * 60), (x + 40, y - sign * 60), (x, y))
    d.polygon(leaf, fill=(34, 139, 34))
wave = [(x, 930 + 28 * math.sin(x / 55)) for x in range(80, 945, 5)]
d.line(wave, fill=(14, 116, 144), width=14, joint="curve")
im.save("curves.png")
print("ok", features.check("freetype2"))
