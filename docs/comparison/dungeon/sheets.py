"""sheets.py : the proof sheet of single pieces"""
from PIL import Image, ImageDraw, ImageFont
import re
F = lambda n, b=False: ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if b else "segoeui.ttf"), n); BG, INK, DIM = (24, 23, 22), (240, 236, 228), (170, 164, 154)
K = ["arch", "pillar", "rubble", "cart", "chandelier", "brazier", "railing", "mace", "shield"]; C, L = 212, 190; T = {s: dict(re.findall(r"TRIS (\w+) (\d+)", "".join(open(f).read() for f in fs))) for s, fs in (("with", ["proof_with.txt"]), ("code", ["pc1.txt", "pc2.txt"]))}
ROWS = [("assetwright", "saved as GLB", "with", "tex"), ("assetwright", "shape only", "with", "clay"), ("Code only", "in Blender", "code", "tex"), ("Code only", "shape only", "code", "clay"), ("Code only", "saved as GLB", "code", "glb")]
im = Image.new("RGB", (L + C * len(K), 44 + len(ROWS) * (C + 6) + 62), BG); d = ImageDraw.Draw(im)
for i, k in enumerate(K): d.text((L + i * C + C / 2, 12), k.capitalize(), INK, F(18, True), anchor="mt")
for j, (a, b, s, m) in enumerate(ROWS):
    y = 44 + j * (C + 6); d.text((14, y + C / 2 - 12), a, INK, F(20, True), anchor="lm"); d.text((14, y + C / 2 + 14), b, DIM, F(16), anchor="lm")
    for i, k in enumerate(K): im.paste(Image.open(f"proof_{s}/{k}_{m}.png").convert("RGB").resize((C - 4, C - 4), Image.LANCZOS), (L + i * C, y))
y = 44 + len(ROWS) * (C + 6) + 6; d.text((14, y + 12), "Triangles", INK, F(18, True), anchor="lm")
for i, k in enumerate(K): d.text((L + i * C + C / 2, y + 2), f"assetwright {int(T['with'][k]) // 1000}k", INK, F(16), anchor="mt"); d.text((L + i * C + C / 2, y + 24), f"code {int(T['code'][k]) // 1000}k", DIM, F(16), anchor="mt")
im.save("sheet_pieces.png"); print(im.size, {s: sum(map(int, v.values())) for s, v in T.items()})
