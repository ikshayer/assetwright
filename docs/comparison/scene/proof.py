"""proof.py : builds the comparison pictures from finished renders. Left is always 'without', right is 'with', except on the blind sheet."""
import json, glob, random, sys; from pathlib import Path; from PIL import Image, ImageDraw, ImageFont
H = Path(__file__).parent; N = [a['name'] for a in json.load(open(sys.argv[1]))['assets']]; OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True, parents=True); F = lambda s: ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', s); INK = (235, 232, 225); BG = (24, 24, 26)
P = lambda side, n, tag: Image.open(next(iter(sorted(glob.glob(str(H / f'look_{side}/{n}_{tag}*.png')))))).convert('RGB')
def label(d, xy, t, s=22, a='mm'): d.text(xy, t, fill=INK, font=F(s), anchor=a)
def grid(name, tags, rows, w=300):
    s = Image.new('RGB', (190 + w * 2 * len(tags) + 24, 74 + w * len(rows)), BG); d = ImageDraw.Draw(s); k = w * len(tags)
    label(d, (190 + k / 2, 26), 'Without assetwright', 26); label(d, (214 + k * 1.5, 26), 'With assetwright', 26)
    for i, t in enumerate(tags):
        for x in (190 + i * w, 214 + k + i * w): label(d, (x + w / 2, 58), {'2': 'textured', '3': 'shape only', '1': 'front', '6': 'walk', '7': 'attack', '8': 'attack', 'x': 'after GLB export'}[t], 17)
    for y, n in enumerate(rows):
        label(d, (95, 74 + y * w + w / 2), n[4:].replace('-', '\n'), 21)
        for j, side in enumerate(('code', 'with')):
            for i, t in enumerate(tags):
                q = side if t != 'x' else ('glb' if side == 'code' else 'with'); s.paste(P(q, n, '2' if t == 'x' else t).resize((w, w), Image.LANCZOS), (190 + j * (k + 24) + i * w, 74 + y * w))
    s.save(OUT / name, quality=90)
grid('props.jpg', '23', [n for n in N if n not in ('cmp-skeleton-soldier', 'cmp-executioner', 'cmp-crypt-rat')]); grid('enemies.jpg', '123', ['cmp-skeleton-soldier', 'cmp-executioner', 'cmp-crypt-rat'], 330); grid('attacks.jpg', '678', ['cmp-skeleton-soldier', 'cmp-executioner'], 330); grid('export.jpg', '2x', ['cmp-skeleton-soldier', 'cmp-executioner', 'cmp-crypt-rat', 'cmp-gargoyle', 'cmp-urn', 'cmp-shield'])
rd = random.Random(20261226); w = 380; s = Image.new('RGB', (170 + 2 * w + 8, 50 + w * len(N)), BG); d = ImageDraw.Draw(s); label(d, (170 + w / 2, 25), 'A', 28); label(d, (178 + w * 1.5, 25), 'B', 28); key = {}
for y, n in enumerate(N):
    o = ['code', 'with']; rd.shuffle(o); key[n] = {'A': 'without' if o[0] == 'code' else 'with', 'B': 'without' if o[1] == 'code' else 'with'}; label(d, (85, 50 + y * w + w / 2), str(y + 1) + '\n' + n[4:].replace('-', '\n'), 21); [s.paste(P(q, n, '2').resize((w, w), Image.LANCZOS), (170 + i * (w + 8), 50 + y * w)) for i, q in enumerate(o)]
s.save(OUT / 'blind.jpg', quality=90); json.dump(key, open(OUT / 'blind-key.json', 'w'), indent=1); print('proofs in', OUT)
