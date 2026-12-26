"""The rat's first redo: the same brief, a wide picture and another seed."""
import json, subprocess, time
from pathlib import Path
R = Path(__file__).resolve().parents[3]; A = str(R / '.venv/Scripts/assetwright.exe'); a = next(q for q in json.loads((R / 'docs/comparison/assets.json').read_text())['assets'] if q['name'] == 'cmp-crypt-rat'); n = a['name']; t = time.time()
for cmd in ([A, 'image', n, '--kind', 'creature', '--subject', a['brief'], '--style', 'dark-fantasy-dungeon', '--wide', '--seed', '2'], [A, 'make', n, '--height', str(a['height_m'])]):
    with open(Path(__file__).parent / 'cmp_logs' / f'{n}-redo1.log', 'a') as f: f.write('$ ' + ' '.join(cmd[1:]) + '\n'); f.flush(); code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=R).returncode
    if code: break
print(n, 'redo 1 exit', code, round(time.time() - t), 's', flush=True)
