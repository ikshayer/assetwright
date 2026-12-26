"""cmp_redo.py picture name:seed ... | make name ... : a redo with the same brief, only assetwright's own commands."""
import json, subprocess, sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[3]; A = str(R / '.venv/Scripts/assetwright.exe'); SPEC = {a['name'][4:]: a for a in json.loads((R / 'docs/comparison/assets.json').read_text())['assets']}; step, *what = sys.argv[1:]
for w in what:
    k, _, seed = w.partition(':'); a = SPEC[k]; n = a['name']; t = time.time()
    cmd = [A, 'image', n, '--kind', a['kind'], '--subject', a['brief'], '--style', 'dark-fantasy-dungeon', '--seed', seed] + (['--wide'] if a['kind'] == 'creature' else []) if step == 'picture' else [A, 'make', n, '--height', str(a['height_m'])]
    with open(Path(__file__).parent / 'cmp_logs' / f'{n}-redo.log', 'a') as f: f.write('$ ' + ' '.join(cmd[1:]) + '\n'); f.flush(); code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=R).returncode
    print(step, n, seed, 'exit', code, round(time.time() - t), 's', flush=True)
