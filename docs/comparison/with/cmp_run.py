"""First try of all ten assets through assetwright's own commands. Prints only names, exit codes and seconds: nobody looks at results yet."""
import json, subprocess, sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[3]; A = R / '.venv/Scripts/assetwright.exe'; J = json.loads((R / 'docs/comparison/assets.json').read_text()); L = Path(__file__).parent / 'cmp_logs'; L.mkdir(exist_ok=True)
for a in J['assets']:
    n = a['name']; t = time.time()
    if len(sys.argv) > 1 and n not in sys.argv[1:]: continue
    d = R / 'library' / n
    if any((d / f'{k}.glb').exists() for k in ('character', 'creature', 'prop')) or (n == 'cmp-crypt-rat' and n not in sys.argv[1:]): print(n, 'done before, skipped', flush=True); continue
    make = [A, 'make', n, '--height', str(a['height_m'])] + (['--clip-set', 'universal-animation-library', '--clips', *J['clips']] if a['kind'] == 'character' else [])
    for cmd in ([make] if (d / 'image.png').exists() else ([A, 'image', n, '--kind', a['kind'], '--subject', a['brief'], '--style', J['style']], make)):
        with open(L / f'{n}.log', 'a') as f: f.write('$ ' + ' '.join(map(str, cmd[1:])) + '\n'); f.flush(); code = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, cwd=R).returncode
        if code: break
    print(n, 'exit', code, round(time.time() - t), 's', flush=True)
