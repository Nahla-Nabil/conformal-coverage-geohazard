"""
Revision-1: download the remaining Indonesia benchmark rasters (Samodra et al. 2024,
Mendeley Data DOI 10.17632/vrtx3w6mjd.1, CC BY 4.0) listed in data/indonesia/mendeley_api.json,
verifying each file's sha256 against the Mendeley metadata. Skips files already present
with a matching hash. Output: data/indonesia/rasters/ (gitignored).
"""
import ast
import hashlib
import json
import os
import urllib.request

OUT = 'data/indonesia/rasters'
WANT = ['map_elev', 'map_planc', 'map_twi', 'map_spi', 'map_distriv', 'map_distroad',
        'map_geologi', 'map_landuse']

meta = json.load(open('data/indonesia/mendeley_api.json'))
os.makedirs(OUT, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


for f in meta['files']:
    name = f['filename']
    if not any(name.startswith(w + '.') for w in WANT):
        continue
    cd = f['content_details']
    cd = cd if isinstance(cd, dict) else ast.literal_eval(cd)
    dest = os.path.join(OUT, name)
    if os.path.exists(dest) and sha256(dest) == cd['sha256_hash']:
        print(f'ok (cached)  {name}')
        continue
    req = urllib.request.Request(cd['download_url'], headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as r, open(dest, 'wb') as out:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    got = sha256(dest)
    if got != cd['sha256_hash']:
        os.remove(dest)
        raise SystemExit(f'SHA256 MISMATCH for {name}: got {got}, expected {cd["sha256_hash"]}')
    print(f'ok           {name}  ({os.path.getsize(dest) / 1e6:.1f} MB)')
print('All requested layers downloaded and sha256-verified.')
