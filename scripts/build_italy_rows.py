"""Rebuild the two combined predictor tables, which need the Italian rows, from the
Italian benchmark of Alvioli et al. (2024).

The Italian benchmark (7,360 slope units in Umbria) is not redistributed here
because its source does not state a licence. Download it from its authors:

    https://geomorphology.irpi.cnr.it/tools/slope-units
    (Data -> Benchmark dataset and workflow -> input_data_gpkg.zip)

Unzip it so that this file exists:

    data/italy/gpkg/input_data_gpkg/su_benchmark_final.csv

Then run, from the repository root:

    python scripts/build_italy_rows.py

This writes

    data/combined_common4_predictors.csv           (Italy + Indonesia)
    data/combined_common4_predictors_3region.csv   (Italy + Indonesia + Washington)

by putting the Italian rows (id, slope_aver, tcurv_aver, nthns_aver, easns_aver,
presence1 as id, slope, curvature, northness, eastness, target) in front of the
shipped non-Italian rows (data/*_noitaly.csv). The script stops unless both
outputs are byte-identical to the files used for the paper (SHA-256 below,
computed with LF line endings, which is how git stores them; the check works
the same on Windows, macOS and Linux). Every analysis script reads these two
files.

Citation: Alvioli, M., Loche, M., Jacobs, L., et al. (2024). A benchmark dataset
and workflow for landslide susceptibility zonation. Earth-Science Reviews 258,
104927. https://doi.org/10.1016/j.earscirev.2024.104927
"""
import hashlib
import sys

import pandas as pd

BENCHMARK = 'data/italy/gpkg/input_data_gpkg/su_benchmark_final.csv'
TARGETS = {
    'data/combined_common4_predictors.csv':
        '814fb5a3f2d5238c9762e8b13c577279411d4d8c166f076b802ba50ce6e6696b',
    'data/combined_common4_predictors_3region.csv':
        '793d3403a84a0ecb172494a030176d84549bb0863978f8fc46509e84c8ff1fcc',
}
EOL = '\n'  # line endings are normalized to LF before hashing and writing

path = sys.argv[1] if len(sys.argv) > 1 else BENCHMARK
try:
    b = pd.read_csv(path)
except FileNotFoundError:
    sys.exit(f'Italian benchmark not found at {path}; see the instructions at the top of this script.')

italy = pd.DataFrame({
    'id': b['id'], 'slope': b['slope_aver'], 'curvature': b['tcurv_aver'],
    'northness': b['nthns_aver'], 'eastness': b['easns_aver'],
    'target': b['presence1'], 'region': 'Italy',
})
if len(italy) != 7360:
    sys.exit(f'expected 7,360 Italian slope units, found {len(italy)}')
italy_block = italy.to_csv(index=False, lineterminator=EOL).split(EOL, 1)[1]

built = {}
for out, expected in TARGETS.items():
    rest = open(out.replace('.csv', '_noitaly.csv'), 'rb').read().decode('utf-8').replace('\r\n', '\n')
    header, body = rest.split(EOL, 1)
    data = (header + EOL + italy_block + body).encode('utf-8')
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        sys.exit(f'{out}: SHA-256 {got} does not match the published table ({expected}); '
                 'check that the benchmark file is the original download. Nothing was written.')
    built[out] = data

for out, data in built.items():  # write only after both tables have passed the check
    open(out, 'wb').write(data)
    print(f'{out}: written, byte-identical to the table used in the paper')
