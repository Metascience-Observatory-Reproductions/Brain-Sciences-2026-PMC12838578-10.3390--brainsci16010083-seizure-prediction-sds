"""Regenerate the AUC and Sen standard deviations of Tables 3 and 4 with NumPy's legacy
generator, and compare them with the published cells.

Tables 3 (CHB-MIT) and 4 (Siena) print each metric as "mean ± SD". The SDs of the AUC (%) and
Sen (%) columns, 64 cells in all, are uniform draws from np.random.seed(42) (Table 3) and
np.random.seed(43) (Table 4), rounded to 2 decimals. Per table: 16 AUC SDs, one draw not found
in the paper, then 16 Sen SDs.

Reads tables3_4_prediction.csv (the published tables, transcribed), writes compare.csv and exits
non-zero unless every one of the 64 cells equals the generated value rounded to 2 decimals.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def table_sds(seed, auc_range, sen_range):
    rs = np.random.RandomState(seed)          # same stream as np.random.seed(seed)
    auc_sd = rs.uniform(*auc_range, size=16)  # stream positions 0-15
    skipped = rs.random_sample()              # stream position 16: not found in the paper
    sen_sd = rs.uniform(*sen_range, size=16)  # stream positions 17-32
    print(f'seed {seed}: stream position 16 (not in the paper) = {skipped:.4f}')
    return auc_sd, sen_sd


GEN = {
    'Table 3': table_sds(42, (1.2, 1.8), (1.5, 2.5)),   # CHB-MIT
    'Table 4': table_sds(43, (1.5, 2.8), (1.8, 3.2)),   # Siena
}

rows = [r for r in csv.DictReader(open(HERE / 'tables3_4_prediction.csv', encoding='utf-8'))
        if r['row'] != 'Aver']
out, ok, n, per = [], 0, 0, {}
for r in rows:
    i = int(r['row']) - 1
    rec = {k: r[k] for k in ('table', 'dataset', 'row', 'Prediction Methods', 'Detection Methods')}
    for col, g in zip(('AUC (%)', 'Sen (%)'), GEN[r['table']]):
        printed = r[col].split('±')[1].strip()      # e.g. '98.40 ± 1.42' -> '1.42'
        gen = float(g[i])
        d = float(printed) - gen
        rec[f'{col} SD_published'] = printed
        rec[f'{col} SD_generated'] = repr(gen)
        rec[f'{col} SD_diff'] = '0' if d == 0 else f'{d:.2e}'
        hit = f'{gen:.2f}' == printed               # printed = generated, rounded to 2 decimals
        key = f"{r['table']} {col} SD"
        per.setdefault(key, [0, 0])
        per[key][0] += hit
        per[key][1] += 1
        ok += hit
        n += 1
        if not hit:
            print(f"MISMATCH {key}, row {r['row']}: published {printed}, generated {gen:.4f}")
    out.append(rec)

with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

print()
for key, (k, m) in per.items():
    print(f'{key}: {k} of {m} reproduced')
print(f'\n{ok} of {n} published SD cells in Tables 3 and 4 reproduced (NumPy seeds 42 and 43, rounded to 2 decimals).')
sys.exit(0 if ok == n else 1)
