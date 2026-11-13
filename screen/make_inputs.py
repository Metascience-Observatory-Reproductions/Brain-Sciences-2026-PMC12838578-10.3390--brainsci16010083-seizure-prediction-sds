"""Write the article's tables (from the JATS XML in the paper folder) as CSVs for `rngdetect screen`.

Every 'mean ± SD' cell is split into a <col>_mean and a <col>_sd column; the printed text is kept
as is, so the screen sees the printed precision. Run from this folder:
    python make_inputs.py ../../10.3390--brainsci16010083.xml
Writes inputs/table<N>.csv.
"""
import csv
import re
import sys
from pathlib import Path

xml = open(sys.argv[1], encoding='utf-8').read()
out = Path(__file__).resolve().parent / 'inputs'
out.mkdir(exist_ok=True)


def text(s):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', s)).replace('&amp;', '&').strip()


for t in re.findall(r'<table-wrap\b.*?</table-wrap>', xml, re.S):
    num = re.search(r'<label>Table (\d+)</label>', t).group(1)
    rows = [[text(c) for c in re.findall(r'<t[hd]\b.*?</t[hd]>', r, re.S)]
            for r in re.findall(r'<tr\b.*?</tr>', t, re.S)]
    width = max(len(r) for r in rows)
    # data rows only: a header cell such as 'Latency (ms) ± SD' contains '±' but no number before it
    body = [r for r in rows if len(r) >= width - 2
            and any(re.fullmatch(r'-?[\d.]+ *± *[\d.]+|-?[\d.]+%?', c) for c in r)
            and not any(c in ('Aver', 'Total', 'Mean ± SD') for c in r)]   # summary rows left out
    # numeric columns, right-aligned (rows with a merged first cell are one cell short)
    ncols = max(sum(1 for c in r if '±' in c or re.fullmatch(r'-?[\d.]+%?|-', c)) for r in body)
    cols = {}
    for r in body:
        vals = r[-ncols:]
        for j, c in enumerate(vals):
            if '±' in c:
                m, s = [x.strip() for x in c.split('±')]
                cols.setdefault(f'c{j + 1}_mean', []).append(m)
                cols.setdefault(f'c{j + 1}_sd', []).append(s)
            elif c != '-':   # '-' (not applicable) cells are dropped, order kept
                cols.setdefault(f'c{j + 1}', []).append(c.rstrip('%'))
    keep = {k: v for k, v in cols.items()
            if len(v) >= 5 and all(re.fullmatch(r'-?\d+(\.\d+)?', x) for x in v) and len(set(v)) > 2}
    if not keep:
        continue
    n = max(len(v) for v in keep.values())
    with open(out / f'table{num}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(keep)
        for i in range(n):
            w.writerow([v[i] if i < len(v) else '' for v in keep.values()])
    print(f'table{num}.csv: {n} rows, columns {[(k, len(v)) for k, v in keep.items()]}')


# Row-major orderings: the percentage SD columns of each table read row by row (one sequence per table),
# for a program that filled the table one row at a time.
for f in sorted(out.glob('table[0-9]*.csv')):
    if f.stem.endswith('_rowmajor'):
        continue
    rows = list(csv.DictReader(open(f, encoding='utf-8')))
    # percentage SDs only (FPR/h SDs are on another scale and would break an affine fit)
    sds = [k for k in rows[0] if k.endswith('_sd')
           and min(float(r[k]) for r in rows if r[k] != '') > 0.2]
    if len(sds) < 2:
        continue
    seq = [r[k] for r in rows for k in sds if r[k] != '']
    with open(out / f'{f.stem}_sd_rowmajor.csv', 'w', newline='', encoding='utf-8') as g:
        w = csv.writer(g)
        w.writerow(['sd_rowmajor'])
        w.writerows([x] for x in seq)
    print(f'{f.stem}_sd_rowmajor.csv: {len(seq)} values from {sds}')
