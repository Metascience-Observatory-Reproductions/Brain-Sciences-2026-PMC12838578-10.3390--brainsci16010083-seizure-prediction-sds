"""Consistency checks on Tables 3 and 4 that need no random-number generator.

Reads tables3_4_prediction.csv (Tables 3 and 4, transcribed) and subject_level_sen.csv (seizure
counts from Tables 1 and 2, subject-level Sen and AUC from Tables 10 and 11). Values from other
tables of the paper that are compared here are quoted inline with their table number.
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = list(csv.DictReader(open(HERE / 'tables3_4_prediction.csv', encoding='utf-8')))
S = list(csv.DictReader(open(HERE / 'subject_level_sen.csv', encoding='utf-8')))
GEN_RANGE = {('Table 3', 'AUC (%)'): (1.2, 1.8), ('Table 3', 'Sen (%)'): (1.5, 2.5),
             ('Table 4', 'AUC (%)'): (1.5, 2.8), ('Table 4', 'Sen (%)'): (1.8, 3.2)}


def split(cell):
    m, s = cell.split('±')
    return float(m), s.strip()


def rows(table):
    return [r for r in T if r['table'] == table and r['row'] != 'Aver']


print('1. Ranges of the reproduced SD columns')
allsd = []
for (tab, col), (lo, hi) in GEN_RANGE.items():
    sd = [float(split(r[col])[1]) for r in rows(tab)]
    allsd += sd
    print(f'   {tab} {col} SD: printed {min(sd):.2f}-{max(sd):.2f}; generator interval [{lo}, {hi})')
print(f'   all 64 cells: {min(allsd):.2f}-{max(allsd):.2f}. Section 3.2 says: "Across subjects, the standard '
      f'deviation of each metric ranged from 1% to 3%."')

print('\n2. The "Aver" rows equal the mean of the 16 printed values above them')
for tab in ('Table 3', 'Table 4'):
    aver = next(r for r in T if r['table'] == tab and r['row'] == 'Aver')
    for col, dec in (('AUC (%)', 2), ('Sen (%)', 2), ('FPR/h', 2), ('Params(M)', 3), ('Model Size (MB)', 2)):
        vals = [float(r[col].split('±')[0]) for r in rows(tab)]
        mean = np.mean(vals)
        print(f'   {tab} {col}: mean of rows {mean:.4f} -> {mean:.{dec}f}; printed "Aver" {aver[col]}'
              f' ({"equal" if f"{mean:.{dec}f}" == aver[col] else "DIFFERENT"})')
print('   No "Aver" is printed for the SD parts of the cells.')

print('\n3. Subject-level Sen in Tables 10 and 11 is (seizures predicted) / (seizures) for each subject')
for ds in ('CHB-MIT', 'Siena'):
    subj = [r for r in S if r['dataset'] == ds and r['Patient ID'] != 'Mean ± SD']
    summ = next(r for r in S if r['dataset'] == ds and r['Patient ID'] == 'Mean ± SD')
    n_ok = 0
    for r in subj:
        n = int(r['No. of Seizures'])
        n_ok += any(f'{100 * k / n:.2f}' == r['Sen (%)'] for k in range(n + 1))
    sen = np.array([float(r['Sen (%)']) for r in subj])
    print(f'   {ds} ({subj[0]["subject_table"]}, counts from {subj[0]["counts_table"]}): {n_ok} of {len(subj)} '
          f'subject Sen values equal 100*k/n for the subject\'s seizure count n.')
    print(f'      summary row: printed {summ["Sen (%)"]}; recomputed mean {sen.mean():.2f}, '
          f'SD {sen.std(ddof=1):.2f} (n-1) / {sen.std():.2f} (n)')

print('\n4. Sen means and SDs in Tables 3 and 4 against the subject-level granularity of Sen')
print('   Assumes, as Section 3.1 states, that the SD is across subjects (16 CHB-MIT, 8 Siena), and that each')
print('   subject\'s Sen is a fraction of that subject\'s seizures (seizure counts from Tables 1 and 2).')


def combos(ns, maxdef):
    """Every vector of missed seizures whose total Sen deficit is at most maxdef points."""
    res = []

    def rec(i, cur, d):
        if i == len(ns):
            res.append(list(cur))
            return
        for m in range(ns[i] + 1):
            dd = d + 100 * m / ns[i]
            if dd > maxdef + 1e-9:
                break
            cur.append(m)
            rec(i + 1, cur, dd)
            cur.pop()
    rec(0, [], 0.0)
    return res


BOUND = {}
for tab, ds in (('Table 3', 'CHB-MIT'), ('Table 4', 'Siena')):
    ns =[int(r['No. of Seizures']) for r in S if r['dataset'] == ds and r['Patient ID'] != 'Mean ± SD']
    k = len(ns)
    # smallest possible SD for any mean below 100: one missed seizure in the subject with most seizures
    one = np.full(k, 100.0)
    one[np.argmax(ns)] = 100 * (max(ns) - 1) / max(ns)
    pub = [split(r['Sen (%)']) for r in rows(tab)]
    means = [m for m, _ in pub]
    sds = [float(s) for _, s in pub]
    print(f'   {tab} ({ds}, {k} subjects, {min(ns)}-{max(ns)} seizures each):')
    print(f'      any mean below 100% needs SD >= {one.std(ddof=1):.2f} (n-1) / {one.std():.2f} (n) '
          f'(one missed seizure out of {max(ns)}); printed Sen SDs are {min(sds):.2f}-{max(sds):.2f}, '
          f'{sum(s < one.std() for s in sds)} of {len(sds)} below that bound')
    C = combos(ns, (100 - min(means) + 0.01) * k)
    vals = np.array([[100 * (n - m) / n for m, n in zip(c, ns)] for c in C])
    mu, sd1 = vals.mean(1), vals.std(1, ddof=1)
    attainable = 0
    for m, s in pub:
        hit = np.abs(mu - m) <= 0.005 + 1e-9
        if hit.any():
            attainable += 1
            print(f'      mean {m:.2f} (printed SD {s}): attainable; SD then {sd1[hit].min():.2f}-{sd1[hit].max():.2f} (n-1)')
    print(f'      {attainable} of {len(pub)} printed Sen means can be produced by any combination of subject-level Sen values')
    BOUND[ds] = one.std()

# The bound is not specific to the generated SDs: the RGF-Model's own Sen SD printed in Tables 7/13/17
# (CHB-MIT, 98.71 ± 1.50) and Tables 8/14/17 (Siena, 98.39 ± 2.01) is below it too.
for ds, where, cell in (('CHB-MIT', 'Tables 7, 13, 17', '98.71 ± 1.50'), ('Siena', 'Tables 8, 14, 17', '98.39 ± 2.01')):
    m, s = split(cell)
    print(f'   For comparison, {ds} RGF-Model Sen in {where}: {cell}; SD {s} is '
          f'{"below" if float(s) < BOUND[ds] else "not below"} the bound {BOUND[ds]:.2f} as well '
          f'(the bound does not single out the generated SDs).')

print('\n5. The same model in other tables: same means, different SDs')
# Table 3/4 row 14 is the combination the text calls best ("multidimensional Transformer as the
# prediction teacher and CNN-LSTM with attention as the detection teacher"); Tables 7, 8 (Full KD),
# 13, 14 (RGF-Model) and 17 (RGF-Model) report the distilled RGF-Model again.
OTHER = {
    'Table 3': {'Table 7 (Full KD)': ('99.54 ± 1.36', '98.71 ± 1.50'),
                'Table 13 (RGF-Model)': ('99.54 ± 1.36', '98.71 ± 1.50'),
                'Table 17 (RGF-Model, CHB-MIT)': ('99.54 ± 1.36', '98.71 ± 1.50')},
    'Table 4': {'Table 8 (Full KD)': ('98.97 ± 1.51', '98.39 ± 2.01'),
                'Table 14 (RGF-Model)': ('98.97 ± 1.51', '98.39 ± 2.01'),
                'Table 17 (RGF-Model, Siena)': ('98.97 ± 1.51', '98.39 ± 2.01')},
}
for tab, other in OTHER.items():
    r = rows(tab)[13]
    print(f'   {tab} row 14 ({r["Prediction Methods"]} + {r["Detection Methods"]}): '
          f'AUC {r["AUC (%)"]}, Sen {r["Sen (%)"]}')
    for where, (auc, sen) in other.items():
        same_mean = split(auc)[0] == split(r['AUC (%)'])[0] and split(sen)[0] == split(r['Sen (%)'])[0]
        same_sd = split(auc)[1] == split(r['AUC (%)'])[1] and split(sen)[1] == split(r['Sen (%)'])[1]
        print(f'      {where}: AUC {auc}, Sen {sen} -> means {"equal" if same_mean else "differ"}, '
              f'SDs {"equal" if same_sd else "differ"}')

print('\n6. Text against Table 3')
sen3 = [split(r['Sen (%)'])[0] for r in rows('Table 3')]
print(f'   Section 3.2: "Sen consistently exceeds 98%". Table 3 Sen means below 98: '
      f'{sum(m < 98 for m in sen3)} of 16 (lowest {min(sen3):.2f}).')
