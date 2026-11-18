# Reproducing data in "Efficient and Accurate Epilepsy Seizure Prediction and Detection Based on Multi-Teacher Knowledge Distillation RGF-Model" with a random number generator

**Summary**

- All 64 standard deviations printed for AUC (%) and Sen (%) in Tables 3 (CHB-MIT) and 4 (Siena)
  equal uniform draws from NumPy's legacy generator, rounded to 2 decimals: seed 42 for Table 3,
  seed 43 for Table 4.
- Per table the recipe is 16 AUC SDs, one draw not found in the paper, then 16 Sen SDs, each column
  uniform on a round interval (for example 1.2 to 1.8).
- The paper presents these SDs as variability across subjects of trained student models. It does not
  say that any value in these tables was simulated.
- The best combination (row 14 of each table) is reported again in Tables 7, 13 and 17 (CHB-MIT) and
  8, 14 and 17 (Siena) with the same means but different SDs; only the Table 3 and 4 SDs reproduce
  (`checks.py`, observation 5).

## Paper

Wei Cao, Qi Li, Anyuan Zhang, Tianze Wang. "Efficient and Accurate Epilepsy Seizure Prediction and
Detection Based on Multi-Teacher Knowledge Distillation RGF-Model." *Brain Sciences* 2026; 16(1): 83.
[doi:10.3390/brainsci16010083](https://doi.org/10.3390/brainsci16010083) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC12838578).

## Tables

Table 3 is captioned "CHB-MIT Multi-Teacher Combination Distillation RGF-Model Performance on
Prediction Tasks." and Table 4 "Siena Multi-Teacher Combination Distillation RGF-Model Performance
on Prediction Tasks." Each has 16 rows, one per pair of a prediction teacher and a detection teacher,
plus an "Aver" row. Each row gives AUC (%), Sen (%) and FPR/h as "mean ± SD", then Sig. (%),
Params(M) and Model Size (MB). `tables3_4_prediction.csv` transcribes both tables from the article
XML, every row and column as printed.

What the paper says about these values:

- Section 3.1 (Experimental Settings): "To quantify performance variability across subjects, all
  aggregated experimental results are reported as mean ± standard deviation (SD)." It defines Sen
  this way: "Sen measures the proportion of seizures correctly predicted relative to all episodes".
- Section 3.2 (Experimental Results): "Table 3 presents the performance of student models on
  CHB-MIT after distillation with different teacher combinations for the prediction task." Later in
  the same section: "Across subjects, the standard deviation of each metric ranged from 1% to 3%."
- Section 2.8 (Experimental Environment): "All experiments were conducted in Python 3.9 with
  PyTorch 1.10.0".
- The only random seeds the paper mentions belong to the robustness runs of Table 12 (Section 3.5,
  "varying only the random seed"), a different table.
- Data Availability Statement: "The CHB-MIT dataset and the Siena dataset used in this study are
  open datasets." No code or per-subject results are shared for Tables 3 and 4.

## Finding

```python
import numpy as np

np.random.seed(42)                              # Table 3, CHB-MIT
auc_sd = np.random.uniform(1.2, 1.8, 16)        # AUC (%) SD, rows 1-16
np.random.random_sample()                       # one draw, not found in the paper
sen_sd = np.random.uniform(1.5, 2.5, 16)        # Sen (%) SD, rows 1-16

np.random.seed(43)                              # Table 4, Siena
auc_sd = np.random.uniform(1.5, 2.8, 16)
np.random.random_sample()
sen_sd = np.random.uniform(1.8, 3.2, 16)
# printed: round(sd, 2)
```

- **Ranges.** The four columns are uniform on 1.2–1.8, 1.5–2.5, 1.5–2.8 and 1.8–3.2. The printed
  values span 1.21–1.78, 1.55–2.29, 1.54–2.63 and 1.81–3.16.
- **Order.** The values follow the tables' row order. Within each table the AUC column is draws 0–15
  and the Sen column draws 17–32 of one stream, so one program drew both columns in turn.
- **All 64 cells reproduce**, including Table 3 row 9 Sen (2.29), which the automated screen had left
  out of its fit.
- **Not reproduced:** the means, the FPR/h SDs and every other column of Tables 3 and 4, and the SDs
  of the other tables (see "Not explained").
- The paper does not say these values were simulated.

Run `python replay.py`. It regenerates the 64 SDs with NumPy only, writes `compare.csv` and exits
non-zero on any mismatch. It prints:

    64 of 64 published SD cells in Tables 3 and 4 reproduced (NumPy seeds 42 and 43, rounded to 2 decimals).

## Published vs generated values

Generated values are rounded to 2 decimals as printed; `compare.csv` has all 32 rows with the
generator's exact output and the difference.

<table>
<tr><th rowspan="2">table</th><th rowspan="2">row</th><th rowspan="2">Prediction Methods</th><th rowspan="2">Detection Methods</th><th colspan="2">AUC (%) SD</th><th colspan="2">Sen (%) SD</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>3</td><td>1</td><td>CBAM-3D CNN-LSTM [39]</td><td>SDCAE [9]</td><td>1.42</td><td>1.42</td><td>2.02</td><td>2.02</td></tr>
<tr><td>3</td><td>2</td><td>CBAM-3D CNN-LSTM [39]</td><td>CNN-LSTM-SAT [40]</td><td>1.77</td><td>1.77</td><td>1.93</td><td>1.93</td></tr>
<tr><td>3</td><td>3</td><td>CBAM-3D CNN-LSTM [39]</td><td>GTN [41]</td><td>1.64</td><td>1.64</td><td>1.79</td><td>1.79</td></tr>
<tr><td colspan="8">… rows 4–13: see <code>compare.csv</code></td></tr>
<tr><td>3</td><td>14</td><td>Multidimensional Transformer &amp; LSTM-GRU Fusion [8]</td><td>CNN-LSTM-SAT [40]</td><td>1.33</td><td>1.33</td><td>2.11</td><td>2.11</td></tr>
<tr><td>3</td><td>15</td><td>Multidimensional Transformer &amp; LSTM-GRU Fusion [8]</td><td>GTN [41]</td><td>1.31</td><td>1.31</td><td>1.67</td><td>1.67</td></tr>
<tr><td>3</td><td>16</td><td>Multidimensional Transformer &amp; LSTM-GRU Fusion [8]</td><td>CNN-LSTM-Bilinear [10]</td><td>1.31</td><td>1.31</td><td>1.57</td><td>1.57</td></tr>
<tr><td>4</td><td>1</td><td>CBAM-3D CNN-LSTM [39]</td><td>SDCAE [9]</td><td>1.65</td><td>1.65</td><td>2.24</td><td>2.24</td></tr>
<tr><td>4</td><td>2</td><td>CBAM-3D CNN-LSTM [39]</td><td>CNN-LSTM-SAT [40]</td><td>2.29</td><td>2.29</td><td>1.91</td><td>1.91</td></tr>
<tr><td>4</td><td>3</td><td>CBAM-3D CNN-LSTM [39]</td><td>GTN [41]</td><td>1.67</td><td>1.67</td><td>2.98</td><td>2.98</td></tr>
<tr><td colspan="8">… rows 4–13: see <code>compare.csv</code></td></tr>
<tr><td>4</td><td>14</td><td>Multidimensional Transformer &amp; LSTM-GRU Fusion [8]</td><td>CNN-LSTM-SAT [40]</td><td>1.57</td><td>1.57</td><td>1.81</td><td>1.81</td></tr>
<tr><td>4</td><td>15</td><td>Multidimensional Transformer &amp; LSTM-GRU Fusion [8]</td><td>GTN [41]</td><td>2.63</td><td>2.63</td><td>2.56</td><td>2.56</td></tr>
<tr><td>4</td><td>16</td><td>Multidimensional Transformer &amp; LSTM-GRU Fusion [8]</td><td>CNN-LSTM-Bilinear [10]</td><td>1.79</td><td>1.79</td><td>2.47</td><td>2.47</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **The ranges match the text.** The 64 reproduced SDs run from 1.21 to 3.16, in line with the
   Section 3.2 sentence that the SD "ranged from 1% to 3%".
2. **The means are internally consistent.** Each "Aver" row equals the mean of the 16 printed values
   above it, for AUC, Sen, FPR/h, Params(M) and Model Size (MB) in both tables. No average is printed
   for the SDs.
3. **Subject-level Sen comes in fractions of seizures.** In Tables 10 and 11, all 24 subject-level Sen
   values equal (seizures predicted)/(seizures) for the subject's seizure count in Tables 1 and 2
   (for example 66.67 for 3 seizures, 70.00 for 10). Their printed means (87.92, 83.02) recompute
   from the rows.
4. **The Sen SDs cannot arise across subjects.** Taking the SD across the 16 CHB-MIT or 8 Siena
   subjects, as Section 3.1 states, any Sen mean below 100% needs at least one missed seizure. The
   smallest SD that allows is 2.42 for CHB-MIT and 3.31 for Siena (one miss out of 10 seizures,
   population SD; 2.50 and 3.54 with n − 1). All 32 printed Sen SDs are below these bounds: 1.55–2.29
   in Table 3, 1.81–3.16 in Table 4. Also, only 4 of the 16 Table 3 Sen means and none of the 16
   Table 4 means can be produced by any combination of subject-level fractions. The 4 that can need
   SDs of 6.42 or more. The bound does not single out the generated values: the RGF-Model's own Sen
   SDs elsewhere in the paper (1.50 for CHB-MIT, 2.01 for Siena) are below it too.
5. **The same model is reported with other SDs.** Row 14 of each table is the combination Section
   3.2 calls best. Its means reappear for the distilled RGF-Model in Tables 7, 13 and 17 (CHB-MIT;
   99.54 ± 1.36 and 98.71 ± 1.50) and Tables 8, 14 and 17 (Siena; 98.97 ± 1.51 and 98.39 ± 2.01).
   Row 14 instead prints the generated SDs 1.33 and 2.11 (Table 3) and 1.57 and 1.81 (Table 4).
6. **Text and table differ.** Section 3.2 says "Sen consistently exceeds 98%", but 6 of the 16 Table 3
   Sen means are below 98 (lowest 96.55).

## Not explained

- **Stream position 16.** Between the AUC and Sen columns, one draw (seed 42: 0.3042; seed 43:
  0.4050) is not found in either table. It may have been used for something not printed.
- **The means and the FPR/h SDs.** No indexed generator reproduces the AUC, Sen or FPR/h means or the
  FPR/h SDs of Tables 3 and 4 (`screen/`, column by column). They may be measured, or produced some
  other way; observation 4 suggests the Sen means are not subject-level averages either.
- **The other tables.** The SDs of Tables 5–9 and 13–18 (detection metrics, ablations,
  cross-dataset results, teacher and comparison tables) are not reproduced, read column by column
  or row by row, and neither are the columns of Tables 1, 2, 10, 11 and 19 (`screen/`). Table 12
  has two rows and was too short to screen.
- **Why the SDs were generated.** Placeholder values that were never replaced with computed ones
  would fit; so would values filled in where per-subject results were not kept.
- **A side discrepancy.** Table 11's summary Sen SD (14.5) does not recompute from its 16 rows
  (13.58 with n − 1, 13.15 with n). Table 10's (13.9) matches the population SD (13.94).

## Open checks

- A web search found no earlier version (preprint, thesis or conference paper) of this work.
- Whether the Sen SDs were computed across subjects, as Section 3.1 states, or some other way
  (for example across repeated runs), which observation 4 depends on.
- Whether the authors' code or per-subject results for Tables 3 and 4 exist.

## Technical notes

- `np.random.uniform(lo, hi, n)` is `lo + (hi - lo) * random_sample(n)` on the legacy Mersenne
  Twister; the kit's maps (`1.2 + 0.6 * u` and so on) round to the same printed values. MATLAB's
  `rng(42); rand` gives the same stream, but the paper names Python, so the recipe is given in NumPy.
- The skipped position 16 is one 53-bit double (two 32-bit words). Any call consuming exactly two
  words there would give the same alignment.
- `screen/make_inputs.py` writes the tables as CSVs (each "mean ± SD" split, plus a row-major
  sequence of each table's percentage SDs); `screen/out/` holds the deep GPU screen of every input,
  and `screen/screen_stdout.txt`, `screen/screen_rowmajor_stdout.txt` and
  `screen/screen_table19_stdout.txt` its summaries. Only the four columns above were hits.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-08).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the
  values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Table 3, column 'AUC (%) [2nd]' | `np.random.seed(42)`, then `1.2 + 0.6 * np.random.random_sample(16)` | `rng(42)`, then `1.2 + 0.6 * rand(16, 1)` | 0–15 | 16 of 16 |
| F1B2 | Table 3, column 'Sen (%) [2nd]' | `np.random.seed(42)`, then `1.5 + 1 * np.random.random_sample(33)` | `rng(42)`, then `1.5 + 1 * rand(33, 1)` | 17–32 | 15 of 15 |
| F2B1 | Table 4, column 'AUC (%) [2nd]' | `np.random.seed(43)`, then `1.5 + 1.3 * np.random.random_sample(16)` | `rng(43)`, then `1.5 + 1.3 * rand(16, 1)` | 0–15 | 16 of 16 |
| F2B2 | Table 4, column 'Sen (%) [2nd]' | `np.random.seed(43)`, then `1.8 + 1.4 * np.random.random_sample(33)` | `rng(43)`, then `1.8 + 1.4 * rand(33, 1)` | 17–32 | 16 of 16 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `tables3_4_prediction.csv` | Tables 3 and 4 as printed, every row and column |
| `subject_level_sen.csv` | seizure counts (Tables 1, 2) and subject-level Sen and AUC (Tables 10, 11) |
| `replay.py` | regenerates the 64 SDs with NumPy and compares every cell; exits non-zero on any mismatch |
| `checks.py` | consistency checks that need no generator |
| `compare.csv` | published, generated (exact) and diff for every SD cell, written by `replay.py` |
| `screen/` | screen inputs (`make_inputs.py`, `inputs/`) and `rngdetect screen` output for every table |
| `requirements.txt` | `numpy` |
| `.gitignore` | keeps `sources/` out of the repository |
| `sources/` | local reference material; not committed |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This research received no external funding."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
