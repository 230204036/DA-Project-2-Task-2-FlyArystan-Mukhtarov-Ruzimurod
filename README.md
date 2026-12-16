# project2-flyarystan: delay chains at FlyArystan

Student: Mukhtarov Ruzimurod | Data Analytics, Project 2, Task 2

**Problem:** delayed flights lead to passenger complaints, regulator fines and court losses, even though on-time performance rose to 84% in summer 2026.
**Bottleneck:** ground turnaround of the same aircraft between two flights: one late arrival makes the next departure late.
**Read first:** `memo.pdf` (1 page), then `data_note.pdf` (1 page).

> The flight data is **simulated** on real anchors (on-time rates 84% / 83% / 81%, the 15-minute OTP rule, FlightStats delay statistics). The delay chain is built into the generator, so results show the effect size under my assumptions, not FlyArystan's measured behaviour. See the bias check in `data_note.pdf`.

## Files
| File | What |
|---|---|
| `memo.pdf` | 1-page memo: problem, bottleneck, H1, H0, result, advice |
| `data_note.pdf` | 1-page data note: sources, contents, what is missing, bias check |
| `data_raw.csv` | raw data (21,123 rows) |
| `data_clean.csv` | clean data (20,999 rows, 23 columns) |
| `analysis.ipynb` | cleaning and 3 hypothesis tests, with outputs |
| `analysis.py` | same code as the notebook, as a script |
| `simulate_raw.py` | builds `data_raw.csv` (random seed 2026) |
| `data_dictionary.csv` | name, meaning, type, unit, range, missing-value code for every column |
| `sources_anchors.csv` | public sources, what was taken, URL, download date (2026-12-13) |

## Reproduce
Python 3 with pandas, numpy, scipy, matplotlib. Put all files in one folder, then run `python simulate_raw.py` and `python analysis.py` (or open `analysis.ipynb`). Same seed gives the same files.

## Hypotheses (written before running, not changed)
| Test | H0 | Method | Result |
|---|---|---|---|
| A | mean departure delay is the same after an on-time and a late previous arrival | Welch t-test | H0 rejected: +24.3 min, p < 0.001 |
| B | share of late departures is the same for 30-35 and 45-60 min turnaround | chi-square | H0 rejected: 23.5% vs 17.6%, p < 0.001 |
| C (control) | mean departure delay is the same on weekdays and weekends | Welch t-test | t-test p = 0.001, but rank test p = 0.69 and late share 18.9% vs 18.9%; driven by two extreme days, not treated as real |
