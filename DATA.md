# Data used in the paper and how to reproduce it

All data are public. They come from the CDC FluSight forecast hub:
https://github.com/cdcepi/FluSight-forecast-hub

## Exact version used

| Item | Value |
|---|---|
| Repository | `https://github.com/cdcepi/FluSight-forecast-hub.git` |
| Commit | `90ad961d8618d63cf186b2fbf8c01d06d7667c1a` |
| Commit date | Wed 25 Nov 2026, 20:06:18 −0500 |
| SHA-256 `target-data/time-series.csv` | `6309bfd879dad2667c6bc358db8a4989aa54c5e2e346ae10e512b08efecdddd1` |
| SHA-256 `target-data/target-hospital-admissions.csv` | `a0ff6a8d6dd7b8458bfb0bf65e54a26d801f144f2b51450bd5598d8e33db40cb` |

The hub is updated every week and NHSN counts are revised, so a fresh clone
will give slightly different "latest" truth values. Use the commit above, or
the snapshot in `data_snapshot/`, to get identical numbers.

## Files and what they are used for

| File | Content | Used for |
|---|---|---|
| `target-data/time-series.csv` | NHSN weekly confirmed-influenza admissions for every archived release (`as_of`), all 53 jurisdictions | Training data: each forecast uses only the release dated 3 days before its reference date |
| `target-data/target-hospital-admissions.csv` | Latest NHSN weekly admissions | Ground truth for scoring |
| `model-output/FluSight-ensemble/<date>-FluSight-ensemble.csv` | CDC ensemble quantile forecasts | Comparator |
| `model-output/FluSight-baseline/<date>-FluSight-baseline.csv` | CDC baseline quantile forecasts | Comparator |

Only the target `wk inc flu hosp` is used, with quantile forecasts for horizons 0–3.

Underlying source of the admissions: NHSN Weekly Hospital Respiratory Data,
https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy/about_data

Data vintages (`as_of`) used:
- 2024–25 model development: 2024-11-30, 2024-12-14, 2024-12-28, 2025-01-11, 2025-01-25, 2025-02-08, 2025-02-22, 2025-03-08, 2025-03-22
- 2025–26 evaluation: every Wednesday from 2025-11-19 to 2026-05-20, except 2025-12-03, which is not archived. That reference date (2025-12-06) is excluded for all models.

## `data_snapshot/` (included in this repository)

This folder is a filtered copy of the files above at the commit listed, laid
out exactly like the hub:
- `time-series.csv` restricted to `wk inc flu hosp` and the 35 vintages listed above
- the full truth file
- ensemble and baseline files for the 27 reference dates, restricted to `wk inc flu hosp` quantile rows

I checked that, using the snapshot, `score.py` reproduces every score
identically, and that rerunning the hybrid model for 2026-01-17 gives a
byte-identical forecast file.

## How to reproduce

**Option A: snapshot (fastest, identical results)**
```bash
pip install -r code/requirements.txt
cd code
export FLUSIGHT_HUB=../data_snapshot
./run_all.sh          # about 2 h on 2 CPU cores; or run single steps, e.g. python score.py
```

**Option B: from GitHub at the same commit**
```bash
git clone https://github.com/cdcepi/FluSight-forecast-hub.git
cd FluSight-forecast-hub
git checkout 90ad961d8618d63cf186b2fbf8c01d06d7667c1a
sha256sum target-data/time-series.csv target-data/target-hospital-admissions.csv   # compare with the table above
export FLUSIGHT_HUB=$PWD
cd <this repository>/code && ./run_all.sh
```

**Quick check without refitting.** `results/forecasts/` contains every forecast
the paper scored. `python score.py && python analysis.py && python figures.py`
rebuilds all tables and figures in a few minutes.

## Attribution

CDC's FluSight team confirmed by email (December 2026) that the data may be used. They asked that the manuscript:
- cite the repository as the data source (https://github.com/cdcepi/FluSight-forecast-hub), and
- if helpful, cite the preprint on the history of the collaboration: Hines et al. (2026), "A Decade of CDC FluSight Influenza Forecasting", medRxiv, https://www.medrxiv.org/content/10.64898/2026.06.05.26354941v1

They also suggested, as optional, acknowledging "the FluSight collaboration, including the teams submitting forecasts". The paper does all three.
