# Hybrid SIR–neural network forecasts of influenza hospital admissions

Code and data for the paper:

> Onyekachi Williams. *A hybrid mechanistic–neural transmission model for real-time
> forecasting of influenza hospital admissions: a retrospective evaluation against the
> CDC FluSight ensemble, 2025–26.* Manuscript in preparation.

The repository also holds the weekly pipeline for the model's prospective submissions
to the CDC FluSight 2026–27 challenge (model id `DSU-HybridUDE`).

## What is here

| Folder / file | Content |
|---|---|
| `code/` | Model, retrospective forecasting, tuning, scoring, tables and figures |
| `prospective/` | Weekly FluSight submission script, local file check, model metadata |
| `results/` | All retrospective forecasts (hub quantile format), scores, tuning results, fitted curves |
| `data_snapshot/` | Filtered copy of every CDC FluSight hub file the paper uses |
| `DATA.md` | Data source, exact hub commit, checksums, how to reproduce |

## The model in brief

An SIR model whose transmission rate is multiplied by a bounded neural network of the
susceptible fraction, log prevalence and seasonal phase. It is integrated with a
positivity-preserving exponential Euler scheme and fitted with a negative binomial
likelihood (JAX, Optax). Forecast uncertainty comes from the negative binomial noise,
8 likelihood-weighted restarts, and a random walk on the log transmission rate.

## Reproducing the paper

Python 3.13 on CPU.

```bash
pip install -r code/requirements.txt
cd code
python score.py && python analysis.py && python figures.py    # minutes: rebuild scores, tables, figures
./run_all.sh                                                  # about 2 hours on 2 cores: everything from scratch
```

By default the code reads `data_snapshot/`, which reproduces the published numbers
exactly. To use a full clone of the hub instead, set `FLUSIGHT_HUB=/path/to/FluSight-forecast-hub`.
Tables and figures are written to `outputs/`.

## Weekly FluSight submission

```bash
cd prospective
HYB_FEATURES=state HYB_LAMF=10 python weekly_forecast.py \
    --hub /path/to/FluSight-forecast-hub --model-id DSU-HybridUDE \
    --reference-date YYYY-MM-DD --out model-output
python check_submission.py --hub /path/to/FluSight-forecast-hub \
    --file model-output/DSU-HybridUDE/YYYY-MM-DD-DSU-HybridUDE.csv
```

The reference date is the Saturday after the Wednesday due date.

### Frozen settings (recorded 16 December 2026, before the first submission)

Network inputs: susceptible fraction, log prevalence, seasonal phase. Penalty on
network output 10. Random-walk sd on log transmission 0.4 per week. Training window
20 weeks. 8 restarts, 2000 Adam steps, 50 closure paths. Recovery rate 7/3 per week.
No backfill adjustment. Any change during the season will be logged here with its date.

Change log: none.

## Data

All data are public, from the CDC FluSight forecast hub
(https://github.com/cdcepi/FluSight-forecast-hub), with target data from NHSN.
See `DATA.md`. We acknowledge the FluSight collaboration, including the teams
submitting forecasts.

## AI assistance

The code in this repository was written with the assistance of Claude Opus 5.5
(Anthropic) and checked by the author.

## License

Code: MIT (see `LICENSE`). Data in `data_snapshot/` come from the CDC FluSight hub
and keep their original terms; cite the hub when you use them.
