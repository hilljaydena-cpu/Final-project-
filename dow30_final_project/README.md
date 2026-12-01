# DASC 1302 Final Project: Predicting Next-Day Direction for the Dow 30

Predict whether each Dow 30 stock goes up tomorrow (`y_t = 1{log(P_{t+1}/P_t) > 0}`) from price,
volume, cross-sectional and lagged macro features, using walk-forward evaluation.
For learning only; not investment advice.

## 1. Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Provide your data access
**Stock prices (yfinance):** no key needed. Downloaded automatically, cached in `data/raw/prices/`.

**FRED macro data:** needs a free API key (https://fred.stlouisfed.org/docs/api/api_key.html).
Create a file named `.env` in the project root with one line (see `.env.example`):
```
FRED_API_KEY=your_key_here
```
`.env` is git-ignored, so the key never goes to GitHub. (You can instead set a `FRED_API_KEY`
environment variable.) Series are cached in `data/raw/fred/`. A file downloaded from the FRED
website (e.g. `DJIA.csv`) can be dropped into `data/raw/fred/` and will be used instead of downloading.

**Choosing your own settings:** edit `config.yaml` (dates, FRED series, fold sizes, ablation group, seed).

## 3. Run everything (one command)
```bash
python run_all.py
```
download/cache -> clean -> features -> walk-forward train -> evaluate -> ablation -> plots.

Other options:
```bash
python run_all.py --skip-ablation   # faster
python run_all.py --synthetic       # fake data, only to check the code runs offline
pytest                              # tests (or: python tests/run_without_pytest.py)
```
The demo notebook is `notebooks/final_project.ipynb`; it calls the same `src/` code.

## Layout
```
config.yaml        all settings (dates, FRED series, folds, model params, seed)
configs/dow30.txt  ticker list (loaded from here, never hard-coded)
src/data.py        yfinance + FRED download, caching, cleaning
src/features.py    features + label (leakage rules documented here)
src/models.py      logistic regression (scaler inside a Pipeline) and random forest
src/evaluate.py    walk-forward splits, metrics, error analysis
src/plots.py       figures
src/pipeline.py    ties the steps together
tests/             leakage, lag, label, data and walk-forward tests
data/              raw/prices, raw/fred, processed
reports/           figures/ and tables/ written by the pipeline
notebooks/         demo notebook
```

## How leakage is avoided
- Features at day t use rolling windows ending on day t. A test checks that changing prices after t does not change features at t.
- The label is the only thing using P_{t+1}; each ticker's last row is dropped.
- Macro series: optional transform, then shifted by publication lag (e.g. 35 days for monthly UNRATE), forward-filled onto trading days, then lagged 1-5 trading days (never lag 0).
- Walk-forward splits are made on unique dates (all stocks share each date) with a 1-day gap.
- `StandardScaler` sits inside a sklearn `Pipeline`, so it is re-fit on each fold's training window only.
- Seeds are fixed (`seed: 42`).

## Outputs
`reports/tables/`: `metrics_by_fold.csv`, `metrics_overall.csv`, `ablation_without_<group>.csv`,
`error_by_{ticker,year,vol_regime}.csv`, `rf_importance.csv`, `predictions.csv`.
`reports/figures/`: `metrics_by_fold.png`, `roc_curve.png`, `rf_importance.png`, `ablation.png`.

## Notes and limitations
- The ticker list is the assignment's fixed universe (31 symbols, current and former index members), so there is survivorship bias.
- yfinance prices are split/dividend adjusted (`auto_adjust=True`).
- Daily direction is very noisy; always compare to the `always_up` baseline.
