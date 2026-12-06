# CENG 463 – Machine Learning: Take-Home Midterm

Student ID: 310201046

Classification (Q1, Q2, Q4, Q5): IBM Telco Customer Churn, target `Churn`.
Regression (Q3): UCI Auto MPG, target `mpg`.

## Contents

| Path | Description |
|---|---|
| `CENG463_Midterm.ipynb` | Executed notebook with all experiments (Q1–Q5) and their outputs |
| `requirements.txt` | Pinned package versions |
| `environment.txt` | Hardware/software summary of the reported run |
| `data/` | Archived raw data (`telco_churn_raw.csv`, `auto_mpg_raw.csv`) |
| `tables/` | Result tables (CSV) |
| `figures/` | All figures (PNG) |
| `report/` | LaTeX source (`report.tex`, `latex_tables/`, `figures/`) and compiled `report.pdf` |

## How to reproduce

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace CENG463_Midterm.ipynb
```

The notebook reads the archived CSV files in `data/` and downloads them only if they are missing.
It writes all tables to `tables/` and all figures to `figures/`. A full run takes about 11 minutes on a
2-core machine (less on more cores).

To rebuild the report:

```bash
cd report
pdflatex report.tex
pdflatex report.tex
```

## Protocol summary

- Seed 42 for every split, CV shuffle, model, corruption mask and bootstrap.
- Telco: stratified 60/20/20 split (4,225 / 1,409 / 1,409). Hyperparameters chosen by 5-fold stratified CV on the
  training partition (Macro-F1). The validation partition is used for comparison, error analysis, robustness and the
  paired bootstrap. The test partition is used once, in Q5(e).
- Auto MPG: random 60/20/20 split (238 / 80 / 80), 5-fold KFold CV (RMSE).
- Every preprocessing step (imputation, scaling, one-hot encoding) is inside a scikit-learn `Pipeline`.

## Reproducibility note

Timings depend on the machine. A re-run on Linux with the same package versions reproduced Q1–Q3 and all
non-Gradient-Boosting results exactly. The Gradient Boosting grid search can pick different hyperparameters on another
platform because of a near-tie (CV 0.7310 vs. 0.7311). This changes a few Gradient Boosting numbers in Q4/Q5 slightly,
but the selected final model (Logistic Regression) stays the same. The report uses the outputs saved in the submitted
notebook. Details are in Section 6.5 of the report.
