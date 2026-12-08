# CyberGuard Analytics

CyberGuard Analytics is a Streamlit application for university-level probability and statistical analysis of the authentic UNSW-NB15 network dataset. It does not use AI or machine-learning models.

## Required dataset

Download these exact original files from the official UNSW-NB15 project page:

- `UNSW_NB15_training-set.csv`
- `UNSW_NB15_testing-set.csv`

Official source: https://research.unsw.edu.au/projects/unsw-nb15-dataset

Place both files in the `data/` directory, or upload them in the application sidebar.

The application intentionally displays a dataset-not-loaded state until both files pass the expected UNSW-NB15 label-column validation. It does not generate or substitute synthetic records.

## Features

- SOC-style dashboard
- Mean, median, mode, variance, standard deviation, minimum, and maximum
- Basic empirical probability
- Poisson and normal distributions
- Z-score anomaly detection
- Conditional probability
- Confusion matrix, accuracy, precision, recall, and false-positive rate
- Dataset preview, missing-values report, distributions, and CSV/text exports

## Setup

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Or run `./run_app.ps1` after dependency installation.

Open the local URL shown by Streamlit, normally `http://localhost:8501`.

## Testing

```powershell
python -m unittest discover -s tests -v
```

## Statistical interpretation

Z-scores and anomalies are statistical indicators. They are not confirmed attacks. Evaluation metrics compare threshold-based results with the original UNSW-NB15 `label` column; no predictive model is trained.
