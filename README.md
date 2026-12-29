# ClimateHealth AI

A reproducible **research prototype** for forecasting next-week aggregate disease cases from historical weather, air pollution and surveillance observations. An interactive dashboard shows forecasts, uncertainty estimates and held-out model evaluation.

**Important:** the included ten-year (2016–2025) dataset is entirely synthetic, with fictional weekly figures for Dhaka, Chattogram and Sylhet. This is not a validated public-health system, not a clinical tool and not evidence about actual disease burden.

## Quick start

Python 3.10+ required.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs.

## Method

1. Validate consecutive weekly district records.
2. Derive four-week trailing means, seasonal sine/cosine features and the latest observed case count. Target = cases in the following week.
3. Split by **target date**, chronologically: 70% train, 15% validation, 15% held-out test. No future case counts are used as features.
4. Fit scikit-learn histogram gradient boosting regression; compare held-out MAE against a persistence baseline (last observed cases).
5. Estimate illustrative ranges using the 10th and 90th percentiles of validation residuals. Report empirical test coverage; this is not a guaranteed calibrated interval.

## Architecture

```text
CSV / synthetic generator -> validation -> lag/seasonal features
  -> temporal training & validation -> next-week prediction
  -> FastAPI -> browser dashboard
```

- `model.py`: validation, demo generation, features, training and inference
- `app.py`: API and interface server
- `index.html`: responsive dashboard
- `test_model.py`: reproducibility, temporal split and validation tests

## Reproducible demo results

On the seeded **synthetic** dataset, the held-out MAE was 8.45 cases versus 8.87 for persistence, across 234 held-out district-weeks. The empirical range covered 76.5% of test observations. These are demonstration metrics only, not real-world performance.

## Bring your own data

Provide a district-week CSV with headers:

```csv
date,district,temperature_c,rainfall_mm,humidity_pct,pm25,cases
2016-01-04,Dhaka,21.2,3.5,65.0,84.2,14
```

Use consistent units (°C, mm, percent, µg/m³), dates seven days apart per district, at least 52 weeks per district, complete values, and independently verified data. Weather and pollution values represent the current observed week. Set the `CLIMATEHEALTH_DATA` environment variable to the CSV path and start the server.

Potential sources for future research: ERA5 weather reanalysis, Copernicus CAMS atmospheric reanalysis and authorised DGHS disease surveillance records. Matching resolution, permissions, missingness, privacy and reporting delays require careful treatment.

## API

- `GET /api/districts`: dataset mode and supported districts
- `GET /api/forecast/{district}`: next-week estimate, validation-derived range, history, inputs and evaluation metrics

## Tests

```bash
python -m unittest discover -v
```

## Limitations and next steps

Synthetic patterns are intentionally constructed and cannot establish causal relationships or real model performance. Real-world use requires proper epidemiological collaboration, local surveillance data, prospective evaluation, calibration, monitoring and appropriate authorisation. Current implementation estimates one week ahead, not long-term climate scenarios or medication demand. PM2.5 is an input, not a demonstrated causal predictor of dengue.
