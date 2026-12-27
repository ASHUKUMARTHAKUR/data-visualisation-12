# Data Visualisation 12 — Ride-Hailing Analytics & Forecasting

End-to-end data cleaning, exploratory analysis, GPS anomaly auditing, pickup hotspot extraction, surge-pricing model evaluation, and 14-day zone demand forecasting pipeline for the `data-visualisation-12` Kaggle competition.

## Competition Scoring

`Score = 50% Part A + 20% Part B + 10% Part C + 20% Part D` (out of 100)

| Part | Weight | Task | Output IDs | Count |
| :--- | :--- | :--- | :--- | :--- |
| **Part A** | 50% | 40 insight questions (Q01–Q30 trips/zones/drivers/weather/events; Q31–Q40 surge model) | `Q01`–`Q40` | 40 |
| **Part B** | 20% | Bad GPS detection (F1 score on the bad-GPS class) | `B_<trip_id>` | 10,000 |
| **Part C** | 10% | Top-10 pickup grid cells (`0.01°` cells formatted as `floor(lat*100)_floor(lon*100)`) | `H_01`–`H_10` | 10 |
| **Part D** | 20% | Zone-level daily demand forecast for `2025-01-01` to `2025-01-14` (20 zones × 14 days) | `F_<zone>_<date>` | 280 |

Total submission rows: **10,330** (`id`, `value`) matching `sample_submission.csv` order and header.

## Dataset Overview

Raw data files are placed locally inside `data/raw/` (excluded from Git via `.gitignore` because `trips.csv` is ~338 MB):

| File | Size / Rows | Contents |
| :--- | :--- | :--- |
| `trips.csv` | 2,997,055 raw rows | Trip records with mixed timestamp formats, duplicates, missing tokens, fare unit issues, and swapped GPS coordinates |
| `audit_trips.csv` | 10,000 rows | Target `trip_id`s for Part B GPS auditing |
| `zones.json` | 20 zones | District mapping, centroids, bounding boxes, and landmark lists |
| `drivers.json` | 8,000 drivers | Vehicle details (`type`, `year`, `make`), home zones, and monthly ratings |
| `weather_events.xlsx` | 2 sheets | `Weather` (1,096 daily rows, 2022–2024: `temp_c`, `rain_mm`) and `Events` (297 rows: concerts, matches, festivals, strikes) |
| `surge_model.csv` | 200,000 rows | Surge-pricing model `score` and ground-truth `is_surge` label |
| `questions.csv` | 40 rows | Question prompts and expected answer formats |
| `sample_submission.csv` | 10,330 rows | Required submission template (`id`, `value`) |

## Project Structure

```text
data-visualisation-12/
├── data/
│   ├── raw/                   # Original Kaggle files (gitignored)
│   └── processed/             # Cleaned Parquet, JSON stats & intermediate CSVs (gitignored)
├── notebooks/
│   └── starter_notebook.ipynb # Starter/exploration notebook (supports local & Kaggle paths)
├── outputs/
│   ├── charts/                # Generated diagnostic and EDA visualizations
│   │   ├── 01_eda_fare_vs_distance.png
│   │   ├── 02_surge_confusion_and_fnr.png
│   │   └── 03_part_d_daily_trend_and_forecast.png
│   ├── submission/
│   │   └── submission.csv     # Final validated submission file
│   └── inspect_report.txt     # Schema, payment variants, missing tokens & questions audit
├── src/
│   ├── 00_inspect_data.py     # Audits raw schemas, JSON structures, tokens, and questions
│   ├── 01_clean_and_eda.py    # Applies official 7 cleaning rules, flags bad GPS, exports Parquet
│   ├── 02_part_a_questions.py # Computes Q01–Q40 and surge confusion/FNR diagnostics
│   ├── 03_part_b_gps_audit.py # Maps cleaned bad GPS flags to audit_trips.csv IDs
│   ├── 04_part_c_hotspots.py  # Extracts top-10 unique 0.01° pickup hotspot cells
│   ├── 05_part_d_forecast.py  # Backtests and selects the Jan 1–14, 2025 demand forecast model
│   ├── 06_build_submission.py # Merges & strictly validates outputs/submission/submission.csv
│   └── download_data.py       # Optional placeholder script for API-based downloads
├── .gitignore
├── README.md
└── requirements.txt
```

## Cleaning Rules & Methodology

1. **Vectorized ingestion & deduplication:** `trips.csv` is loaded with `dtype=str` and `keep_default_na=False`, then exact duplicate rows are dropped.
2. **Missing values:** `N/A`, `?`, blank strings, and observed `--` tokens are treated as missing.
3. **Payment normalization:** Case- and space-insensitive mapping of variants (`csh`, `crd`, `wlt`, `Credit Card`, `E-Wallet`, etc.) to `Cash`, `Card`, or `Wallet`.
4. **Fare unit correction:** Fares below `20` are multiplied by `100` (recorded in hundreds of rupees).
5. **Timestamp parsing:** All four mixed formats (`%Y-%m-%d %H:%M:%S`, `%d/%m/%Y %H:%M`, `%b %d, %Y %I:%M %p`, `%Y-%m-%dT%H:%M:%SZ`) are parsed via strict regex matching; duration is computed as `dropoff_time - pickup_time` in minutes.
6. **Coordinate swap fix:** Rows with `pickup_lat > 60` have latitude and longitude swapped back for both pickup and dropoff points.
7. **No imputation (Part A):** Pairwise deletion is used per question with `ddof=1` standard deviation, `pandas.skew()`, and `1.5 × IQR` outlier fences.
8. **Bad GPS rule (Part B & C):** After rules 1–6, trips outside the city bounding box (`lat: 18.00–18.40`, `lon: 72.80–73.20`) or with identical pickup and dropoff coordinates (frozen GPS) are flagged as bad. Fixed swapped coordinates are not bad.
9. **Surge model (Q31–Q40):** Evaluated strictly on `surge_model.csv` using `score >= 0.5`, cost-minimizing threshold sweep `{0.01..0.99}` (`8 × FN + 1 × FP`), district FNR (`FN / (FN + TP)`), and ROC AUC.
10. **Demand forecasting (Part D):** Evaluates recent 4-week/8-week zone-weekday averages, event/heavy-rain-excluded averages, YoY-scaled same-month averages, log-linear Ridge regression models (month, Fourier seasonality, `zone × month`, weather, and events), and a blended model on the competition metric `max(0, 1 - |y - y_hat| / (0.30 * y))` across **Jan 1–14, 2024** and **Dec 1–14, 2024** backtests before forecasting **Jan 1–14, 2025**.

## Setup & Reproduction (Windows PowerShell)

1. **Create and activate the virtual environment**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Place competition files**
   Download the `data-visualisation-12` competition dataset from Kaggle and place the 8 raw files in `data/raw/` (and `starter_notebook.ipynb` in `notebooks/`).

3. **Run the pipeline sequentially**
   ```powershell
   python src\00_inspect_data.py
   python src\01_clean_and_eda.py
   python src\02_part_a_questions.py
   python src\03_part_b_gps_audit.py
   python src\04_part_c_hotspots.py
   python src\05_part_d_forecast.py
   python src\06_build_submission.py
   ```

4. **Output**
   The validated submission file is written to `outputs/submission/submission.csv` with checks for row count (`10,330`), column order (`id`, `value`), exact ID alignment, null/blank checks, 10 unique `H_` cells, binary `B_` flags, and non-negative `F_` forecasts.

## Author

**Ashu Kumar Thakur** — [GitHub (@ASHUKUMARTHAKUR)](https://github.com/ASHUKUMARTHAKUR)
