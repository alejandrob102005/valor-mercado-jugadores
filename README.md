# Who is undervalued? Explaining football players' market value with machine learning

Visual Analytics final project (UPF). Data: [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets), frozen at July 2026.

Cohort: player-seasons with at least 900 minutes in the Big Five leagues (Premier League, LaLiga, Serie A, Bundesliga, Ligue 1), seasons 2021/22 to 2025/26.

## How to run

Install the libraries:

```
pip install -r requirements.txt
```

Run the notebooks in `notebooks/` in order. The first one downloads the raw data (about 190 MB).

| Notebook | What it does | Output |
|---|---|---|
| `01_eda.ipynb` | Downloads the raw tables and explores them | `data/raw/` |
| `02_preprocessing.ipynb` | Builds one row per player-season | `data/processed/player_season.csv` |
| `03_modeling.ipynb` | Baseline and XGBoost (train 2021/22 to 2024/25, test 2025/26) | `models/model.json`, `data/processed/predictions_2025_26.csv` |
| `04_shap.ipynb` | SHAP explanations of the test predictions | Plots |

### Streamlit app

Player profile with its SHAP explanation, bargain ranking and a value simulator. It needs the files created by notebooks 02 and 03. Run it from the project folder:

```
streamlit run app.py
```

### Tableau

Open `tableau/VA_market_value.twbx` with Tableau Desktop or Tableau Public. The data is already inside the workbook. It has three dashboards and a story about the market from 2015 to 2026.

## Structure

```
data/raw/         original Transfermarkt tables (downloaded, not in git)
data/processed/   tables created by the notebooks (not in git)
models/           trained model
notebooks/        notebooks 01 to 04
tableau/          Tableau workbook and its data
app.py            Streamlit app
```
