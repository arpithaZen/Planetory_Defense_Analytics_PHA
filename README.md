# Planetary Defense Analytics

 machine-learning project using a NASA small-body dataset. It covers PHA classification and asteroid-diameter regression without using target leakage fields such as `moid`, `neo`, `q`, or `class` in the PHA model.

## Project structure
- `notebooks/`: guided notebook
- `src/eda.py`: data understanding and EDA
- `src/train_classification.py`: four classifier experiments, including baseline, class-weight balancing, and SMOTE
- `src/train_regression.py`: three regression models
- `streamlit_app/app.py`: prediction interface
- `models/` and `reports/`: generated outputs

## Windows + VS Code setup

1. Open **Terminal > New Terminal**.
2. Create a virtual environment:
   `py -m venv .venv`
3. Activate it in PowerShell:
    use Command Prompt and run
    `.venv\Scripts\activate.bat`.
4. Install packages:
   `python -m pip install --upgrade pip`
   `python -m pip install -r requirements.txt`
5. Run everything:
   `python run_all.py`
6. Start the app:
   `streamlit run streamlit_app/app.py`

## Run one stage at a time
- `python src/eda.py`
- `python src/train_classification.py`
- `python src/train_regression.py`

## Modeling notes
- Targets are never imputed. Rows missing `pha` or `diameter` are removed for the relevant case.
- Identifier, sigma, and leakage/derived fields are excluded.
- `om`, `w`, and `ma` are represented by sine/cosine features.
- Preprocessing is fitted only on training data through pipelines.
- The full CSV is large, so laptop-friendly sample caps are configured in `config.py`. Set the caps to `None` only if your computer has enough memory and time.
- Classification model selection prioritizes recall, then F1 and ROC-AUC because missing a hazardous object is especially costly.
- Diameter is trained on `log1p(diameter)` to reduce target skew; predictions are converted back to kilometres.

## Outputs
Training creates `models/pha_classifier.joblib`, `models/diameter_regressor.joblib`, metric CSVs, and EDA
images.
