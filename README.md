# GLOBEM depression-survey model: educational demo

**Educational research demo—not a diagnosis or a tool for making health decisions.**

Interactive explanation of a frozen logistic-regression model from a class project on the
GLOBEM dataset (PhysioNet). The model estimates whether a weekly survey answer shows elevated
depressive symptoms from the 14 days of sleep, steps and phone-screen behaviour before it.

* **All inputs in the app are synthetic.** No participant data, records or IDs are included.
* `outputs/frozen/` holds the fitted pipeline as frozen (preprocessing parameters and
  coefficients; the hosting of this file is permitted by the project's data agreement). Its
  SHA-256 is checked against `reports/runs/cross_year/frozen_pipeline.json` at start-up.
* `reports/runs/cross_year/` holds aggregate results only. Nothing is retrained or re-evaluated.
* `src/` holds unchanged copies of the project modules the model and feature code need.

Run locally: `pip install -r requirements.txt && streamlit run app/streamlit_app.py`
Check: `python verify_deploy.py` (synthetic cases must reproduce the original app's scores exactly).

No license has been chosen for this code.
