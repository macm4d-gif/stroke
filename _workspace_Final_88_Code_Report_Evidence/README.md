# Stroke History Classification — Streamlit App

## Package contents
- `app.py` — Streamlit application
- `best_stroke_model.pkl` — selected trained model
- `app_config.json` — model configuration and input feature definitions
- `requirements.txt` — pinned Python dependencies
- `README.md` — setup instructions

## Run locally

Python 3.10 or 3.11 is recommended.

1. Extract the ZIP file.
2. Open a terminal in the extracted folder.
3. Create and activate a virtual environment.
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the application:

   ```bash
   streamlit run app.py
   ```

## Important model compatibility note

The supplied model was saved using scikit-learn 1.6.1. The requirements file pins that version because scikit-learn pickle/joblib artifacts are not reliably portable across different scikit-learn versions. Do not upgrade scikit-learn independently of the model.

The `.pkl` file was created using `joblib.dump()`, so the app correctly loads it with `joblib.load()`.

## Target and medical-use limitation

The dataset target represents recorded stroke history (0/1). The application classifies that historical label based on the supplied features. It does not predict future stroke occurrence, provide a diagnosis, or replace advice from a qualified healthcare professional.

## Explainability

- Patient-level SHAP explanation is generated dynamically for the selected input.
- The global chart uses the Random Forest model's built-in feature importance. It is not presented as global SHAP importance.
- SHAP explanations describe model behaviour, not causation or clinical importance.
