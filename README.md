# Credit Card Customer Segmentation (K-Means)

Quick start

1. Create and activate a Python environment (recommend Python 3.8+)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Place `CC GENERAL.csv` in this folder (already present).

3. Run the Streamlit UI:

```bash
streamlit run app.py
```

4. Or run an offline training and artifact save:

```bash
python train.py --n_clusters 4
```

Artifacts produced by `train.py`:
- `artifacts/kmeans_model.joblib`
- `artifacts/scaler.joblib`
- `artifacts/clustered_cc_general.csv`
