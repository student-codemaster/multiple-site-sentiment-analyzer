# Sentiment Analysis — Multi-Platform Project

## Setup
1. Create and activate a Python virtual environment.
2. `pip install -r requirements.txt`
3. Fill API keys in `config.py`.
4. Collect data: `python data_collection.py`
5. Preprocess: `python preprocess.py`
6. Merge: `python merge_datasets.py`
7. Train: `python train_models.py`
8. Evaluate: `python evaluate.py`
9. Run dashboard: `streamlit run dashboard_app.py`

## Notes
- For supervised training, prepare `merged/labeled.csv` with `text_clean` and `label`.
- Replace weak labels (VADER) with hand-labeled data for best results.
