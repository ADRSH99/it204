import joblib
import pandas as pd

# Load trained components
xgb_model = joblib.load('./models/xgb_genre_model.joblib')
scaler = joblib.load('./models/scaler.joblib')
encoder = joblib.load('./models/label_encoder.joblib')

# Define feature columns (must match GTZAN features.csv)
# You can auto-load from your training CSV
df = pd.read_csv('./features_3_sec.csv')
feature_columns = [c for c in df.columns if c not in ['filename', 'label']]

# Bundle everything together into one dict
pipeline = {
    'model': xgb_model,
    'scaler': scaler,
    'encoder': encoder,
    'feature_columns': feature_columns
}

# Save unified pipeline
joblib.dump(pipeline, 'music_genre_pipeline.joblib')
print("Saved pipeline as music_genre_pipeline.joblib")
