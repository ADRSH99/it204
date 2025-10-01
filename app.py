from flask import Flask, render_template, request, jsonify
import librosa
import numpy as np
import pandas as pd
import joblib
import os
import tempfile

app = Flask(__name__)

pipeline = joblib.load('music_genre_pipeline.joblib')

def extract_features(file_path):
    try:
        # librosa can handle AU files automatically
        y, sr = librosa.load(file_path, duration=30)
        
        features = {}
        features['length'] = len(y)
        features['chroma_stft_mean'] = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
        features['chroma_stft_var'] = np.var(librosa.feature.chroma_stft(y=y, sr=sr))
        features['rms_mean'] = np.mean(librosa.feature.rms(y=y))
        features['rms_var'] = np.var(librosa.feature.rms(y=y))
        features['spectral_centroid_mean'] = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        features['spectral_centroid_var'] = np.var(librosa.feature.spectral_centroid(y=y, sr=sr))
        features['spectral_bandwidth_mean'] = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        features['spectral_bandwidth_var'] = np.var(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        features['rolloff_mean'] = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        features['rolloff_var'] = np.var(librosa.feature.spectral_rolloff(y=y, sr=sr))
        features['zero_crossing_rate_mean'] = np.mean(librosa.feature.zero_crossing_rate(y))
        features['zero_crossing_rate_var'] = np.var(librosa.feature.zero_crossing_rate(y))
        
        y_harmonic = librosa.effects.harmonic(y)
        y_percussive = librosa.effects.percussive(y)
        features['harmony_mean'] = np.mean(y_harmonic)
        features['harmony_var'] = np.var(y_harmonic)
        features['perceptr_mean'] = np.mean(y_percussive)
        features['perceptr_var'] = np.var(y_percussive)
        
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features['tempo'] = tempo
        
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        for i in range(20):
            features[f'mfcc{i+1}_mean'] = np.mean(mfcc[i])
            features[f'mfcc{i+1}_var'] = np.var(mfcc[i])
        
        return features
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Music Genre Classifier</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            .container { background: #f5f5f5; padding: 20px; border-radius: 10px; }
            .upload-area { border: 2px dashed #ccc; padding: 40px; text-align: center; margin: 20px 0; }
            .result { background: white; padding: 20px; border-radius: 5px; margin-top: 20px; }
            .genre { font-size: 24px; font-weight: bold; color: #2c3e50; }
            .confidence { color: #27ae60; font-weight: bold; }
            button { background: #3498db; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
            button:hover { background: #2980b9; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎵 Music Genre Classifier</h1>
            <p>Upload a WAV or AU file to predict its music genre</p>
            
            <form id="uploadForm" enctype="multipart/form-data">
                <div class="upload-area">
                    <input type="file" name="file" accept=".wav,.au,.snd" required>
                    <br><br>
                    <button type="submit">Predict Genre</button>
                </div>
            </form>
            
            <div id="result" class="result" style="display:none;">
                <h3>Prediction Result:</h3>
                <div class="genre" id="predictedGenre"></div>
                <div class="confidence" id="confidence"></div>
                <div id="topPredictions"></div>
            </div>
            
            <div style="margin-top: 30px; font-size: 14px; color: #666;">
                <strong>Supported file formats:</strong> WAV, AU<br>
                <strong>Supported genres:</strong> blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock
            </div>
        </div>

        <script>
            document.getElementById('uploadForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const formData = new FormData();
                formData.append('file', document.querySelector('input[type="file"]').files[0]);
                
                const resultDiv = document.getElementById('result');
                resultDiv.style.display = 'none';
                
                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await response.json();
                    
                    if (data.error) {
                        alert('Error: ' + data.error);
                        return;
                    }
                    
                    document.getElementById('predictedGenre').textContent = data.predicted_genre;
                    document.getElementById('confidence').textContent = 'Confidence: ' + (data.confidence * 100).toFixed(1) + '%';
                    
                    let topPredictions = '<br><strong>Top predictions:</strong><br>';
                    data.top_predictions.forEach((pred, index) => {
                        topPredictions += `${index + 1}. ${pred.genre} (${(pred.confidence * 100).toFixed(1)}%)<br>`;
                    });
                    document.getElementById('topPredictions').innerHTML = topPredictions;
                    
                    resultDiv.style.display = 'block';
                    
                } catch (error) {
                    alert('Error: ' + error.message);
                }
            });
        </script>
    </body>
    </html>
    '''

@app.route('/predict', methods=['POST'])

def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    # Check for supported file formats
    allowed_extensions = {'.wav', '.au', '.snd'}
    file_ext = os.path.splitext(file.filename.lower())[1]
    if file_ext not in allowed_extensions:
        return jsonify({'error': 'Please upload a WAV or AU file'})
    
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            file.save(tmp_file.name)
            tmp_path = tmp_file.name
        
        features = extract_features(tmp_path)
        if features is None:
            return jsonify({'error': 'Could not process audio file'})
        
        feature_df = pd.DataFrame([features])
        feature_df = feature_df.reindex(columns=pipeline['feature_columns'], fill_value=0)
        
        scaled_features = pipeline['scaler'].transform(feature_df)
        prediction = pipeline['model'].predict(scaled_features)
        prediction_proba = pipeline['model'].predict_proba(scaled_features)
        
        genre = pipeline['encoder'].inverse_transform(prediction)[0]
        confidence = np.max(prediction_proba)
        
        top_3_indices = np.argsort(prediction_proba[0])[-3:][::-1]
        top_3_genres = pipeline['encoder'].inverse_transform(top_3_indices)
        top_3_confidences = prediction_proba[0][top_3_indices]
        
        result = {
            'predicted_genre': genre,
            'confidence': float(confidence),
            'top_predictions': [{'genre': g, 'confidence': float(c)} for g, c in zip(top_3_genres, top_3_confidences)]
        }
        
        os.unlink(tmp_path)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'})

if __name__ == '__main__':
    print("Music Genre Classifier running on http://localhost:5000")
    print("Supports WAV and AU files")
    app.run(debug=True)