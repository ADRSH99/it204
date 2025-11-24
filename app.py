from flask import Flask, render_template, request, jsonify
import librosa
import numpy as np
import pandas as pd
import joblib
import os
import tempfile
import random

app = Flask(__name__)

pipeline = joblib.load('music_genre_pipeline.joblib')

# Load song recommendations
try:
    songs_df = pd.read_csv('gtzan_genre_examples.csv')
except FileNotFoundError:
    songs_df = pd.DataFrame()  # Empty DataFrame if file not found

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

def get_song_recommendations(genre, num_songs=5):
    """Get random song recommendations for a specific genre"""
    if songs_df.empty:
        return []

    # Filter songs by genre
    genre_songs = songs_df[songs_df['genre'] == genre.lower()]

    if genre_songs.empty:
        return []

    # Get random sample of songs (or all if less than num_songs available)
    sample_size = min(num_songs, len(genre_songs))
    recommended_songs = genre_songs.sample(n=sample_size).to_dict('records')

    return recommended_songs

@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Music Genre Classifier</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }

            body {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                background: #000000;
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 20px;
                color: #e0e0e0;
                overflow-x: hidden;
            }

            .background-animation {
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                z-index: 0;
                overflow: hidden;
                pointer-events: none;
            }

            .floating-note {
                position: absolute;
                font-size: 40px;
                opacity: 0.05;
                animation: float 20s infinite ease-in-out;
            }

            @keyframes float {
                0%, 100% { transform: translateY(0) rotate(0deg); }
                50% { transform: translateY(-50px) rotate(180deg); }
            }

            .container {
                background: rgba(15, 15, 15, 0.8);
                backdrop-filter: blur(20px);
                padding: 50px 40px;
                border-radius: 24px;
                max-width: 600px;
                width: 100%;
                box-shadow: 0 20px 60px rgba(0, 0, 0, 0.8), 0 0 1px rgba(255, 255, 255, 0.1);
                border: 1px solid rgba(255, 255, 255, 0.08);
                position: relative;
                z-index: 1;
                animation: slideUp 0.6s ease-out;
            }

            @keyframes slideUp {
                from { opacity: 0; transform: translateY(30px); }
                to { opacity: 1; transform: translateY(0); }
            }

            h1 {
                font-size: 2.5em;
                font-weight: 700;
                text-align: center;
                margin-bottom: 12px;
                color: #ffffff;
                letter-spacing: -0.5px;
            }

            .subtitle {
                text-align: center;
                color: #888888;
                margin-bottom: 40px;
                font-size: 0.95em;
                font-weight: 300;
            }

            .upload-area {
                border: 2px dashed rgba(255, 255, 255, 0.15);
                padding: 50px 30px;
                text-align: center;
                margin: 30px 0;
                border-radius: 16px;
                background: rgba(255, 255, 255, 0.02);
                transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
                cursor: pointer;
                position: relative;
                overflow: hidden;
            }

            .upload-area::before {
                content: '';
                position: absolute;
                top: 50%;
                left: 50%;
                width: 0;
                height: 0;
                border-radius: 50%;
                background: rgba(255, 255, 255, 0.05);
                transform: translate(-50%, -50%);
                transition: width 0.6s, height 0.6s;
            }

            .upload-area:hover::before {
                width: 300px;
                height: 300px;
            }

            .upload-area:hover {
                border-color: rgba(255, 255, 255, 0.3);
                background: rgba(255, 255, 255, 0.05);
                transform: translateY(-2px);
            }

            .upload-icon {
                font-size: 3em;
                margin-bottom: 15px;
                display: block;
                opacity: 0.8;
            }

            input[type="file"] {
                display: none;
            }

            .file-label {
                color: #999999;
                font-size: 0.95em;
                position: relative;
                z-index: 1;
                font-weight: 400;
            }

            .selected-file {
                margin-top: 15px;
                color: #ffffff;
                font-weight: 500;
                font-size: 0.9em;
                position: relative;
                z-index: 1;
            }

            button {
                background: #ffffff;
                color: #000000;
                padding: 14px 36px;
                border: none;
                border-radius: 12px;
                cursor: pointer;
                font-size: 1em;
                font-weight: 600;
                width: 100%;
                margin-top: 20px;
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                box-shadow: 0 4px 15px rgba(255, 255, 255, 0.1);
                position: relative;
                overflow: hidden;
            }

            button::before {
                content: '';
                position: absolute;
                top: 0;
                left: -100%;
                width: 100%;
                height: 100%;
                background: linear-gradient(90deg, transparent, rgba(0, 0, 0, 0.1), transparent);
                transition: left 0.5s;
            }

            button:hover::before {
                left: 100%;
            }

            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 25px rgba(255, 255, 255, 0.2);
            }

            button:active {
                transform: translateY(0);
            }

            button:disabled {
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }

            .result {
                background: rgba(10, 10, 10, 0.6);
                padding: 30px;
                border-radius: 16px;
                margin-top: 30px;
                border: 1px solid rgba(255, 255, 255, 0.1);
                animation: fadeIn 0.5s ease-out;
            }

            @keyframes fadeIn {
                from { opacity: 0; transform: scale(0.95); }
                to { opacity: 1; transform: scale(1); }
            }

            .result h3 {
                color: #888888;
                font-size: 0.85em;
                text-transform: uppercase;
                letter-spacing: 1.5px;
                margin-bottom: 20px;
                font-weight: 500;
            }

            .genre {
                font-size: 2.2em;
                font-weight: 700;
                color: #ffffff;
                margin-bottom: 10px;
                text-transform: capitalize;
                animation: slideIn 0.5s ease-out 0.1s backwards;
            }

            @keyframes slideIn {
                from { opacity: 0; transform: translateX(-20px); }
                to { opacity: 1; transform: translateX(0); }
            }

            .confidence {
                color: #cccccc;
                font-weight: 600;
                font-size: 1.1em;
                margin-bottom: 25px;
                animation: slideIn 0.5s ease-out 0.2s backwards;
            }

            .top-predictions {
                border-top: 1px solid rgba(255, 255, 255, 0.1);
                padding-top: 20px;
                margin-top: 20px;
            }

            .top-predictions h4 {
                color: #888888;
                font-size: 0.8em;
                text-transform: uppercase;
                letter-spacing: 1.2px;
                margin-bottom: 15px;
                font-weight: 500;
            }

            .prediction-item {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 12px 0;
                animation: slideIn 0.5s ease-out backwards;
            }

            .prediction-item:nth-child(2) { animation-delay: 0.3s; }
            .prediction-item:nth-child(3) { animation-delay: 0.4s; }
            .prediction-item:nth-child(4) { animation-delay: 0.5s; }

            .prediction-genre {
                color: #e0e0e0;
                font-weight: 500;
                text-transform: capitalize;
            }

            .prediction-confidence {
                color: #ffffff;
                font-weight: 600;
                font-size: 0.9em;
            }

            .progress-bar {
                height: 4px;
                background: rgba(255, 255, 255, 0.1);
                border-radius: 2px;
                margin-top: 6px;
                overflow: hidden;
            }

            .progress-fill {
                height: 100%;
                background: #ffffff;
                border-radius: 2px;
                transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
            }

            .info-section {
                margin-top: 30px;
                padding-top: 25px;
                border-top: 1px solid rgba(255, 255, 255, 0.05);
                font-size: 0.85em;
                color: #666666;
                text-align: center;
                line-height: 1.8;
            }

            .info-section strong {
                color: #999999;
                font-weight: 600;
            }

            .loader {
                display: none;
                width: 50px;
                height: 50px;
                border: 4px solid rgba(255, 255, 255, 0.1);
                border-top-color: #ffffff;
                border-radius: 50%;
                animation: spin 1s linear infinite;
                margin: 20px auto;
            }

            @keyframes spin {
                to { transform: rotate(360deg); }
            }

            .loader.active {
                display: block;
            }

            .recommendations {
                border-top: 1px solid rgba(255, 255, 255, 0.1);
                padding-top: 20px;
                margin-top: 20px;
            }

            .recommendations h4 {
                color: #888888;
                font-size: 0.8em;
                text-transform: uppercase;
                letter-spacing: 1.2px;
                margin-bottom: 15px;
                font-weight: 500;
            }

            .song-item {
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 12px 0;
                border-bottom: 1px solid rgba(255, 255, 255, 0.05);
                animation: slideIn 0.5s ease-out backwards;
            }

            .song-item:last-child {
                border-bottom: none;
            }

            .song-item:nth-child(2) { animation-delay: 0.6s; }
            .song-item:nth-child(3) { animation-delay: 0.7s; }
            .song-item:nth-child(4) { animation-delay: 0.8s; }
            .song-item:nth-child(5) { animation-delay: 0.9s; }
            .song-item:nth-child(6) { animation-delay: 1.0s; }

            .song-info {
                flex: 1;
            }

            .song-title {
                color: #ffffff;
                font-weight: 600;
                font-size: 0.95em;
                margin-bottom: 2px;
            }

            .song-artist {
                color: #999999;
                font-size: 0.85em;
                font-weight: 400;
            }

            .song-number {
                color: #666666;
                font-size: 0.8em;
                font-weight: 500;
                margin-right: 15px;
                min-width: 20px;
            }

            @media (max-width: 600px) {
                .container {
                    padding: 40px 25px;
                }
                h1 {
                    font-size: 2em;
                }
                .genre {
                    font-size: 1.8em;
                }
                .song-item {
                    flex-direction: column;
                    align-items: flex-start;
                    gap: 5px;
                }
                .song-number {
                    margin-right: 0;
                }
            }
        </style>
    </head>
    <body>
        <div class="background-animation">
            <div class="floating-note" style="top: 10%; left: 10%; animation-delay: 0s;">🎵</div>
            <div class="floating-note" style="top: 60%; left: 80%; animation-delay: 5s;">🎶</div>
            <div class="floating-note" style="top: 80%; left: 20%; animation-delay: 10s;">🎵</div>
            <div class="floating-note" style="top: 30%; left: 70%; animation-delay: 15s;">🎶</div>
        </div>

        <div class="container">
            <h1>🎵 Genre Classifier</h1>
            <p class="subtitle">AI-powered music genre detection</p>

            <form id="uploadForm" enctype="multipart/form-data">
                <div class="upload-area" id="uploadArea">
                    <span class="upload-icon">📁</span>
                    <input type="file" name="file" id="fileInput" accept=".wav,.au,.snd" required>
                    <label for="fileInput" class="file-label">
                        Click or drag to upload audio file
                    </label>
                    <div id="selectedFile" class="selected-file"></div>
                </div>

                <button type="submit" id="submitBtn">Analyze Genre</button>
                <div class="loader" id="loader"></div>
            </form>

            <div id="result" class="result" style="display:none;">
                <h3>Analysis Complete</h3>
                <div class="genre" id="predictedGenre"></div>
                <div class="confidence" id="confidence"></div>
                <div class="top-predictions">
                    <h4>Prediction Breakdown</h4>
                    <div id="topPredictions"></div>
                </div>
                <div class="recommendations" id="recommendations" style="display:none;">
                    <h4>🎵 Recommended Songs</h4>
                    <div id="songList"></div>
                </div>
            </div>

            <div class="info-section">
                <strong>Formats:</strong> WAV, AU<br>
                <strong>Genres:</strong> Blues • Classical • Country • Disco • Hip Hop • Jazz • Metal • Pop • Reggae • Rock
            </div>
        </div>

        <script>
            const uploadArea = document.getElementById('uploadArea');
            const fileInput = document.getElementById('fileInput');
            const selectedFile = document.getElementById('selectedFile');
            const submitBtn = document.getElementById('submitBtn');
            const loader = document.getElementById('loader');

            // File drag and drop
            uploadArea.addEventListener('click', () => fileInput.click());

            uploadArea.addEventListener('dragover', (e) => {
                e.preventDefault();
                uploadArea.style.borderColor = 'rgba(255, 255, 255, 0.4)';
            });

            uploadArea.addEventListener('dragleave', () => {
                uploadArea.style.borderColor = 'rgba(255, 255, 255, 0.15)';
            });

            uploadArea.addEventListener('drop', (e) => {
                e.preventDefault();
                uploadArea.style.borderColor = 'rgba(255, 255, 255, 0.15)';
                const files = e.dataTransfer.files;
                if (files.length > 0) {
                    fileInput.files = files;
                    selectedFile.textContent = '✓ ' + files[0].name;
                }
            });

            fileInput.addEventListener('change', (e) => {
                if (e.target.files.length > 0) {
                    selectedFile.textContent = '✓ ' + e.target.files[0].name;
                }
            });

            document.getElementById('uploadForm').addEventListener('submit', async function(e) {
                e.preventDefault();

                const formData = new FormData();
                formData.append('file', fileInput.files[0]);

                const resultDiv = document.getElementById('result');
                resultDiv.style.display = 'none';
                submitBtn.disabled = true;
                submitBtn.textContent = 'Analyzing...';
                loader.classList.add('active');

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
                    document.getElementById('confidence').textContent = '✨ Confidence: ' + (data.confidence * 100).toFixed(1) + '%';

                    let topPredictions = '';
                    data.top_predictions.forEach((pred, index) => {
                        topPredictions += `
                            <div class="prediction-item">
                                <span class="prediction-genre">${index + 1}. ${pred.genre}</span>
                                <span class="prediction-confidence">${(pred.confidence * 100).toFixed(1)}%</span>
                            </div>
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: ${(pred.confidence * 100).toFixed(1)}%"></div>
                            </div>
                        `;
                    });
                    document.getElementById('topPredictions').innerHTML = topPredictions;

                    // Display song recommendations
                    const recommendationsDiv = document.getElementById('recommendations');
                    const songList = document.getElementById('songList');

                    if (data.recommendations && data.recommendations.length > 0) {
                        let songsHtml = '';
                        data.recommendations.forEach((song, index) => {
                            songsHtml += `
                                <div class="song-item">
                                    <div class="song-number">${index + 1}</div>
                                    <div class="song-info">
                                        <div class="song-title">${song.song}</div>
                                        <div class="song-artist">${song.artist}</div>
                                    </div>
                                </div>
                            `;
                        });
                        songList.innerHTML = songsHtml;
                        recommendationsDiv.style.display = 'block';
                    } else {
                        recommendationsDiv.style.display = 'none';
                    }

                    resultDiv.style.display = 'block';

                } catch (error) {
                    alert('Error: ' + error.message);
                } finally {
                    loader.classList.remove('active');
                    submitBtn.disabled = false;
                    submitBtn.textContent = 'Analyze Genre';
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

        # Get song recommendations for the predicted genre
        recommendations = get_song_recommendations(genre)

        result = {
            'predicted_genre': genre,
            'confidence': float(confidence),
            'top_predictions': [{'genre': g, 'confidence': float(c)} for g, c in zip(top_3_genres, top_3_confidences)],
            'recommendations': recommendations
        }

        os.unlink(tmp_path)

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'})

if __name__ == '__main__':
    print("Music Genre Classifier running on http://localhost:5000")
    print("Supports WAV and AU files")
    app.run(debug=True)