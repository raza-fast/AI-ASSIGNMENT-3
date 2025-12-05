import streamlit as st
import numpy as np
import pandas as pd
import joblib
import pickle
import torch
import torch.nn as nn
import librosa
import soundfile as sf
from io import BytesIO
import sys

# Page configuration
st.set_page_config(
    page_title="ML Assignment - Deepfake & Defect Detection",
    page_icon="🤖",
    layout="wide"
)

# Title
st.title("🤖 Machine Learning Classification System")
st.markdown("### Audio Deepfake Detection & Software Defect Prediction")
st.markdown("---")

# Sidebar for model selection and navigation
with st.sidebar:
    st.header("Navigation")
    task = st.selectbox(
        "Select Task",
        ["Audio Deepfake Detection", "Software Defect Prediction"]
    )
    
    st.markdown("---")
    st.header("About")
    st.info(
        "This application demonstrates multi-class classification using:\n"
        "- Support Vector Machine (SVM)\n"
        "- Logistic Regression\n"
        "- Perceptron\n"
        "- Deep Neural Network (DNN)"
    )

# ===== AUDIO DEEPFAKE DETECTION =====
if task == "Audio Deepfake Detection":
    st.header("🎵 Audio Deepfake Detection")
    st.markdown("Upload an audio file to detect if it's bonafide or deepfake.")
    
    # Model selection
    audio_model_choice = st.selectbox(
        "Select Model",
        ["SVM", "Logistic Regression", "Perceptron", "DNN"]
    )
    
    # File uploader
    audio_file = st.file_uploader(
        "Upload Audio File (WAV, MP3)",
        type=['wav', 'mp3', 'flac'],
        key="audio_uploader"
    )
    
    if audio_file is not None:
        st.audio(audio_file, format='audio/wav')
        
        if st.button("Predict", key="audio_predict"):
            try:
                with st.spinner("Processing audio..."):
                    # Feature extraction function
                    def extract_audio_features(audio_array, sr=16000, max_len=5):
                        target_length = sr * max_len
                        if len(audio_array) > target_length:
                            audio_array = audio_array[:target_length]
                        else:
                            audio_array = np.pad(audio_array, (0, target_length - len(audio_array)), 'constant')
                        
                        features = []
                        
                        # MFCCs
                        mfccs = librosa.feature.mfcc(y=audio_array, sr=sr, n_mfcc=40)
                        features.extend(np.mean(mfccs, axis=1))
                        features.extend(np.std(mfccs, axis=1))
                        
                        # Chroma
                        chroma = librosa.feature.chroma_stft(y=audio_array, sr=sr)
                        features.extend(np.mean(chroma, axis=1))
                        
                        # Mel Spectrogram
                        mel_spec = librosa.feature.melspectrogram(y=audio_array, sr=sr)
                        features.extend(np.mean(mel_spec, axis=1))
                        
                        # Spectral features
                        spectral_centroids = librosa.feature.spectral_centroid(y=audio_array, sr=sr)
                        features.append(np.mean(spectral_centroids))
                        features.append(np.std(spectral_centroids))
                        
                        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_array, sr=sr)
                        features.append(np.mean(spectral_rolloff))
                        
                        # Zero Crossing Rate
                        zcr = librosa.feature.zero_crossing_rate(audio_array)
                        features.append(np.mean(zcr))
                        features.append(np.std(zcr))
                        
                        # RMS Energy
                        rms = librosa.feature.rms(y=audio_array)
                        features.append(np.mean(rms))
                        
                        return np.array(features)
                    
                    # Load audio
                    audio_data, sr = librosa.load(BytesIO(audio_file.read()), sr=16000)
                    
                    # Extract features
                    features = extract_audio_features(audio_data, sr=sr)
                    features = features.reshape(1, -1)
                    
                    # Load scaler
                    scaler = joblib.load('audio_scaler.pkl')
                    features_scaled = scaler.transform(features)
                    
                    # Load model and predict
                    if audio_model_choice == "SVM":
                        model = joblib.load('svm_audio_model.pkl')
                        prediction = model.predict(features_scaled)[0]
                        proba = model.predict_proba(features_scaled)[0]
                    
                    elif audio_model_choice == "Logistic Regression":
                        model = joblib.load('logistic_regression_audio_model.pkl')
                        prediction = model.predict(features_scaled)[0]
                        proba = model.predict_proba(features_scaled)[0]
                    
                    elif audio_model_choice == "Perceptron":
                        model = joblib.load('perceptron_audio_model.pkl')
                        prediction = model.predict(features_scaled)[0]
                        proba = [1 - prediction, prediction]  # Simple binary
                    
                    elif audio_model_choice == "DNN":
                        # Define DNN architecture (must match training)
                        class AudioDNN(nn.Module):
                            def __init__(self, input_dim):
                                super(AudioDNN, self).__init__()
                                self.fc1 = nn.Linear(input_dim, 256)
                                self.bn1 = nn.BatchNorm1d(256)
                                self.dropout1 = nn.Dropout(0.3)
                                self.fc2 = nn.Linear(256, 128)
                                self.bn2 = nn.BatchNorm1d(128)
                                self.dropout2 = nn.Dropout(0.3)
                                self.fc3 = nn.Linear(128, 64)
                                self.bn3 = nn.BatchNorm1d(64)
                                self.dropout3 = nn.Dropout(0.2)
                                self.fc4 = nn.Linear(64, 1)
                                self.relu = nn.ReLU()
                                self.sigmoid = nn.Sigmoid()
                            
                            def forward(self, x):
                                x = self.relu(self.bn1(self.fc1(x)))
                                x = self.dropout1(x)
                                x = self.relu(self.bn2(self.fc2(x)))
                                x = self.dropout2(x)
                                x = self.relu(self.bn3(self.fc3(x)))
                                x = self.dropout3(x)
                                x = self.sigmoid(self.fc4(x))
                                return x
                        
                        model = AudioDNN(features_scaled.shape[1])
                        model.load_state_dict(torch.load('dnn_audio_model.pth', map_location='cpu'))
                        model.eval()
                        
                        with torch.no_grad():
                            X_tensor = torch.FloatTensor(features_scaled)
                            output = model(X_tensor).numpy()[0][0]
                            prediction = 1 if output > 0.5 else 0
                            proba = [1 - output, output]
                    
                    # Display results
                    st.markdown("---")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if prediction == 0:
                            st.success("### 🎙️ Prediction: BONAFIDE")
                        else:
                            st.error("### 🎭 Prediction: DEEPFAKE")
                    
                    with col2:
                        st.metric("Confidence", f"{max(proba) * 100:.2f}%")
                    
                    # Probability bar chart
                    st.markdown("### Prediction Probabilities")
                    prob_df = pd.DataFrame({
                        'Class': ['Bonafide', 'Deepfake'],
                        'Probability': proba
                    })
                    st.bar_chart(prob_df.set_index('Class'))
                    
            except Exception as e:
                st.error(f"Error processing audio: {str(e)}")
                st.exception(e)

# ===== SOFTWARE DEFECT PREDICTION =====
elif task == "Software Defect Prediction":
    st.header("🐛 Software Defect Prediction")
    st.markdown("Enter a software defect report to predict defect types.")
    
    # Model selection
    defect_model_choice = st.selectbox(
        "Select Model",
        ["SVM", "Logistic Regression", "Online Perceptron", "DNN"]
    )
    
    # Text input
    report_text = st.text_area(
        "Enter Defect Report",
        height=200,
        placeholder="Paste or type your software defect report here..."
    )
    
    if st.button("Predict", key="defect_predict"):
        if report_text.strip():
            try:
                with st.spinner("Analyzing report..."):
                    # Text preprocessing
                    import re
                    from nltk.corpus import stopwords
                    from nltk.tokenize import word_tokenize
                    from nltk.stem import WordNetLemmatizer
                    
                    def clean_text(text):
                        lemmatizer = WordNetLemmatizer()
                        stop_words = set(stopwords.words('english'))
                        
                        text = text.lower()
                        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
                        text = re.sub(r'[^a-zA-Z\s]', '', text)
                        tokens = word_tokenize(text)
                        tokens = [lemmatizer.lemmatize(word) for word in tokens 
                                 if word not in stop_words and len(word) > 2]
                        return ' '.join(tokens)
                    
                    processed_text = clean_text(report_text)
                    
                    # Load vectorizer and transform
                    vectorizer = joblib.load('tfidf_vectorizer.pkl')
                    features = vectorizer.transform([processed_text])
                    
                    # Label names
                    label_names = [
                        'type_blocker',
                        'type_regression', 
                        'type_bug',
                        'type_documentation',
                        'type_enhancement',
                        'type_task',
                        'type_dependency_upgrade'
                    ]
                    
                    # Load model and predict
                    if defect_model_choice == "Logistic Regression":
                        model = joblib.load('logistic_regression_defect_model.pkl')
                        predictions = model.predict(features)[0]
                        probas = model.predict_proba(features)
                        # Extract probabilities for each label
                        label_probas = []
                        for i, est in enumerate(model.estimators_):
                            if hasattr(est, 'predict_proba'):
                                label_probas.append(est.predict_proba(features)[0][1])
                            else:
                                label_probas.append(predictions[i])
                    
                    elif defect_model_choice == "SVM":
                        model = joblib.load('svm_defect_model.pkl')
                        predictions = model.predict(features)[0]
                        # Get decision function scores
                        decision_scores = model.decision_function(features)[0]
                        # Normalize to [0, 1]
                        label_probas = (decision_scores - decision_scores.min()) / (decision_scores.max() - decision_scores.min() + 1e-10)
                    
                    elif defect_model_choice == "Online Perceptron":
                        with open('perceptron_defect_model.pkl', 'rb') as f:
                            model = pickle.load(f)
                        label_probas = model.predict_proba(features)[0]
                        predictions = (label_probas > 0.5).astype(int)
                    
                    elif defect_model_choice == "DNN":
                        # Define DNN architecture
                        class DefectDNN(nn.Module):
                            def __init__(self, input_dim, output_dim):
                                super(DefectDNN, self).__init__()
                                self.fc1 = nn.Linear(input_dim, 512)
                                self.bn1 = nn.BatchNorm1d(512)
                                self.dropout1 = nn.Dropout(0.4)
                                self.fc2 = nn.Linear(512, 256)
                                self.bn2 = nn.BatchNorm1d(256)
                                self.dropout2 = nn.Dropout(0.3)
                                self.fc3 = nn.Linear(256, 128)
                                self.bn3 = nn.BatchNorm1d(128)
                                self.dropout3 = nn.Dropout(0.2)
                                self.fc4 = nn.Linear(128, output_dim)
                                self.relu = nn.ReLU()
                                self.sigmoid = nn.Sigmoid()
                            
                            def forward(self, x):
                                x = self.relu(self.bn1(self.fc1(x)))
                                x = self.dropout1(x)
                                x = self.relu(self.bn2(self.fc2(x)))
                                x = self.dropout2(x)
                                x = self.relu(self.bn3(self.fc3(x)))
                                x = self.dropout3(x)
                                x = self.sigmoid(self.fc4(x))
                                return x
                        
                        features_dense = features.toarray()
                        model = DefectDNN(features_dense.shape[1], len(label_names))
                        model.load_state_dict(torch.load('dnn_defect_model.pth', map_location='cpu'))
                        model.eval()
                        
                        with torch.no_grad():
                            X_tensor = torch.FloatTensor(features_dense)
                            label_probas = model(X_tensor).numpy()[0]
                            predictions = (label_probas > 0.5).astype(int)
                    
                    # Display results
                    st.markdown("---")
                    st.markdown("### Predicted Defect Types")
                    
                    predicted_labels = [label_names[i] for i in range(len(predictions)) if predictions[i] == 1]
                    
                    if predicted_labels:
                        for label in predicted_labels:
                            st.success(f"✅ {label.replace('type_', '').title()}")
                    else:
                        st.warning("No defect types predicted with high confidence.")
                    
                    # Probability chart
                    st.markdown("### Prediction Probabilities")
                    prob_df = pd.DataFrame({
                        'Defect Type': [l.replace('type_', '').title() for l in label_names],
                        'Probability': label_probas
                    })
                    prob_df = prob_df.sort_values('Probability', ascending=False)
                    
                    fig_col1, fig_col2 = st.columns(2)
                    
                    with fig_col1:
                        st.bar_chart(prob_df.set_index('Defect Type'))
                    
                    with fig_col2:
                        st.dataframe(
                            prob_df.style.format({'Probability': '{:.2%}'}),
                            use_container_width=True
                        )
                    
            except Exception as e:
                st.error(f"Error processing report: {str(e)}")
                st.exception(e)
        else:
            st.warning("Please enter a defect report.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Built with ❤️ using Streamlit | Machine Learning Assignment #3</p>
    </div>
    """,
    unsafe_allow_html=True
)
