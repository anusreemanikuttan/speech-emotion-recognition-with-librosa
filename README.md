# 🎙️ Speech Emotion Recognition With Librosa

### Understanding Human Emotions Through Speech Using Machine Learning

A machine learning project that identifies emotions expressed in human speech using audio feature extraction and classification algorithms.

Built with **Python, Librosa, and Scikit-learn**, this project explores speech emotion classification and includes an interactive Streamlit application with audio upload and live recording options.

---

## ✨ Project Highlights

- 🎧 Audio processing and feature extraction using Librosa.
- 📊 Extraction of MFCC, Chroma, and Mel Spectrogram features.
- 🤖 Implementation and comparison of five machine learning algorithms.
- 📈 Model evaluation using cross-validation and classification metrics.
- 🏆 Achieved **79.87% accuracy using Multi-Layer Perceptron (MLP)**.
- 💻 Interactive Streamlit application for emotion prediction.
- 🎙️ Two audio input options: upload a WAV file or record audio live.

## 📂 Dataset

**RAVDESS – Ryerson Audio-Visual Database of Emotional Speech and Song**

The project uses the speech portion of the RAVDESS dataset, consisting of 1,440 audio recordings from 24 professional actors.

The original dataset contains eight emotion categories:

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

For this project, four emotions were selected for model development:

**Calm | Happy | Fearful | Disgust**

**Dataset Source:** [RAVDESS – Zenodo](https://zenodo.org/records/1188976)

*The dataset is not included in this repository.*

## 🎼 Audio Feature Extraction

Audio features were extracted using **Librosa** to capture important characteristics of speech signals.

| Feature | Description | Dimensions |
|---|---|---:|
| MFCC | Mel-Frequency Cepstral Coefficients | 40 |
| Chroma | Pitch class information | 12 |
| Mel Spectrogram | Frequency information on the Mel scale | 128 |
| **Total** | | **180** |

The extracted features are combined to create the input data for machine learning models.

## 🤖 Machine Learning Models

Five classification algorithms were implemented and compared:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Random Forest
5. Multi-Layer Perceptron (MLP)

### 🏆 Model Performance

The Multi-Layer Perceptron (MLP) achieved an accuracy of:

# **79.87%**

Model evaluation and optimization involved:

- Stratified K-Fold Cross-Validation
- GridSearchCV for hyperparameter tuning
- Accuracy Score
- Confusion Matrix
- Classification Report

## 🖥️ Streamlit Application

An interactive web application was developed using **Streamlit** to make speech emotion prediction easier to explore.

The application provides two ways to input audio:

### 📁 Upload Audio
Upload an existing WAV audio recording and get an emotion prediction.

### 🎙️ Record Live Audio
Record speech directly through the application using a microphone and submit it for emotion prediction.

The application processes the audio, extracts the required features, and uses the trained MLP model to predict one of the four selected emotions.

*Note: The live recording feature is currently being tested and improved.*

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Audio Processing | Librosa, SoundFile |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Application | Streamlit |
| Development Environment | JupyterLab |

## 🔮 Future Improvements

- Extend emotion classification to all eight RAVDESS emotion categories.
- Explore deep learning approaches for speech emotion recognition.
- Improve prediction performance through further feature engineering.
- Refine live audio recording and improve prediction consistency.
- Explore real-time emotion recognition.

## 📚 Dataset Citation

Livingstone, S. R., & Russo, F. A. (2018).

*The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English.*

PLoS ONE, 13(5), e0196391.

DOI: **10.5281/zenodo.1188976**

Dataset License: **CC BY-NC-SA 4.0**

## 🙌 Acknowledgements

Special thanks to Steven R. Livingstone and Frank A. Russo for creating and providing the RAVDESS dataset for research and educational purposes.

---

⭐ _If you find this project interesting, consider giving the repository a star!_