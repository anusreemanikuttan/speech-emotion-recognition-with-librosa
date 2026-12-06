import streamlit as st
import numpy as np
import librosa
import soundfile as sf
import pickle
import tempfile
import os

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Import Google Font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* Main application background */
.stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(139, 92, 246, 0.18), transparent 30%),
        radial-gradient(circle at 85% 15%, rgba(56, 189, 248, 0.12), transparent 28%),
        radial-gradient(circle at 50% 90%, rgba(236, 72, 153, 0.10), transparent 30%),
        #090b14;
    color: var(--text);
    font-family: 'Inter', sans-serif;
}

/* Main content width and spacing */
.block-container {
    max-width: 850px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Hide Streamlit's default footer */
header[data-testid="stHeader"] {
    background: transparent;
}

footer {
    visibility: hidden;
}

/* Hero section */
.hero {
    text-align: center;
    padding: 35px 20px 25px 20px;
    margin-bottom: 25px;
}

.hero-icon {
    font-size: 54px;
    margin-bottom: 12px;
    filter: drop-shadow(0 0 18px rgba(167, 139, 250, 0.45));
}

.hero h1 {
    font-size: clamp(30px, 5vw, 43px);
    font-weight: 800;
    letter-spacing: -1.5px;
    line-height: 1.2;
    margin: 0 0 16px 0;
    background: linear-gradient(90deg, #FFFFFF, #C4B5FD, #A5B4FC);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    font-size: 16px;
    color: #B9B3D1;
    line-height: 1.8;
    max-width: 580px;
    margin: auto;
}

/* Technology badge */
.badge-container {
    text-align: center;
    margin: 10px 0 30px 0;
}

.badge {
    display: inline-block;
    padding: 8px 16px;
    border: 1px solid rgba(167, 139, 250, 0.35);
    border-radius: 30px;
    background: rgba(139, 92, 246, 0.10);
    color: #D8B4FE;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}
/* EMOTION CARDS */

.emotion-strip {
    display: flex;
    justify-content: center;
    gap: 10px;
    flex-wrap: wrap;
    margin: 15px 0 28px;
}

.emotion-chip {
    padding: 8px 13px;
    border-radius: 100px;
    font-size: 12px;
    color: #d8d5e5;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.08);
    
    transition: all 0.3s ease;
    cursor: pointer;
}

.emotion-chip:hover {
    transform: translateY(-4px);
    background: rgba(139, 92, 246, 0.15);
    border-color: rgba(167, 139, 250, 0.5);
    box-shadow: 0 5px 18px rgba(139, 92, 246, 0.18);
    color: #FFFFFF;
}

/* Section headings */
.section-title {
    font-size: 20px;
    font-weight: 700;
    color: #F5F3FF;
    margin: 10px 0 8px 0;
}

.section-description {
    color: #AAA3C4;
    font-size: 14px;
    line-height: 1.7;
    margin-bottom: 18px;
}


/* Main cards */
.upload-card {
    box-sizing: border-box;
    background: linear-gradient(
        145deg,
        rgba(42, 34, 70, 0.92),
        rgba(28, 24, 49, 0.96)
    );
    border: 1px solid rgba(167, 139, 250, 0.25);
    border-radius: 22px;
    padding: 28px;
    box-shadow: 0 15px 40px rgba(0, 0, 0, 0.20);
    margin-bottom: 20px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(139, 92, 246, 0.06);
    border: 1px dashed #8B5CF6;
    border-radius: 16px;
    padding: 16px;
    transition: border-color 0.25s ease,
                background 0.25s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: #C4B5FD;
    background: rgba(139, 92, 246, 0.10);
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #E9E4F7 !important;
}

/* Buttons */
.stButton > button {
    width: 100%;
    min-height: 52px;
    border: none;
    border-radius: 14px;
    background: linear-gradient(90deg, #8B5CF6, #6366F1);
    color: white;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.3px;
    box-shadow: 0 7px 22px rgba(99, 102, 241, 0.25);
    transition: all 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #A78BFA, #818CF8);
    box-shadow: 0 10px 28px rgba(139, 92, 246, 0.38);
    transform: translateY(-2px);
    color: white;
}

.stButton > button:focus {
    color: white;
    border: 1px solid #C4B5FD;
}

/* Audio player */
audio {
    width: 100%;
    border-radius: 12px;
    margin: 10px 0;
}

/* Prediction card */
.prediction-card {
    background: linear-gradient(
        135deg,
        rgba(91, 33, 182, 0.32),
        rgba(49, 46, 129, 0.28)
    );
    border: 1px solid rgba(167, 139, 250, 0.50);
    border-radius: 20px;
    padding: 30px 20px;
    margin: 25px 0;
    text-align: center;
    box-shadow:
        0 0 25px rgba(139, 92, 246, 0.12),
        0 12px 35px rgba(91, 33, 182, 0.20);
}

.prediction-label {
    color: #C4B5FD;
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.prediction-value {
    color: #FFFFFF;
    font-size: clamp(28px, 5vw, 38px);
    font-weight: 800;
    margin-bottom: 8px;
    overflow-wrap: anywhere;
}

.prediction-caption {
    color: #C4B5FD;
    font-size: 14px;
    line-height: 1.7;
}

/* Information cards */
.info-card {
    box-sizing: border-box;
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 16px;
    padding: 20px;
    min-height: 190px;
    height: 100%;
    transition: transform 0.25s ease,
                border-color 0.25s ease,
                background 0.25s ease;
}

.info-card:hover {
    transform: translateY(-4px);
    border-color: rgba(167, 139, 250, 0.45);
    background: rgba(139, 92, 246, 0.08);
}

.info-icon {
    font-size: 26px;
    margin-bottom: 10px;
}

.info-heading {
    color: #E9D5FF;
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 7px;
}

.info-text {
    color: #AAA3C4;
    font-size: 13px;
    line-height: 1.7;
}

/* Divider */
hr {
    border-color: rgba(196, 181, 253, 0.15);
    margin: 30px 0;
}


/* Footer */
.custom-footer {
    width: 100%;
    box-sizing: border-box;
    text-align: center;
    color: #A8A0C2;
    font-size: 12px;
    padding: 25px 10px 10px 10px;
    margin: 25px auto 0 auto;
    line-height: 2;
    border-top: 1px solid rgba(196, 181, 253, 0.15);
}

.custom-footer span {
    color: #C4B5FD;
    font-weight: 600;
}

.custom-footer .footer-tagline {
    color: #817997;
    font-size: 11px;
    letter-spacing: 0.3px;
    font-weight: 400;
}

/* Success and error messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Responsive design */
@media (max-width: 600px) {
    .block-container {
        padding: 1rem 1rem 2rem 1rem;
    }

    .hero {
        padding: 25px 5px 20px 5px;
    }

    .upload-card {
        padding: 18px;
    }

    .hero p {
        font-size: 14px;
    }

    .info-card {
        min-height: auto;
        margin-bottom: 12px;
    }

    .prediction-card {
        padding: 24px 14px;
    }

    .prediction-caption {
        line-height: 1.7;
    }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-icon">🎙️</div>
    <h1>Speech Emotion Recognition</h1>
    <p>
        Discover the emotions behind the voice.
        Upload a speech recording and let machine learning
        analyze its acoustic features to predict the expressed emotion.
    </p>
</div>

<div class="badge-container">
    <span class="badge">
        MACHINE LEARNING &nbsp; • &nbsp; AUDIO ANALYSIS
    </span>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="emotion-strip">
    <span class="emotion-chip">😌 Calm</span>
    <span class="emotion-chip">😊 Happy</span>
    <span class="emotion-chip">😨 Fearful</span>
    <span class="emotion-chip">🤢 Disgust</span>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "emotion_model.pkl"
    )

    with open(model_path, "rb") as file:
        return pickle.load(file)


try:
    model = load_model()

except Exception:
    st.error(
        "Unable to load the trained model. "
        "Ensure emotion_model.pkl is in the same folder as app.py."
    )
    st.stop()


# --------------------------------------------------
# AUDIO UPLOAD SECTION
# --------------------------------------------------

st.markdown("""
<div class="section-title">🎧 Analyze your audio</div>
<div class="section-description">
    Upload a WAV recording to get started. For best results,
    use a clear speech recording compatible with your trained model.
</div>
""", unsafe_allow_html=True)


# Choose audio input method
input_method = st.radio(
    "Choose how you want to provide audio",
    ["📁 Upload Audio", "🎙️ Record Live Audio"],
    horizontal=True
)

audio_file = None

if input_method == "📁 Upload Audio":

    audio_file = st.file_uploader(
        "Choose your speech recording",
        type=["wav"],
        help="Upload a WAV audio file."
    )

else:

    audio_file = st.audio_input(
        "Record your voice"
    )


if audio_file is not None:

    st.markdown("""
    <div class="section-title">🎵 Audio ready</div>
    <div class="section-description">
        Your recording has been uploaded successfully.
        Listen to it before running the prediction.
    </div>
    """, unsafe_allow_html=True)

    st.audio(
    audio_file.getvalue(),
    format="audio/wav"
)

    st.markdown("</div>", unsafe_allow_html=True)

    if st.button(
        "✨  Predict Emotion",
        use_container_width=True
    ):

        temp_path = None

        try:
            with st.spinner("Analyzing audio features..."):

                # Save uploaded audio temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as temp_file:

                    temp_file.write(audio_file.getvalue())
                    temp_path = temp_file.name

                # Load audio
                # Use the same sample rate and mono conversion
                # settings as the training pipeline.
                with sf.SoundFile(temp_path) as sound_file:
                    X = sound_file.read(dtype="float32")
                    sample_rate = sound_file.samplerate

                # Resample audio to match the training sample rate
                if sample_rate != 48000:
                    X = librosa.resample(
                        y=X,
                        orig_sr=sample_rate,
                        target_sr=48000
                    )
                    sample_rate = 48000
                
                # Convert stereo audio to mono
                if X.ndim == 2:
                    X = np.mean(X, axis=1)

                if len(X) == 0:
                    raise ValueError(
                        "The uploaded audio file contains no audio samples."
                    )

                # Extract MFCC features: 40
                mfccs = np.mean(
                    librosa.feature.mfcc(
                        y=X,
                        sr=sample_rate,
                        n_mfcc=40
                    ).T,
                    axis=0
                )

                # Extract STFT for chroma features
                stft = np.abs(librosa.stft(X))

                # Extract chroma features: usually 12
                chroma_features = np.mean(
                    librosa.feature.chroma_stft(
                        S=stft,
                        sr=sample_rate
                    ).T,
                    axis=0
                )

                # Extract Mel spectrogram features: usually 128
                mel_features = np.mean(
                    librosa.feature.melspectrogram(
                        y=X,
                        sr=sample_rate
                    ).T,
                    axis=0
                )

                # Combine features in the same order as training
                features = np.hstack(
                    (mfccs, chroma_features, mel_features)
                ).reshape(1, -1)

                # Check the expected number of features
                if (
                    hasattr(model, "n_features_in_")
                    and features.shape[1] != model.n_features_in_
                ):
                    raise ValueError(
                        f"The model expects {model.n_features_in_} features, "
                        f"but the app extracted {features.shape[1]}. "
                        "Check the training and prediction feature pipelines."
                    )

                # Predict emotion
                prediction = model.predict(features)[0]

            # Emotion icons for the four trained emotions
            emotion_icons = {
                "calm": "😌",
                "happy": "😊",
                "fearful": "😨",
                "disgust": "🤢"
            }

            emotion_name = str(prediction).strip().lower()
            emotion_icon = emotion_icons.get(emotion_name, "🎭")

            # Display prediction card
            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="prediction-label">
                        ✨ Prediction Result
                    </div>
                    <div class="prediction-value">
                        {emotion_icon} {emotion_name.title()}
                    </div>
                    <div class="prediction-caption">
                        Predicted emotional expression in the recording
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as e:
            st.error(f"Could not process the audio: {e}")

        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass


else:

    st.markdown("""
    <div class="upload-card">
        <div style="text-align:center; padding:12px 0;">
            <div style="font-size:42px; margin-bottom:12px;">
                🎼
            </div>
            <div class="section-title">
                Ready to predict emotions
            </div>
            <div class="section-description" style="margin-bottom:0;">
                Choose a WAV file above to begin the emotion
                prediction process.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# HOW IT WORKS
# --------------------------------------------------

st.markdown("""
<div class="section-title">🧠 Behind the Model</div>
<div class="section-description">
    A closer look at the dataset, audio features and machine learning
    algorithm powering this application.
</div>
""", unsafe_allow_html=True)


col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="info-icon">🎙️</div>
        <div class="info-heading">Dataset</div>
        <div class="info-text">
            RAVDESS<br>
            Ryerson Audio-Visual Database of Emotional Speech and Song.
        </div>
    </div>
    """, unsafe_allow_html=True)


with col2:
    st.markdown("""
    <div class="info-card">
        <div class="info-icon">📊</div>
        <div class="info-heading">Audio Features</div>
        <div class="info-text">
            180 Features<br>
            40 MFCC • 12 Chroma • 128 Mel features.
        </div>
    </div>
    """, unsafe_allow_html=True)


with col3:
    st.markdown("""
    <div class="info-card">
        <div class="info-icon">⚙️</div>
        <div class="info-heading">Classifier</div>
        <div class="info-text">
            Multi-Layer Perceptron (MLP)<br>
            A neural-network-based machine learning classifier.
        </div>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="custom-footer">
    <span>Speech Emotion Recognition</span>
    <br>
    Powered by Python, Streamlit &amp; Librosa
    <br>
    <span class="footer-tagline">
        Turning audio into insights ✨
    </span>
</div>
""", unsafe_allow_html=True)