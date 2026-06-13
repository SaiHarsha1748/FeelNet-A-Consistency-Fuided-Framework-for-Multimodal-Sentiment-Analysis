from flask import Flask, render_template, request, send_from_directory, redirect, url_for
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import pickle
import os
import uuid
import re
import torch
import torch.nn as nn
import pandas as pd
import speech_recognition as sr
import sqlite3
import soundfile as sf

from tensorflow.keras.models import load_model
from transformers import BertTokenizer, BertModel
from topic_modelling import Topic_modeling


# ---------------- App Config ----------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["PLOT_FOLDER"] = "static/plots"

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["PLOT_FOLDER"], exist_ok=True)

# ---------------- AUDIO EMOTION MODEL ----------------
emotion_model = load_model("Models/cnn_emotion_model.h5", compile=False)

with open("Models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']
EXPECTED_FEATURES = 1620
CONFIDENCE_THRESHOLD = 0.6

# ---------------- TEXT SENTIMENT MODEL ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABELS = ["Negative", "Neutral", "Positive"]
MAX_LEN = 128

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

class BertClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(self.bert.config.hidden_size, 256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x = self.fc1(outputs.pooler_output)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)

sentiment_model = BertClassifier()
sentiment_model.load_state_dict(torch.load("Models/bert_model.pth", map_location=device))
sentiment_model.to(device)
sentiment_model.eval()

# ---------------- UTILITIES ----------------
def clean_text(text):
    text = re.sub(r"http\S+|@\S+|#\S+", "", text)
    text = re.sub(r"[^A-Za-z\s]", "", text)
    return text.strip().upper()

# ---------------- AUDIO FEATURES ----------------
def zcr(data):
    return np.squeeze(librosa.feature.zero_crossing_rate(y=data))

def rmse(data):
    return np.squeeze(librosa.feature.rms(y=data))

def mfcc(data, sr, n_mfcc=13):
    return np.ravel(librosa.feature.mfcc(y=data, sr=sr, n_mfcc=n_mfcc).T)

def extract_features(data, sr):
    return np.hstack((zcr(data), rmse(data), mfcc(data, sr)))

def process_audio(path):
    data, sr = librosa.load(path, duration=2.5, offset=0.6)
    features = extract_features(data, sr)
    features = np.nan_to_num(features)

    if len(features) < EXPECTED_FEATURES:
        features = np.pad(features, (0, EXPECTED_FEATURES - len(features)))
    else:
        features = features[:EXPECTED_FEATURES]

    features = scaler.transform(features.reshape(1, -1))
    features = np.expand_dims(features, axis=2)

    return features, data, sr

# ---------------- PLOTS ----------------
def save_waveplot(data, sr, name):
    path = os.path.join(app.config["PLOT_FOLDER"], f"{name}_wave.png")
    plt.figure(figsize=(8, 3))
    librosa.display.waveshow(data, sr=sr)
    plt.title("Waveform")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path

def save_melspectrogram(data, sr, name):
    path = os.path.join(app.config["PLOT_FOLDER"], f"{name}_mel.png")
    plt.figure(figsize=(8, 3))
    mel = librosa.feature.melspectrogram(y=data, sr=sr)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel Spectrogram")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path

# ---------------- SPEECH TO TEXT ----------------
def convert_to_wav(audio_path, output_path=None):
    """Convert audio file to WAV format compatible with speech_recognition"""
    if output_path is None:
        base_name = os.path.splitext(audio_path)[0]
        output_path = f"{base_name}_converted.wav"
    
    try:
        # Load audio with librosa (handles many formats)
        data, sr = librosa.load(audio_path, sr=16000)  # 16kHz is standard for speech recognition
        
        # Save as WAV using soundfile
        sf.write(output_path, data, sr, format='WAV', subtype='PCM_16')
        return output_path
    except Exception as e:
        # If conversion fails, try to use original file
        print(f"Audio conversion warning: {e}")
        return audio_path

def speech_to_text(audio_path):
    recognizer = sr.Recognizer()
    
    # Convert to WAV format if needed
    wav_path = convert_to_wav(audio_path)
    
    try:
        with sr.AudioFile(wav_path) as source:
            audio = recognizer.record(source)
        try:
            return recognizer.recognize_google(audio)
        except:
            return ""
    except Exception as e:
        print(f"Speech recognition error: {e}")
        return ""

# ---------------- ROUTES ----------------
@app.route("/predict_audio", methods=["POST"])
def predict_audio():
    try:
        # Check if audio file is present
        if "audio" not in request.files:
            return render_template("home.html", error_message="No audio file provided. Please record or upload an audio file.")
        
        audio = request.files["audio"]
        
        # Check if file is empty
        if audio.filename == '' or not audio.filename:
            return render_template("home.html", error_message="No audio file selected. Please record or upload an audio file.")
        
        filename = f"audio_{uuid.uuid4()}.wav"
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        audio.save(path)
        
        # Validate audio file - check if it can be loaded
        try:
            test_data, test_sr = librosa.load(path, duration=0.1)
            if len(test_data) == 0:
                raise ValueError("Audio file appears to be empty or corrupted.")
        except Exception as e:
            return render_template("home.html", error_message="Invalid audio file. Please ensure the audio is recorded properly and try again.")
        
        # -------- Speech → Text --------
        try:
            raw_text = speech_to_text(path)
            if not raw_text or raw_text.strip() == "":
                return render_template("home.html", error_message="Could not convert speech to text. Please ensure the audio contains clear speech and try recording again.")
            cleaned_text = clean_text(raw_text)
            
            # Check if cleaned text is empty after cleaning
            if not cleaned_text or cleaned_text.strip() == "":
                return render_template("home.html", error_message="No speech detected in the audio. Please record audio with clear speech and try again.")
        except Exception as e:
            return render_template("home.html", error_message="Error converting speech to text. Please ensure your audio contains clear speech and try recording again.")
        
        # Clean up converted file if it was created
        base_name = os.path.splitext(path)[0]
        converted_path = f"{base_name}_converted.wav"
        if os.path.exists(converted_path) and converted_path != path:
            try:
                os.remove(converted_path)
            except:
                pass

        # -------- Sentiment --------
        try:
            encoding = tokenizer.encode_plus(
                cleaned_text,
                max_length=MAX_LEN,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

            with torch.no_grad():
                outputs = sentiment_model(
                    encoding["input_ids"].to(device),
                    encoding["attention_mask"].to(device)
                )
                probs = torch.softmax(outputs, dim=1)
                sent_idx = torch.argmax(probs).item()

            sentiment = LABELS[sent_idx]
            sentiment_conf = round(probs[0][sent_idx].item() * 100, 2)
        except Exception as e:
            print(f"SENTIMENT ERROR: {e}")
            return render_template("home.html", error_message="Error processing sentiment analysis. Please try again.")
        # -------- Topic Modeling --------
        try:
            df = pd.DataFrame({"sentence": [cleaned_text]})
            topic_id, top_words = Topic_modeling(df)
        except Exception as e:
            topic_id = "N/A"
            top_words = "N/A"

        # -------- Emotion --------
        try:
            features, data, sr = process_audio(path)
            emo_probs = emotion_model.predict(features)[0]
            emo_idx = np.argmax(emo_probs)

            emotion = EMOTIONS[emo_idx]
            emotion_conf = round(emo_probs[emo_idx] * 100, 2)

            emotion_probs = {EMOTIONS[i]: round(emo_probs[i] * 100, 2) for i in range(len(EMOTIONS))}

            wave = save_waveplot(data, sr, "audio")
            mel = save_melspectrogram(data, sr, "audio")
        except Exception as e:
            return render_template("home.html", error_message="Error processing audio features. Please ensure the audio file is valid and try again.")

        return render_template(
            "result.html",
            text=cleaned_text,
            sentiment=sentiment,
            sentiment_conf=sentiment_conf,
            emotion=emotion,
            emotion_conf=emotion_conf,
            emotion_probs=emotion_probs,
            topic_id=topic_id,
            top_words=top_words,
            waveplot=wave,
            melplot=mel
        )
    except Exception as e:
        return render_template("home.html", error_message="An unexpected error occurred. Please ensure the audio is recorded properly and try again.")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")
    else:
        username = request.form.get('user','')
        name = request.form.get('name','')
        email = request.form.get('email','')
        number = request.form.get('mobile','')
        password = request.form.get('password','')

        # Server-side validation
        username_pattern = r'^.{6,}$'
        name_pattern = r'^[A-Za-z ]{3,}$'
        email_pattern = r'^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$'
        mobile_pattern = r'^[6-9][0-9]{9}$'
        password_pattern = r'^(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}$'

        if not re.match(username_pattern, username):
            return render_template("signup.html", message="Username must be at least 6 characters.")
        if not re.match(name_pattern, name):
            return render_template("signup.html", message="Full Name must be at least 3 letters, only letters and spaces allowed.")
        if not re.match(email_pattern, email):
            return render_template("signup.html", message="Enter a valid email address.")
        if not re.match(mobile_pattern, number):
            return render_template("signup.html", message="Mobile must start with 6-9 and be 10 digits.")
        if not re.match(password_pattern, password):
            return render_template("signup.html", message="Password must be at least 8 characters, with an uppercase letter, a number, and a lowercase letter.")

        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("SELECT 1 FROM info WHERE user = ?", (username,))
        if cur.fetchone():
            con.close()
            return render_template("signup.html", message="Username already exists. Please choose another.")
        
        cur.execute("insert into `info` (`user`,`name`, `email`,`mobile`,`password`) VALUES (?, ?, ?, ?, ?)",(username,name,email,number,password))
        con.commit()
        con.close()
        return redirect(url_for('login'))

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")
    else:
        mail1 = request.form.get('user','')
        password1 = request.form.get('password','')
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
        data = cur.fetchone()

        if data == None:
            return render_template("signin.html", message="Invalid username or password.")    

        elif mail1 == 'admin' and password1 == 'admin':
            return render_template("home.html")

        elif mail1 == str(data[0]) and password1 == str(data[1]):
            return render_template("home.html")
        else:
            return render_template("signin.html", message="Invalid username or password.")

@app.route('/')
def index():
	return render_template('index.html')

@app.route('/home')
def home():
	return render_template('home.html')

@app.route("/graphs1")
def graphs1():
    return render_template("graphs1.html")

@app.route("/graphs2")
def graphs2():
    return render_template("graphs2.html")

@app.route('/logon')
def logon():
	return render_template('signup.html')

@app.route('/login')
def login():
	return render_template('signin.html')


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=False)
