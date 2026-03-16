from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import mediapipe as mp
import pyttsx3
import threading
import os
import nltk

from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from utils import load_model, calc_landmark_list, draw_landmarks

# ---------------- INITIAL SETUP ----------------
app = Flask(__name__)

# Download required NLTK packages (runs once safely)
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')
nltk.download('wordnet')

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

# ---------------- LOAD SIGN MODEL ----------------
MODEL_PATH = "./classifier"
letter_model = load_model(f"{MODEL_PATH}/classify_letter_model.p")

# ---------------- GLOBAL VARIABLES ----------------
current_word = ""
sentence = []

last_letter = ""
last_spoken_word = ""

no_hand_frames = 0
SPACE_THRESHOLD = 18

stable_letter = ""
stable_count = 0
STABLE_THRESHOLD = 6

cooldown_frames = 0
ACTION_COOLDOWN = 12

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 255, 0)

# ---------------- TEXT TO SPEECH ----------------
def speak_word(word):
    def tts():
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.say(word)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=tts).start()

# ---------------- SIGN RECOGNITION ----------------
def recognize_gesture(image, results):
    global current_word, last_letter, last_spoken_word
    global no_hand_frames, stable_letter, stable_count, cooldown_frames

    if cooldown_frames > 0:
        cooldown_frames -= 1

    if results.multi_hand_landmarks:
        no_hand_frames = 0

        for hand_landmarks in results.multi_hand_landmarks:
            data_aux = []

            image = draw_landmarks(image, calc_landmark_list(image, hand_landmarks))

            x_vals = [lm.x for lm in hand_landmarks.landmark]
            y_vals = [lm.y for lm in hand_landmarks.landmark]

            for i in range(len(hand_landmarks.landmark)):
                data_aux.append(x_vals[i] - min(x_vals))
                data_aux.append(y_vals[i] - min(y_vals))

            prediction = letter_model.predict([np.asarray(data_aux)])
            predicted = prediction[0]

            # Ignore unknown predictions
            if str(predicted).lower().startswith("unknown"):
                stable_letter = ""
                stable_count = 0
                return image

            predicted = predicted.upper()

            # Stability window
            if predicted == stable_letter:
                stable_count += 1
            else:
                stable_letter = predicted
                stable_count = 1

            # Accept only stable predictions
            if stable_count >= STABLE_THRESHOLD and cooldown_frames == 0:
                if predicted != last_letter:
                    current_word += predicted
                    last_letter = predicted
                    cooldown_frames = ACTION_COOLDOWN

            cv2.putText(image, current_word, (10, 40),
                        FONT, 1, GREEN, 2)

    else:
        no_hand_frames += 1

        if no_hand_frames > SPACE_THRESHOLD and current_word:
            sentence.append(current_word)

            if current_word != last_spoken_word:
                speak_word(current_word)
                last_spoken_word = current_word

            current_word = ""
            last_letter = ""
            stable_letter = ""
            stable_count = 0
            no_hand_frames = 0

    return image

# ---------------- VIDEO STREAM ----------------
def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        frame = recognize_gesture(frame, results)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ---------------- SPEECH TO SIGN (API) ----------------
@app.route("/process_speech", methods=["POST"])
def process_speech():
    data = request.get_json()
    text = data.get("text", "").lower()

    if not text:
        return jsonify({"words": [], "confidence": 0})

    words = word_tokenize(text)
    tagged = nltk.pos_tag(words)

    stop_words = set(nltk.corpus.stopwords.words("english"))
    lr = WordNetLemmatizer()

    filtered_text = []
    meaningful_count = 0

    for w, p in zip(words, tagged):
        if w not in stop_words:
            meaningful_count += 1
            if p[1] in ['VBG','VBD','VBZ','VBN','NN']:
                filtered_text.append(lr.lemmatize(w, pos='v'))
            elif p[1] in ['JJ','JJR','JJS','RBR','RBS']:
                filtered_text.append(lr.lemmatize(w, pos='a'))
            else:
                filtered_text.append(lr.lemmatize(w))

    final_words = []
    asset_folder = os.path.join("static", "assets")

    for w in filtered_text:
        video_path = os.path.join(asset_folder, w + ".mp4")
        if os.path.exists(video_path):
            final_words.append(w)
        else:
            for c in w:
                if os.path.exists(os.path.join(asset_folder, c + ".mp4")):
                    final_words.append(c)

    confidence = round((meaningful_count / len(words)) * 100, 2)

    return jsonify({
        "words": final_words,
        "confidence": confidence
    })

# ---------------- PAGE ROUTES ----------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/sign_to_speech")
def sign_to_speech():
    return render_template("sign_to_speech.html")

@app.route("/speech_to_sign")
def speech_to_sign():
    return render_template("speech_to_sign.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/get_text")
def get_text():
    return jsonify({
        "current_word": current_word,
        "sentence": " ".join(sentence)
    })

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)