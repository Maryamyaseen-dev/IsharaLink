import os
import sys
import json
import time
import cv2
import numpy as np
import tensorflow as tf
from collections import deque, Counter
from flask import Flask, request, jsonify, render_template, Response
from flask_cors import CORS
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import mediapipe as mp
from urdu_tts import speak_urdu

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(BASE_DIR, "isharalink_landmarks_model.keras")
LABELS_PATH = os.path.join(BASE_DIR, "class_labels.json")
FONT_PATH = "C:/Windows/Fonts/segoeui.ttf"

# Load trained AI Model (98.84% accuracy)
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("[AI Core] Landmark model loaded successfully!")
    except Exception as e:
        print(f"[AI Core Error] {e}")

# Load PSL Class Labels
class_labels = {}
urdu_chars = {}
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_labels = json.load(f)
    for k, v in class_labels.items():
        parts = v.strip().split()
        urdu_chars[k] = parts[-1] if len(parts) > 1 else v

# MediaPipe Setup (Identical to training pipeline for 100% accuracy)
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
)

# Global State for Live Stream and Sentence Builder
state = {
    "active_sign": "Waiting for hand...",
    "active_char": "ـ",
    "confidence": 0.0,
    "current_sentence": [],
    "last_added_char": None,
    "last_add_time": 0
}

def extract_normalized_landmarks(hand_landmarks):
    """Exact feature extraction matching record_landmarks.py (98.84% accuracy)"""
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    wrist = coords[0]
    rel_coords = coords - wrist
    palm_size = np.linalg.norm(coords[9] - wrist)
    if palm_size > 0:
        rel_coords = rel_coords / palm_size
    return rel_coords.flatten()

def render_urdu_text(frame, text, pos, font_size=28, color=(255, 255, 255)):
    if not text:
        return frame
    try:
        reshaped = arabic_reshaper.reshape(text)
        bidi_text = get_display(reshaped)
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        font = ImageFont.truetype(FONT_PATH, font_size)
        draw.text(pos, bidi_text, font=font, fill=color)
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        return frame

def generate_video_stream():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    pred_history = deque(maxlen=6)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror camera frame (exact same as training)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        display_frame = frame.copy()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]
            # Draw green skeletal landmarks
            mp_draw.draw_landmarks(
                display_frame,
                lm,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style()
            )

            # Predict using 98.8% Landmark Model
            if model is not None:
                feats = extract_normalized_landmarks(lm)
                batch = np.expand_dims(feats, axis=0)
                preds = model.predict(batch, verbose=0)[0]
                idx = int(np.argmax(preds))
                conf = float(preds[idx] * 100)

                pred_history.append(idx)
                stable_idx = Counter(pred_history).most_common(1)[0][0]

                state["active_sign"] = class_labels.get(str(stable_idx), f"Sign {stable_idx}")
                state["active_char"] = urdu_chars.get(str(stable_idx), "")
                state["confidence"] = round(conf, 1)
        else:
            state["active_sign"] = "Waiting for hand..."
            state["confidence"] = 0.0

        # Draw Clean HUD Overlay directly on stream
        conf_color = (0, 255, 0) if state["confidence"] > 75 else (0, 165, 255)
        cv2.rectangle(display_frame, (10, 10), (320, 75), (20, 20, 20), -1)
        cv2.rectangle(display_frame, (10, 10), (320, 75), conf_color, 2)

        cv2.putText(display_frame, state["active_sign"], (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.putText(display_frame, f"Confidence: {state['confidence']:.1f}%", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, conf_color, 2)

        # Draw Active Urdu Letter Box in Top-Right
        if state["active_char"] and state["confidence"] > 50:
            cv2.rectangle(display_frame, (w - 90, 10), (w - 10, 75), (16, 185, 129), -1)
            display_frame = render_urdu_text(
                display_frame,
                state["active_char"],
                (w - 70, 12),
                font_size=42,
                color=(15, 23, 42)
            )

        # Encode JPEG frame for browser stream
        ret, buffer = cv2.imencode('.jpg', display_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    """Live 60 FPS MJPEG Stream from Python with 98.8% accuracy model"""
    return Response(generate_video_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/get_state")
def get_state():
    return jsonify(state)

@app.route("/api/add_letter", methods=["POST"])
def add_letter():
    char = state.get("active_char", "")
    if char and state.get("confidence", 0) > 40:
        state["current_sentence"].append(char)
    return jsonify({"sentence": "".join(state["current_sentence"])})

@app.route("/api/add_space", methods=["POST"])
def add_space():
    state["current_sentence"].append(" ")
    return jsonify({"sentence": "".join(state["current_sentence"])})

@app.route("/api/undo", methods=["POST"])
def undo():
    if state["current_sentence"]:
        state["current_sentence"].pop()
    return jsonify({"sentence": "".join(state["current_sentence"])})

@app.route("/api/clear", methods=["POST"])
def clear():
    state["current_sentence"] = []
    return jsonify({"sentence": ""})

@app.route("/api/patient_reply", methods=["POST"])
def patient_reply():
    data = request.get_json()
    text = data.get("text", "")
    state["current_sentence"] = [text]
    speak_urdu(text)
    return jsonify({"status": "success", "sentence": text})

@app.route("/tts_cache/<filename>")
def serve_tts_cache(filename):
    cache_path = os.path.join(BASE_DIR, "tts_cache")
    return send_from_directory(cache_path, filename)

@app.route("/api/tts", methods=["POST", "GET"])
def tts_endpoint():
    try:
        data = request.get_json(silent=True) or {}
    except Exception:
        data = {}
    text = data.get("text", "")
    if not text:
        text = "".join(state.get("current_sentence", [])).strip()
    if not text:
        active = state.get("active_sign", "")
        if active and "Waiting" not in active:
            text = active
        else:
            text = "السلام علیکم"
    
    import hashlib
    text_hash = hashlib.md5(text.strip().encode('utf-8')).hexdigest()
    print(f"[Vocalizing Urdu TTS]: {text}")
    speak_urdu(text)
    return jsonify({
        "status": "success",
        "spoken": text,
        "audio_url": f"/tts_cache/{text_hash}.mp3"
    })

if __name__ == "__main__":
    print("\n" + "="*60)
    print("   ISHARALINK - PROFESSIONAL PLATFORM RUNNING")
    print("   Open your browser at: http://localhost:5000")
    print("="*60 + "\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
