from flask import Flask, render_template, request, redirect, url_for
import os
import cv2
import numpy as np
import json
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from mtcnn import MTCNN
from werkzeug.utils import secure_filename

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
PREDICTION_STORE = 'static/predictions.json'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model and feature extractor
MODEL_PATH = "C:/Users/jafar/OneDrive/Desktop/WEBSITE/model/facefor_model.h5"  # adjust as needed
model = load_model(MODEL_PATH)
feature_extractor = ResNet50(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
NUM_FRAMES = 60

# Load or initialize prediction cache
def load_predictions():
    if os.path.exists(PREDICTION_STORE):
        with open(PREDICTION_STORE, 'r') as f:
            return json.load(f)
    return {}

def save_predictions(predictions):
    with open(PREDICTION_STORE, 'w') as f:
        json.dump(predictions, f)

def extract_faces_from_video(video_path, num_frames=NUM_FRAMES):
    detector = MTCNN()
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_idx = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = total_frames // num_frames if total_frames > num_frames else 1

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            faces = detector.detect_faces(frame)
            for face in faces:
                x, y, w, h = face['box']
                face_crop = frame[y:y + h, x:x + w]
                face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                frames.append(face_rgb)
                break
        frame_idx += 1
        if len(frames) >= num_frames:
            break
    cap.release()
    return frames

def extract_features_from_faces(faces):
    processed_faces = []
    for face in faces:
        img = cv2.resize(face, (224, 224))
        img = img_to_array(img)
        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img)
        processed_faces.append(img)
    if not processed_faces:
        return None
    processed_faces = np.vstack(processed_faces)
    features = feature_extractor.predict(processed_faces, verbose=0)
    return features

def predict_video(video_path):
    faces = extract_faces_from_video(video_path)
    if not faces:
        return None, None
    features = extract_features_from_faces(faces)
    if features is None:
        return None, None
    predictions = model.predict(features)
    avg_prediction = np.mean(predictions)
    label = "REAL" if avg_prediction > 0.5 else "FAKE"
    return label, float(avg_prediction)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    confidence = None
    video_name = None

    predictions = load_predictions()

    if request.method == 'POST':
        file = request.files.get('video')
        if file and file.filename:
            filename = secure_filename(file.filename)
            video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(video_path)
            result, confidence = predict_video(video_path)
            video_name = filename
            predictions[filename] = {'label': result, 'confidence': confidence}
            save_predictions(predictions)

    uploaded_videos = []
    for fname in os.listdir(UPLOAD_FOLDER):
        if fname.lower().endswith(('.mp4', '.avi')):
            label = predictions.get(fname, {}).get('label')
            conf = predictions.get(fname, {}).get('confidence')
            uploaded_videos.append((fname, label, conf))

    return render_template('index.html', result=result, confidence=confidence,
                           video_name=video_name, uploaded_videos=uploaded_videos)

@app.route('/delete', methods=['POST'])
def delete_video():
    filename = request.form.get('filename')
    if filename:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if os.path.exists(filepath):
            os.remove(filepath)
        predictions = load_predictions()
        if filename in predictions:
            del predictions[filename]
            save_predictions(predictions)
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
