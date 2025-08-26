from flask import Flask, render_template, request, redirect, url_for, Response
import os
import cv2
import numpy as np
import pickle
from utils import train_model, load_models, recognize_faces
import uuid

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(os.getcwd(), 'database')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    name = request.form['name']
    images = request.files.getlist('images')

    person_folder = os.path.join(UPLOAD_FOLDER, name)
    os.makedirs(person_folder, exist_ok=True)

    for image in images:
        if image.filename != '':
            filename = f"{uuid.uuid4().hex}.jpg"
            image.save(os.path.join(person_folder, filename))

    return redirect(url_for('index'))

@app.route('/train')
def train():
    train_model()
    return redirect(url_for('index'))

def generate_frames():
    print("[INFO] Starting webcam stream...")

    face_detector, face_recognizer = load_models()
    with open("recognizer.pickle", "rb") as f:
        recognizer = pickle.load(f)
    with open("le.pickle", "rb") as f:
        le = pickle.load(f)

    cap = cv2.VideoCapture(0)  # Change to 1 or 2 if multiple webcams

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = recognize_faces(frame, face_detector, face_recognizer, recognizer, le)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
