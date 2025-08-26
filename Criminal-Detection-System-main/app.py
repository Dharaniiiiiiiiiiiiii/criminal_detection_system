import os
import cv2
import pickle
from flask import Flask, render_template, redirect, session, request, Response
from auth import auth
from models import init_db
from utils import load_models, train_model, recognize_faces
from queue import Queue

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", 'your_secret_key_here')  # Use a strong key in production

# Register the auth blueprint
app.register_blueprint(auth)

# Initialize the database
init_db()

# Initialize the alert queue
alert_queue = Queue()

# Load face detection and recognition models once
try:
    face_detector, face_recognizer = load_models()
except Exception as e:
    print(f"[ERROR] Failed to load models: {e}")
    face_detector, face_recognizer = None, None

# Load trained face recognition model and label encoder if they exist
recognizer = None
le = None
try:
    recognizer = pickle.load(open('model/recognizer.pickle', 'rb'))
    le = pickle.load(open('model/le.pickle', 'rb'))
except FileNotFoundError:
    print("[INFO] Trained model not found. Please train first.")


# ---------------- Routes ----------------

@app.route('/')
def home():
    if 'user' not in session:
        return redirect('/login')
    return render_template('index.html', user=session['user'])


@app.route('/upload_faces', methods=['GET', 'POST'])
def upload_faces():
    if 'user' not in session:
        return redirect('/login')

    if request.method == 'POST':
        name = request.form.get('name')
        files = request.files.getlist('images')

        if not name or len(files) < 5:
            return render_template('upload_faces.html', message="Please provide a name and at least 5 images.")

        save_path = os.path.join('database', 'faces', name)
        os.makedirs(save_path, exist_ok=True)

        for i, file in enumerate(files):
            if file and file.filename != '':
                file_path = os.path.join(save_path, f"{name}_{i}.jpg")
                file.save(file_path)

        return render_template('upload_faces.html',
                               message="Images uploaded successfully! You can now train the model.",
                               train_button=True)

    return render_template('upload_faces.html')


@app.route('/train_model', methods=['GET', 'POST'])
def train_model_route():
    if 'user' not in session:
        return redirect('/login')

    if not face_detector or not face_recognizer:
        return render_template('train_model.html', message="Model files are missing or not loaded.")

    base_dir = os.path.join('database', 'faces')

    if request.method == 'POST':
        result = train_model(base_dir, face_detector, face_recognizer)
        return render_template('train_model.html', message=result['message'])

    return render_template('train_model.html')


@app.route('/watch_live_recognition')
def watch_live_recognition():
    if 'user' not in session:
        return redirect('/login')
    return render_template('live_recognition.html')


@app.route('/about_us')
def about_us():
    if 'user' not in session:
        return redirect('/login')
    return render_template('about_us.html')


@app.route('/alert')
def alert():
    if 'user' not in session:
        return redirect('/login')
    return render_template('alert.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')


# ---------------- Live Video Recognition ----------------

def generate_video(face_detector, face_recognizer, recognizer, le, alert_queue):
    camera = cv2.VideoCapture(0)
    while True:
        success, frame = camera.read()
        if not success:
            break
        frame = recognize_faces(frame, face_detector, face_recognizer, recognizer, le, alert_queue)
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    camera.release()


@app.route('/video_feed')
def video_feed():
    if 'user' not in session:
        return redirect('/login')
    return Response(generate_video(face_detector, face_recognizer, recognizer, le, alert_queue),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------- Main Entry ----------------

if __name__ == '__main__':
    app.run(debug=True)
