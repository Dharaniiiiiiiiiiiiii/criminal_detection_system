import os
import cv2
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

def load_models():
    # Load face detector model
    prototxt_path = 'face_detector/deploy.prototxt'
    model_path = 'face_detector/res10_300x300_ssd_iter_140000.caffemodel'
    face_detector = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

    # Load face embedder model
    embedder_path = 'face_detector/openface_nn4.small2.v1.t7'
    face_recognizer = cv2.dnn.readNetFromTorch(embedder_path)

    return face_detector, face_recognizer


def train_model(dataset_path, face_detector, face_recognizer):
    known_embeddings = []
    known_names = []

    image_count = 0

    for person_name in os.listdir(dataset_path):
        person_dir = os.path.join(dataset_path, person_name)
        if not os.path.isdir(person_dir):
            continue

        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)
            image = cv2.imread(image_path)
            if image is None:
                continue

            (h, w) = image.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                         (300, 300), (104.0, 177.0, 123.0))
            face_detector.setInput(blob)
            detections = face_detector.forward()

            if len(detections) > 0:
                i = np.argmax(detections[0, 0, :, 2])
                confidence = detections[0, 0, i, 2]

                if confidence > 0.5:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (startX, startY, endX, endY) = box.astype("int")

                    face = image[startY:endY, startX:endX]
                    (fH, fW) = face.shape[:2]

                    if fW < 20 or fH < 20:
                        continue

                    face_blob = cv2.dnn.blobFromImage(face, 1.0 / 255,
                                                      (96, 96), (0, 0, 0),
                                                      swapRB=True, crop=False)
                    face_recognizer.setInput(face_blob)
                    vec = face_recognizer.forward()

                    known_embeddings.append(vec.flatten())
                    known_names.append(person_name)
                    image_count += 1

    if image_count == 0:
        return {'message': "No valid faces found to train."}

    # Encode labels
    le = LabelEncoder()
    labels = le.fit_transform(known_names)

    # Train the model
    recognizer = SVC(C=1.0, kernel="linear", probability=True)
    recognizer.fit(known_embeddings, labels)

    os.makedirs("model", exist_ok=True)
    with open("model/recognizer.pickle", "wb") as f:
        f.write(pickle.dumps(recognizer))
    with open("model/le.pickle", "wb") as f:
        f.write(pickle.dumps(le))

    return {'message': f"Training complete. {image_count} faces processed."}


def recognize_faces(frame, face_detector, face_recognizer, recognizer, le, alert_queue=None):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    face_detector.setInput(blob)
    detections = face_detector.forward()

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence < 0.5:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        face = frame[startY:endY, startX:endX]
        (fH, fW) = face.shape[:2]

        if fW < 20 or fH < 20:
            continue

        face_blob = cv2.dnn.blobFromImage(face, 1.0 / 255, (96, 96),
                                          (0, 0, 0), swapRB=True, crop=False)
        face_recognizer.setInput(face_blob)
        vec = face_recognizer.forward()

        preds = recognizer.predict_proba([vec.flatten()])[0]
        j = np.argmax(preds)
        proba = preds[j]
        name = le.classes_[j]

        if proba > 0.8 and alert_queue is not None:
            alert_queue.put({"name": name, "image": f"/get_person_image/{name}"})

        text = f"{name}: {proba * 100:.2f}%"
        y = startY - 10 if startY - 10 > 10 else startY + 10
        cv2.rectangle(frame, (startX, startY), (endX, endY),
                      (0, 255, 0), 2)
        cv2.putText(frame, text, (startX, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

    return frame
