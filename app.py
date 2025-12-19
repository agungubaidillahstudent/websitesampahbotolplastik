from flask import Flask, render_template, request, jsonify, send_from_directory, Response
from ultralytics import YOLO
import cv2
import os
from datetime import datetime

app = Flask(__name__)

model = YOLO("best.pt")

UPLOAD_FOLDER = "static/uploads"
DETECTED_FOLDER = "static/detected"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DETECTED_FOLDER, exist_ok=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/detect", methods=["POST"])
def detect():
    if "file" not in request.files:
        return jsonify({"error": "no_file"}), 400

    file = request.files["file"]
    filename = datetime.now().strftime("%Y%m%d%H%M%S") + ".jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    results = model(filepath, save=False)
    result_img = results[0].plot()
    detected_path = os.path.join(DETECTED_FOLDER, filename)
    cv2.imwrite(detected_path, result_img)

    return jsonify({
        "original": f"{UPLOAD_FOLDER}/{filename}",
        "detected": f"{DETECTED_FOLDER}/{filename}"
    })

def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break
        results = model(frame, save=False)
        frame = results[0].plot()

        _, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(debug=True)

