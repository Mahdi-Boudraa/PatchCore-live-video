# stream_source.py (Runs on host machine with direct webcam access)
import cv2
from flask import Flask, Response

app = Flask(__name__)
cap = cv2.VideoCapture(0)


def generate():
  while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
      break
    _, buffer = cv2.imencode(".jpg", frame)
    yield (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n\r\n" + bytearray(buffer) + b"\r\n"
    )


@app.route("/video")
def video():
  return Response(
      generate(), mimetype="multipart/x-mixed-replace; boundary=frame"
  )


if __name__ == "__main__":
  app.run(host="0.0.0.0", port=5000)