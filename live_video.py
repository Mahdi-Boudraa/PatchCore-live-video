import os
import time
import threading
import cv2
import torch
from flask import Flask, Response

from src.patchcore import PatchCore
from src.image_transformer import ImageTransformer

app = Flask(__name__)

# Global thread-safe frame buffer for web streaming
latest_overlay_bytes = None
frame_lock = threading.Lock()


def init_patchcore(category, device="cuda"):
    patchcore = PatchCore(category, device)
    
    #### uncomment this if using python localy
    # memory_banks = '.\\memory_banks'
    ########

    ##### uncomment this if running the code using docker compose
    memory_banks = "/app/memory_banks"
    #######
    patchcore.load_memory_bank(memory_banks, category)

    return patchcore


def processing_loop():
    global latest_overlay_bytes

    category = "wood"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running PatchCore inference on device: {device}")

    patch_core = init_patchcore(category, device)

    #######  uncomment this is using docker container with compose up
    stream_host = os.getenv("STREAM_HOST", "host.docker.internal")
    stream_url = f"http://{stream_host}:5000/video"  # this is the camera source http, can later be replaced by an API call
    
    cap = cv2.VideoCapture(stream_url)

    if not cap.isOpened():
        print(f"Error: Could not open camera stream at {stream_url}")
        return
    ########

    ######  uncomment this if running it localy with python live_video.py
    # cap = cv2.VideoCapture(0)

    ################

    print("Camera initialized successfully! Starting video processing loop...")
    prev_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret or frame is None:
            print("Stream ended or empty frame received.")
            time.sleep(0.01)
            continue

        # Preprocess frame
        transformer = ImageTransformer(frame, (224, 224), device)
        frame_tensor = transformer.get_frame_tensor().to(device)
        resized_bgr = transformer.get_resized_bgr()

        # Run PatchCore prediction
        with torch.no_grad():
            colored_heatmap, image_score, status_text, text_color = patch_core.predict(frame_tensor)

        if resized_bgr.shape != colored_heatmap.shape:
            colored_heatmap = cv2.resize(
                colored_heatmap, (resized_bgr.shape[1], resized_bgr.shape[0])
            )

        # Blend original frame and anomaly heatmap
        overlay = cv2.addWeighted(resized_bgr, 0.6, colored_heatmap, 0.4, 0)

        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time + 1e-8)
        prev_time = curr_time

        # Render HUD Annotations onto Frame
        status_label = "ANOMALY" if image_score > patch_core.threshold else "NORMAL"
        badge_color = (0, 0, 255) if image_score > patch_core.threshold else (0, 255, 0)

        cv2.putText(
            overlay, f"FPS: {fps:.1f}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )
        cv2.putText(
            overlay, f"Score: {image_score:.2f}", (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )
        cv2.putText(
            overlay, f"Status: {status_label}", (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, badge_color, 2
        )

        # Encode processed frame to JPEG format for web streaming
        success, encoded_image = cv2.imencode(".jpg", overlay)
        if success:
            with frame_lock:
                latest_overlay_bytes = encoded_image.tobytes()

    cap.release()


def generate_mjpeg_stream():
    """Generator function that continuously yields JPEG frames to HTTP clients."""
    global latest_overlay_bytes
    while True:
        with frame_lock:
            frame_bytes = latest_overlay_bytes

        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.03)  # Stream output at ~30 FPS


@app.route("/")
@app.route("/results")
def video_feed():
    return Response(
        generate_mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    # Start PatchCore inference in a background daemon thread
    inference_thread = threading.Thread(target=processing_loop, daemon=True)
    inference_thread.start()

    # Serve output stream server on port 5001 inside Docker
    app.run(host="0.0.0.0", port=5001, threaded=True)