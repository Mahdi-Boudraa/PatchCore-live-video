import cv2
import time
import torch
from src.patchcore import PatchCore
from src.image_transformer import ImageTransformer


def init_patchcore(category,device='cuda'):


    # dataset_path = '.\\datasets\\MVTec_AD'

    patchcore = PatchCore(category,device)

    # patchcore = train_patchcore(patchcore,dataset_path,sampling_rate=0.01,memory_bank_path='.\\memory_banks')

    memory_banks = '.\\memory_banks'
    
    patchcore.load_memory_bank(memory_banks,category)

    return patchcore
    


def main():

    category = 'wood'

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f'running test on device: {device}')


    patch_core = init_patchcore(category,device)

    # Initialize camera (0 is usually the default internal/external webcam)
    cap = cv2.VideoCapture(0)

    # 1. Explicit Check: Verify if camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open camera/webcam. Check index or device permissions.")
        exit()

    print("Camera initialized successfully! Starting video stream...")
    prev_time = time.time()

    while cap.isOpened():
        # 2. Read frame & capture status flag
        ret, frame = cap.read()

        if not ret or frame is None:
            print("stream ended.")
            break

        transfromer = ImageTransformer(frame,(224,224),'cuda')
        frame_tensor = transfromer.get_frame_tensor().to(device)
        resized_bgr = transfromer.get_resized_bgr()

        with torch.no_grad():
            colored_heatmap, image_score, status_text, text_color = patch_core.predict(frame_tensor)
        if resized_bgr.shape != colored_heatmap.shape:
            colored_heatmap = cv2.resize(
                colored_heatmap, (resized_bgr.shape[1], resized_bgr.shape[0])
            )

        # 5. Blend Original Frame and Heatmap
        overlay = cv2.addWeighted(resized_bgr, 0.6, colored_heatmap, 0.4, 0)

        # 6. Calculate Real-time FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time + 1e-8)
        prev_time = curr_time

        # 7. Render HUD Annotations onto Frame
        status_label = "ANOMALY" if image_score > patch_core.threshold else "NORMAL"
        badge_color = (0, 0, 255) if image_score > patch_core.threshold else (0, 255, 0)

        cv2.putText(
            overlay,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            overlay,
            f"Score: {image_score:.2f}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            overlay,
            f"Status: {status_label}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            badge_color,
            2,
        )

        # Display Resulting Live Feed
        cv2.imshow("PatchCore Live Anomaly Detection", overlay)

        # Press 'q' to stop the stream
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()