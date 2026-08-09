import torch
import cv2

class Visualize():
    def __init__(self,original_img, colored_heatmap,image_score,status_text,text_color ):
 
        overlay = cv2.addWeighted(original_img, 0.6, colored_heatmap, 0.4, 0)

        cv2.putText(
        overlay,
        f"Score: {image_score:.2f} | Status: {status_text}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        text_color,
        2,
        )
        cv2.putText(
            original_img,
            'Original image',
            (10,30),
            cv2.FONT_HERSHEY_COMPLEX,
            0.7,
            (255,0,0),
            2
        )
        cv2.imshow('PatchcCore original image', original_img)
        cv2.imshow("PatchCore Anomaly Detection", overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    
