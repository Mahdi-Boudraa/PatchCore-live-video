import torch
import numpy as np
import cv2

class InputTransform():
    def __init__(self,image_frame):
        self.original_bgr_frame = image_frame

    def _get_transformed_frame(self):
        original_bgr_frame = self.original_bgr_frame
        if isinstance(original_bgr_frame, torch.Tensor):
            original_bgr_frame = original_bgr_frame.squeeze().cpu().numpy()

# Ensure 2D/3D structure [cite: 4]
        if original_bgr_frame.ndim == 4:
            original_bgr_frame = original_bgr_frame.squeeze() # Remove batch/channel singletons 

        if original_bgr_frame.ndim == 3 and original_bgr_frame.shape[0] in [1, 3]:
    # Convert CHW -> HWC
            original_bgr_frame = np.transpose(original_bgr_frame, (1, 2, 0))

# Normalize frame to uint8 [0, 255] if float
        if original_bgr_frame.dtype != np.uint8:
            original_bgr_frame = (
            (original_bgr_frame - original_bgr_frame.min()) / 
            (original_bgr_frame.max() - original_bgr_frame.min() + 1e-8) * 255
                ).astype(np.uint8)

# Convert grayscale to 3-channel BGR if necessary 
        if original_bgr_frame.ndim == 2 or original_bgr_frame.shape[2] == 1:
            original_bgr_frame = cv2.cvtColor(original_bgr_frame, cv2.COLOR_GRAY2BGR)

# 4. Resize original frame using explicit (width, height)
        self.resized_original = cv2.resize(original_bgr_frame, (224, 224))

        return self.resized_original
