import cv2
import numpy as np
import torch


class ImageTransformer:

    def __init__(self, original_bgr_frame, target_size=(224, 224), device="cuda"):
        self.original_bgr_frame = original_bgr_frame
        self.target_size = target_size
        self.device = device

    def get_resized_bgr(self):
        """Preprocesses the input frame/tensor and returns a resized BGR NumPy array

        (uint8, HWC format).
        """
        original_bgr_frame = self.original_bgr_frame

        # 1. Convert PyTorch Tensor to NumPy if needed
        if isinstance(original_bgr_frame, torch.Tensor):
            original_bgr_frame = original_bgr_frame.squeeze().cpu().numpy()

        # 2. Handle 4D arrays (squeeze singletons)
        if original_bgr_frame.ndim == 4:
            original_bgr_frame = original_bgr_frame.squeeze()

        # 3. Handle CHW -> HWC conversion
        if original_bgr_frame.ndim == 3 and original_bgr_frame.shape[0] in [
            1,
            3,
        ]:
            original_bgr_frame = np.transpose(original_bgr_frame, (1, 2, 0))

        # 4. Normalize frame to uint8 [0, 255] if float
        if original_bgr_frame.dtype != np.uint8:
            original_bgr_frame = (
                (original_bgr_frame - original_bgr_frame.min())
                / (original_bgr_frame.max() - original_bgr_frame.min() + 1e-8)
                * 255
            ).astype(np.uint8)

        # 5. Convert grayscale to 3-channel BGR
        if (
            original_bgr_frame.ndim == 2
            or original_bgr_frame.shape[2] == 1
        ):
            original_bgr_frame = cv2.cvtColor(
                original_bgr_frame, cv2.COLOR_GRAY2BGR
            )

        # 6. Resize original BGR frame (useful for Visualization/Overlay)
        resized_bgr = cv2.resize(original_bgr_frame, self.target_size)

        return resized_bgr

    def get_frame_tensor(self):
        """Converts the resized BGR NumPy image into a normalized PyTorch tensor

        (1, 3, H, W) ready for backbone model inference.
        """
        # Obtain the clean resized BGR frame
        resized_bgr = self.get_resized_bgr()

        # -----------------------------------------------------------------
        # PYTORCH BACKBONE PREPARATION (BGR -> RGB -> Tensor NCHW)
        # -----------------------------------------------------------------

        # Convert BGR (OpenCV) to RGB (PyTorch backbone standard)
        rgb_frame = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

        # Convert HWC uint8 -> CHW float32 tensor [0.0, 1.0]
        tensor = torch.from_numpy(rgb_frame).permute(2, 0, 1).float() / 255.0

        # Apply ImageNet mean and std normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std

        # Add batch dimension -> Shape becomes (1, 3, H, W)
        frame_tensor = tensor.unsqueeze(0).to(self.device)

        return frame_tensor