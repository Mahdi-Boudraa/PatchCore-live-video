import os
import cv2
import numpy as np


class Visualizer:

    def save_portfolio_images(
        self,
        images,
        heatmaps,
        scores,
        y_true,
        category,
        output_dir=".\\results",
        threshold=19,
    ):
        """
        Iterates over evaluation batches/lists and saves side-by-side comparison images.

        Args:
            images (list/array): List of original input images (NumPy arrays).
            heatmaps (list/array): List of generated color heatmaps (NumPy arrays).
            scores (list/array): List of anomaly numerical scores.
            y_true (list/array): Ground truth labels (0 for Good/Normal, 1 for Anomaly).
            output_dir (str): Directory where images will be saved.
            threshold (float, optional): Anomaly decision threshold. If set, determines status text/color.
        """
        if category is not None:
            output_dir = os.path.join(output_dir,category)

        os.makedirs(output_dir, exist_ok=True)


        for i, (orig_img, heatmap, score, label) in enumerate(
            zip(images, heatmaps, scores, y_true)
        ):
            # 1. Convert PyTorch Tensors to NumPy if needed
            if hasattr(orig_img, "cpu"):
                orig_img = orig_img.squeeze().cpu().numpy()
            if hasattr(heatmap, "cpu"):
                heatmap = heatmap.squeeze().cpu().numpy()
            if hasattr(score, "item"):
                score = score.item()
            if hasattr(label, "item"):
                label = label.item()

            # Ensure channel ordering/dimension adjustments (CHW -> HWC)
            if orig_img.ndim == 3 and orig_img.shape[0] in [1, 3]:
                orig_img = np.transpose(orig_img, (1, 2, 0))

            # 2. Ensure matching dimensions before stacking
            if orig_img.shape[:2] != heatmap.shape[:2]:
                heatmap = cv2.resize(
                    heatmap, (orig_img.shape[1], orig_img.shape[0])
                )

            # Ensure 3 channels for cv2 blending
            if orig_img.dtype != np.uint8:
                orig_img = (orig_img * 255).astype(np.uint8) if orig_img.max() <= 1.0 else orig_img.astype(np.uint8)


            # 3. Create blended overlay
            img_left = orig_img.copy()
            overlay_right = cv2.addWeighted(
                orig_img, 0.6, heatmap, 0.4, 0
            )

            # Determine status text and color based on ground truth or threshold
            gt_label_str = "ANOMALY" if label == 1 else "GOOD"
            if threshold is not None:
                is_anomaly = score > threshold
                status_text = f"Pred: {'ANOMALY' if is_anomaly else 'OK'} | GT: {gt_label_str}"
                text_color = (0, 0, 255) if is_anomaly else (0, 255, 0)  # Red for Anomaly, Green for OK
            else:
                status_text = f"GT: {gt_label_str}"
                text_color = (0, 0, 255) if label == 1 else (0, 255, 0)

            # 4. Add HUD Annotations
            cv2.putText(
                img_left,
                "Original Frame",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                overlay_right,
                f"Score: {score:.2f} | {status_text}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                text_color,
                2,
            )

            # 5. Side-by-Side Stacking (Horizontal)
            comparison_view = np.hstack((img_left, overlay_right))
            save_path = os.path.join(output_dir, f"sample_{i:04d}_{gt_label_str}_pred_{str(not is_anomaly)}_.png")
            cv2.imwrite(save_path, comparison_view)

        print(f"Successfully saved {len(images)} portfolio visualizations to: {output_dir}")