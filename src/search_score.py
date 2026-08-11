import torch.nn as nn
import torch
import cv2
import numpy as np
import json



class SearchScore():
    '''
        apply it to the distances matrix to get a heatmap, and a score
    '''
    def __init__(self,threshold,kernel_size=33,device='cuda'):
        self.kernel_size=kernel_size
        self.device = device
        self.kernel = self._get_gaussian_kernel2d(kernel_size, device=self.device)
        self.padding = kernel_size//2 
        self.threshold = threshold
        
 
    def _get_search_scores(self,distances):
        
        interpolated_distance = nn.functional.interpolate(distances , size=(224,224),mode='bilinear',align_corners=False)

        smooth_heatmap = nn.functional.conv2d(interpolated_distance,self.kernel,padding=self.padding)

        heatmap_np = np.power(smooth_heatmap.squeeze().cpu().numpy(),2)
    
        # Normalize heatmap values to [0, 255] range for OpenCV color mapping
        heatmap_norm = ((heatmap_np - heatmap_np.min()) / (heatmap_np.max() - heatmap_np.min() + 1e-8) * 255).astype(np.uint8)

        # 2. Generate colored heatmap -> Shape is (H, W, 3), dtype=uint8
        self.colored_heatmap = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

        self.image_score = torch.max(smooth_heatmap).item()
        self.status_text = "ANOMALY" if self.image_score > self.threshold else "OK" 
        self.text_color = (0, 0, 255) if self.image_score > self.threshold else (0, 255, 0) 

        return self.colored_heatmap, self.image_score, self.status_text,self.text_color

    
    @staticmethod
    def _get_gaussian_kernel2d(kernel_size: int = 33, sigma: float = 4.0, device="cpu") -> torch.Tensor:
        """Generates a normalized 2D Gaussian kernel tensor formatted for F.conv2d [Out, In, H, W]."""
    # Create 1D coordinate vector
        coords = torch.arange(kernel_size, dtype=torch.float32, device=device) - (kernel_size - 1) / 2
    
    # Calculate 1D Gaussian formula
        g1d = torch.exp(- (coords ** 2) / (2 * sigma ** 2))
    
    # Outer product to get 2D kernel
        g2d = torch.outer(g1d, g1d)
    
    # Normalize sum to 1.0 (so total energy/scale doesn't change)
        g2d = g2d / g2d.sum()
    
    # Reshape for Conv2d: [Out_Channels, In_Channels/Groups, Kernel_H, Kernel_W]
        return g2d.unsqueeze(0).unsqueeze(0)
