import torch
from tqdm import tqdm
import os

class MemoryBank:

    def __init__(self, category:str='', device="cuda"):
        self.device = device
        self.features_list = []
        self.category = category
        self.memory_bank = None
        if os.path.exists('.\\memory_bank.pt'):
            os.remove('.\\memory_bank.pt')

    def add_features(self, features: torch.Tensor):
        # 1. Store incoming batches in a Python list (avoids GPU fragmentation)
        # 2. Detach features so PyTorch drops the computation graph
        self.features_list.append(features.detach().to(self.device))

    def _build_bank(self):
        """Concatenates all batch tensors into a single GPU tensor once."""
        if self.memory_bank is None and self.features_list:
            self.memory_bank = torch.cat(self.features_list, dim=0)
            self.features_list = []  # Clear list to free references

    def coreset(self, size_ratio):
        self._build_bank()
        if self.memory_bank is None or self.memory_bank.shape[0] == 0:
            return

        n_samples = int(self.memory_bank.shape[0] * size_ratio)

        # Precompute squared norms for memory bank vectors: ||x||^2
        # Shape: (N,) -> Uses minimal memory
        bank_norms_sq = torch.sum(self.memory_bank**2, dim=1)

        # Pick random first point
        selected_idx = [
            torch.randint(0, self.memory_bank.shape[0], (1,)).item()
        ]

        # Calculate initial squared Euclidean distances using: ||a-b||^2 = ||a||^2 + ||b||^2 - 2<a,b>
        last_selected = self.memory_bank[selected_idx[0]]
        last_norm_sq = torch.sum(last_selected**2)

        # Matrix-vector multiplication (N, D) @ (D,) -> (N,)
        dot_product = torch.mv(self.memory_bank, last_selected)
        min_distances_sq = bank_norms_sq + last_norm_sq - 2 * dot_product
        min_distances_sq = torch.clamp(
            min_distances_sq, min=0.0
        )  # Guard against precision errors

        # Greedy K-Center Selection Loop
        for _ in tqdm(range(1, n_samples),desc='building coreset', unit='sample'):
            farthest_idx = torch.argmax(min_distances_sq).item()
            selected_idx.append(farthest_idx)

            new_selected = self.memory_bank[farthest_idx]
            new_norm_sq = torch.sum(new_selected**2)

            dot_product = torch.mv(self.memory_bank, new_selected)
            dist_to_new_sq = torch.clamp(
                bank_norms_sq + new_norm_sq - 2 * dot_product, min=0.0
            )

            min_distances_sq = torch.minimum(min_distances_sq, dist_to_new_sq)

        # Keep only selected coreset features
        self.memory_bank = self.memory_bank[selected_idx]
        
    def search(self, query_patches):
        self._build_bank()

        # Ensure query_patches are on GPU
        query_patches = query_patches.to(self.device)

        # Calculate pairwise distance on GPU
        diff_matrix = torch.cdist(query_patches, self.memory_bank)
        min_dist, _ = torch.min(diff_matrix, dim=1)

        return min_dist.reshape(1, 1, 28, 28)
    
    def _get_memory_bank(self):
        return self.memory_bank