import torch


class MemoryBank:

    def __init__(self, device="cuda"):
        self.device = device
        self.memory_bank = None

    def add_features(self,features: torch.Tensor):
        if self.memory_bank is None:
            self.memory_bank = features.to(self.device)
        else:
            self.memory_bank = torch.cat(self.memory_bank,features.to(self.device),dim=0)

    def coreset(self, size_ratio):

        n_samples = int(self.memory_bank.shape[0]*size_ratio)
        def dist(base, feature):
            return torch.linalg.norm(base - feature,dim=1)
        
        selected_idx = [torch.randint(0,self.memory_bank.shape[0],(1,)).item()]
        min_distances = dist(self.memory_bank,self.memory_bank[selected_idx[0]])

        for _ in range(1,n_samples):
            farthest_idx = torch.argmax(min_distances).item()
            selected_idx.append(farthest_idx)


            distance_to_new = dist(self.memory_bank, self.memory_bank[farthest_idx])
            min_distances = torch.minimum(min_distances,distance_to_new)

        self.memory_bank = self.memory_bank[selected_idx]
        print(f'memory bank compressed  to {len(self.memory_bank)} ')

    def search(self, query_patches):
        diff_matrix = torch.cdist(query_patches,self.memory_bank)
        min_dist, _= torch.min(diff_matrix,dim=1)

        return min_dist.reshape(1,1,28,28)
