import torch
import torch.nn as nn
from tqdm import tqdm

from src.backbone import Backbone_wide_resnet50
from src.memory_bank import MemoryBank
from src.search_score import SearchScore

class PatchCore(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        self.feature_extractor = Backbone_wide_resnet50()
        self.memory_bank = MemoryBank(device)
        self.search_score = SearchScore()


    def fit(self,train_loader,sampling_rate = 0.01):

        self.feature_extractor.eval()
        with torch.no_grad():
            for image in tqdm(train_loader, desc='Extracting features', unit='batch'):
                image = image.to(self.device)
                patches = self.feature_extractor.forward(image)
                self.memory_bank.add_features(patches)

        self.memory_bank.coreset(sampling_rate)
        print(f'fitting completed successfully.{self.memory_bank.features_list}')



    def predict(self, frame_tensor):
        self.feature_extractor.evla()
        with torch.no_grad():
            query_patches = self.feature_extractor.forward(frame_tensor)
            min_distances = self.memory_bank.search(query_patches)
            colored_heatmap, image_score, status_text, text_color = self.search_score._get_search_scores(min_distances)

        return colored_heatmap, image_score, status_text, text_color
