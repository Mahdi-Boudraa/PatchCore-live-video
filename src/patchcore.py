import torch
import torch.nn as nn
from tqdm import tqdm
import os

from src.backbone import Backbone_wide_resnet50
from src.memory_bank import MemoryBank
from src.search_score import SearchScore
from src.image_transformer import ImageTransformer

class PatchCore(nn.Module):
    def __init__(self, category:str='',device='cuda'):
        super().__init__()
        self.device = device
        self.feature_extractor = Backbone_wide_resnet50()
        self.memory_bank = MemoryBank(category,device)
        self.search_score = SearchScore()
        self.category = ''


    def fit(self,train_loader,sampling_rate = 0.01,memory_bank_path='.'):

        self.feature_extractor.eval()
        with torch.no_grad():
            for image in tqdm(train_loader, desc='Extracting features', unit='batch'):
                transformer = ImageTransformer(image, target_size=(224, 224), device=self.device)
                image = transformer.get_frame_tensor()
                image = image.to(self.device)
                patches = self.feature_extractor.forward(image)
                self.memory_bank.add_features(patches)

        self.memory_bank.coreset(sampling_rate)
        print(f'fitting completed successfully.{self.memory_bank.features_list}')
        torch.save(self.memory_bank.memory_bank,f'{memory_bank_path}\\memory_bank_{self.memory_bank.category}.pt')
        print(f'Memory bank saved in: {os.getcwd()}')



    def predict(self, input_image,memory_bank_path=None):
        transformer = ImageTransformer(input_image, target_size=(224, 224), device=self.device)
        frame_tensor = transformer.get_frame_tensor()
        
        if memory_bank_path is not None:
            self.memory_bank.memory_bank = torch.load(memory_bank_path,map_location=torch.device('cuda'))
        self.feature_extractor.eval()
        with torch.no_grad():
            query_patches = self.feature_extractor.forward(frame_tensor)
            min_distances = self.memory_bank.search(query_patches)
            colored_heatmap, image_score, status_text, text_color = self.search_score._get_search_scores(min_distances)

        return colored_heatmap, image_score, status_text, text_color
