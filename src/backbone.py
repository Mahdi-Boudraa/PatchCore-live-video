import torch
import torch.nn as nn
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights
from torchinfo import summary


class Backbone_wide_resnet50(nn.Module):
    """
    features extractor from images using wide_resnet50_2
    """
    def __init__(self,device='cuda'):
        super().__init__()
        self.device = device
        weights = Wide_ResNet50_2_Weights.DEFAULT
        if weights is not None:
            self.model = wide_resnet50_2(weights= weights).to(self.device)
        else:
            raise ImportError('Error importing model weights')

        #Freeze backbone weights
        for param in self.model.parameters():
            param.requires_grad = False


        #for storing extracted features from model directly (from hooks)
        self.extracted_features={}

        #holds handels intel they get deleted at the end
        self.handels=[]

        self._setup_hooks()

        self.avg_pool = nn.AvgPool2d(kernel_size=3,stride=1,padding=1)




    def _get_hook(self, layer):
        def hook_fn(module, input, output):
            self.extracted_features[layer] = output
        return hook_fn

    def _setup_hooks(self):
        self.handels.append(self.model.layer2.register_forward_hook(hook=self._get_hook("layer2")))
        self.handels.append(self.model.layer3.register_forward_hook(hook=self._get_hook("layer3")))



    def remove_hooks(self):
        for handle in self.handels:
            handle.remove()

    def features_concatination(self, input_layer, target_layer):
        interpolated_layer = nn.functional.interpolate(
            input_layer,
            size=target_layer.shape[2:],
            mode='bilinear',
            align_corners=False # preserves the scale factor uniformly across pixels rather than pinning corner pixels
        )
        
        aggregated_features = torch.cat([target_layer,interpolated_layer],dim=1)

        smoothed_features = self.avg_pool(aggregated_features)

        return smoothed_features

    def forward(self,x):
        self.model.eval()
        self.extracted_features.clear()
        with torch.no_grad():
            _ = self.model(x)
        features_layer2 = self.extracted_features['layer2'].to(self.device)
        features_layer3 = self.extracted_features['layer3'].to(self.device) 
        concatenated = self.features_concatination(features_layer3,features_layer2)
        features_permuted = concatenated.permute(0,2,3,1) # change layout to BHWC; required by reshape

        patch_vectores = features_permuted.reshape(-1,features_permuted.shape[3])# features_permuted.shape[3]: number of channels
        #output shape: torch.Size([784, 1536]) : 784 is the number of patches(featuers), 1536 is embedding of each feature (vector)

        return patch_vectores