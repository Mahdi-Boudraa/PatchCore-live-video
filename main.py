from src.backbone import *
from src.memory_bank import *

if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f'running test on device: {device}')

    feature_extractor = Backbone_wide_resnet50().to(device)

    dummy_input = torch.randn(1,3,224,224).to(device)

    with torch.no_grad():
        patches = feature_extractor(dummy_input)

    print(f' Output Patch Embeddings shape: {patches.shape}')

    memory_bank = MemoryBank(device)

    memory_bank.add_features(patches)
    memory_bank.coreset(0.01)

    querry = torch.randn((784,1536)).to(device)
    
    min_dist = memory_bank.search(querry)
    print(f'torch output shape: {min_dist.shape}')