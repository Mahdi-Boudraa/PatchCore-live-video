import torch
from src.patchcore import PatchCore
from src.train import train_patchcore
from src.test import evaluate_patchcore

if __name__ == '__main__':
    memory_banks_path= '.\\memory_banks'
    dataset_path = '.\\datasets\\MVTec_AD'
    category = 'carpet'

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f'running test on device: {device}')


    patchcore_carpet = PatchCore(category,device)

    ### uncomment this to rebuild the memory bank
    # patchcore_carpet = train_patchcore(patchcore_carpet,dataset_path,sampling_rate=0.01,memory_bank_path='.')


    images,heatmaps,scores,y_true = evaluate_patchcore(patchcore_carpet,category=category,memory_banks=memory_banks_path,load_memory_bank=True)
