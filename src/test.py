import torch
from tqdm import tqdm
from .patchcore import PatchCore
from .datasetloader import MVTecDataset
from .image_transformer import ImageTransformer
from sklearn.metrics import roc_auc_score
import os

def evaluate_patchcore(patchcore:PatchCore,category,dataset_path:str='.\\datasets\\MVTec_AD',load_memory_bank=False,memory_banks:str=None):
    if load_memory_bank:
        path_to_file = os.path.join(memory_banks,f'memory_bank_{category}.pt')
        patchcore.memory_bank.memory_bank = torch.load(path_to_file,map_location=torch.device('cuda'))

    y_true = []
    images = []
    heatmaps= []
    scores = []

    #first we do the good ones:
    print('evaluating the good dataset ...')
    good_dataset = MVTecDataset(dataset_path,category,'good')

    for img in tqdm(good_dataset,desc= 'evaluating good dataset'):
        images.append(img)
        image_transformer = ImageTransformer(img,target_size=(244,244))
        img = image_transformer.get_frame_tensor()
        heatmap, score ,_,_ = patchcore.predict(img)
        heatmaps.append(heatmap)
        scores.append(score)
        y_true.append(0)

    print('evaluating the Anomalous dataset ...')
    anomalous_dataset = MVTecDataset(dataset_path,category,'anomalous')

    for img in tqdm(anomalous_dataset,desc= 'evaluating anomalous dataset'):
        images.append(img)
        image_transformer = ImageTransformer(img,target_size=(244,244))
        img = image_transformer.get_frame_tensor()
        heatmap, score ,_,_ = patchcore.predict(img)
        heatmaps.append(heatmap)
        scores.append(score)
        y_true.append(1)

    image_auroc = roc_auc_score(y_true, scores)
    
    print("\n" + "="*50)
    print("      PATCHCORE EVALUATION SUMMARY")
    print("="*50)
    print(f"Total Test Samples : {len(y_true)}")
    print(f"Normal Samples     : {y_true.count(0)}")
    print(f"Anomalous Samples  : {y_true.count(1)}")
    print(f"Image-Level AUROC  : {image_auroc * 100:.2f}%")
    print("="*50)


    return images,heatmaps,scores,y_true
    