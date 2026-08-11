import torch
from src.patchcore import PatchCore
from src.save_images import Visualizer
from src.train import train_patchcore
from src.test import evaluate_patchcore

if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f'running test on device: {device}')

    dataset_path = '.\\datasets\\MVTec_AD'

    category = 'toothbrush'

    patchcore_toothbrush = PatchCore(category,device)
    # patchcore_carpet = train_patchcore(patchcore_carpet,dataset_path,sampling_rate=0.01,memory_bank_path='.\\memory_banks')

    memory_banks = '.\\memory_banks'
    
    patchcore_toothbrush.load_memory_bank(memory_banks,category)

    img = 'C:\\Users\\test\\Documents\\Python_CV\\PatchCore\\datasets\\MVTec_AD\\toothbrush\\test\\defective\\005.png'

    colored_heatmap, image_score, status_text, text_color = patchcore_toothbrush.predict(path=img,from_path=True)

    print(image_score,status_text)


    # images,heatmaps,scores,y_true = evaluate_patchcore(patchcore_carpet,category)

    # viz = Visualizer()
    # viz.save_portfolio_images(images,heatmaps,scores,y_true,category=category,threshold=26.59)