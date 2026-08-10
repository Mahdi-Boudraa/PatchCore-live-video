from src.backbone import *
from src.memory_bank import *
from src.image_transformer import ImageTransformer
from src.search_score import *
from src.Visualize import *
from src.datasetloader import MVTecDataset
from src.patchcore import PatchCore


    root_dir = '.\\datasets\\MVTec_AD'

    train_data_carpet = MVTecDataset(root_dir,'carpet','train')
    patchcore_carpet = PatchCore('carpet',device)
    # fitting the model to our data and creating the da
    patchcore_carpet.fit(train_data_carpet,sampling_rate=0.01)