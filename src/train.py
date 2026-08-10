from .datasetloader import MVTecDataset
from .patchcore import PatchCore

def train_patchcore(patchcore:PatchCore,dataset_path:str='.\\datasets\\MVTec_AD',sampling_rate=0.01,memory_bank_path:str='.\\memory_banks'):
    root_dir = dataset_path

    train_data = MVTecDataset(root_dir,patchcore.category,'train')
    patchcore_ = patchcore
    # fitting the model to our data and creating the da
    patchcore_.fit(train_data,sampling_rate,memory_bank_path)

    return patchcore