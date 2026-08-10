import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torch.utils.data import DataLoader

class MVTecDataset(Dataset):
    def __init__(self, root_dir, category, split='train'):
        self.split_dir = os.path.join(root_dir, category)
        self.image_paths = []
        
        if split == "train":
            # Training set only uses normal images ('good')
            good_dir = os.path.join(self.split_dir,'train', "good")
            for fname in sorted(os.listdir(good_dir)):
                if fname.lower().endswith(('.png','.jpg','.jpeg')):
                    self.image_paths.append(os.path.join(good_dir, fname))

        elif split == 'anomalous':
            test_dir = os.path.join(self.split_dir,'test')
            # print(f'test dir:{test_dir}')
            for subfoler in sorted(os.listdir(test_dir)):
                # print(f'subfoler : {subfoler}')
                if subfoler != 'good':
                    subfoler = os.path.join(test_dir,subfoler)
                    # print(f'subfoler joined: {subfoler}')
                    for fname in sorted(os.listdir(subfoler)):
                        # print(f'fname : {fname}')
                        if fname.lower().endswith(('.png','.jpg','.jpeg')):
                            self.image_paths.append(os.path.join(subfoler,fname))

        else:
            good_dir = os.path.join(self.split_dir,'test','good')
            for fname in sorted(os.listdir(good_dir)):
                if fname.lower().endswith(('.png','.jpg','.jpeg')):
                    self.image_paths.append(os.path.join(good_dir,fname))




    

            
                    
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        return self.transform(image)
