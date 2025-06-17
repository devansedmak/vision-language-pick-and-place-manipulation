import os
import json
from torch.utils.data import Dataset
from PIL import Image
import torch
from torchvision import transforms
from transformers import BertTokenizer

class PickPlaceDataset(Dataset):
    def __init__(self, data_dir, image_size=224):
        self.data_dir = data_dir
        self.image_size = image_size

        # Get all .png image paths
        self.image_paths = sorted([
            f for f in os.listdir(data_dir)
            if f.endswith('.png')
        ])

        # Image preprocessor
        self.image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

        # Tokenizer
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_filename = self.image_paths[idx]
        image_path = os.path.join(self.data_dir, image_filename)
        json_path = os.path.join(self.data_dir, image_filename.replace('.png', '.json'))

        # Load and process image
        image = Image.open(image_path).convert('RGB')
        image = self.image_transform(image)

        # Load instruction and coordinates
        with open(json_path, 'r') as f:
            ann = json.load(f)

        text = ann['instruction']
        encoding = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=32,
            return_tensors='pt' # returns pytorch tensors (pt)
        )
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0) # model ignore paddings (put to 0)

        pick = torch.tensor(ann['pick'], dtype=torch.float32)
        place = torch.tensor(ann['place'], dtype=torch.float32)
        target = torch.cat([pick, place])  # shape [4]

        return {
            'image': image,                       # [3, 224, 224]
            'input_ids': input_ids,               # [32]
            'attention_mask': attention_mask,     # [32]
            'target': target                      # [4]
        }