import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import xml.etree.ElementTree as ET
import albumentations as A
from albumentations.pytorch import ToTensorV2

class OxfordIIITPetDataset(Dataset):
    def __init__(self, root_dir, split="trainval", transform=None):

        self.root_dir = root_dir
        self.transform = transform
        
        split_file = os.path.join(root_dir, "annotations", f"{split}.txt")
        with open(split_file, "r") as f:
            lines = f.readlines()

            self.data = [line.split() for line in lines]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, class_id, _, _ = self.data[idx]
      
        img_path = os.path.join(self.root_dir, "images", f"{img_name}.jpg")
        image = np.array(Image.open(img_path).convert("RGB"))

    
        xml_path = os.path.join(self.root_dir, "annotations", "xmls", f"{img_name}.xml")
        tree = ET.parse(xml_path)
        root = tree.getroot()
        bbox_obj = root.find("object").find("bndbox")
        
        xmin = float(bbox_obj.find("xmin").text)
        ymin = float(bbox_obj.find("ymin").text)
        xmax = float(bbox_obj.find("xmax").text)
        ymax = float(bbox_obj.find("ymax").text)
        
        w = xmax - xmin
        h = ymax - ymin
        xc = xmin + w / 2
        yc = ymin + h / 2
        bbox = torch.tensor([xc, yc, w, h], dtype=torch.float32)

        breed_label = int(class_id) - 1

        mask_path = os.path.join(self.root_dir, "annotations", "trimaps", f"{img_name}.png")
        mask = np.array(Image.open(mask_path)) 
        mask = (mask - 1).astype(np.int64)

       
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return {
            "image": image,
            "label": breed_label,
            "bbox": bbox,
            "mask": mask
        }