import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import xml.etree.ElementTree as ET

class OxfordIIITPetDataset(Dataset):
    def __init__(self, root_dir, split="trainval", transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        split_file = os.path.join(root_dir, "annotations", f"{split}.txt")
        with open(split_file, "r") as f:
            self.image_names = [line.split()[0] for line in f]

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        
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
        bbox = np.array([xc, yc, w, h], dtype=np.float32)

        label = int(root.find("object").find("name").text == "dog") 

  
        mask_path = os.path.join(self.root_dir, "annotations", "trimaps", f"{img_name}.png")
        mask = np.array(Image.open(mask_path)) 
        mask = mask - 1 

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return {
            "image": image,
            "label": label,
            "bbox": torch.tensor(bbox),
            "mask": mask.long()
        }