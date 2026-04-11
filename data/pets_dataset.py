import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import xml.etree.ElementTree as ET

class OxfordIIITPetDataset(Dataset):
    def __init__(self, root_dir, split="trainval", transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Load the split file (trainval.txt or test.txt)
        split_file = os.path.join(root_dir, "annotations", f"{split}.txt")
        with open(split_file, "r") as f:
            lines = f.readlines()
        
        # Filter: Only keep images that have an XML file for Task 2
        self.data = []
        for line in lines:
            parts = line.split()
            if not parts: continue
            img_name = parts[0]
            xml_path = os.path.join(self.root_dir, "annotations", "xmls", f"{img_name}.xml")
            if os.path.exists(xml_path):
                self.data.append(parts)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, class_id, _, _ = self.data[idx]
        
        # 1. Load Image
        img_path = os.path.join(self.root_dir, "images", f"{img_name}.jpg")
        image = np.array(Image.open(img_path).convert("RGB"))

        # 2. Load Bbox (Pixel Space)
        xml_path = os.path.join(self.root_dir, "annotations", "xmls", f"{img_name}.xml")
        tree = ET.parse(xml_path)
        root = tree.getroot()
        bbox_obj = root.find("object").find("bndbox")
        xmin, ymin = float(bbox_obj.find("xmin").text), float(bbox_obj.find("ymin").text)
        xmax, ymax = float(bbox_obj.find("xmax").text), float(bbox_obj.find("ymax").text)
        
        w, h = xmax - xmin, ymax - ymin
        bbox = torch.tensor([xmin + w/2, ymin + h/2, w, h], dtype=torch.float32)

        # 3. Load Breed Label (0-36)
        breed_label = int(class_id) - 1

        # 4. Load Segmentation Mask
        mask_path = os.path.join(self.root_dir, "annotations", "trimaps", f"{img_name}.png")
        mask = (np.array(Image.open(mask_path)) - 1).astype(np.int64)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]

        return {"image": image, "label": breed_label, "bbox": bbox, "mask": mask}