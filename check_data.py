import torch
from data.pets_dataset import OxfordIIITPetDataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Define the required normalization
transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

dataset = OxfordIIITPetDataset(root_dir="data/oxford-pets", split="trainval", transform=transform)
sample = dataset[0]

print(f"Image shape: {sample['image'].shape}")
print(f"Breed Label (0-36): {sample['label']}")
print(f"Bbox [xc, yc, w, h]: {sample['bbox']}")
print(f"Mask shape: {sample['mask'].shape}")