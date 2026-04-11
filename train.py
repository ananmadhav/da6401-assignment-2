import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import wandb
import albumentations as A
from albumentations.pytorch import ToTensorV2

from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet
from data.pets_dataset import OxfordIIITPetDataset
from losses.iou_loss import iou_loss

DEVICE = torch.device("cuda")
BATCH_SIZE = 16 

def get_loaders():
    tf = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5), # Augmentation helps hit >0.8
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    ds = OxfordIIITPetDataset(root_dir="data/oxford-pets", split="trainval", transform=tf)
    tr_sz = int(0.8 * len(ds))
    tr_ds, val_ds = random_split(ds, [tr_sz, len(ds)-tr_sz])
    return DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0), \
           DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

def train_localization():
    wandb.init(project="dl_assignment_2", name="task_localization_fixed")
    train_loader, _ = get_loaders()
    model = VGG11Localizer().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    for epoch in range(10):
        model.train()
        for batch in train_loader:
            img, bbox = batch["image"].to(DEVICE), batch["bbox"].to(DEVICE)
            optimizer.zero_grad()
            out = model(img)
            loss = F.smooth_l1_loss(out, bbox) # Better for box regression
            loss.backward()
            optimizer.step()
        
        torch.save(model.state_dict(), "checkpoints/localizer.pth")
        print(f"Loc Epoch {epoch} saved.")
    wandb.finish()

def train_segmentation():
    wandb.init(project="dl_assignment_2", name="task_segmentation_polish")
    train_loader, _ = get_loaders()
    model = VGG11UNet(num_classes=3).to(DEVICE)
    
    # Start from your 0.78 weights if you have them
    if os.path.exists("checkpoints/unet.pth"):
        model.load_state_dict(torch.load("checkpoints/unet.pth"))

    # Tiny learning rate for the final 0.8 push
    optimizer = optim.Adam(model.parameters(), lr=1e-5) 
    crit = nn.CrossEntropyLoss()
    
    for epoch in range(5):
        model.train()
        for batch in train_loader:
            img, msk = batch["image"].to(DEVICE), batch["mask"].to(DEVICE).long()
            optimizer.zero_grad()
            out = model(img)
            loss = crit(out, msk) + iou_loss(out, msk)
            loss.backward()
            optimizer.step()
            
        torch.save(model.state_dict(), "checkpoints/unet.pth")
        print(f"Seg Epoch {epoch} saved.")
    wandb.finish()

if __name__ == "__main__":
    os.makedirs("checkpoints", exist_ok=True)
    # Run these to fix the remaining metrics
    train_localization()
    train_segmentation()