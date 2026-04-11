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

# --- SHARED CONFIG ---
DEVICE = torch.device("cuda")
BATCH_SIZE = 16 
EPOCHS = 5      

def get_loaders():
    tf = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    ds = OxfordIIITPetDataset(root_dir="data/oxford-pets", split="trainval", transform=tf)
    tr_sz = int(0.8 * len(ds))
    tr_ds, val_ds = random_split(ds, [tr_sz, len(ds)-tr_sz])
    return DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0), \
           DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# --- TASK 1: CLASSIFICATION ---
def train_classification():
    wandb.init(project="dl_assignment_2", name="task_classification")
    train_loader, _ = get_loaders()
    model = VGG11Classifier(num_classes=37, dropout_p=0.5).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()
    
    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            img, lbl = batch["image"].to(DEVICE), batch["label"].to(DEVICE).long() # Added .long()
            opt.zero_grad(); out = model(img); loss = crit(out, lbl); loss.backward(); opt.step()
        torch.save(model.state_dict(), "checkpoints/classifier.pth")
        print(f"Classification Epoch {epoch} saved.")
    wandb.finish()

# --- TASK 2: LOCALIZATION ---
def train_localization():
    wandb.init(project="dl_assignment_2", name="task_localization")
    train_loader, _ = get_loaders()
    model = VGG11Localizer().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-4)
    
    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            img, bbox = batch["image"].to(DEVICE), batch["bbox"].to(DEVICE)
            opt.zero_grad(); out = model(img); loss = F.smooth_l1_loss(out, bbox); loss.backward(); opt.step()
        torch.save(model.state_dict(), "checkpoints/localizer.pth")
        print(f"Localization Epoch {epoch} saved.")
    wandb.finish()

# --- TASK 3: SEGMENTATION ---
def train_segmentation():
    wandb.init(project="dl_assignment_2", name="task_segmentation")
    train_loader, _ = get_loaders()
    model = VGG11UNet(num_classes=3).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()
    
    for epoch in range(EPOCHS):
        model.train()
        for i, batch in enumerate(train_loader):
            img = batch["image"].to(DEVICE)
            msk = batch["mask"].to(DEVICE).long() # FIX APPLIED HERE
            
            opt.zero_grad()
            out = model(img)
            
            loss_ce = crit(out, msk)
            loss_iou = iou_loss(out, msk)
            loss = loss_ce + loss_iou
            
            loss.backward()
            opt.step()
            
        torch.save(model.state_dict(), "checkpoints/seg_finetune.pth")
        print(f"Segmentation Epoch {epoch} saved.")
    wandb.finish()

if __name__ == "__main__":
    os.makedirs("checkpoints", exist_ok=True)
    
    # Since Classification and Localization are already done, you can keep them commented out
    # print("--- STARTING CLASSIFICATION ---")
    # train_classification()
    
    # print("--- STARTING LOCALIZATION ---")
    # train_localization()
    
    print("--- STARTING SEGMENTATION ---")
    train_segmentation()