import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import wandb
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os

from models.classification import VGG11Classifier
from data.pets_dataset import OxfordIIITPetDataset

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for i, batch in enumerate(loader):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        if i % 10 == 0:
            wandb.log({"batch_loss": loss.item()})
            
    return total_loss / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item()
            correct += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(loader), 100 * correct / (len(loader.dataset))

def run_experiment(p_value, device, train_loader, val_loader):
    wandb.init(project="dl_assignment_2", name=f"dropout_{p_value}", config={"p": p_value})
    
    model = VGG11Classifier(num_classes=37, dropout_p=p_value).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    # Check if GPU is actually being used
    print(f"--- Starting Experiment p={p_value} on {device} ---")
    
    for epoch in range(5): # Doing 5 epochs to see the trend
        t_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        v_loss, v_acc = validate(model, val_loader, criterion, device)
        
        wandb.log({"epoch": epoch, "train_loss": t_loss, "val_loss": v_loss, "val_acc": v_acc})
        print(f"Epoch {epoch}: Train Loss: {t_loss:.4f} | Val Acc: {v_acc:.2f}%")

    wandb.finish()

if __name__ == "__main__":
    # FORCE CUDA
    device = torch.device("cuda")
    
    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    ds = OxfordIIITPetDataset(root_dir="data/oxford-pets", split="trainval", transform=transform)
    train_ds, val_ds = random_split(ds, [int(0.8*len(ds)), len(ds)-int(0.8*len(ds))])
    
    # num_workers=0 is MANDATORY for speed in WSL if you have I/O issues
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    for p in [0.0, 0.2, 0.5]:
        run_experiment(p, device, train_loader, val_loader)