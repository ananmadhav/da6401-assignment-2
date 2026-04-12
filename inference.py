import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
import wandb
from model import MultiTaskModel 

def run_inference(image_paths, model_path, device='cuda'):
    wandb.init(project="da6401-assignment2", name="inference_showcase") 

    # 2. Load Model
    model = MultiTaskModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval() 

   
    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    results_images = []

    for img_path in image_paths:

        orig_image = cv2.imread(img_path)
        orig_image = cv2.cvtColor(orig_image, cv2.COLOR_BGR2RGB)
        h, w, _ = orig_image.shape
        
        input_tensor = transform(image=orig_image)["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            cls_logits, bbox_pred, seg_logits = model(input_tensor) # 


        pred_class = torch.argmax(cls_logits, dim=1).item()

     
        bx, by, bw, bh = bbox_pred[0].cpu().numpy()
        x1 = int((bx - bw/2) * w)
        y1 = int((by - bh/2) * h)
        x2 = int((bx + bw/2) * w)
        y2 = int((by + bh/2) * h)

  
        seg_mask = torch.argmax(seg_logits, dim=1).squeeze(0).cpu().numpy()
        seg_mask_resized = cv2.resize(seg_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.imshow(orig_image)
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, color='red', linewidth=2)
        plt.gca().add_patch(rect)
        plt.title(f"Class: {pred_class} | Detection")
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.imshow(seg_mask_resized, cmap='jet')
        plt.title("Predicted Mask")
        plt.axis('off')

        wandb.log({f"In-the-Wild/{img_path}": wandb.Image(plt)})
        plt.show()

if __name__ == "__main__":
   
    internet_images = ["dog1.jpg", "cat1.jpg", "pet1.jpg"] 
    run_inference(internet_images, "best_model.pth")