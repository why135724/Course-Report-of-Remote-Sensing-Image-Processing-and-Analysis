# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import segmentation_models_pytorch as smp
import os
import re
import random

seed = 1  # set random seed
# CUDA_VISIBLE_DEVICES=3 python -u MI2_EEGNET_CROSS_EA.py
# nohup bash -c "CUDA_VISIBLE_DEVICES=3 python -u MI2_EEGNET_CROSS_EA.py" > MI2_EEGNET_CROSS_EA.log 2>&1 &

print(f"Seed:{seed} GPU:{os.environ.get('CUDA_VISIBLE_DEVICES', 'Not Set')}")


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


set_random_seed(seed)


# ----------------------------
# RLE encode / decode
# ----------------------------
def rle_encode(im):
    pixels = im.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)


def rle_decode(mask_rle, shape=(512, 512)):
    if pd.isna(mask_rle) or not isinstance(mask_rle, str) or mask_rle.strip() == '':
        return np.zeros(shape, dtype=np.uint8)

    mask_rle = re.sub(r'\t+', ' ', mask_rle.strip())

    s = mask_rle.split()
    try:
        starts, lengths = [np.asarray(x, dtype=int) for x in (s[0:][::2], s[1:][::2])]
        starts -= 1
        ends = starts + lengths
        img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
        for lo, hi in zip(starts, ends):
            img[lo:hi] = 1
        return img.reshape(shape, order='F')
    except Exception as e:
        print(f"Error decoding RLE: {e}")
        return np.zeros(shape, dtype=np.uint8)


# ----------------------------
# Dataset
# ----------------------------
class BuildingDataset(Dataset):
    def __init__(self, df, img_dir, transform=None, mode='train'):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform
        self.mode = mode
        self.df['name'] = self.df['name'].apply(lambda x: re.sub(r'\t+', '', str(x).strip()))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        filename = self.df.iloc[idx, 0]
        if not filename.lower().endswith(('.jpg', '.jpeg')):
            filename += '.jpg'

        img_path = os.path.join(self.img_dir, filename)

        if not os.path.exists(img_path):
            img_dir_files = os.listdir(self.img_dir)
            matched_files = [f for f in img_dir_files if f.lower() == filename.lower()]

            if matched_files:
                img_path = os.path.join(self.img_dir, matched_files[0])
                print(f"Fix filename case: {filename} -> {matched_files[0]}")
            else:
                print(f"File not found: {img_path}")
                image = np.zeros((512, 512, 3), dtype=np.uint8)
                if self.mode in ['train', 'val']:
                    mask = np.zeros((512, 512), dtype=np.float32)
                    if self.transform:
                        aug = self.transform(image=image, mask=mask)
                        return aug['image'], aug['mask']
                    return image, mask
                else:
                    if self.transform:
                        aug = self.transform(image=image)
                        return aug['image']
                    return image

        image = cv2.imread(img_path)
        if image is None:
            print(f"Failed to read image: {img_path}")
            image = np.zeros((512, 512, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.mode in ['train', 'val']:
            mask = rle_decode(self.df.iloc[idx, 1], shape=image.shape[:2]).astype(np.float32)
            if self.transform:
                aug = self.transform(image=image, mask=mask)
                return aug['image'], aug['mask']
            return image, mask
        else:
            if self.transform:
                aug = self.transform(image=image)
                return aug['image']
            return image


# ----------------------------
# Transforms
# ----------------------------
def get_train_transform():
    return A.Compose([
        A.Resize(384, 384),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_val_transform():
    return A.Compose([
        A.Resize(384, 384),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


# ----------------------------
# Metrics
# ----------------------------
def dice_coeff(pred, target, smooth=1e-6):
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


# ----------------------------
# Training with early stopping
# ----------------------------
def train_model(model, train_loader, val_loader, optimizer, criterion, device,
                num_epochs=15, patience=5):
    best_val_dice = 0.0
    best_epoch = 0
    history = {'train_loss': [], 'val_dice': []}
    no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, (images, masks) in enumerate(
                tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} Training")
        ):
            images = images.to(device)
            masks = masks.to(device).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            if batch_idx % 100 == 0:
                print(f"Batch {batch_idx} Loss: {loss.item():.4f}")

        epoch_loss = running_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_loss)

        # Validation
        model.eval()
        val_dice = 0.0
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc="Validating"):
                images = images.to(device)
                masks = masks.to(device).unsqueeze(1)
                outputs = model(images)
                preds = torch.sigmoid(outputs) > 0.5
                val_dice += dice_coeff(preds.float(), masks).item()

        val_dice /= len(val_loader)
        history['val_dice'].append(val_dice)

        print(f"Epoch {epoch + 1} | Train Loss: {epoch_loss:.4f} | Val Dice: {val_dice:.4f}")

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), 'checkpoints/best_model.pth')
            print(f"New best model saved. Dice: {best_val_dice:.4f}")
        else:
            no_improve += 1
            print(f"No improvement for {no_improve}/{patience}")
            if no_improve >= patience:
                print("Early stopping triggered.")
                break

    print(f"Training finished. Best Dice: {best_val_dice:.4f} at epoch {best_epoch + 1}")
    return history


# ==========================
# Inference & Visualization
# ==========================
def inference_and_save(
        model,
        test_loader,
        test_df,
        device,
        out_dir='checkpoints/test_results'
):
    import cv2
    import numpy as np
    import os
    import torch

    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    global_idx = 0  #

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):

            # ==========================
            # ==========================
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch

            images = images.to(device)

            # ==========================
            # ==========================
            if images.dim() == 3:
                images = images.unsqueeze(0)

            # ==========================
            # ==========================
            outputs = model(images)
            preds = (torch.sigmoid(outputs) > 0.5).cpu().numpy().astype(np.uint8)

            bs = images.size(0)

            # ==========================
            # ==========================
            for j in range(bs):
                if global_idx >= len(test_df):
                    break

                img_name = str(test_df.iloc[global_idx, 0]).strip()
                if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_name += '.jpg'

                #
                img = images[j].permute(1, 2, 0).cpu().numpy()
                img = img * np.array([0.229, 0.224, 0.225]) + \
                      np.array([0.485, 0.456, 0.406])
                img = (np.clip(img, 0, 1) * 255).astype(np.uint8)

                mask = preds[j, 0] * 255

                base_name = os.path.splitext(img_name)[0]

                # ---- mask ----
                cv2.imwrite(
                    os.path.join(out_dir, base_name + '_mask.png'),
                    mask
                )

                # ---- overlay ----
                overlay = img.copy()
                color = np.array([255, 0, 0], dtype=np.uint8)
                overlay[mask > 0] = (
                        0.5 * overlay[mask > 0] + 0.5 * color
                ).astype(np.uint8)

                cv2.imwrite(
                    os.path.join(out_dir, base_name + '_overlay.png'),
                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
                )

                # ---- label ----
                cv2.imwrite(
                    os.path.join(out_dir, base_name + '_label.png'),
                    mask
                )

                global_idx += 1

import torch
import torch.nn as nn
import torch.nn.functional as F

class BoundaryLoss(nn.Module):
    """
    Boundary Loss: encourages predicted boundary close to GT boundary.
    GT boundary is extracted by dilation - erosion (Sobel-like).
    """
    def __init__(self, mode='binary'):
        super().__init__()
        self.mode = mode
        # Sobel kernel for edge detection
        self.sobel_x = nn.Parameter(
            torch.tensor([[[[1, 0, -1],
                           [2, 0, -2],
                           [1, 0, -1]]]], dtype=torch.float32),
            requires_grad=False
        )
        self.sobel_y = nn.Parameter(
            torch.tensor([[[[1, 2, 1],
                           [0, 0, 0],
                           [-1, -2, -1]]]], dtype=torch.float32),
            requires_grad=False
        )

    def get_boundary(self, mask):
        # mask: [B,1,H,W]
        mask = mask.float()
        edge_x = F.conv2d(mask, self.sobel_x.to(mask.device), padding=1)
        edge_y = F.conv2d(mask, self.sobel_y.to(mask.device), padding=1)
        edge = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)
        edge = (edge > 0.1).float()
        return edge

    def forward(self, y_pred, y_true):
        # y_pred: logits, y_true: [B,1,H,W]
        if y_pred.shape != y_true.shape:
            y_true = y_true.unsqueeze(1) if y_true.ndim == 3 else y_true

        prob = torch.sigmoid(y_pred)
        gt_b = self.get_boundary(y_true)
        pr_b = self.get_boundary(prob)

        return F.binary_cross_entropy(pr_b, gt_b)

# ----------------------------
# Main
# ----------------------------
def main():
    BATCH_SIZE = 8
    LR = 0.001
    EPOCHS = 1
    PATIENCE = 5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 50)
    print("Start Building Segmentation Training")
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LR}")
    print(f"Epochs: {EPOCHS}")
    print(f"Early stopping patience: {PATIENCE}")
    print("=" * 50)

    # Load CSV
    print("Loading data...")
    train_df = pd.read_csv(
        '/data2/hywu/Buildings_Recognition/data/train.csv',
        header=None, sep='\t', names=['name', 'mask'], on_bad_lines='warn'
    )
    test_df = pd.read_csv(
        '/data2/hywu/Buildings_Recognition/data/test.csv',
        header=None, sep='\t', names=['name', 'mask'], on_bad_lines='warn'
    )

    train_df['mask'] = train_df['mask'].fillna('')
    test_df['mask'] = test_df['mask'].fillna('')

    train_df['name'] = train_df['name'].apply(lambda x: re.sub(r'\t+', '', str(x).strip()))
    test_df['name'] = test_df['name'].apply(lambda x: re.sub(r'\t+', '', str(x).strip()))

    print("\nTraining data samples:")
    print(train_df.head())
    print(f"Train size: {len(train_df)}")
    print(f"Images without buildings: {(train_df['mask'] == '').sum()}")

    train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # Datasets
    train_dataset = BuildingDataset(
        train_df,
        img_dir='/data2/hywu/Buildings_Recognition/data/train',
        transform=get_train_transform(),
        mode='train'
    )
    val_dataset = BuildingDataset(
        val_df,
        img_dir='/data2/hywu/Buildings_Recognition/data/train',
        transform=get_val_transform(),
        mode='val'
    )
    test_dataset = BuildingDataset(
        test_df,
        img_dir='/data2/hywu/Buildings_Recognition/data/test',
        transform=get_val_transform(),
        mode='test'
    )

    # Check sample
    sample_file = os.path.join('/data2/hywu/Buildings_Recognition/data/train', train_df.iloc[0, 0])
    print(f"\nCheck file path: {sample_file}")
    print(f"File exists: {os.path.exists(sample_file)}")
    if os.path.exists(sample_file):
        print(f"File size: {os.path.getsize(sample_file)} bytes")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Model
    print("\nInitializing model...")
    model = smp.Unet(
        encoder_name='efficientnet-b4',
        encoder_weights='imagenet',
        in_channels=3,
        classes=1,
        activation=None
    ).to(DEVICE)

    print("Model architecture: U-Net with EfficientNet-B4")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params / 1e6:.2f}M")

    # criterion = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)  #原版

    # 改进版
    # import segmentation_models_pytorch as smp

    dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
    boundary = BoundaryLoss()

    def criterion(y_pred, y_true):
        return dice(y_pred, y_true) + 0.5 * boundary(y_pred, y_true)

    optimizer = optim.Adam(model.parameters(), lr=LR)

    # Train
    print("\nStarting training...")
    train_model(
        model, train_loader, val_loader,
        optimizer, criterion, DEVICE,
        num_epochs=EPOCHS, patience=PATIENCE
    )

    # Evaluation
    print("\nEvaluating on validation set...")
    model.load_state_dict(torch.load('checkpoints/best_model.pth'))
    model.eval()

    test_dice = 0.0
    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc="Testing"):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE).unsqueeze(1)
            outputs = model(images)
            preds = torch.sigmoid(outputs) > 0.5
            test_dice += dice_coeff(preds.float(), masks).item()

    test_dice /= len(val_loader)
    print(f"Validation Dice: {test_dice:.4f}")

    # Visualization
    print("\nVisualizing predictions...")
    model.eval()
    with torch.no_grad():
        fig, axes = plt.subplots(5, 3, figsize=(15, 25))
        indices = np.random.choice(len(test_dataset), 5, replace=False)

        for i, idx in enumerate(indices):
            image = test_dataset[idx]
            if isinstance(image, tuple):
                image_tensor, true_mask = image
                true_mask = true_mask.cpu().numpy()
            else:
                image_tensor = image
                true_mask = None

            input_tensor = image_tensor.unsqueeze(0).to(DEVICE)
            output = model(input_tensor)
            pred_mask = (torch.sigmoid(output) > 0.5).squeeze().cpu().numpy()

            image_np = image_tensor.permute(1, 2, 0).cpu().numpy()
            image_np = image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            image_np = np.clip(image_np, 0, 1)

            axes[i, 0].imshow(image_np)
            axes[i, 0].set_title(f"Origin: {test_df.iloc[idx, 0]}")
            axes[i, 0].axis('off')

            if true_mask is not None:
                axes[i, 1].imshow(true_mask, cmap='gray')
                axes[i, 1].set_title("Ground Truth")
            else:
                axes[i, 1].axis('off')
                axes[i, 1].set_title("No Mask")

            axes[i, 2].imshow(pred_mask, cmap='gray')
            axes[i, 2].set_title("Prediction")
            axes[i, 2].axis('off')

        plt.tight_layout()
        plt.savefig('checkpoints/predictions.png')
        plt.show()
        print("Predictions saved to checkpoints/predictions.png")

        print("\nRunning inference on test set...")
        inference_and_save(
            model=model,
            test_loader=test_loader,
            test_df=test_df,
            device=DEVICE
        )
        print("Test results saved to checkpoints/test_results/")


if __name__ == '__main__':
    main()