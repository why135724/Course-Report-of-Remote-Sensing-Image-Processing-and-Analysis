# -*- coding: utf-8 -*-
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
import os
from tqdm import tqdm


# ----------------------------
# RLE encode
# ----------------------------
def rle_encode(im):
    pixels = im.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)


# ----------------------------
# Prediction Dataset
# ----------------------------
class PredictionDataset(Dataset):
    def __init__(self, file_list, img_dir, transform=None):
        self.file_list = file_list
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        full_line = self.file_list[idx]
        filename = full_line.split('\t')[0].strip()

        img_path = os.path.join(self.img_dir, filename)
        image = cv2.imread(img_path)

        if image is None:
            if not filename.lower().endswith(('.jpg', '.jpeg')):
                img_path = os.path.join(self.img_dir, filename + '.jpg')
                image = cv2.imread(img_path)
                if image is not None:
                    filename += '.jpg'

        if image is None:
            image = np.zeros((512, 512, 3), dtype=np.uint8)
            h, w = 512, 512
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = image.shape[:2]

        if self.transform:
            image = self.transform(image=image)['image']

        return image, filename, h, w


# ----------------------------
# Transform
# ----------------------------
def get_prediction_transform():
    return A.Compose([
        A.Resize(384, 384),
        A.Normalize(),
        ToTensorV2()
    ])


# ----------------------------
# Overlay function
# ----------------------------
def overlay_mask(image, mask, color=(0, 255, 255), alpha=0.4):
    """
    image: H×W×3 RGB uint8
    mask: H×W binary uint8
    """
    color_mask = np.zeros_like(image)
    color_mask[mask == 1] = color

    overlay = cv2.addWeighted(
        image, 1 - alpha,
        color_mask, alpha,
        0
    )
    return overlay


# ----------------------------
# Main
# ----------------------------
def main():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 4
    MODEL_PATH = '/data2/hywu/Buildings_Recognition/checkpoints/best_model.pth'
    TEST_A_DIR = './data/test_a'
    SUBMISSION_FILE = './data/test_a_samplesubmit.csv'
    OUTPUT_CSV = 'test_a_samplesubmit_final.csv'

    MASK_DIR = './pred_masks'
    OVERLAY_DIR = './pred_overlays'   # ✅ 新增

    os.makedirs(MASK_DIR, exist_ok=True)
    os.makedirs(OVERLAY_DIR, exist_ok=True)

    print("=" * 50)
    print("Building Segmentation Inference (+ Overlay)")
    print("=" * 50)

    with open(SUBMISSION_FILE, 'r') as f:
        submission_lines = [line.strip() for line in f.readlines()]

    dataset = PredictionDataset(
        submission_lines,
        TEST_A_DIR,
        transform=get_prediction_transform()
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = smp.Unet(
        encoder_name='efficientnet-b4',
        encoder_weights=None,
        in_channels=3,
        classes=1
    ).to(DEVICE)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    results = []
    with torch.no_grad():
        for images, filenames, heights, widths in tqdm(loader, desc="Inference"):
            images = images.to(DEVICE)
            outputs = model(images)
            preds = (torch.sigmoid(outputs) > 0.5).cpu().numpy()

            for i in range(len(filenames)):
                h, w = heights[i].item(), widths[i].item()

                mask = cv2.resize(
                    preds[i][0].astype(np.uint8),
                    (w, h),
                    interpolation=cv2.INTER_NEAREST
                )

                # ---- 读取原图 ----
                img_path = os.path.join(TEST_A_DIR, filenames[i])
                raw_img = cv2.imread(img_path)
                if raw_img is None and not filenames[i].lower().endswith('.jpg'):
                    raw_img = cv2.imread(img_path + '.jpg')

                if raw_img is None:
                    raw_img = np.zeros((h, w, 3), dtype=np.uint8)

                raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

                # ---- 保存灰度 mask ----
                cv2.imwrite(
                    os.path.join(MASK_DIR, filenames[i].replace('.jpg', '.png')),
                    mask * 255
                )

                # ---- 保存叠加图 ----
                overlay = overlay_mask(raw_img, mask)
                overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
                cv2.imwrite(
                    os.path.join(OVERLAY_DIR, filenames[i].replace('.jpg', '_overlay.png')),
                    overlay_bgr
                )

                rle = rle_encode(mask) if mask.sum() > 0 else ""
                results.append((filenames[i], rle))

    with open(OUTPUT_CSV, 'w') as f:
        for i, (_, rle) in enumerate(results):
            name = submission_lines[i].split('\t')[0].strip()
            f.write(f"{name}\t{rle}\n")

    print(f"✅ CSV saved: {OUTPUT_CSV}")
    print(f"✅ Masks saved: {MASK_DIR}")
    print(f"✅ Overlays saved: {OVERLAY_DIR}")


if __name__ == '__main__':
    main()