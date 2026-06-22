import os
import numpy as np
import pandas as pd
import cv2

# RLE 解码函数
def rle_decode(mask_rle, shape=(512, 512)):
    """
    mask_rle: run-length as string (start length)
    shape: (height, width)
    return: binary mask (0/1)
    """
    if pd.isna(mask_rle):
        return np.zeros(shape, dtype=np.uint8)

    s = mask_rle.split()
    starts, lengths = [
        np.asarray(x, dtype=int) for x in (s[0::2], s[1::2])
    ]
    starts -= 1
    ends = starts + lengths

    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1

    return img.reshape(shape, order='F')


# ==========================
# 配置路径
# ==========================
csv_path = '/data2/hywu/Buildings_Recognition/data/test.csv'
image_dir = 'test'
save_dir = '/data2/hywu/Buildings_Recognition/data/test_label'

os.makedirs(save_dir, exist_ok=True)

# 读取 CSV
train_mask = pd.read_csv(
    csv_path,
    sep='\t',
    names=['name', 'mask']
)

# 遍历所有行
for idx, row in train_mask.iterrows():
    img_name = row['name']
    mask_rle = row['mask']

    # 解码 mask
    mask = rle_decode(mask_rle, shape=(512, 512))

    # 转为 0–255（PNG 需要）
    mask_img = (mask * 255).astype(np.uint8)

    # 保存 PNG
    save_path = os.path.join(save_dir, img_name.replace('.jpg', '.png'))
    cv2.imwrite(save_path, mask_img)

    if idx % 100 == 0:
        print(f'Processed {idx} masks')

print('finish')