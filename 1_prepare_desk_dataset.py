import os, glob, random, zipfile
import cv2
import numpy as np
from icrawler.builtin import BingImageCrawler

# 5 Non-COCO Desk Items (strictly satisfies YOLO custom class rule)
CLASSES = {
    "highlighter": "highlighter marker pen isolated white background",
    "stapler": "office desk stapler isolated white background",
    "sticky_notes": "yellow sticky notes pad isolated white background",
    "id_card": "student office id card lanyard isolated white background",
    "earbuds_case": "wireless earbuds charging case isolated white background"
}

TARGET_PER_CLASS = 22
RAW_DIR = "raw_desk_dataset"
YOLO_DIR = "yolo_desk_dataset"

# 1. Download images until at least 22 valid images per class are collected
for cls_name, query in CLASSES.items():
    save_dir = os.path.join(RAW_DIR, cls_name)
    os.makedirs(save_dir, exist_ok=True)
    if len(glob.glob(f"{save_dir}/*.*")) < TARGET_PER_CLASS:
        crawler = BingImageCrawler(storage={"root_dir": save_dir})
        crawler.crawl(keyword=query, max_num=30)

# 2. Extract foreground bounding boxes for up to 22 images per class
for split in ["train", "val"]:
    os.makedirs(f"{YOLO_DIR}/images/{split}", exist_ok=True)
    os.makedirs(f"{YOLO_DIR}/labels/{split}", exist_ok=True)

class_list = list(CLASSES.keys())
cropped_bank = {i: [] for i in range(len(class_list))}
samples = []

for cls_id, cls_name in enumerate(class_list):
    all_imgs = sorted(glob.glob(f"{RAW_DIR}/{cls_name}/*.*"))
    count = 0
    for idx, p in enumerate(all_imgs):
        if count >= TARGET_PER_CLASS:
            break
        img = cv2.imread(p)
        if img is None:
            continue
        img = cv2.resize(img, (640, 640))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            if w > 40 and h > 40:
                xc, yc, wn, hn = (x + w/2)/640, (y + h/2)/640, w/640, h/640
                samples.append((f"{cls_name}_{count}", img, [f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}"]))
                cropped_bank[cls_id].append(img[y:y+h, x:x+w])
                count += 1
    print(f"Collected {count}/{TARGET_PER_CLASS} valid images for: {cls_name}")

# 3. Generate 40 synthetic multi-item desk scenes for multi-object counting
for c_idx in range(40):
    canvas = np.full((640, 640, 3), random.randint(210, 245), dtype=np.uint8)
    labels = []
    positions = [(40, 40), (340, 40), (40, 340), (340, 340)]
    random.shuffle(positions)
    for pos_x, pos_y in positions[:random.randint(2, 4)]:
        cid = random.randint(0, len(class_list) - 1)
        if not cropped_bank[cid]:
            continue
        crop = random.choice(cropped_bank[cid])
        crop = cv2.resize(crop, (random.randint(150, 220), random.randint(150, 220)))
        ch, cw = crop.shape[:2]
        canvas[pos_y:pos_y+ch, pos_x:pos_x+cw] = crop
        xc, yc, wn, hn = (pos_x + cw/2)/640, (pos_y + ch/2)/640, cw/640, ch/640
        labels.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
    if labels:
        samples.append((f"desk_collage_{c_idx}", canvas, labels))

random.shuffle(samples)
split_idx = int(len(samples) * 0.8)

for i, (name, img, lbls) in enumerate(samples):
    split = "train" if i < split_idx else "val"
    cv2.imwrite(f"{YOLO_DIR}/images/{split}/{name}.jpg", img)
    with open(f"{YOLO_DIR}/labels/{split}/{name}.txt", "w") as f:
        f.write("\n".join(lbls))

with open(f"{YOLO_DIR}/data.yaml", "w") as f:
    f.write(f"path: /content/{YOLO_DIR}\ntrain: images/train\nval: images/val\nnc: {len(class_list)}\nnames: {class_list}\n")

with zipfile.ZipFile("yolo_desk_dataset.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(YOLO_DIR):
        for file in files:
            full_path = os.path.join(root, file)
            zf.write(full_path, full_path)

print(f"\nDone! Created yolo_desk_dataset.zip with {len(samples)} total images.")