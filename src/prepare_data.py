import os
import json
import shutil
import urllib.request
import zipfile
import cv2
import pandas as pd
from tqdm import tqdm

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
OUT_DIR = os.path.join(BASE_DIR, "data", "yolo_dataset")

# Sequence-level split to prevent frames from the same video from leaking across splits.
SPLIT_MAP = {
    "MOT17-02-FRCNN": "train",
    "MOT17-04-FRCNN": "train",
    "MOT17-09-FRCNN": "train",
    "MOT17-10-FRCNN": "train",
    "MOT17-05-FRCNN": "val",
    "MOT17-11-FRCNN": "test",
    "MOT17-13-FRCNN": "test",
}

FRAME_STRIDE = 3  # Sample every 3rd frame to reduce redundancy across consecutive frames.


def download_file(url: str, dest_path: str):
    if os.path.exists(dest_path):
        print(f"[INFO] File already exists: {dest_path}")
        return
    print(f"[INFO] Downloading {url} ...")
    urllib.request.urlretrieve(url, dest_path)


def prepare_mot17():
    os.makedirs(RAW_DIR, exist_ok=True)
    mot_zip = os.path.join(RAW_DIR, "MOT17.zip")
    download_file("https://motchallenge.net/data/MOT17.zip", mot_zip)

    mot_extracted = os.path.join(RAW_DIR, "MOT17")
    if not os.path.exists(mot_extracted):
        print("[INFO] Extracting MOT17.zip...")
        with zipfile.ZipFile(mot_zip, "r") as zf:
            zf.extractall(RAW_DIR)

    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(OUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", split), exist_ok=True)

    train_root = os.path.join(mot_extracted, "train")
    for seq_name, split in SPLIT_MAP.items():
        seq_dir = os.path.join(train_root, seq_name)
        gt_path = os.path.join(seq_dir, "gt", "gt.txt")
        img_dir = os.path.join(seq_dir, "img1")

        sample_img = cv2.imread(os.path.join(img_dir, "000001.jpg"))
        img_h, img_w = sample_img.shape[:2]

        cols = ["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"]
        df = pd.read_csv(gt_path, names=cols)

        # Keep pedestrians (cls == 1), valid ground-truth boxes (conf == 1), and visibility >= 25%.
        df = df[(df["cls"] == 1) & (df["conf"] == 1) & (df["vis"] >= 0.25)]

        frames = sorted(df["frame"].unique())[::FRAME_STRIDE]
        print(f"[INFO] {seq_name} -> {split} ({len(frames)} frames)")

        for frame_idx in tqdm(frames, leave=False):
            img_name = f"{frame_idx:06d}.jpg"
            src_img = os.path.join(img_dir, img_name)
            if not os.path.exists(src_img):
                continue

            out_stem = f"{seq_name}_{frame_idx:06d}"
            dst_img = os.path.join(OUT_DIR, "images", split, f"{out_stem}.jpg")
            dst_lbl = os.path.join(OUT_DIR, "labels", split, f"{out_stem}.txt")

            shutil.copy2(src_img, dst_img)

            frame_boxes = df[df["frame"] == frame_idx]
            yolo_lines = []
            for _, row in frame_boxes.iterrows():
                x1 = max(0.0, float(row["x"]))
                y1 = max(0.0, float(row["y"]))
                x2 = min(float(img_w), float(row["x"] + row["w"]))
                y2 = min(float(img_h), float(row["y"] + row["h"]))

                bw = x2 - x1
                bh = y2 - y1
                if bw <= 2 or bh <= 2:
                    continue

                xc = (x1 + bw / 2.0) / img_w
                yc = (y1 + bh / 2.0) / img_h
                wn = bw / img_w
                hn = bh / img_h
                yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

            with open(dst_lbl, "w") as f:
                f.write("\n".join(yolo_lines))


def add_negative_samples_to_test(max_negatives: int = 250):
    """Add person-free COCO val2017 frames (containing other objects) to the test split."""
    ann_zip = os.path.join(RAW_DIR, "annotations_trainval2017.zip")
    download_file(
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        ann_zip,
    )

    ann_json = os.path.join(RAW_DIR, "annotations", "instances_val2017.json")
    if not os.path.exists(ann_json):
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extract("annotations/instances_val2017.json", RAW_DIR)

    with open(ann_json, "r") as f:
        coco = json.load(f)

    images_with_person = {
        ann["image_id"] for ann in coco["annotations"] if ann["category_id"] == 1
    }
    images_with_other_objects = {
        ann["image_id"] for ann in coco["annotations"] if ann["category_id"] != 1
    }

    neg_candidates = [
        img
        for img in coco["images"]
        if img["id"] not in images_with_person and img["id"] in images_with_other_objects
    ][:max_negatives]

    print(f"[INFO] Downloading {len(neg_candidates)} negative frames (no persons) into test...")
    for img_info in tqdm(neg_candidates):
        file_name = img_info["file_name"]
        url = f"http://images.cocodataset.org/val2017/{file_name}"
        out_stem = f"neg_coco_{os.path.splitext(file_name)[0]}"
        dst_img = os.path.join(OUT_DIR, "images", "test", f"{out_stem}.jpg")
        dst_lbl = os.path.join(OUT_DIR, "labels", "test", f"{out_stem}.txt")

        if not os.path.exists(dst_img):
            urllib.request.urlretrieve(url, dst_img)
        open(dst_lbl, "w").close()


def write_dataset_yaml():
    yaml_path = os.path.join(BASE_DIR, "configs", "dataset.yaml")
    content = """path: ../data/yolo_dataset
train: images/train
val: images/val
test: images/test

names:
  0: person
"""
    with open(yaml_path, "w") as f:
        f.write(content)
    print(f"[SUCCESS] Dataset config saved to: {yaml_path}")


if __name__ == "__main__":
    prepare_mot17()
    add_negative_samples_to_test(max_negatives=250)
    write_dataset_yaml()
