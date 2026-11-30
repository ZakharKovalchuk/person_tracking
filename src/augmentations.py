import os
import random
import cv2
import albumentations as A
import matplotlib.pyplot as plt


def get_custom_augmentations() -> A.Compose:
    """
    Кастомний пайплайн аугментацій для відеодетекції людей у реальному часі.
    Кожна трансформація вирішує конкретну проблему відеопотоку.
    """
    return A.Compose(
        [
            # 1. Адаптація до перепадів освітлення (тіні, контрове світло, сутінки)
            A.OneOf(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=0.25, contrast_limit=0.25, p=1.0
                    ),
                    A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=1.0),
                ],
                p=0.6,
            ),
            # 2. Імітація змазування при швидкому русі людини або панорамуванні камери
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=(3, 7), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                ],
                p=0.3,
            ),
            # 3. Імітація перекриття (occlusion) стовпами, авто чи іншими пішоходами
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(16, 48),
                hole_width_range=(16, 48),
                fill=0,
                p=0.4,
            ),
            # 4. Інваріантність до напрямку руху та легкого нахилу камери спостереження
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.85, 1.15),
                translate_percent=(-0.05, 0.05),
                rotate=(-8, 8),
                p=0.5,
            ),
            # 5. Стійкість до шумів матриці дешевих IP-камер у нічний час
            A.GaussNoise(std_range=(0.02, 0.08), p=0.25),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.3,
            clip=True,
        ),
    )


def load_yolo_sample(img_path: str, lbl_path: str):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    bboxes, labels = [], []
    if os.path.exists(lbl_path):
        with open(lbl_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = [float(x) for x in parts[1:]]
                    # Захист від виходу за межі [0, 1] через округлення float
                    x1 = max(0.0, xc - bw / 2.0)
                    y1 = max(0.0, yc - bh / 2.0)
                    x2 = min(1.0, xc + bw / 2.0)
                    y2 = min(1.0, yc + bh / 2.0)
                    bw_c, bh_c = x2 - x1, y2 - y1
                    if bw_c > 1e-4 and bh_c > 1e-4:
                        labels.append(cls_id)
                        bboxes.append([x1 + bw_c / 2.0, y1 + bh_c / 2.0, bw_c, bh_c])
    return img, bboxes, labels


def draw_yolo_boxes(img, bboxes, color=(0, 255, 0)):
    vis = img.copy()
    h, w = vis.shape[:2]
    for xc, yc, bw, bh in bboxes:
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
    return vis


def visualize_augmentations(dataset_dir: str, out_path: str, num_samples: int = 3):
    img_dir = os.path.join(dataset_dir, "images", "train")
    lbl_dir = os.path.join(dataset_dir, "labels", "train")
    files = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]
    chosen = random.sample(files, min(num_samples, len(files)))

    transform = get_custom_augmentations()
    fig, axes = plt.subplots(len(chosen), 2, figsize=(12, 4 * len(chosen)))
    if len(chosen) == 1:
        axes = [axes]

    for idx, fname in enumerate(chosen):
        stem = os.path.splitext(fname)[0]
        img, bboxes, labels = load_yolo_sample(
            os.path.join(img_dir, fname),
            os.path.join(lbl_dir, f"{stem}.txt"),
        )
        aug = transform(image=img, bboxes=bboxes, class_labels=labels)

        axes[idx][0].imshow(draw_yolo_boxes(img, bboxes, (0, 220, 0)))
        axes[idx][0].set_title(f"Original: {fname}")
        axes[idx][0].axis("off")

        axes[idx][1].imshow(draw_yolo_boxes(aug["image"], aug["bboxes"], (255, 165, 0)))
        axes[idx][1].set_title("Augmented (Albumentations)")
        axes[idx][1].axis("off")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SUCCESS] Приклади аугментацій збережено: {out_path}")


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    visualize_augmentations(
        dataset_dir=os.path.join(base_dir, "data", "yolo_dataset"),
        out_path=os.path.join(base_dir, "outputs", "figures", "augmentations_preview.png"),
    )
