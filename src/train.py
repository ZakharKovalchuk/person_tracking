import os
import shutil
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from augmentations import get_pixel_augmentations


class CustomAugDetectionTrainer(DetectionTrainer):
    """Інтеграція кастомного пайплану Albumentations у тренувальний цикл YOLO."""

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode=mode, batch=batch)
        if mode == "train":
            custom_tf = get_pixel_augmentations()
            if hasattr(dataset, "transforms") and hasattr(dataset.transforms, "transforms"):
                for t in dataset.transforms.transforms:
                    if type(t).__name__ == "Albumentations":
                        t.transform = custom_tf
                        print("[INFO] Підключено кастомні аугментації з src/augmentations.py")
        return dataset


def train_detector():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dataset_yaml = os.path.join(base_dir, "configs", "dataset.yaml")
    models_dir = os.path.join(base_dir, "models")
    figures_dir = os.path.join(base_dir, "outputs", "figures")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    model = YOLO("yolo11s.pt")

    model.train(
        trainer=CustomAugDetectionTrainer,
        data=dataset_yaml,
        epochs=35,
        imgsz=960,
        batch=8,
        device=0,
        workers=4,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        patience=10,
        cos_lr=True,
        mosaic=0.8,
        close_mosaic=10,
        single_cls=True,
        project=os.path.join(base_dir, "runs"),
        name="yolo11s_person",
        exist_ok=True,
    )

    best_weights_src = os.path.join(base_dir, "runs", "yolo11s_person", "weights", "best.pt")
    best_weights_dst = os.path.join(models_dir, "best.pt")
    shutil.copy2(best_weights_src, best_weights_dst)

    for plot_name in ["results.png", "PR_curve.png", "F1_curve.png", "confusion_matrix.png"]:
        src_plot = os.path.join(base_dir, "runs", "yolo11s_person", plot_name)
        if os.path.exists(src_plot):
            shutil.copy2(src_plot, os.path.join(figures_dir, f"train_{plot_name}"))

    print(f"[SUCCESS] Найкращі ваги збережено: {best_weights_dst}")


if __name__ == "__main__":
    train_detector()
