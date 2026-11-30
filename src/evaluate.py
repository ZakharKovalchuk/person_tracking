import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from ultralytics import YOLO


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Обчислює матрицю IoU між двома масивами боксів у форматі [x1, y1, x2, y2]."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    inter_x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = area1[:, None] + area2[None, :] - inter_area
    return np.where(union_area > 0, inter_area / union_area, 0.0)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Обчислює Average Precision (101-point COCO interpolation)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    return float(np.mean([np.max(mpre[mrec >= r]) if np.any(mrec >= r) else 0.0 for r in recall_thresholds]))


def get_size_bucket(box: np.ndarray) -> str:
    """Категорія розміру за стандартом COCO (площа у пікселях при оригінальній роздільній здатності)."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area < 32 ** 2:
        return "Small (<32x32)"
    elif area < 96 ** 2:
        return "Medium (32x32..96x96)"
    return "Large (>96x96)"


def evaluate_model(weights_path: str, imgsz: int = 960, conf_op: float = 0.35, iou_thresh: float = 0.50):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    test_img_dir = os.path.join(base_dir, "data", "yolo_dataset", "images", "test")
    test_lbl_dir = os.path.join(base_dir, "data", "yolo_dataset", "labels", "test")
    out_dir = os.path.join(base_dir, "outputs")
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)

    model = YOLO(weights_path)
    test_files = sorted([f for f in os.listdir(test_img_dir) if f.endswith(".jpg")])

    buckets = ["All", "Small (<32x32)", "Medium (32x32..96x96)", "Large (>96x96)"]
    gt_counts = {b: 0 for b in buckets}
    detections = {b: [] for b in buckets}

    neg_total_images = 0
    neg_images_with_fp = 0
    neg_total_fp_boxes = 0

    print(f"[INFO] Запуск оцінки моделі {weights_path} на {len(test_files)} тестових кадрах...")
    for fname in tqdm(test_files):
        img_path = os.path.join(test_img_dir, fname)
        lbl_path = os.path.join(test_lbl_dir, f"{os.path.splitext(fname)[0]}.txt")
        is_negative = fname.startswith("neg_coco_")

        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        gt_boxes = []
        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        _, xc, yc, bw, bh = [float(v) for v in parts]
                        x1 = (xc - bw / 2.0) * w
                        y1 = (yc - bh / 2.0) * h
                        x2 = (xc + bw / 2.0) * w
                        y2 = (yc + bh / 2.0) * h
                        gt_boxes.append([x1, y1, x2, y2])
        gt_boxes = np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 4), dtype=np.float32)

        res = model.predict(img, imgsz=imgsz, conf=0.05, iou=0.5, verbose=False)[0]
        pred_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0, 4), dtype=np.float32)
        pred_confs = res.boxes.conf.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0,), dtype=np.float32)

        if is_negative:
            neg_total_images += 1
            op_mask = pred_confs >= conf_op
            fp_count = int(np.sum(op_mask))
            if fp_count > 0:
                neg_images_with_fp += 1
                neg_total_fp_boxes += fp_count

        gt_buckets = [get_size_bucket(box) for box in gt_boxes]
        gt_counts["All"] += len(gt_boxes)
        for b in gt_buckets:
            gt_counts[b] += 1

        order = np.argsort(-pred_confs)
        pred_boxes = pred_boxes[order]
        pred_confs = pred_confs[order]

        iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
        matched_gt = set()

        for p_idx in range(len(pred_boxes)):
            conf = float(pred_confs[p_idx])
            p_box = pred_boxes[p_idx]
            p_bucket = get_size_bucket(p_box)

            best_iou = 0.0
            best_gt_idx = -1
            for g_idx in range(len(gt_boxes)):
                if g_idx in matched_gt:
                    continue
                if iou_mat[p_idx, g_idx] > best_iou:
                    best_iou = iou_mat[p_idx, g_idx]
                    best_gt_idx = g_idx

            if best_iou >= iou_thresh and best_gt_idx != -1:
                matched_gt.add(best_gt_idx)
                matched_bucket = gt_buckets[best_gt_idx]
                detections["All"].append((conf, 1))
                detections[matched_bucket].append((conf, 1))
            else:
                detections["All"].append((conf, 0))
                detections[p_bucket].append((conf, 0))

    summary = {"operating_conf": conf_op, "iou_threshold": iou_thresh, "size_breakdown": {}, "negative_frames": {}}

    print("\n" + "=" * 78)
    print(f"{'Size Category':<24} | {'GT Count':>8} | {'Precision':>9} | {'Recall':>8} | {'mAP@50':>8}")
    print("-" * 78)

    for b in buckets:
        dets = sorted(detections[b], key=lambda x: -x[0])
        total_gt = gt_counts[b]
        if len(dets) == 0 or total_gt == 0:
            prec_op = rec_op = ap50 = 0.0
        else:
            confs = np.array([d[0] for d in dets])
            tps = np.array([d[1] for d in dets])
            fps = 1 - tps

            cum_tp = np.cumsum(tps)
            cum_fp = np.cumsum(fps)
            recalls = cum_tp / total_gt
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            ap50 = compute_ap(recalls, precisions)

            op_idx = np.where(confs >= conf_op)[0]
            if len(op_idx) > 0:
                last = op_idx[-1]
                prec_op = float(precisions[last])
                rec_op = float(recalls[last])
            else:
                prec_op = rec_op = 0.0

        summary["size_breakdown"][b] = {
            "gt_count": int(total_gt),
            "precision": round(prec_op, 4),
            "recall": round(rec_op, 4),
            "mAP50": round(ap50, 4),
        }
        print(f"{b:<24} | {total_gt:>8d} | {prec_op:>9.4f} | {rec_op:>8.4f} | {ap50:>8.4f}")

    fp_image_rate = (neg_images_with_fp / neg_total_images * 100.0) if neg_total_images else 0.0
    summary["negative_frames"] = {
        "total_negative_images": neg_total_images,
        "images_with_false_alarms": neg_images_with_fp,
        "clean_images_without_alarms": neg_total_images - neg_images_with_fp,
        "false_alarm_image_rate_pct": round(fp_image_rate, 2),
        "total_false_positive_boxes": neg_total_fp_boxes,
    }

    print("=" * 78)
    print("\n[Оцінка хибних тривог на негативних кадрах COCO без людей]")
    print(f"  Всього негативних кадрів:           {neg_total_images}")
    print(f"  Чистих кадрів (0 хибних рамок):     {neg_total_images - neg_images_with_fp} ({100 - fp_image_rate:.1f}%)")
    print(f"  Кадрів із хибними спрацьовуваннями: {neg_images_with_fp} ({fp_image_rate:.1f}%)")
    print(f"  Всього хибних рамок (при conf>={conf_op}): {neg_total_fp_boxes}\n")

    json_path = os.path.join(out_dir, "test_evaluation.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    cats = ["All", "Small (<32x32)", "Medium (32x32..96x96)", "Large (>96x96)"]
    p_vals = [summary["size_breakdown"][c]["precision"] for c in cats]
    r_vals = [summary["size_breakdown"][c]["recall"] for c in cats]
    map_vals = [summary["size_breakdown"][c]["mAP50"] for c in cats]

    x = np.arange(len(cats))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, p_vals, width, label="Precision", color="#2b7bba")
    ax.bar(x, r_vals, width, label="Recall", color="#4daf4a")
    ax.bar(x + width, map_vals, width, label="mAP@50", color="#ff7f00")

    ax.set_ylabel("Score")
    ax.set_title(f"Test Set Performance by Object Size (conf={conf_op}, imgsz={imgsz})")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

    fig_path = os.path.join(out_dir, "figures", "test_metrics_by_size.png")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"[SUCCESS] Звіт збережено у {json_path} та {fig_path}")


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    evaluate_model(weights_path=os.path.join(base_dir, "models", "best.pt"), imgsz=960, conf_op=0.35)
