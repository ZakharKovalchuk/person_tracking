import os
import time
import json
import shutil
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from ultralytics import YOLO
from evaluate import compute_iou_matrix, compute_ap, get_size_bucket


def export_models(pt_path: str, models_dir: str, imgsz: int = 960):
    """Export PyTorch weights to ONNX and a compiled TensorRT engine."""
    onnx_dst = os.path.join(models_dir, "best.onnx")
    engine_dst = os.path.join(models_dir, "best.engine")

    if not os.path.exists(onnx_dst):
        print("\n[INFO] Exporting model to ONNX...")
        model = YOLO(pt_path)
        exported_onnx = model.export(format="onnx", imgsz=imgsz, simplify=True)
        if os.path.abspath(exported_onnx) != os.path.abspath(onnx_dst):
            shutil.move(exported_onnx, onnx_dst)
        print(f"[SUCCESS] ONNX model saved to: {onnx_dst}")

    if not os.path.exists(engine_dst):
        print("\n[INFO] Exporting and compiling TensorRT engine (this may take 1-3 minutes)...")
        model = YOLO(pt_path)
        exported_engine = model.export(format="engine", imgsz=imgsz, half=False, device=0, workspace=4, simplify=True)
        if os.path.abspath(exported_engine) != os.path.abspath(engine_dst):
            shutil.move(exported_engine, engine_dst)
        print(f"[SUCCESS] TensorRT engine saved to: {engine_dst}")

    return onnx_dst, engine_dst


def evaluate_backend(model_path: str, backend_name: str, test_img_dir: str, test_lbl_dir: str, imgsz: int = 960, conf_op: float = 0.35):
    """Evaluate accuracy (Precision, Recall, mAP@50, negative FP), FPS, and GPU memory usage."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    mem_before = torch.cuda.memory_allocated(0)

    model = YOLO(model_path, task="detect")
    test_files = sorted([f for f in os.listdir(test_img_dir) if f.endswith(".jpg")])

    # Warm up the backend before measuring inference latency.
    dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(15):
        model.predict(dummy, imgsz=imgsz, conf=0.35, verbose=False)
    torch.cuda.synchronize()

    buckets = ["All", "Large (>96x96)"]
    gt_counts = {b: 0 for b in buckets}
    detections = {b: [] for b in buckets}
    neg_fp_boxes = 0
    pure_infer_times = []

    print(f"\n[INFO] Running evaluation and benchmark for [{backend_name}] ({os.path.basename(model_path)})...")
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
                        gt_boxes.append([
                            (xc - bw / 2.0) * w,
                            (yc - bh / 2.0) * h,
                            (xc + bw / 2.0) * w,
                            (yc + bh / 2.0) * h,
                        ])
        gt_boxes = np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 4), dtype=np.float32)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(img, imgsz=imgsz, conf=0.05, iou=0.5, verbose=False)[0]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        pure_infer_times.append(t1 - t0)

        pred_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0, 4), dtype=np.float32)
        pred_confs = res.boxes.conf.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0,), dtype=np.float32)

        if is_negative:
            neg_fp_boxes += int(np.sum(pred_confs >= conf_op))

        gt_buckets = [get_size_bucket(box) for box in gt_boxes]
        gt_counts["All"] += len(gt_boxes)
        for b in gt_buckets:
            if b in gt_counts:
                gt_counts[b] += 1

        order = np.argsort(-pred_confs)
        pred_boxes = pred_boxes[order]
        pred_confs = pred_confs[order]

        iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
        matched_gt = set()

        for p_idx in range(len(pred_boxes)):
            conf = float(pred_confs[p_idx])
            p_bucket = get_size_bucket(pred_boxes[p_idx])
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx in range(len(gt_boxes)):
                if g_idx in matched_gt:
                    continue
                if iou_mat[p_idx, g_idx] > best_iou:
                    best_iou = iou_mat[p_idx, g_idx]
                    best_gt_idx = g_idx

            if best_iou >= 0.50 and best_gt_idx != -1:
                matched_gt.add(best_gt_idx)
                matched_bucket = gt_buckets[best_gt_idx]
                detections["All"].append((conf, 1))
                if matched_bucket in detections:
                    detections[matched_bucket].append((conf, 1))
            else:
                detections["All"].append((conf, 0))
                if p_bucket in detections:
                    detections[p_bucket].append((conf, 0))

    metrics = {}
    for b in buckets:
        dets = sorted(detections[b], key=lambda x: -x[0])
        total_gt = gt_counts[b]
        confs = np.array([d[0] for d in dets])
        tps = np.array([d[1] for d in dets])
        fps = 1 - tps
        cum_tp = np.cumsum(tps)
        cum_fp = np.cumsum(fps)
        recalls = cum_tp / max(total_gt, 1)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        ap50 = compute_ap(recalls, precisions)

        op_idx = np.where(confs >= conf_op)[0]
        if len(op_idx) > 0:
            last = op_idx[-1]
            prec_op = float(precisions[last])
            rec_op = float(recalls[last])
        else:
            prec_op = rec_op = 0.0
        metrics[b] = {"precision": round(prec_op, 4), "recall": round(rec_op, 4), "mAP50": round(ap50, 4)}

    avg_ms = float(np.mean(pure_infer_times) * 1000.0)
    fps = float(1000.0 / avg_ms)
    file_size_mb = os.path.getsize(model_path) / (1024 ** 2)

    peak_torch_mb = (torch.cuda.max_memory_allocated(0) - mem_before) / (1024 ** 2)
    free_b, total_b = torch.cuda.mem_get_info(0)
    used_gpu_mb = (total_b - free_b) / (1024 ** 2)

    del model
    torch.cuda.empty_cache()

    return {
        "backend": backend_name,
        "file": os.path.basename(model_path),
        "file_size_mb": round(file_size_mb, 2),
        "latency_ms": round(avg_ms, 2),
        "fps": round(fps, 2),
        "torch_vram_mb": round(max(peak_torch_mb, 0.0), 1),
        "total_gpu_vram_used_mb": round(used_gpu_mb, 1),
        "neg_fp_boxes": int(neg_fp_boxes),
        "metrics_all": metrics["All"],
        "metrics_large": metrics["Large (>96x96)"],
    }


def run_benchmark():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    models_dir = os.path.join(base_dir, "models")
    pt_path = os.path.join(models_dir, "best.pt")
    test_img_dir = os.path.join(base_dir, "data", "yolo_dataset", "images", "test")
    test_lbl_dir = os.path.join(base_dir, "data", "yolo_dataset", "labels", "test")
    out_dir = os.path.join(base_dir, "outputs")
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)

    onnx_path, engine_path = export_models(pt_path, models_dir, imgsz=960)

    results = [
        evaluate_backend(pt_path, "PyTorch", test_img_dir, test_lbl_dir, imgsz=960),
        evaluate_backend(onnx_path, "ONNX Runtime", test_img_dir, test_lbl_dir, imgsz=960),
        evaluate_backend(engine_path, "TensorRT", test_img_dir, test_lbl_dir, imgsz=960),
    ]

    print("\n" + "=" * 106)
    print(
        f"{'Backend':<21} | {'Size(MB)':>8} | {'Latency':>9} | {'FPS':>7} | "
        f"{'mAP50(All)':>10} | {'mAP50(L)':>8} | {'P(All)':>7} | {'R(All)':>7} | {'Neg FP':>6}"
    )
    print("-" * 106)
    for r in results:
        print(
            f"{r['backend']:<21} | {r['file_size_mb']:>8.2f} | {r['latency_ms']:>6.2f} ms | {r['fps']:>7.2f} | "
            f"{r['metrics_all']['mAP50']:>10.4f} | {r['metrics_large']['mAP50']:>8.4f} | "
            f"{r['metrics_all']['precision']:>7.4f} | {r['metrics_all']['recall']:>7.4f} | {r['neg_fp_boxes']:>6d}"
        )
    print("=" * 106)

    json_path = os.path.join(out_dir, "optimization_benchmark.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    labels = [r["backend"] for r in results]
    fps_vals = [r["fps"] for r in results]
    map_all = [r["metrics_all"]["mAP50"] for r in results]
    map_large = [r["metrics_large"]["mAP50"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    bars1 = ax1.bar(labels, fps_vals, color=["#4c72b0", "#dd8452", "#55a868"], width=0.5)
    ax1.set_title("Inference Throughput (FPS, higher is better)")
    ax1.set_ylabel("Frames Per Second (FPS)")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.bar_label(bars1, fmt="%.1f", padding=3)
    ax1.set_ylim(0, max(fps_vals) * 1.18)

    x = np.arange(len(labels))
    w = 0.32
    b_all = ax2.bar(x - w / 2, map_all, w, label="mAP@50 (All)", color="#2b7bba")
    b_lrg = ax2.bar(x + w / 2, map_large, w, label="mAP@50 (Large)", color="#ff7f00")
    ax2.set_title("Detection Quality Preservation (mAP@50)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend()
    ax2.bar_label(b_all, fmt="%.4f", padding=2, fontsize=8)
    ax2.bar_label(b_lrg, fmt="%.4f", padding=2, fontsize=8)

    fig_path = os.path.join(out_dir, "figures", "optimization_benchmark.png")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\n[SUCCESS] Benchmark results saved to {json_path} and {fig_path}")


if __name__ == "__main__":
    run_benchmark()
