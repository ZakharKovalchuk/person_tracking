import os
import time
import argparse
from collections import defaultdict
import cv2
import numpy as np
from ultralytics import YOLO


def build_demo_video_from_mot(mot_seq_dir: str, out_video_path: str, fps: int = 30) -> str:
    """Assemble a test MP4 video from MOT17 sequence frames if no input video exists yet."""
    if os.path.exists(out_video_path):
        return out_video_path

    img_dir = os.path.join(mot_seq_dir, "img1")
    frames = sorted([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
    if not frames:
        raise FileNotFoundError(f"No frames found in {img_dir}")

    first_frame = cv2.imread(os.path.join(img_dir, frames[0]))
    h, w = first_frame.shape[:2]

    os.makedirs(os.path.dirname(out_video_path), exist_ok=True)
    writer = cv2.VideoWriter(out_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fname in frames:
        writer.write(cv2.imread(os.path.join(img_dir, fname)))
    writer.release()
    print(f"[INFO] Built input test video ({len(frames)} frames): {out_video_path}")
    return out_video_path


def get_color_for_id(track_id: int) -> tuple:
    """Generate a deterministic bright BGR color for each unique track ID."""
    np.random.seed(track_id * 37)
    color = np.random.randint(60, 255, size=3).tolist()
    return int(color[0]), int(color[1]), int(color[2])


def run_tracking_pipeline(
    weights_path: str,
    source_video: str,
    output_video: str,
    tracker_cfg: str,
    imgsz: int = 960,
    conf_thresh: float = 0.35,
):
    model = YOLO(weights_path)
    cap = cv2.VideoCapture(source_video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source_video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if os.path.dirname(output_video):
        os.makedirs(os.path.dirname(output_video), exist_ok=True)
    writer = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (width, height))

    track_history = defaultdict(list)
    unique_ids = set()
    frame_times = []

    print(f"[INFO] Starting tracking pipeline: {source_video} -> {output_video}")
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_start = time.perf_counter()

        # Run detection + ByteTrack association (persist=True preserves track state across frames).
        results = model.track(
            frame,
            imgsz=imgsz,
            conf=conf_thresh,
            iou=0.5,
            tracker=tracker_cfg,
            persist=True,
            verbose=False,
        )[0]

        t_end = time.perf_counter()
        dt = t_end - t_start
        frame_times.append(dt)
        inst_fps = 1.0 / max(dt, 1e-6)

        active_count = 0
        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            track_ids = results.boxes.id.int().cpu().tolist()
            confs = results.boxes.conf.cpu().numpy()
            active_count = len(track_ids)

            for box, tid, conf in zip(boxes, track_ids, confs):
                unique_ids.add(tid)
                x1, y1, x2, y2 = map(int, box)
                color = get_color_for_id(tid)

                # Update trajectory history using the bottom-center foot anchor.
                foot_pt = ((x1 + x2) // 2, y2)
                track_history[tid].append(foot_pt)
                if len(track_history[tid]) > 25:
                    track_history[tid].pop(0)

                # Draw bounding box and track ID badge.
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID:{tid} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 3, max(th + 2, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (15, 15, 15),
                    2,
                    cv2.LINE_AA,
                )

                # Draw motion trajectory trail.
                if len(track_history[tid]) >= 2:
                    pts = np.array(track_history[tid], dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)

        # Top-left telemetry HUD overlay.
        cv2.rectangle(frame, (12, 12), (430, 92), (20, 20, 20), -1)
        cv2.putText(
            frame,
            f"FPS: {inst_fps:.1f} | Frame: {frame_idx + 1}/{total_frames}",
            (22, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Active persons: {active_count} | Unique IDs: {len(unique_ids)}",
            (22, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    # Skip the first 5 frames (CUDA warm-up) for steady-state throughput measurement.
    steady_times = frame_times[5:] if len(frame_times) > 5 else frame_times
    avg_fps = 1.0 / np.mean(steady_times)

    print("\n" + "=" * 60)
    print(f"[SUCCESS] Tracked output video saved to: {output_video}")
    print(f"  Processed frames:           {frame_idx}")
    print(f"  Average throughput (PyTorch): {avg_fps:.2f} FPS ({np.mean(steady_times)*1000:.2f} ms/frame)")
    print(f"  Unique tracks (IDs):        {len(unique_ids)}")
    print("=" * 60)


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_mot_seq = os.path.join(base_dir, "data", "raw", "MOT17", "train", "MOT17-11-FRCNN")
    default_in_video = os.path.join(base_dir, "data", "sample_test.mp4")
    default_out_video = os.path.join(base_dir, "outputs", "videos", "tracked_demo.mp4")

    parser = argparse.ArgumentParser(description="Real-time Person Detection & ByteTrack Pipeline")
    parser.add_argument("--weights", type=str, default=os.path.join(base_dir, "models", "best.pt"))
    parser.add_argument("--source", type=str, default="")
    parser.add_argument("--output", type=str, default=default_out_video)
    parser.add_argument("--tracker", type=str, default=os.path.join(base_dir, "configs", "bytetrack.yaml"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    src_path = args.source
    if not src_path:
        src_path = build_demo_video_from_mot(default_mot_seq, default_in_video, fps=30)

    run_tracking_pipeline(
        weights_path=args.weights,
        source_video=src_path,
        output_video=args.output,
        tracker_cfg=args.tracker,
        imgsz=args.imgsz,
        conf_thresh=args.conf,
    )
