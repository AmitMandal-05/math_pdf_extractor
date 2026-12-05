# ============================================
# FILE: src/detector.py
# PURPOSE: Phase 1 — Mathematical Formula Detection (MFD)
# MODEL: YOLOv8 Nano (fine-tuned on IBEM dataset)
# GPU: NVIDIA RTX 3050 (4GB VRAM safe)
# ============================================


# ============================================
# SECTION 1: Imports ✅
# ============================================

import os
import sys
import shutil
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO


# ============================================
# SECTION 2: Project Paths + Hardware Config ✅
# ============================================

# Project root (math_pdf_extractor/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Paths
DATA_YAML = PROJECT_ROOT / "data" / "ibem" / "yolo_format" / "data.yaml"
YOLO_PRETRAINED = PROJECT_ROOT / "models" / "yolo_weights" / "yolov8n.pt"
YOLO_BEST = PROJECT_ROOT / "models" / "yolo_weights" / "best.pt"
CROPPED_OUTPUT = PROJECT_ROOT / "outputs" / "cropped_equations"
RESULTS_OUTPUT = PROJECT_ROOT / "outputs" / "results"

# Class mapping
CLASS_NAMES = {0: "embedded", 1: "isolated"}

# Hardware config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMGSZ = 640
BATCH_SIZE = 8
WORKERS = 2


def print_config():
    """Print current configuration."""
    print("=" * 55)
    print("       DETECTOR CONFIGURATION")
    print("=" * 55)
    print(f"  Project Root  : {PROJECT_ROOT}")
    print(f"  data.yaml     : {DATA_YAML}")
    print(f"  Pretrained    : {YOLO_PRETRAINED}")
    print(f"  Best Weights  : {YOLO_BEST}")
    print(f"  Crop Output   : {CROPPED_OUTPUT}")
    print(f"  Device        : {DEVICE}")
    if DEVICE == "cuda":
        print(f"  GPU           : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  VRAM          : {vram:.2f} GB")
    print(f"  Image Size    : {IMGSZ}")
    print(f"  Batch Size    : {BATCH_SIZE}")
    print(f"  Workers       : {WORKERS}")
    print("=" * 55)


# ============================================
# SECTION 3: YOLOv8n Model Loading ✅
# ============================================

def load_model(weights_path: Optional[str] = None) -> YOLO:
    """
    Load YOLOv8 Nano model.

    Args:
        weights_path: Path to weights file.
                      If None, tries best.pt first, then yolov8n.pt.

    Returns:
        YOLO model instance.
    """
    if weights_path and Path(weights_path).exists():
        print(f"✅ Loading weights: {weights_path}")
        model = YOLO(str(weights_path))

    elif YOLO_BEST.exists():
        print(f"✅ Loading fine-tuned weights: {YOLO_BEST}")
        model = YOLO(str(YOLO_BEST))

    else:
        print(f"⚠️  No fine-tuned weights found. Loading pretrained YOLOv8n...")
        # ultralytics auto-downloads yolov8n.pt if not present
        model = YOLO("yolov8n.pt")

    return model


# ============================================
# SECTION 4: Smoke-Test Training Function ✅
# ============================================

def smoke_test_training():
    """
    Run a quick 2-epoch training to verify:
    - Dataset loads correctly
    - GPU works without OOM
    - Labels are accepted
    - Loss decreases
    - Checkpoints save

    Run this BEFORE full training.
    """
    print("\n" + "=" * 55)
    print("  🔥 SMOKE TEST — 2 Epoch Quick Training")
    print("=" * 55)

    # Verify data.yaml exists
    if not DATA_YAML.exists():
        print(f"❌ data.yaml not found at: {DATA_YAML}")
        return None

    # Clear GPU memory
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        print("✅ GPU memory cleared")

    # Load pretrained YOLOv8n
    model = YOLO("yolov8n.pt")

    # Smoke test: 2 epochs only
    results = model.train(
        data=str(DATA_YAML),
        epochs=2,
        imgsz=IMGSZ,
        batch=BATCH_SIZE,
        device=0 if DEVICE == "cuda" else "cpu",
        workers=WORKERS,
        cache=False,
        amp=True,
        project=str(PROJECT_ROOT / "runs"),
        name="smoke_test",
        exist_ok=True,
        verbose=True,
    )

    print("\n" + "=" * 55)
    print("  ✅ SMOKE TEST COMPLETED SUCCESSFULLY!")
    print("  Check runs/smoke_test/ for results.")
    print("=" * 55)

    return results


# ============================================
# SECTION 5: Full Training Function ✅
# ============================================

def train_model(epochs: int = 50, resume: bool = False):
    """
    Full YOLOv8n fine-tuning on IBEM dataset.

    Args:
        epochs: Number of training epochs (default: 50).
        resume: Resume from last checkpoint if True.

    Returns:
        Training results.
    """
    print("\n" + "=" * 55)
    print(f"  🚀 FULL TRAINING — {epochs} Epochs")
    print("=" * 55)

    # Verify data.yaml
    if not DATA_YAML.exists():
        print(f"❌ data.yaml not found at: {DATA_YAML}")
        return None

    # Clear GPU memory
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        print("✅ GPU memory cleared")

    # Load model
    if resume and (PROJECT_ROOT / "runs" / "train" / "weights" / "last.pt").exists():
        print("✅ Resuming from last checkpoint...")
        model = YOLO(str(PROJECT_ROOT / "runs" / "train" / "weights" / "last.pt"))
    else:
        model = YOLO("yolov8n.pt")
        print("✅ Starting from pretrained YOLOv8n")

    # Full training
    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=IMGSZ,
        batch=BATCH_SIZE,
        device=0 if DEVICE == "cuda" else "cpu",
        workers=WORKERS,
        cache=False,
        amp=True,
        patience=10,               # Early stopping patience
        save=True,
        save_period=10,             # Save checkpoint every 10 epochs
        project=str(PROJECT_ROOT / "runs"),
        name="train",
        exist_ok=True,
        verbose=True,
        # Hyperparameters safe for 4GB VRAM
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3,
        box=7.5,
        cls=0.5,
        mosaic=1.0,
        flipud=0.0,
        fliplr=0.5,
    )

    # Copy best weights to models/yolo_weights/best.pt
    train_best = PROJECT_ROOT / "runs" / "train" / "weights" / "best.pt"
    if train_best.exists():
        YOLO_BEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(train_best), str(YOLO_BEST))
        print(f"\n✅ Best weights saved to: {YOLO_BEST}")

    print("\n" + "=" * 55)
    print("  ✅ FULL TRAINING COMPLETED!")
    print("=" * 55)

    return results


# ============================================
# SECTION 6: Detector Inference ✅
# ============================================

def detect(
    image_input,
    model: Optional[YOLO] = None,
    conf_threshold: float = 0.25,
) -> List[Dict]:
    """
    Run YOLOv8n detection on a single image.

    Args:
        image_input: Path to image (str/Path) or PIL.Image or numpy array.
        model: YOLO model instance. Loads best.pt if None.
        conf_threshold: Minimum confidence threshold.

    Returns:
        List of detection dicts with keys:
            bbox, confidence, class_id, class_name
    """
    # Load model if not provided
    if model is None:
        model = load_model()

    # Run inference
    results = model.predict(
        source=image_input,
        conf=conf_threshold,
        imgsz=IMGSZ,
        device=0 if DEVICE == "cuda" else "cpu",
        verbose=False,
    )

    # Parse detections
    detections = []

    for result in results:
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            continue

        for i in range(len(boxes)):
            # Bounding box: [x1, y1, x2, y2] in pixels
            bbox = boxes.xyxy[i].cpu().numpy().tolist()
            conf = float(boxes.conf[i].cpu().numpy())
            cls_id = int(boxes.cls[i].cpu().numpy())
            cls_name = CLASS_NAMES.get(cls_id, "unknown")

            detections.append({
                "bbox": [round(c, 2) for c in bbox],
                "confidence": round(conf, 4),
                "class_id": cls_id,
                "class_name": cls_name,
            })

    return detections


# ============================================
# SECTION 7: Bounding Box Processing ✅
# ============================================

def sort_reading_order(detections: List[Dict]) -> List[Dict]:
    """
    Sort detections in reading order:
    - Top to bottom (primary)
    - Left to right (secondary)

    Uses y-center for vertical grouping with a tolerance band.

    Args:
        detections: List of detection dicts.

    Returns:
        Sorted list of detection dicts.
    """
    if not detections:
        return detections

    # Calculate center points
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        det["_y_center"] = (y1 + y2) / 2
        det["_x_center"] = (x1 + x2) / 2

    # Get average height for line grouping tolerance
    heights = [(det["bbox"][3] - det["bbox"][1]) for det in detections]
    avg_height = np.mean(heights) if heights else 20

    # Sort by y_center first, then x_center
    # Group items on the same "line" (within avg_height tolerance)
    sorted_dets = sorted(detections, key=lambda d: (d["_y_center"], d["_x_center"]))

    # Group into lines
    lines = []
    current_line = [sorted_dets[0]]

    for det in sorted_dets[1:]:
        # If y_center is close to the previous detection, same line
        if abs(det["_y_center"] - current_line[-1]["_y_center"]) < avg_height * 0.5:
            current_line.append(det)
        else:
            lines.append(current_line)
            current_line = [det]
    lines.append(current_line)

    # Sort each line left-to-right, then flatten
    result = []
    for line in lines:
        line_sorted = sorted(line, key=lambda d: d["_x_center"])
        result.extend(line_sorted)

    # Clean up temporary keys
    for det in result:
        det.pop("_y_center", None)
        det.pop("_x_center", None)

    return result


# ============================================
# SECTION 8: Crop Saving ✅
# ============================================

def crop_equations(
    image_input,
    detections: List[Dict],
    output_dir: Optional[Path] = None,
    page_num: int = 1,
) -> List[Dict]:
    """
    Crop detected equations from the image and save them.

    Args:
        image_input: Path to image or PIL.Image.
        detections: List of detection dicts from detect().
        output_dir: Directory to save crops. Uses default if None.
        page_num: Page number for naming crops.

    Returns:
        Updated detections with 'crop_path' added.
    """
    # Load image
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input).convert("RGB")
    else:
        img = image_input.convert("RGB")

    # Set output dir
    if output_dir is None:
        output_dir = CROPPED_OUTPUT
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_w, img_h = img.size

    for idx, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = det["bbox"]

        # Clamp to image bounds
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(img_w, int(x2))
        y2 = min(img_h, int(y2))

        # Skip invalid crops
        if x2 <= x1 or y2 <= y1:
            continue

        # Crop
        crop = img.crop((x1, y1, x2, y2))

        # Save
        crop_name = f"page{page_num:04d}_eq{idx:03d}_{det['class_name']}.png"
        crop_path = output_dir / crop_name
        crop.save(crop_path)

        # Add path to detection dict
        det["crop_path"] = str(crop_path)

    return detections


# ============================================
# SECTION 9: Full Page Detection Pipeline ✅
# ============================================

def detect_page(
    image_input,
    model: Optional[YOLO] = None,
    conf_threshold: float = 0.25,
    save_crops: bool = True,
    output_dir: Optional[Path] = None,
    page_num: int = 1,
) -> List[Dict]:
    """
    Complete detection pipeline for a single page:
    1. Run YOLOv8n detection
    2. Sort in reading order
    3. Crop and save equations

    Args:
        image_input: Path to image, PIL.Image, or numpy array.
        model: YOLO model instance (loads best.pt if None).
        conf_threshold: Detection confidence threshold.
        save_crops: Whether to save cropped equations.
        output_dir: Directory for crops.
        page_num: Page number for naming.

    Returns:
        List of detection dicts sorted in reading order.
    """
    # Step 1: Detect
    detections = detect(image_input, model=model, conf_threshold=conf_threshold)

    if not detections:
        print(f"  Page {page_num}: No equations detected.")
        return []

    # Step 2: Sort reading order
    detections = sort_reading_order(detections)

    # Step 3: Crop and save
    if save_crops:
        detections = crop_equations(
            image_input, detections,
            output_dir=output_dir, page_num=page_num,
        )

    print(f"  Page {page_num}: {len(detections)} equations detected "
          f"({sum(1 for d in detections if d['class_name'] == 'embedded')} embedded, "
          f"{sum(1 for d in detections if d['class_name'] == 'isolated')} isolated)")

    return detections


# ============================================
# SECTION 10: CLI / Test Entry Point ✅
# ============================================

def main():
    """
    CLI entry point for detector.py.

    Usage:
        python src/detector.py                   → Print config
        python src/detector.py smoke             → Run smoke test (2 epochs)
        python src/detector.py train             → Full training (50 epochs)
        python src/detector.py train 100         → Full training (100 epochs)
        python src/detector.py detect <image>    → Detect on single image
    """
    print_config()

    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python src/detector.py                  → Print config")
        print("  python src/detector.py smoke            → Smoke test (2 epochs)")
        print("  python src/detector.py train            → Full training (50 epochs)")
        print("  python src/detector.py train <epochs>   → Full training (N epochs)")
        print("  python src/detector.py detect <image>   → Detect equations in image")
        return

    command = sys.argv[1].lower()

    # ------ SMOKE TEST ------
    if command == "smoke":
        smoke_test_training()

    # ------ FULL TRAINING ------
    elif command == "train":
        epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 50
        train_model(epochs=epochs)

    # ------ DETECT ON IMAGE ------
    elif command == "detect":
        if len(sys.argv) < 3:
            print("❌ Please provide an image path.")
            print("   Example: python src/detector.py detect data/test_pdfs/sample.png")
            return

        image_path = sys.argv[2]
        if not Path(image_path).exists():
            print(f"❌ Image not found: {image_path}")
            return

        print(f"\n🔍 Detecting equations in: {image_path}")
        model = load_model()
        detections = detect_page(image_path, model=model)

        print(f"\n📊 Results: {len(detections)} equations found")
        for i, det in enumerate(detections, 1):
            print(f"  [{i}] {det['class_name']:10s} | "
                  f"conf={det['confidence']:.3f} | "
                  f"bbox={det['bbox']}")

    else:
        print(f"❌ Unknown command: {command}")


if __name__ == "__main__":
    main()