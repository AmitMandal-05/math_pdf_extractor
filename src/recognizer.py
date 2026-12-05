# ============================================
# FILE: src/recognizer.py
# PURPOSE: Phase 2 — Mathematical Expression Recognition (MER)
# MODEL: pix2tex / LaTeX-OCR (ViT-based)
# INPUT: Cropped equation images
# OUTPUT: LaTeX markup strings
# ============================================


# ============================================
# SECTION 1: Imports ✅
# ============================================

import sys
from pathlib import Path
from typing import Optional, List, Dict

import torch
import numpy as np
from PIL import Image
from pix2tex.cli import LatexOCR


# ============================================
# SECTION 2: Configuration ✅
# ============================================

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Paths
CROPPED_INPUT = PROJECT_ROOT / "outputs" / "cropped_equations"
RESULTS_OUTPUT = PROJECT_ROOT / "outputs" / "results"

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def print_config():
    """Print recognizer configuration."""
    print("=" * 55)
    print("       RECOGNIZER CONFIGURATION")
    print("=" * 55)
    print(f"  Project Root  : {PROJECT_ROOT}")
    print(f"  Crop Input    : {CROPPED_INPUT}")
    print(f"  Results Output: {RESULTS_OUTPUT}")
    print(f"  Device        : {DEVICE}")
    if DEVICE == "cuda":
        print(f"  GPU           : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  VRAM          : {vram:.2f} GB")
    print("=" * 55)


# ============================================
# SECTION 3: Model Loading ✅
# ============================================

# Global model instance (loaded once, reused)
_model_instance: Optional[LatexOCR] = None


def load_model() -> LatexOCR:
    """
    Load pix2tex LaTeX-OCR model.
    Uses singleton pattern — loads only once.
    Pretrained weights auto-download on first run (~100 MB).

    Returns:
        LatexOCR model instance.
    """
    global _model_instance

    if _model_instance is not None:
        return _model_instance

    print("⏳ Loading pix2tex LaTeX-OCR model...")

    # Clear GPU memory before loading
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    _model_instance = LatexOCR()

    print("✅ pix2tex model loaded successfully!")
    return _model_instance


# ============================================
# SECTION 4: Image Preprocessing ✅
# ============================================

def preprocess_image(image_input) -> Image.Image:
    """
    Preprocess image for pix2tex.
    pix2tex works best with:
    - RGB images
    - White background, black text
    - Reasonable resolution (not too large)

    Args:
        image_input: Path (str/Path), PIL.Image, or numpy array.

    Returns:
        Preprocessed PIL.Image in RGB.
    """
    # Load image
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input)
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input)
    else:
        img = image_input

    # Convert to RGB
    if img.mode != "RGB":
        # Handle grayscale (L) and RGBA
        if img.mode == "L":
            img = img.convert("RGB")
        elif img.mode == "RGBA":
            # Paste on white background
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[3])
            img = background
        else:
            img = img.convert("RGB")

    # Resize if too large (pix2tex works best with smaller images)
    max_dim = 1024
    if max(img.size) > max_dim:
        ratio = max_dim / max(img.size)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.LANCZOS)

    return img


# ============================================
# SECTION 5: Single Image Recognition ✅
# ============================================

def recognize(image_input, model: Optional[LatexOCR] = None) -> str:
    """
    Recognize LaTeX from a single equation image.

    Args:
        image_input: Path (str/Path), PIL.Image, or numpy array.
        model: LatexOCR instance. Loads if None.

    Returns:
        LaTeX string. Returns empty string on failure.
    """
    # Load model
    if model is None:
        model = load_model()

    # Preprocess
    try:
        img = preprocess_image(image_input)
    except Exception as e:
        print(f"  ⚠️ Image preprocessing failed: {e}")
        return ""

    # Recognize
    try:
        latex = model(img)

        # Clean up the output
        latex = clean_latex(latex)

        return latex

    except Exception as e:
        print(f"  ⚠️ LaTeX recognition failed: {e}")
        return ""


# ============================================
# SECTION 6: LaTeX Cleaning ✅
# ============================================

def clean_latex(latex: str) -> str:
    """
    Clean and normalize LaTeX output from pix2tex.

    Args:
        latex: Raw LaTeX string from pix2tex.

    Returns:
        Cleaned LaTeX string.
    """
    if not latex:
        return ""

    # Strip whitespace
    latex = latex.strip()

    # Remove surrounding $$ or $ if present
    if latex.startswith("$$") and latex.endswith("$$"):
        latex = latex[2:-2].strip()
    elif latex.startswith("$") and latex.endswith("$"):
        latex = latex[1:-1].strip()

    # Remove \displaystyle if at the beginning
    if latex.startswith("\\displaystyle"):
        latex = latex[len("\\displaystyle"):].strip()

    return latex


# ============================================
# SECTION 7: Batch Recognition ✅
# ============================================

def recognize_batch(
    image_inputs: List,
    model: Optional[LatexOCR] = None,
) -> List[str]:
    """
    Recognize LaTeX from multiple equation images.

    Args:
        image_inputs: List of image paths, PIL.Images, or numpy arrays.
        model: LatexOCR instance. Loads if None.

    Returns:
        List of LaTeX strings.
    """
    if model is None:
        model = load_model()

    results = []
    total = len(image_inputs)

    for idx, img_input in enumerate(image_inputs, 1):
        latex = recognize(img_input, model=model)
        results.append(latex)

        # Progress
        if idx % 10 == 0 or idx == total:
            print(f"  Recognized {idx}/{total} equations")

    return results


# ============================================
# SECTION 8: Recognition with Detection Dict ✅
# ============================================

def recognize_detections(
    detections: List[Dict],
    model: Optional[LatexOCR] = None,
) -> List[Dict]:
    """
    Add LaTeX to detection dicts from detector.py.

    Expects each detection to have 'crop_path' key
    (added by detector.crop_equations).

    Args:
        detections: List of detection dicts from detector.
        model: LatexOCR instance.

    Returns:
        Updated detections with 'latex' key added.
    """
    if model is None:
        model = load_model()

    total = len(detections)
    success = 0

    for idx, det in enumerate(detections, 1):
        crop_path = det.get("crop_path", "")

        if crop_path and Path(crop_path).exists():
            latex = recognize(crop_path, model=model)
            det["latex"] = latex
            if latex:
                success += 1
        else:
            det["latex"] = ""
            print(f"  ⚠️ Crop not found: {crop_path}")

        # Progress
        if idx % 10 == 0 or idx == total:
            print(f"  Recognized {idx}/{total} equations")

    print(f"\n  ✅ Successfully recognized {success}/{total} equations")
    return detections


# ============================================
# SECTION 9: Recognize from Folder ✅
# ============================================

def recognize_folder(
    folder_path: Optional[Path] = None,
    model: Optional[LatexOCR] = None,
) -> List[Dict]:
    """
    Recognize all equation images in a folder.

    Args:
        folder_path: Path to folder with cropped equations.
                     Uses default cropped_equations folder if None.
        model: LatexOCR instance.

    Returns:
        List of dicts with 'image', 'latex' keys.
    """
    if folder_path is None:
        folder_path = CROPPED_INPUT

    folder_path = Path(folder_path)

    if not folder_path.exists():
        print(f"❌ Folder not found: {folder_path}")
        return []

    # Find all images
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    image_files = sorted([
        f for f in folder_path.iterdir()
        if f.suffix.lower() in image_extensions
    ])

    if not image_files:
        print(f"❌ No images found in: {folder_path}")
        return []

    print(f"📂 Found {len(image_files)} equation images in: {folder_path}")

    if model is None:
        model = load_model()

    results = []
    for idx, img_path in enumerate(image_files, 1):
        latex = recognize(img_path, model=model)
        results.append({
            "image": str(img_path),
            "filename": img_path.name,
            "latex": latex,
        })

        if idx % 10 == 0 or idx == len(image_files):
            print(f"  Recognized {idx}/{len(image_files)} equations")

    success = sum(1 for r in results if r["latex"])
    print(f"\n✅ Successfully recognized {success}/{len(image_files)} equations")

    return results


# ============================================
# SECTION 10: CLI / Test Entry Point ✅
# ============================================

def main():
    """
    CLI entry point for recognizer.py.

    Usage:
        python src/recognizer.py                   → Print config
        python src/recognizer.py test              → Test with sample
        python src/recognizer.py image <path>      → Recognize single image
        python src/recognizer.py folder [path]     → Recognize all in folder
    """
    print_config()

    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python src/recognizer.py                  → Print config")
        print("  python src/recognizer.py test             → Load model test")
        print("  python src/recognizer.py image <path>     → Recognize one image")
        print("  python src/recognizer.py folder [path]    → Recognize folder")
        return

    command = sys.argv[1].lower()

    # ------ TEST MODEL LOADING ------
    if command == "test":
        print("\n⏳ Testing pix2tex model loading...")
        model = load_model()
        print("✅ Model loaded and ready for inference!")

    # ------ RECOGNIZE SINGLE IMAGE ------
    elif command == "image":
        if len(sys.argv) < 3:
            print("❌ Please provide an image path.")
            print("   Example: python src/recognizer.py image outputs/cropped_equations/eq001.png")
            return

        image_path = sys.argv[2]
        if not Path(image_path).exists():
            print(f"❌ Image not found: {image_path}")
            return

        print(f"\n🔍 Recognizing: {image_path}")
        model = load_model()
        latex = recognize(image_path, model=model)

        print(f"\n📊 Result:")
        print(f"  LaTeX: {latex}")

    # ------ RECOGNIZE FOLDER ------
    elif command == "folder":
        folder = sys.argv[2] if len(sys.argv) > 2 else None
        results = recognize_folder(folder_path=folder)

        if results:
            print(f"\n📊 Results:")
            for r in results:
                print(f"  {r['filename']:40s} → {r['latex']}")

    else:
        print(f"❌ Unknown command: {command}")


if __name__ == "__main__":
    main()