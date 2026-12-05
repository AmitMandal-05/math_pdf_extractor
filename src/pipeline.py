# ============================================
# FILE: src/pipeline.py
# PURPOSE: Full Pipeline — PDF → Equations → LaTeX
# FLOW: PDF → PyMuPDF → Images → YOLOv8n → Crops → pix2tex → LaTeX
# 100% OFFLINE
# ============================================


# ============================================
# SECTION 1: Imports ✅
# ============================================

import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Optional

import torch
import numpy as np
from PIL import Image

# PDF processing
import fitz  # PyMuPDF

# Our modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.detector import load_model as load_detector, detect_page, DEVICE
from src.recognizer import load_model as load_recognizer, recognize


# ============================================
# SECTION 2: Configuration ✅
# ============================================

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Paths
CROPPED_OUTPUT = PROJECT_ROOT / "outputs" / "cropped_equations"
RESULTS_OUTPUT = PROJECT_ROOT / "outputs" / "results"

# PDF to Image settings
PDF_DPI = 200  # Resolution for PDF rendering (higher = better quality, more VRAM)


def print_config():
    """Print pipeline configuration."""
    print("=" * 55)
    print("       PIPELINE CONFIGURATION")
    print("=" * 55)
    print(f"  Project Root  : {PROJECT_ROOT}")
    print(f"  Crop Output   : {CROPPED_OUTPUT}")
    print(f"  Results Output: {RESULTS_OUTPUT}")
    print(f"  PDF DPI       : {PDF_DPI}")
    print(f"  Device        : {DEVICE}")
    if DEVICE == "cuda":
        print(f"  GPU           : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  VRAM          : {vram:.2f} GB")
    print("=" * 55)


# ============================================
# SECTION 3: PDF to Images (PyMuPDF) ✅
# ============================================

def pdf_to_images(pdf_path: str, dpi: int = PDF_DPI) -> List[Image.Image]:
    """
    Convert PDF pages to PIL Images using PyMuPDF.

    Args:
        pdf_path: Path to PDF file.
        dpi: Resolution for rendering (default: 200).

    Returns:
        List of PIL.Image (one per page).
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        print(f"❌ PDF not found: {pdf_path}")
        return []

    if not pdf_path.suffix.lower() == ".pdf":
        print(f"❌ Not a PDF file: {pdf_path}")
        return []

    print(f"\n📄 Opening PDF: {pdf_path.name}")

    doc = fitz.open(str(pdf_path))
    images = []

    zoom = dpi / 72  # PyMuPDF default is 72 DPI
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=matrix)

        # Convert to PIL Image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)

    doc.close()

    print(f"  ✅ Converted {len(images)} pages ({images[0].size[0]}x{images[0].size[1]} px)")
    return images


# ============================================
# SECTION 4: Process Single Page ✅
# ============================================

def process_page(
    page_image: Image.Image,
    page_num: int,
    detector_model,
    recognizer_model,
    conf_threshold: float = 0.25,
    save_crops: bool = True,
    output_dir: Optional[Path] = None,
) -> List[Dict]:
    """
    Process a single page: detect equations → crop → recognize LaTeX.

    Args:
        page_image: PIL Image of the page.
        page_num: Page number (1-indexed).
        detector_model: YOLOv8 model instance.
        recognizer_model: pix2tex model instance.
        conf_threshold: Detection confidence threshold.
        save_crops: Whether to save cropped equations.
        output_dir: Directory for crops.

    Returns:
        List of equation dicts with all info.
    """
    # Step 1: Detect equations
    detections = detect_page(
        image_input=page_image,
        model=detector_model,
        conf_threshold=conf_threshold,
        save_crops=save_crops,
        output_dir=output_dir,
        page_num=page_num,
    )

    if not detections:
        return []

    # Step 2: Recognize LaTeX for each detection
    img_array = np.array(page_image)

    for idx, det in enumerate(detections, 1):
        x1, y1, x2, y2 = det["bbox"]

        # Clamp to image bounds
        h, w = img_array.shape[:2]
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(w, int(x2))
        y2 = min(h, int(y2))

        # Skip invalid crops
        if x2 <= x1 or y2 <= y1:
            det["latex"] = ""
            continue

        # Crop from original image
        crop = page_image.crop((x1, y1, x2, y2))

        # Recognize LaTeX
        latex = recognize(crop, model=recognizer_model)
        det["latex"] = latex

    return detections


# ============================================
# SECTION 5: Process Full PDF ✅
# ============================================

def process_pdf(
    pdf_path: str,
    conf_threshold: float = 0.25,
    save_crops: bool = True,
    save_results: bool = True,
    dpi: int = PDF_DPI,
) -> Dict:
    """
    Full pipeline: PDF → Pages → Detect → Crop → Recognize → Results.

    Args:
        pdf_path: Path to PDF file.
        conf_threshold: Detection confidence threshold.
        save_crops: Whether to save cropped equation images.
        save_results: Whether to save results JSON.
        dpi: PDF rendering resolution.

    Returns:
        Dict with 'pdf', 'pages', 'total_equations', 'results', 'time'.
    """
    start_time = time.time()

    pdf_name = Path(pdf_path).stem

    print("\n" + "=" * 55)
    print(f"  🚀 PROCESSING: {Path(pdf_path).name}")
    print("=" * 55)

    # Step 1: Convert PDF to images
    page_images = pdf_to_images(pdf_path, dpi=dpi)

    if not page_images:
        return {"pdf": str(pdf_path), "pages": 0, "total_equations": 0, "results": []}

    # Step 2: Load models
    print("\n⏳ Loading models...")

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    detector_model = load_detector()
    recognizer_model = load_recognizer()
    print("✅ Both models loaded!\n")

    # Step 3: Process each page
    crop_dir = CROPPED_OUTPUT / pdf_name
    crop_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    total_equations = 0

    for page_num, page_img in enumerate(page_images, 1):
        print(f"\n📄 Page {page_num}/{len(page_images)}")
        print("-" * 40)

        # Process page
        detections = process_page(
            page_image=page_img,
            page_num=page_num,
            detector_model=detector_model,
            recognizer_model=recognizer_model,
            conf_threshold=conf_threshold,
            save_crops=save_crops,
            output_dir=crop_dir,
        )

        # Build page results
        for eq_idx, det in enumerate(detections, 1):
            total_equations += 1
            result = {
                "page": page_num,
                "equation_id": total_equations,
                "equation_on_page": eq_idx,
                "class": det["class_name"],
                "confidence": det["confidence"],
                "bbox": det["bbox"],
                "latex": det.get("latex", ""),
                "crop_path": det.get("crop_path", ""),
            }
            all_results.append(result)

        # Clear GPU cache between pages
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Step 4: Build final output
    elapsed = time.time() - start_time

    output = {
        "pdf": str(pdf_path),
        "pdf_name": pdf_name,
        "total_pages": len(page_images),
        "total_equations": total_equations,
        "processing_time_seconds": round(elapsed, 2),
        "confidence_threshold": conf_threshold,
        "results": all_results,
    }

    # Step 5: Save results
    if save_results:
        RESULTS_OUTPUT.mkdir(parents=True, exist_ok=True)
        results_file = RESULTS_OUTPUT / f"{pdf_name}_results.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to: {results_file}")

    # Step 6: Print summary
    print("\n" + "=" * 55)
    print(f"  ✅ PIPELINE COMPLETE!")
    print("=" * 55)
    print(f"  PDF           : {Path(pdf_path).name}")
    print(f"  Pages         : {len(page_images)}")
    print(f"  Equations     : {total_equations}")
    print(f"  Time          : {elapsed:.1f} seconds")
    print(f"  Speed         : {elapsed/len(page_images):.2f} sec/page")

    # Equation type breakdown
    embedded = sum(1 for r in all_results if r["class"] == "embedded")
    isolated = sum(1 for r in all_results if r["class"] == "isolated")
    recognized = sum(1 for r in all_results if r["latex"])

    print(f"  Embedded      : {embedded}")
    print(f"  Isolated      : {isolated}")
    print(f"  LaTeX found   : {recognized}/{total_equations}")

    if save_crops:
        print(f"  Crops saved   : {crop_dir}")
    if save_results:
        print(f"  Results JSON  : {RESULTS_OUTPUT / f'{pdf_name}_results.json'}")

    print("=" * 55)

    return output


# ============================================
# SECTION 6: Quick Preview of Results ✅
# ============================================

def preview_results(results: Dict, max_show: int = 10):
    """
    Print a quick preview of extracted equations.

    Args:
        results: Output dict from process_pdf().
        max_show: Maximum equations to display.
    """
    if not results or not results.get("results"):
        print("❌ No results to preview.")
        return

    equations = results["results"]
    show_count = min(max_show, len(equations))

    print(f"\n📊 Preview: First {show_count} of {len(equations)} equations")
    print("-" * 70)

    for eq in equations[:show_count]:
        latex_preview = eq["latex"][:60] + "..." if len(eq["latex"]) > 60 else eq["latex"]
        print(
            f"  Page {eq['page']:3d} | "
            f"#{eq['equation_id']:3d} | "
            f"{eq['class']:10s} | "
            f"conf={eq['confidence']:.3f} | "
            f"LaTeX: {latex_preview}"
        )

    print("-" * 70)


# ============================================
# SECTION 7: Load Saved Results ✅
# ============================================

def load_results(pdf_name: str) -> Optional[Dict]:
    """
    Load previously saved results JSON.

    Args:
        pdf_name: PDF filename (without extension).

    Returns:
        Results dict or None if not found.
    """
    results_file = RESULTS_OUTPUT / f"{pdf_name}_results.json"

    if not results_file.exists():
        print(f"❌ Results not found: {results_file}")
        return None

    with open(results_file, "r", encoding="utf-8") as f:
        results = json.load(f)

    print(f"✅ Loaded results: {results_file}")
    print(f"   Pages: {results['total_pages']}, Equations: {results['total_equations']}")

    return results


# ============================================
# SECTION 8: CLI / Test Entry Point ✅
# ============================================

def main():
    """
    CLI entry point for pipeline.py.

    Usage:
        python src/pipeline.py                      → Print config
        python src/pipeline.py run <pdf_path>       → Process a PDF
        python src/pipeline.py preview <pdf_name>   → Preview saved results
    """
    print_config()

    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python src/pipeline.py                     → Print config")
        print("  python src/pipeline.py run <pdf_path>      → Process a PDF")
        print("  python src/pipeline.py preview <pdf_name>  → Preview saved results")
        return

    command = sys.argv[1].lower()

    # ------ PROCESS PDF ------
    if command == "run":
        if len(sys.argv) < 3:
            print("❌ Please provide a PDF path.")
            print("   Example: python src/pipeline.py run data/test_pdfs/sample.pdf")
            return

        pdf_path = sys.argv[2]
        if not Path(pdf_path).exists():
            print(f"❌ PDF not found: {pdf_path}")
            return

        results = process_pdf(pdf_path)
        preview_results(results)

    # ------ PREVIEW RESULTS ------
    elif command == "preview":
        if len(sys.argv) < 3:
            print("❌ Please provide a PDF name.")
            print("   Example: python src/pipeline.py preview sample")
            return

        pdf_name = sys.argv[2]
        results = load_results(pdf_name)
        if results:
            preview_results(results)

    else:
        print(f"❌ Unknown command: {command}")


if __name__ == "__main__":
    main()