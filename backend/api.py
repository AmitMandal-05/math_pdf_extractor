# ============================================
# FILE: backend/api.py
# PURPOSE: FastAPI REST API for Math Equation Extraction
# RUN: python backend/api.py
# ============================================

import sys
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

# Fix imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import process_pdf

# ============================================
# App Setup
# ============================================

app = FastAPI(
    title="Math Equation Extractor API",
    description="Extract mathematical equations from PDFs using YOLOv8 + pix2tex",
    version="1.0.0",
)

# Allow frontend to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend files
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# Serve cropped equations as static files
CROPS_DIR = PROJECT_ROOT / "outputs" / "cropped_equations"
CROPS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/crops", StaticFiles(directory=str(CROPS_DIR)), name="crops")


# ============================================
# Routes
# ============================================

@app.get("/")
async def home():
    """Serve the frontend HTML page."""
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "Math Equation Extractor API is running!"}


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    import torch
    return {
        "status": "ok",
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


@app.post("/api/extract")
async def extract_equations(
    file: UploadFile = File(...),
    confidence: float = 0.25,
    dpi: int = 200,
):
    """
    Upload a PDF and extract all mathematical equations.

    Returns JSON with detected equations and their LaTeX.
    """
    # Validate file type
    if not file.filename.lower().endswith(".pdf"):
        return JSONResponse(
            status_code=400,
            content={"error": "Only PDF files are accepted."},
        )

    # Save uploaded file to temp location
    tmp_dir = tempfile.mkdtemp()
    tmp_path = Path(tmp_dir) / file.filename
    
    try:
        with open(tmp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Run pipeline
        results = process_pdf(
            pdf_path=str(tmp_path),
            conf_threshold=confidence,
            save_crops=True,
            save_results=True,
            dpi=dpi,
        )

        # Fix crop paths for web access
        pdf_name = results.get("pdf_name", "")
        for eq in results.get("results", []):
            crop_path = eq.get("crop_path", "")
            if crop_path:
                crop_filename = Path(crop_path).name
                eq["crop_url"] = f"/crops/{pdf_name}/{crop_filename}"

        return results

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
        )

    finally:
        # Cleanup temp file
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ============================================
# Run Server
# ============================================

if __name__ == "__main__":
    print("=" * 55)
    print("  🚀 Math Equation Extractor — API Server")
    print("=" * 55)
    print(f"  Frontend: http://localhost:8000")
    print(f"  API Docs: http://localhost:8000/docs")
    print("=" * 55)

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )