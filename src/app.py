# ============================================
# FILE: src/app.py
# PURPOSE: Streamlit Frontend — Upload PDF → View Extracted Equations
# RUN: streamlit run src/app.py
# 100% OFFLINE
# ============================================


# ============================================
# SECTION 1: Imports ✅
# ============================================

import sys
import json
import tempfile
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

# Fix path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import process_pdf, pdf_to_images
from src.detector import load_model as load_detector, DEVICE, CLASS_NAMES
from src.recognizer import load_model as load_recognizer

st.text("hello world")
# ============================================
# SECTION 2: Page Configuration ✅
# ============================================

st.set_page_config(
    page_title="Math Equation Extractor",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================
# SECTION 3: Custom CSS ✅
# ============================================

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .equation-box {
        background: #fafafa;
        border-left: 4px solid #1E88E5;
        padding: 10px 15px;
        margin: 8px 0;
        border-radius: 4px;
    }
    .isolated-tag {
        background: #E3F2FD;
        color: #1565C0;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .embedded-tag {
        background: #FFF3E0;
        color: #E65100;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ============================================
# SECTION 4: Sidebar ✅
# ============================================

def render_sidebar():
    """Render sidebar with settings and info."""

    st.sidebar.title("⚙️ Settings")

    # Confidence threshold
    conf_threshold = st.sidebar.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Lower = more detections (may include false positives). "
             "Higher = fewer but more accurate detections."
    )

    # PDF DPI
    dpi = st.sidebar.selectbox(
        "PDF Render Quality (DPI)",
        options=[150, 200, 300],
        index=1,
        help="Higher DPI = better quality but slower processing."
    )

    # Save options
    save_crops = st.sidebar.checkbox("Save Cropped Equations", value=True)
    save_json = st.sidebar.checkbox("Save Results JSON", value=True)

    # Hardware info
    st.sidebar.markdown("---")
    st.sidebar.title("💻 Hardware")

    if DEVICE == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        st.sidebar.success(f"🟢 GPU: {gpu_name}")
        st.sidebar.info(f"VRAM: {vram:.1f} GB")
    else:
        st.sidebar.warning("🟡 Running on CPU (slower)")

    # About
    st.sidebar.markdown("---")
    st.sidebar.title("ℹ️ About")
    st.sidebar.markdown("""
    **Math Equation Extractor**

    A 100% offline, edge-optimized pipeline for extracting
    mathematical equations from PDF documents.

    **Phase 1:** YOLOv8 Nano (Detection)
    **Phase 2:** pix2tex ViT (Recognition)

    Built with ❤️ using PyTorch & Streamlit
    """)

    return conf_threshold, dpi, save_crops, save_json


# ============================================
# SECTION 5: Main Header ✅
# ============================================

def render_header():
    """Render main page header."""
    st.markdown('<p class="main-header">📐 Math Equation Extractor</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Upload a PDF → Detect Equations → Extract LaTeX | 100% Offline</p>',
        unsafe_allow_html=True,
    )


# ============================================
# SECTION 6: Results Display ✅
# ============================================

def render_metrics(results: dict):
    """Render summary metrics cards."""
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("📄 Pages", results["total_pages"])
    with col2:
        st.metric("🔢 Total Equations", results["total_equations"])
    with col3:
        embedded = sum(1 for r in results["results"] if r["class"] == "embedded")
        st.metric("📝 Embedded", embedded)
    with col4:
        isolated = sum(1 for r in results["results"] if r["class"] == "isolated")
        st.metric("🔲 Isolated", isolated)
    with col5:
        st.metric("⏱️ Time", f"{results['processing_time_seconds']:.1f}s")


def render_equations(results: dict, page_images: list):
    """Render detected equations organized by page."""

    equations = results["results"]

    if not equations:
        st.warning("No equations detected in this PDF.")
        return

    # Group by page
    pages = {}
    for eq in equations:
        page_num = eq["page"]
        if page_num not in pages:
            pages[page_num] = []
        pages[page_num].append(eq)

    # Page selector
    page_numbers = sorted(pages.keys())
    selected_page = st.selectbox(
        "📄 Select Page",
        options=page_numbers,
        format_func=lambda x: f"Page {x} ({len(pages[x])} equations)",
    )

    # Display selected page
    col_img, col_eq = st.columns([1, 1])

    # Left: Page image
    with col_img:
        st.subheader(f"📄 Page {selected_page}")
        if selected_page <= len(page_images):
            st.image(page_images[selected_page - 1], use_container_width=True)

    # Right: Equations
    with col_eq:
        st.subheader(f"🔢 Equations ({len(pages[selected_page])})")

        for eq in pages[selected_page]:
            # Equation type tag
            tag_class = "isolated-tag" if eq["class"] == "isolated" else "embedded-tag"
            tag_label = eq["class"].upper()

            st.markdown(
                f'<span class="{tag_class}">{tag_label}</span> '
                f'&nbsp; Confidence: **{eq["confidence"]:.1%}**',
                unsafe_allow_html=True,
            )

            # Show cropped image if available
            crop_path = eq.get("crop_path", "")
            if crop_path and Path(crop_path).exists():
                crop_img = Image.open(crop_path)
                st.image(crop_img, caption=f"Equation #{eq['equation_id']}", width=400)

            # Show LaTeX
            latex = eq.get("latex", "")
            if latex:
                # Rendered LaTeX
                try:
                    st.latex(latex)
                except Exception:
                    st.code(latex, language="latex")

                # Raw LaTeX (expandable)
                with st.expander("📋 Raw LaTeX"):
                    st.code(latex, language="latex")
            else:
                st.warning("LaTeX not recognized")

            st.markdown("---")


# ============================================
# SECTION 7: Download Results ✅
# ============================================

def render_downloads(results: dict):
    """Render download buttons for results."""

    st.subheader("📥 Download Results")

    col1, col2 = st.columns(2)

    # JSON download
    with col1:
        json_str = json.dumps(results, indent=2, ensure_ascii=False)
        st.download_button(
            label="📄 Download JSON",
            data=json_str,
            file_name=f"{results['pdf_name']}_equations.json",
            mime="application/json",
        )

    # LaTeX-only text download
    with col2:
        latex_lines = []
        for eq in results["results"]:
            latex_lines.append(
                f"% Page {eq['page']} | Eq #{eq['equation_id']} | {eq['class']} | conf={eq['confidence']:.3f}"
            )
            if eq["latex"]:
                if eq["class"] == "isolated":
                    latex_lines.append(f"$$ {eq['latex']} $$")
                else:
                    latex_lines.append(f"$ {eq['latex']} $")
            latex_lines.append("")

        latex_text = "\n".join(latex_lines)
        st.download_button(
            label="📝 Download LaTeX",
            data=latex_text,
            file_name=f"{results['pdf_name']}_equations.tex",
            mime="text/plain",
        )


# ============================================
# SECTION 8: Main App Logic ✅
# ============================================

def main():
    """Main Streamlit app."""

    # Sidebar
    conf_threshold, dpi, save_crops, save_json = render_sidebar()

    # Header
    render_header()

    # File uploader
    uploaded_file = st.file_uploader(
        "📂 Upload a PDF file",
        type=["pdf"],
        help="Upload a PDF containing mathematical equations.",
    )

    if uploaded_file is None:
        # Show instructions when no file uploaded
        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### 1️⃣ Upload")
            st.markdown("Upload any PDF with math equations")

        with col2:
            st.markdown("### 2️⃣ Detect")
            st.markdown("YOLOv8 Nano finds all formulas")

        with col3:
            st.markdown("### 3️⃣ Extract")
            st.markdown("pix2tex converts them to LaTeX")

        return

    # Process button
    if st.button("🚀 Extract Equations", type="primary", use_container_width=True):

        # Save uploaded file to temp location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name

        # Progress bar
        progress_bar = st.progress(0, text="Starting pipeline...")

        try:
            # Step 1: Convert PDF to images
            progress_bar.progress(10, text="📄 Converting PDF to images...")
            page_images = pdf_to_images(tmp_path, dpi=dpi)

            if not page_images:
                st.error("❌ Failed to convert PDF to images.")
                return

            # Step 2: Process PDF
            progress_bar.progress(20, text="🔍 Detecting and recognizing equations...")

            results = process_pdf(
                pdf_path=tmp_path,
                conf_threshold=conf_threshold,
                save_crops=save_crops,
                save_results=save_json,
                dpi=dpi,
            )

            progress_bar.progress(100, text="✅ Complete!")

            # Store results in session
            st.session_state["results"] = results
            st.session_state["page_images"] = page_images

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            return

        finally:
            # Clean up temp file
            Path(tmp_path).unlink(missing_ok=True)

    # Display results if available
    if "results" in st.session_state and st.session_state["results"]:
        results = st.session_state["results"]
        page_images = st.session_state.get("page_images", [])

        st.markdown("---")

        # Metrics
        render_metrics(results)

        st.markdown("---")

        # Equations
        render_equations(results, page_images)

        st.markdown("---")

        # Downloads
        render_downloads(results)


# ============================================
# SECTION 9: Run App ✅
# ============================================

if __name__ == "__main__":
    main()