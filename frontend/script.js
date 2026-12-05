// ============================================
// FILE: frontend/script.js
// PURPOSE: Upload, Extract, Display Logic
// ============================================

const API_BASE = "";  // Same origin

// ====== DOM ELEMENTS ======
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const fileInfo = document.getElementById("fileInfo");
const fileName = document.getElementById("fileName");
const fileSize = document.getElementById("fileSize");
const removeFile = document.getElementById("removeFile");
const confidence = document.getElementById("confidence");
const confValue = document.getElementById("confValue");
const dpi = document.getElementById("dpi");
const extractBtn = document.getElementById("extractBtn");
const progressSection = document.getElementById("progressSection");
const progressFill = document.getElementById("progressFill");
const progressText = document.getElementById("progressText");
const errorBox = document.getElementById("errorBox");
const errorText = document.getElementById("errorText");
const metricsSection = document.getElementById("metricsSection");
const resultsSection = document.getElementById("resultsSection");
const pageSelect = document.getElementById("pageSelect");
const equationsList = document.getElementById("equationsList");
const gpuBadge = document.getElementById("gpuBadge");
const downloadJson = document.getElementById("downloadJson");
const downloadLatex = document.getElementById("downloadLatex");

let selectedFile = null;
let currentResults = null;

// ====== HEALTH CHECK ======
async function checkHealth() {
    try {
        const res = await fetch(`${API_BASE}/api/health`);
        const data = await res.json();
        if (data.cuda) {
            gpuBadge.textContent = `🟢 GPU: ${data.gpu}`;
            gpuBadge.classList.remove("error");
        } else {
            gpuBadge.textContent = `🟡 Running on CPU`;
            gpuBadge.classList.add("error");
        }
    } catch (e) {
        gpuBadge.textContent = `🔴 API not connected`;
        gpuBadge.classList.add("error");
    }
}
checkHealth();

// ====== FILE UPLOAD ======

// Click to browse
dropZone.addEventListener("click", () => fileInput.click());

// File selected via browse
fileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

// Drag & Drop
dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});

function handleFile(file) {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
        showError("Please upload a PDF file.");
        return;
    }
    selectedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = `(${(file.size / 1024 / 1024).toFixed(2)} MB)`;
    fileInfo.style.display = "flex";
    dropZone.style.display = "none";
    extractBtn.disabled = false;
    hideError();
}

// Remove file
removeFile.addEventListener("click", () => {
    selectedFile = null;
    fileInput.value = "";
    fileInfo.style.display = "none";
    dropZone.style.display = "block";
    extractBtn.disabled = true;
    hideResults();
});

// Confidence slider
confidence.addEventListener("input", () => {
    confValue.textContent = confidence.value;
});

// ====== EXTRACT EQUATIONS ======
extractBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    hideError();
    hideResults();
    showProgress();
    extractBtn.disabled = true;

    const formData = new FormData();
    formData.append("file", selectedFile);

    const confVal = confidence.value;
    const dpiVal = dpi.value;

    try {
        updateProgress(30, "🔍 Detecting and recognizing equations...");

        const res = await fetch(
            `${API_BASE}/api/extract?confidence=${confVal}&dpi=${dpiVal}`,
            { method: "POST", body: formData }
        );

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.error || "Server error");
        }

        updateProgress(90, "📊 Building results...");

        const data = await res.json();
        currentResults = data;

        updateProgress(100, "✅ Complete!");

        setTimeout(() => {
            hideProgress();
            showResults(data);
        }, 500);

    } catch (e) {
        hideProgress();
        showError(e.message || "Something went wrong.");
    }

    extractBtn.disabled = false;
});

// ====== PROGRESS ======
function showProgress() {
    progressSection.style.display = "block";
    progressFill.style.width = "10%";
    progressText.textContent = "Initializing pipeline...";
}

function updateProgress(percent, text) {
    progressFill.style.width = `${percent}%`;
    progressText.textContent = text;
}

function hideProgress() {
    progressSection.style.display = "none";
    progressFill.style.width = "0%";
}

// ====== ERROR ======
function showError(msg) {
    errorBox.style.display = "block";
    errorText.textContent = msg;
}

function hideError() {
    errorBox.style.display = "none";
}

// ====== RESULTS ======
function showResults(data) {
    // Metrics
    const embedded = data.results.filter(r => r.class === "embedded").length;
    const isolated = data.results.filter(r => r.class === "isolated").length;

    document.getElementById("metricPages").textContent = data.total_pages;
    document.getElementById("metricTotal").textContent = data.total_equations;
    document.getElementById("metricEmbedded").textContent = embedded;
    document.getElementById("metricIsolated").textContent = isolated;
    document.getElementById("metricTime").textContent = `${data.processing_time_seconds}s`;

    metricsSection.style.display = "grid";

    // Page selector
    const pages = [...new Set(data.results.map(r => r.page))].sort((a, b) => a - b);
    pageSelect.innerHTML = "";

    pages.forEach(p => {
        const count = data.results.filter(r => r.page === p).length;
        const opt = document.createElement("option");
        opt.value = p;
        opt.textContent = `Page ${p} (${count} equations)`;
        pageSelect.appendChild(opt);
    });

    if (pages.length === 0) {
        const opt = document.createElement("option");
        opt.textContent = "No equations found";
        pageSelect.appendChild(opt);
    }

    // Show first page
    if (pages.length > 0) {
        renderPage(pages[0], data.results);
    }

    pageSelect.addEventListener("change", () => {
        renderPage(parseInt(pageSelect.value), data.results);
    });

    resultsSection.style.display = "block";
}

function renderPage(pageNum, results) {
    const pageEqs = results.filter(r => r.page === pageNum);
    equationsList.innerHTML = "";

    pageEqs.forEach(eq => {
        const card = document.createElement("div");
        card.className = "equation-card";

        const tagClass = eq.class === "isolated" ? "isolated" : "embedded";
        const confPercent = (eq.confidence * 100).toFixed(1);

        // Crop image
        let cropHtml = "";
        if (eq.crop_url) {
            cropHtml = `<img class="eq-crop" src="${eq.crop_url}" alt="Equation #${eq.equation_id}">`;
        }

        // LaTeX
        const latex = eq.latex || "";
        const latexDisplay = eq.class === "isolated" ? `\\[${latex}\\]` : `\\(${latex}\\)`;

        card.innerHTML = `
            <div class="eq-header">
                <span class="eq-id">Equation #${eq.equation_id}</span>
                <span class="eq-tag ${tagClass}">${eq.class}</span>
                <span class="eq-confidence">Confidence: ${confPercent}%</span>
            </div>
            ${cropHtml}
            <div class="eq-latex-rendered">${latexDisplay}</div>
            <details class="eq-latex-raw">
                <summary>📋 View Raw LaTeX</summary>
                <pre>${escapeHtml(latex)}</pre>
                <button class="btn-copy" onclick="copyLatex('${escapeJs(latex)}')">Copy</button>
            </details>
        `;

        equationsList.appendChild(card);
    });

    // Re-render MathJax
    if (window.MathJax && window.MathJax.typesetPromise) {
        MathJax.typesetPromise([equationsList]).catch(err => console.log("MathJax error:", err));
    }
}

function hideResults() {
    metricsSection.style.display = "none";
    resultsSection.style.display = "none";
    equationsList.innerHTML = "";
}

// ====== COPY LATEX ======
function copyLatex(text) {
    navigator.clipboard.writeText(text).then(() => {
        alert("LaTeX copied to clipboard!");
    }).catch(() => {
        // Fallback
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        alert("LaTeX copied!");
    });
}

// ====== DOWNLOAD ======
downloadJson.addEventListener("click", () => {
    if (!currentResults) return;
    const blob = new Blob([JSON.stringify(currentResults, null, 2)], { type: "application/json" });
    downloadBlob(blob, `${currentResults.pdf_name || "equations"}_results.json`);
});

downloadLatex.addEventListener("click", () => {
    if (!currentResults) return;

    let lines = [];
    lines.push("% Extracted Mathematical Equations");
    lines.push(`% Source: ${currentResults.pdf_name || "unknown"}.pdf`);
    lines.push(`% Total: ${currentResults.total_equations} equations`);
    lines.push("");

    currentResults.results.forEach(eq => {
        lines.push(`% Page ${eq.page} | Eq #${eq.equation_id} | ${eq.class} | conf=${eq.confidence.toFixed(3)}`);
        if (eq.latex) {
            if (eq.class === "isolated") {
                lines.push(`$$ ${eq.latex} $$`);
            } else {
                lines.push(`$ ${eq.latex} $`);
            }
        }
        lines.push("");
    });

    const blob = new Blob([lines.join("\n")], { type: "text/plain" });
    downloadBlob(blob, `${currentResults.pdf_name || "equations"}_equations.tex`);
});

function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

// ====== UTILS ======
function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

function escapeJs(text) {
    return text.replace(/\\/g, "\\\\").replace(/'/g, "\\'").replace(/"/g, '\\"');
}