// BloodGuard AI - shared client-side interactions for all pages

function initUploadPage() {
  const dropzone = document.getElementById("dropzone");
  if (!dropzone) return;

  const fileInput = document.getElementById("file-input");
  const fileInfo = document.getElementById("file-info");
  const fileNameEl = document.getElementById("file-name");
  const fileRemove = document.getElementById("file-remove");
  const submitBtn = document.getElementById("submit-btn");
  const form = document.getElementById("upload-form");
  const errorBanner = document.getElementById("error-banner");
  const ALLOWED = ["pdf", "jpg", "jpeg", "png"];
  const MAX_SIZE = 10 * 1024 * 1024;

  let selectedFile = null;

  function showError(message) {
    if (!errorBanner) return;
    errorBanner.textContent = message;
    errorBanner.style.display = "flex";
  }

  function hideError() {
    if (errorBanner) errorBanner.style.display = "none";
  }

  function setFile(file) {
    const ext = file.name.split(".").pop().toLowerCase();
    if (!ALLOWED.includes(ext)) {
      showError("Unsupported file type. Please upload a PDF, JPG or PNG.");
      return;
    }
    if (file.size > MAX_SIZE) {
      showError("File is too large. Maximum size is 10 MB.");
      return;
    }
    hideError();
    selectedFile = file;
    fileNameEl.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
    fileInfo.classList.add("show");
    submitBtn.disabled = false;
  }

  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dropzone--active");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dropzone--active");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dropzone--active");
    if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) setFile(fileInput.files[0]);
  });

  fileRemove.addEventListener("click", (e) => {
    e.stopPropagation();
    selectedFile = null;
    fileInput.value = "";
    fileInfo.classList.remove("show");
    submitBtn.disabled = true;
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    submitBtn.disabled = true;
    submitBtn.textContent = "Uploading...";
    hideError();

    const formData = new FormData();
    formData.append("report", selectedFile);

    try {
      const res = await fetch("/upload", { method: "POST", body: formData });
      const data = await res.json();

      if (!res.ok) {
        showError(data.error || "Upload failed.");
        submitBtn.disabled = false;
        submitBtn.textContent = "Analyze Report";
        return;
      }

      window.location.href = `/loading/${data.report_id}`;
    } catch (err) {
      showError("Network error. Please check your connection and try again.");
      submitBtn.disabled = false;
      submitBtn.textContent = "Analyze Report";
    }
  });
}

function initLoadingPage() {
  const root = document.getElementById("loading-root");
  if (!root) return;

  const reportId = root.dataset.reportId;
  const statusEl = document.getElementById("loading-status");
  const fillEl = document.getElementById("progress-fill");
  const errorBanner = document.getElementById("error-banner");

  const stages = [
    "Extracting text via OCR...",
    "Identifying blood biomarkers...",
    "Running Isolation Forest...",
    "Running Autoencoder reconstruction...",
    "Generating AI medical summary...",
  ];

  let stageIndex = 0;
  let progress = 5;

  const interval = setInterval(() => {
    if (stageIndex < stages.length) {
      statusEl.textContent = stages[stageIndex];
      stageIndex += 1;
    }
    progress = Math.min(progress + 15, 92);
    fillEl.style.width = `${progress}%`;
  }, 900);

  fetch(`/process/${reportId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  })
    .then(async (res) => {
      const data = await res.json();
      clearInterval(interval);

      if (!res.ok) {
        statusEl.textContent = "Analysis failed";
        if (errorBanner) {
          errorBanner.textContent = data.error || "Something went wrong. Please try again.";
          errorBanner.style.display = "flex";
        }
        return;
      }

      fillEl.style.width = "100%";
      statusEl.textContent = "Done! Redirecting...";
      setTimeout(() => {
        window.location.href = data.redirect;
      }, 500);
    })
    .catch(() => {
      clearInterval(interval);
      statusEl.textContent = "Analysis failed";
      if (errorBanner) {
        errorBanner.textContent = "Network error. Please try again.";
        errorBanner.style.display = "flex";
      }
    });
}

function animateCount(el, target, suffix, duration) {
  const startTime = performance.now();
  function tick(now) {
    const progress = Math.min((now - startTime) / duration, 1);
    const value = target * progress;
    el.textContent = `${value.toFixed(1)}${suffix}`;
    if (progress < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

function initResultPage() {
  const root = document.getElementById("result-root");
  if (!root) return;

  document.querySelectorAll("[data-count]").forEach((el) => {
    const target = parseFloat(el.dataset.count);
    const suffix = el.dataset.suffix || "";
    animateCount(el, target, suffix, 900);
  });

  document.querySelectorAll("[data-bar-fill]").forEach((el) => {
    const pct = el.dataset.barFill;
    requestAnimationFrame(() => {
      el.style.width = `${pct}%`;
    });
  });

  const pointer = document.getElementById("anomaly-pointer");
  if (pointer) {
    const pct = pointer.dataset.pct;
    requestAnimationFrame(() => {
      pointer.style.left = `${pct}%`;
    });
  }

  const ring = document.getElementById("confidence-ring");
  if (ring) {
    ring.style.setProperty("--pct", ring.dataset.pct);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initUploadPage();
  initLoadingPage();
  initResultPage();
});
