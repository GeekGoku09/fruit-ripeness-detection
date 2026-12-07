const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const browseButton = document.getElementById("browse-button");
const analyzeButton = document.getElementById("analyze-button");
const removeButton = document.getElementById("remove-image");
const preview = document.getElementById("image-preview");
const emptyState = document.getElementById("drop-empty");
const resultBody = document.getElementById("result-body");
const resultTitle = document.getElementById("result-title");
const status = document.getElementById("model-status");
const statusText = document.getElementById("model-status-text");
const API_BASE_URL = (window.FRUIT_API_BASE_URL || "").replace(/\/+$/, "");
const PAGES_STATIC_MODE = Boolean(window.FRUIT_PAGES_MODE);

let selectedFile = null;

function setModelStatus(ready, message) {
  status.dataset.state = ready ? "ready" : PAGES_STATIC_MODE && !API_BASE_URL ? "preview" : "error";
  statusText.textContent = PAGES_STATIC_MODE && !API_BASE_URL
    ? "Preview only"
    : ready ? "Model ready" : "Model needed";
  status.title = message || "";
}

if (PAGES_STATIC_MODE && !API_BASE_URL) {
  setModelStatus(false, "GitHub Pages hosts this interface, but not the Flask prediction API.");
} else {
  fetch((API_BASE_URL || "") + "/health")
    .then((response) => response.json())
    .then((data) => setModelStatus(data.model_ready, data.message))
    .catch(() => setModelStatus(false, "Could not reach the prediction service."));
}

function showError(message) {
  resultTitle.textContent = "A small snag";
  resultBody.innerHTML = "";
  const card = document.createElement("div");
  card.className = "result-error";
  card.textContent = message;
  resultBody.appendChild(card);
}

function selectFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showError("Choose a JPG, PNG, or WEBP image.");
    return;
  }
  if (file.size > 12 * 1024 * 1024) {
    showError("This image is over 12 MB. Choose a smaller file.");
    return;
  }
  selectedFile = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  emptyState.hidden = true;
  removeButton.hidden = false;
  analyzeButton.disabled = false;
  resultTitle.textContent = "Ready to look";
  resultBody.innerHTML = '<div class="result-empty"><div class="fruit-outline" aria-hidden="true"><span class="loader"></span></div><p>Your readout will appear here.</p></div>';
}

function clearFile() {
  if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  selectedFile = null;
  preview.removeAttribute("src");
  preview.hidden = true;
  emptyState.hidden = false;
  removeButton.hidden = true;
  analyzeButton.disabled = true;
  resultTitle.textContent = "Your result";
  resultBody.innerHTML = '<div class="result-empty"><div class="fruit-outline" aria-hidden="true"><span>●</span></div><p>A fresh perspective<br>is one photo away.</p></div>';
}

function renderResult(data) {
  resultTitle.textContent = data.status === "not_fruit" ? "Outside the orchard" : data.status === "uncertain" ? "Not quite sure" : "Here’s the read";
  resultBody.innerHTML = "";
  if (data.status === "uncertain" || data.status === "not_fruit") {
    const wrapper = document.createElement("div");
    wrapper.className = "result-card";
    const heading = document.createElement("p");
    heading.className = "result-stage";
    heading.dataset.stage = "uncertain";
    heading.textContent = data.status === "not_fruit" ? "Not a fruit" : "Uncertain";
    const message = document.createElement("p");
    message.className = "result-message";
    message.dataset.tone = "warning";
    message.textContent = data.message || "Try a clear photo of one fruit, centered in the frame.";
    wrapper.append(heading, message);
    if (data.status === "uncertain" && data.candidate) {
      const guess = document.createElement("p");
      guess.className = "result-fruit";
      guess.textContent = "Closest guess: " + data.candidate.fruit_type + " · " + data.candidate.ripeness_stage;
      wrapper.prepend(guess);
    }
    wrapper.appendChild(confidenceMeter(data.confidence));
    resultBody.appendChild(wrapper);
    return;
  }

  const wrapper = document.createElement("div");
  wrapper.className = "result-card";
  const fruit = document.createElement("p");
  fruit.className = "result-fruit";
  fruit.textContent = data.fruit_type || "Fruit";
  const stage = document.createElement("p");
  stage.className = "result-stage";
  stage.dataset.stage = data.ripeness_stage;
  stage.textContent = data.ripeness_stage;
  wrapper.append(fruit, stage, confidenceMeter(data.confidence));
  resultBody.appendChild(wrapper);
}

function confidenceMeter(value) {
  const percent = Math.round((Number(value) || 0) * 100);
  const box = document.createElement("div");
  box.innerHTML = '<div class="confidence-head"><span>Model confidence</span><strong></strong></div><div class="confidence-track" role="meter" aria-label="Model confidence" aria-valuemin="0" aria-valuemax="100"><div class="confidence-fill"></div></div>';
  box.querySelector(".confidence-head strong").textContent = percent + "%";
  box.querySelector(".confidence-track").setAttribute("aria-valuenow", String(percent));
  box.querySelector(".confidence-fill").style.width = percent + "%";
  return box;
}

function setLoading(loading) {
  analyzeButton.disabled = loading || !selectedFile;
  analyzeButton.querySelector("span:first-child").textContent = loading ? "Reading image…" : "Analyze photo";
  if (loading) {
    resultTitle.textContent = "Taking a closer look";
    resultBody.innerHTML = '<div class="loader" role="status" aria-label="Analyzing image"></div>';
  }
}

async function analyze() {
  if (!selectedFile) {
    showError("Choose an image before asking for a prediction.");
    return;
  }
  if (PAGES_STATIC_MODE && !API_BASE_URL) {
    showError("This GitHub Pages site is a static preview. Deploy the Flask API and set FRUIT_API_BASE_URL in config.js to enable predictions.");
    return;
  }
  const form = new FormData();
  form.append("image", selectedFile);
  setLoading(true);
  try {
    const response = await fetch((API_BASE_URL || "") + "/predict", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The image could not be analyzed.");
    renderResult(data);
  } catch (error) {
    showError(error.message || "Could not reach the prediction service. Try again.");
  } finally {
    setLoading(false);
  }
}

browseButton.addEventListener("click", (event) => {
  event.stopPropagation();
  fileInput.click();
});
fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
removeButton.addEventListener("click", (event) => {
  event.stopPropagation();
  clearFile();
  fileInput.value = "";
});
analyzeButton.addEventListener("click", analyze);
dropzone.addEventListener("click", (event) => {
  if (event.target.closest("button")) return;
  fileInput.click();
});
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});
for (const eventName of ["dragenter", "dragover"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add("is-dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragging");
  });
}
dropzone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));
