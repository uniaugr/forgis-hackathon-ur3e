"use strict";

const form = document.querySelector("#labels");
const saveButton = document.querySelector("#save");
const previewButton = document.querySelector("#preview");
const captureButton = document.querySelector("#capture");
const clearButton = document.querySelector("#clear");
const gripperConfirmation = document.querySelector("#gripper-confirm");
const gripperButtons = document.querySelectorAll("[data-gripper]");
const gripperStatus = document.querySelector("#gripper-status");
const statusBadge = document.querySelector("#camera-status");
const cameraError = document.querySelector("#camera-error");
const feedback = document.querySelector("#feedback");
const count = document.querySelector("#pair-count");
const cards = [
  { name: "front", title: "Front", cameraLabel: "Head camera" },
  { name: "back", title: "Back", cameraLabel: "Wrist camera" },
].map((view) => {
  const card = document.querySelector("#view-template").content.firstElementChild.cloneNode(true);
  card.querySelector("h3").textContent = view.title;
  document.querySelector("#views").append(card);
  return {
    ...view,
    status: card.querySelector(".view-status"),
    info: card.querySelector(".capture-info"),
    empty: card.querySelector(".empty"),
    image: card.querySelector("img"),
    displayed: null,
  };
});

let source = "";
let capturing = false;
let saving = false;
let movingGripper = false;
let preview = null;
let pair = null;
const timeFormat = new Intl.DateTimeFormat(undefined, { timeStyle: "medium" });

function cameraStatus(state, text) {
  statusBadge.dataset.state = state;
  statusBadge.textContent = text;
}

function showCameraError(message) {
  cameraError.hidden = !message;
  cameraError.textContent = message;
  if (message && source === "robot") cameraStatus("error", "Camera unavailable");
}

function showFeedback(message, state) {
  feedback.hidden = !message;
  feedback.textContent = message;
  feedback.dataset.state = state || "";
}

function render() {
  for (const card of cards) {
    const live = preview?.views?.[card.name];
    const shot = pair?.views[card.name];
    const displayed = live || shot || null;
    card.empty.hidden = Boolean(displayed);
    card.image.hidden = !displayed;
    if (card.displayed !== displayed) {
      if (displayed) card.image.src = `data:image/jpeg;base64,${displayed.jpeg}`;
      else card.image.removeAttribute("src");
      card.displayed = displayed;
    }
    card.image.alt = live ? `Live ${card.name} preview` : `Captured ${card.name} photo`;
    card.status.dataset.state = preview ? "live" : shot ? "captured" : "idle";
    card.status.textContent = capturing ? "Capturing…" :
      preview ? (live ? "Previewing" : "Connecting…") : shot ? "Captured" : "Waiting";
    card.info.textContent = shot && !live ?
      `${card.cameraLabel} · ${timeFormat.format(new Date(shot.captured_at))}` : card.cameraLabel;
  }

  const busy = capturing || saving || movingGripper;
  document.querySelector("#capture-progress").textContent = pair ? "2 of 2 captured" : "0 of 2 captured";
  saveButton.disabled = !pair || busy;
  saveButton.textContent = saving ? "Saving pair…" : "Save pair";
  previewButton.disabled = captureButton.disabled = !source || busy;
  previewButton.textContent = preview ? "Stop preview" : "Preview both cameras";
  previewButton.setAttribute("aria-pressed", Boolean(preview));
  captureButton.textContent = capturing ? "Capturing both views…" : pair ? "Retake both views" : "Capture both views";
  clearButton.hidden = !pair;
  clearButton.disabled = busy;
  gripperConfirmation.disabled = !source || busy;
  for (const button of gripperButtons) {
    button.disabled = !source || busy || !gripperConfirmation.checked;
  }

  for (const field of form.querySelectorAll("input")) field.disabled = saving;
}

async function errorMessage(response) {
  try {
    const data = await response.json();
    return data.error || `Request failed (${response.status}).`;
  } catch {
    return `Request failed (${response.status}).`;
  }
}

async function moveGripper(action) {
  if (!source || !gripperConfirmation.checked || movingGripper || capturing || saving) return;
  movingGripper = true;
  gripperStatus.hidden = false;
  gripperStatus.classList.remove("error-text");
  gripperStatus.textContent = action === "open" ? "Opening gripper…" : "Closing gripper…";
  render();
  try {
    const response = await fetch("/api/gripper", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, area_confirmed: gripperConfirmation.checked }),
    });
    if (!response.ok) throw new Error(await errorMessage(response));
    const message = action === "open" ? "Open complete." : "Close complete.";
    gripperStatus.textContent = source === "demo" ? `Demo · ${message}` : message;
  } catch (error) {
    gripperStatus.textContent = error.message || "Could not confirm the gripper command.";
    gripperStatus.classList.add("error-text");
  } finally {
    movingGripper = false;
    render();
  }
}

async function requestPair(signal) {
  const response = await fetch("/api/frames", { cache: "no-store", signal });
  if (!response.ok) throw new Error(await errorMessage(response));
  const recording = await response.json();
  if (source === "robot") cameraStatus("ready", "Both cameras responding");
  return recording;
}

function stopPreview() {
  if (!preview) return;
  const current = preview;
  preview = null;
  current.controller.abort();
  clearTimeout(current.timer);
  render();
}

async function pollPreview(current) {
  try {
    const { views } = await requestPair(current.controller.signal);
    if (preview !== current) return;
    current.views = views;
    render();
    current.timer = setTimeout(() => pollPreview(current), 650);
  } catch (error) {
    if (preview !== current) return;
    showCameraError(error.message || "Preview failed. Try again.");
    stopPreview();
  }
}

function togglePreview() {
  if (preview) {
    stopPreview();
    return;
  }
  showCameraError("");
  preview = { controller: new AbortController(), timer: null, views: null };
  render();
  pollPreview(preview);
}

async function capture() {
  stopPreview();
  showCameraError("");
  showFeedback("");
  capturing = true;
  render();
  try {
    pair = await requestPair();
  } catch (error) {
    showCameraError(error.message || "Capture failed. Try again.");
  } finally {
    capturing = false;
    render();
  }
}

function clearCaptures() {
  stopPreview();
  pair = null;
  showCameraError("");
  render();
}

async function savePair(event) {
  event.preventDefault();
  if (saveButton.disabled) return;
  showFeedback("");
  stopPreview();
  saving = true;
  const labels = {
    color: form.elements.color.value,
    defective: form.elements.defective.checked,
    validation: form.elements.validation.checked,
  };
  render();
  try {
    const response = await fetch("/api/pairs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...pair, labels }),
    });
    if (!response.ok) throw new Error(await errorMessage(response));
    const saved = await response.json();
    count.textContent = saved.count;
    form.elements.defective.checked = false;
    form.elements.validation.checked = false;
    clearCaptures();
    showFeedback(`Saved ${saved.pair_id}`, "success");
  } catch (error) {
    showFeedback(error.message || "Could not save the pair. Your captures are still here.", "error");
  } finally {
    saving = false;
    render();
  }
}

async function initialize() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error(await errorMessage(response));
    const state = await response.json();
    source = state.source;
    for (const card of cards) card.cameraLabel += ` · ${state.cameras[card.name]}`;
    document.querySelector("#output").textContent = state.output;
    count.textContent = state.count;
    if (source === "demo") cameraStatus("demo", "Demo · local sample images");
    else cameraStatus("idle", "Robot cameras configured");
  } catch {
    cameraStatus("error", "Collector unavailable");
    showFeedback("Could not reach the local collector. Check the terminal and reload.", "error");
  }
  render();
}

previewButton.addEventListener("click", togglePreview);
captureButton.addEventListener("click", capture);
gripperConfirmation.addEventListener("change", render);
for (const button of gripperButtons) {
  button.addEventListener("click", () => moveGripper(button.dataset.gripper));
}
form.addEventListener("submit", savePair);
clearButton.addEventListener("click", () => {
  if (window.confirm("Clear the unsaved pair?")) clearCaptures();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopPreview();
});
window.addEventListener("beforeunload", (event) => {
  if (!pair) return;
  event.preventDefault();
  event.returnValue = true;
});
render();
initialize();
