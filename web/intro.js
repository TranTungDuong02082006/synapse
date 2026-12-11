import { createScene } from "./intro-scene.js";

const hero = document.querySelector(".hero");
const canvas = document.getElementById("field");
const entrance = document.querySelector(".enter-workspace");
const preview = document.getElementById("workspace-preview");
const previewWindow = preview.parentElement;
const homeTitle = document.title;
const debuggerPath = new URL(entrance.href).pathname;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const clamp = (value) => Math.min(1, Math.max(0, value));
const clampAxis = (value) => Math.min(1, Math.max(-1, value));
const smooth = (value) => value * value * (3 - 2 * value);
const holdDuration = 1280;
const flightDuration = 900;
const state = { x: 0, y: 0, orbitX: 0, orbitY: 0, pointerStrength: 0 };
const pointer = { x: 0, y: 0, active: false };
let scene, gl, frame;
let launchedAt = performance.now();
let previousFrame = launchedAt;
let hold = null;
let flight = null;
let entry = 0;
let swallowClick = false;
let previewReady = false;
let landed = false;
let workspaceOpen = false;

function applyWorkspaceURL(href) {
  const win = preview.contentWindow;
  const oldURL = win.location.href;
  if (oldURL === href) return;
  // Top-level history owns navigation. Route the live document without adding
  // another Back entry or recreating its graph.
  win.history.replaceState(null, "", href);
  win.dispatchEvent(new win.HashChangeEvent("hashchange", { oldURL, newURL: href }));
}

function prepareWorkspace(href) {
  if (!previewReady) return;
  if (new URL(href).hash || !preview.contentWindow.location.hash.startsWith("#debugger")) {
    applyWorkspaceURL(href);
  }
}

function showWorkspace(open) {
  workspaceOpen = open;
  document.body.classList.toggle("workspace-open", open);
  previewWindow.inert = !open;
  previewWindow.setAttribute("aria-hidden", String(!open));
  preview.tabIndex = open ? 0 : -1;
  preview.title = open ? "Synapse Debugger" : "Debugger preview";
  document.title = open ? preview.contentDocument.title : homeTitle;
  if (open) {
    cancelAnimationFrame(frame);
    preview.focus({ preventScroll: true });
  } else {
    hold = flight = null;
    entry = 0;
    landed = swallowClick = false;
    launchedAt = performance.now() - 3000;
    entrance.focus({ preventScroll: true });
    restart();
  }
}

function navigate() {
  if (workspaceOpen) return;
  const href = flight?.href ?? entrance.href;
  if (!previewReady) return location.assign(href);
  prepareWorkspace(href);
  history.pushState(null, "", preview.contentWindow.location.href);
  showWorkspace(true);
}

function restoreRoute() {
  if (location.pathname === debuggerPath && previewReady) {
    applyWorkspaceURL(location.href);
    if (!workspaceOpen) showWorkspace(true);
  } else if (workspaceOpen) {
    showWorkspace(false);
  }
}

function positionPreview(bounds, centerX, centerY, roll) {
  const width = previewWindow.offsetWidth;
  const height = previewWindow.offsetHeight;
  const initialScale = 1 / Math.max(width, height);
  const zoom = smooth(clamp((entry - 0.12) / 0.88));
  const scale = initialScale + (1 - initialScale) * zoom * zoom;
  const pan = smooth(zoom);
  const x = (bounds.left + bounds.width * centerX) * (1 - pan) + width * pan / 2;
  const y = (bounds.top + bounds.height * centerY) * (1 - pan) + height * pan / 2;
  const scaledWidth = width * scale;
  const scaledHeight = height * scale;
  previewWindow.style.setProperty("--preview-x", `${x - width / 2}px`);
  previewWindow.style.setProperty("--preview-y", `${y - height / 2}px`);
  previewWindow.style.setProperty("--preview-scale", scale);
  previewWindow.style.setProperty("--preview-zoom", zoom);
  previewWindow.style.setProperty("--preview-roll", `${-roll}rad`);
  previewWindow.toggleAttribute("data-full-size", zoom === 1);
  return {
    centerX: 2 * (x - bounds.left) / bounds.width - 1,
    centerY: 1 - 2 * (y - bounds.top) / bounds.height,
    halfWidth: scaledWidth / bounds.width,
    halfHeight: scaledHeight / bounds.height,
  };
}

function tick(now) {
  if (landed) {
    navigate();
    return;
  }
  const settling = 1 - Math.exp(-Math.min(Math.max(now - previousFrame, 0), 50) / 145);
  previousFrame = now;
  const bounds = canvas.getBoundingClientRect();
  const { width, height } = bounds;
  const narrow = width <= 800;
  const still = reduced.matches;
  const centerX = narrow ? 0.5 : 0.72;
  const centerY = narrow ? 0.45 : 0.49;

  const holdProgress = hold ? clamp((now - hold.startedAt) / holdDuration) : 0;
  const flightProgress = flight ? clamp((now - flight.startedAt) / flightDuration) : 0;
  entry = flight
    ? flight.from + (1 - flight.from) * smooth(flightProgress)
    : hold ? smooth(holdProgress) : entry > 0.001 ? entry * (1 - settling) : 0;
  hero.style.setProperty("--flight", entry.toFixed(4));
  hero.style.setProperty("--scene-opacity", 1 - smooth(clamp((entry - 0.93) / 0.07)));
  document.body.style.setProperty("--intro-header-opacity", 1 - smooth(clamp(entry * 1.45)));
  entrance.style.setProperty("--hold", holdProgress.toFixed(4));

  if (!hold && !flight) {
    const horizontal = pointer.active ? clampAxis((pointer.x - (2 * centerX - 1)) * 1.65) : 0;
    const vertical = pointer.active ? clampAxis(pointer.y * 1.22) : 0;
    state.orbitX += (horizontal - state.orbitX) * settling;
    state.orbitY += (vertical - state.orbitY) * settling;
  }
  const aim = still ? 0 : 1 - smooth(clamp(entry / 0.72));
  const orbitX = state.orbitX * aim;
  const orbitY = state.orbitY * aim;
  const roll = orbitX * 0.22 + orbitY * 0.09;
  const focusX = centerX + orbitX * (narrow ? 0.045 : 0.073);
  const focusY = centerY - orbitY * 0.076;
  const view = previewReady && width && height && positionPreview(bounds, focusX, focusY, roll);

  if (scene && width && height) {
    const ratio = Math.min(devicePixelRatio || 1, 1.5, 1650 / width, 1280 / height);
    const pixelsWide = Math.round(width * ratio);
    const pixelsHigh = Math.round(height * ratio);
    if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
      canvas.width = pixelsWide;
      canvas.height = pixelsHigh;
    }
    gl.viewport(0, 0, pixelsWide, pixelsHigh);
    const elapsed = (now - launchedAt) / 1000;
    state.x += (pointer.x - state.x) * settling;
    state.y += (pointer.y - state.y) * settling;
    state.pointerStrength += ((pointer.active ? 1 : 0) - state.pointerStrength) * settling;
    const reveal = still ? 1 : clamp(elapsed / 1.85 + entry);
    const opening = 1 - smooth(reveal);
    scene.render({
      ...state,
      now,
      ratio,
      aspect: width / height,
      centerX: view ? view.centerX : 2 * focusX - 1,
      centerY: view ? view.centerY : 1 - 2 * focusY,
      previewHalfWidth: view ? view.halfWidth : 0,
      previewHalfHeight: view ? view.halfHeight : 0,
      pixelStepX: 2 / width,
      pixelStepY: 2 / height,
      // The foreground leaves frame sooner because it is closer than the preview.
      magnification: 7 ** smooth(clamp((entry - 0.08) / 0.92)),
      distance: (narrow ? 6.8 : 6.3) + opening * 0.65,
      focalLength: narrow ? Math.min(1.8, width / height * 1.86) : 2.17,
      time: still ? 0.7 : elapsed,
      yaw: -0.2 + orbitX * 1.02 + aim * (0.08 * Math.sin(elapsed * 0.37) - opening * 0.14),
      pitch: orbitY * 0.63,
      roll,
      entry,
      build: reveal,
      ...(still ? { pointerStrength: 0 } : {}),
    });
  }
  // Present the final zoom frame before enabling input in that same workspace.
  landed = holdProgress === 1 || flightProgress === 1;
  if (!still && (scene || hold || flight || entry)) frame = requestAnimationFrame(tick);
}

function restart() {
  if (workspaceOpen) return;
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(tick);
}

function setup() {
  try {
    gl = canvas.getContext("webgl", { alpha: true, antialias: false, depth: false });
    scene = gl ? createScene(gl) : null;
  } catch (error) {
    scene = null;
    console.warn("The Synapse intro scene could not start.", error);
  }
  hero.classList.toggle("scene-ready", Boolean(scene));
  restart();
}

function loadPreview() {
  previewReady = Boolean(preview.contentDocument?.querySelector("#tab-debugger"));
  previewWindow.hidden = !previewReady;
  document.body.classList.toggle("preview-ready", previewReady);
  if (previewReady) {
    const doc = preview.contentDocument;
    if (!doc.querySelector("base[target]")) {
      const base = doc.createElement("base");
      base.target = "_top";
      doc.head.append(base);
    }
    preview.contentWindow.addEventListener("synapse-case-url", syncCaseURL);
    if (flight) prepareWorkspace(flight.href);
  }
  restart();
}

function syncCaseURL() {
  if (workspaceOpen) history.replaceState(null, "", preview.contentWindow.location.href);
}

addEventListener("pointermove", (event) => {
  if (!scene || reduced.matches || event.pointerType === "touch") return;
  const bounds = canvas.getBoundingClientRect();
  pointer.x = 2 * (event.clientX - bounds.left) / bounds.width - 1;
  pointer.y = 1 - 2 * (event.clientY - bounds.top) / bounds.height;
  pointer.active = true;
});

function resetPointer() {
  pointer.active = false;
}

document.documentElement.addEventListener("pointerleave", resetPointer);
addEventListener("blur", resetPointer);
hero.addEventListener("pointerdown", (event) => {
  if (scene && !reduced.matches && !flight && event.isPrimary && event.button === 0 && !event.target.closest("a")) {
    const bounds = canvas.getBoundingClientRect();
    scene.pulse(2 * (event.clientX - bounds.left) / bounds.width - 1,
      1 - 2 * (event.clientY - bounds.top) / bounds.height, performance.now());
  }
});

entrance.addEventListener("pointerdown", (event) => {
  if (!previewReady || reduced.matches || flight || landed || !event.isPrimary || event.button !== 0
      || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
  prepareWorkspace(entrance.href);
  hold = { id: event.pointerId, startedAt: performance.now(), x: event.clientX, y: event.clientY };
  swallowClick = false;
  entrance.setPointerCapture(event.pointerId);
  restart();
});

function endHold(event) {
  if (hold?.id !== event.pointerId) return;
  swallowClick = performance.now() - hold.startedAt > 220;
  hold = null;
}

entrance.addEventListener("pointerup", endHold);
entrance.addEventListener("lostpointercapture", endHold);
entrance.addEventListener("pointercancel", endHold);
entrance.addEventListener("pointermove", (event) => {
  if (hold?.id !== event.pointerId || Math.hypot(event.clientX - hold.x, event.clientY - hold.y) < 32) return;
  hold = null;
  swallowClick = true;
});
entrance.addEventListener("contextmenu", (event) => {
  if (hold) event.preventDefault();
});
function enterDebugger(event) {
  if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
  event.preventDefault();
  if (flight || landed) return;
  if (event.currentTarget === entrance && event.detail && swallowClick) {
    swallowClick = false;
    return;
  }
  const href = event.currentTarget.href;
  prepareWorkspace(href);
  flight = { startedAt: performance.now(), from: entry, href };
  if (reduced.matches) return navigate();
  restart();
}
entrance.addEventListener("click", enterDebugger);
document.querySelector(".hero-example").addEventListener("click", enterDebugger);

addEventListener("resize", restart);
addEventListener("scroll", restart, { passive: true });
reduced.addEventListener("change", () => {
  if (reduced.matches && (flight || hold)) return navigate();
  entry = 0;
  restart();
});
canvas.addEventListener("webglcontextlost", (event) => {
  event.preventDefault();
  scene = null;
  hero.classList.remove("scene-ready");
});
canvas.addEventListener("webglcontextrestored", setup);
addEventListener("pageshow", (event) => {
  if (!event.persisted) return;
  if (location.pathname === debuggerPath) restoreRoute();
  else showWorkspace(false);
});
addEventListener("popstate", restoreRoute);
addEventListener("hashchange", restoreRoute);
preview.addEventListener("load", loadPreview);
loadPreview();
setup();
