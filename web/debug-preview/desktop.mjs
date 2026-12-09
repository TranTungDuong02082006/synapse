export const desktop = matchMedia("(min-width: 900px)").matches
  && new URLSearchParams(location.search).get("layout") !== "classic";

export function control(text, action) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = text;
  button.addEventListener("click", action);
  return button;
}

// Both workspaces use a bounded secondary pane. Store the preferred fraction
// so resizing a window does not discard it or squeeze the primary pane shut.
export function splitPane(layout, panel, { label, minimum, fraction, primaryMin }) {
  const divider = document.createElement("div");
  divider.className = "desk-divider";
  divider.tabIndex = 0;
  divider.setAttribute("role", "separator");
  divider.setAttribute("aria-orientation", "vertical");
  divider.setAttribute("aria-label", label);
  if (panel.id) divider.setAttribute("aria-controls", panel.id);
  panel.before(divider);
  let preference = fraction;
  function size(px) {
    const width = layout.clientWidth;
    if (!width) return;
    const max = Math.max(minimum, width - primaryMin - divider.offsetWidth);
    if (px != null) preference = Math.max(minimum, Math.min(max, px)) / width;
    const value = Math.round(Math.max(minimum, Math.min(max, preference * width)));
    layout.style.setProperty("--detail-width", value + "px");
    divider.setAttribute("aria-valuemin", minimum);
    divider.setAttribute("aria-valuemax", max);
    divider.setAttribute("aria-valuenow", value);
    divider.setAttribute("aria-valuetext", value + " pixels");
  }
  divider.onpointerdown = event => {
    if (event.button !== 0) return;
    event.preventDefault();
    divider.focus();
    divider.setPointerCapture(event.pointerId);
  };
  divider.onpointermove = event => {
    if (divider.hasPointerCapture(event.pointerId)) size(layout.getBoundingClientRect().right - event.clientX);
  };
  divider.onkeydown = event => {
    if (!["ArrowLeft","ArrowRight","Home","End"].includes(event.key)) return;
    event.preventDefault();
    size(event.key === "Home" ? minimum : event.key === "End" ? layout.clientWidth
      : panel.offsetWidth + (event.key === "ArrowLeft" ? 32 : -32));
  };
  new ResizeObserver(() => size()).observe(layout);
  size();
}

export function graphModes(graph, toolbar) {
  graph.classList.add("desk-graph");
  const siblings = [];
  const focus = control("Focus mode", () => setFocus(!graph.classList.contains("desk-focus")));
  const full = control("Fullscreen", async () => {
    try {
      if (document.fullscreenElement === graph) await document.exitFullscreen();
      else await graph.requestFullscreen();
      full.removeAttribute("title");
    } catch {
      setFocus(true);
      full.title = "Browser fullscreen is unavailable. Focus mode is open.";
      full.textContent = "Retry fullscreen";
    }
  });
  focus.className = "desk-focus-control";
  full.className = "desk-full-control";
  focus.setAttribute("aria-pressed", "false");
  full.setAttribute("aria-pressed", "false");
  toolbar.append(focus, full);
  function setFocus(on) {
    graph.classList.toggle("desk-focus", on);
    focus.textContent = on ? "Exit focus" : "Focus mode";
    focus.setAttribute("aria-pressed", String(on));
    if (on) {
      for (let element = graph; element !== document.body; element = element.parentElement) {
        for (const sibling of element.parentElement.children) {
          if (sibling !== element && sibling instanceof HTMLElement && !sibling.inert && sibling.offsetWidth) {
            sibling.inert = true;
            siblings.push(sibling);
          }
        }
      }
      const canvas = graph.querySelector(".spatial-canvas");
      (canvas?.offsetWidth ? canvas : focus).focus({preventScroll:true});
    } else {
      siblings.splice(0).forEach(element => { element.inert = false; });
      focus.focus({preventScroll:true});
    }
  }
  window.addEventListener("hashchange", () => { if (graph.classList.contains("desk-focus")) setFocus(false); });
  document.addEventListener("fullscreenchange", () => {
    const active = document.fullscreenElement === graph;
    full.textContent = active ? "Exit fullscreen" : "Fullscreen";
    full.setAttribute("aria-pressed", String(active));
    if (active) graph.querySelector(".spatial-canvas")?.focus({preventScroll:true});
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && !document.fullscreenElement && graph.classList.contains("desk-focus"))
      setFocus(false);
  });
}
