import { influenceMap } from "./ctx-graph.mjs";

const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};

export function createGraphPanel(root, onTurn, presentation) {
  const $ = (id) => root.querySelector(`[data-graph-control="${id}"], [id="${id}"]`);
  let current, method, space, pendingSpace, view = "3d", density = null;
  const map = influenceMap($("map"), $("map-tip"), { onPick: onTurn });

  async function ensureSpace() {
    pendingSpace ??= loadSpace();
    return pendingSpace;
  }

  async function loadSpace() {
    try {
      const { createSpace } = await import("./ctx-space.mjs");
      space = createSpace($("space-host"), {
        onTurn: (idx, info) => {
          onTurn?.(idx, "click");
          showSelected(info);
        },
        onFailure: () => setView("flat"),
        onFlow: showFlow,
      });
      presentation?.scene(space.space);
    } catch { space = null; }
    return space;
  }

  function showSelected(info) {
    $("selected").hidden = !info;
    if (info) { $("selected-title").textContent = info.title; $("selected-text").textContent = info.text; }
  }

  /* The pinned flow: the route through the graph that runs through the node you hover or click. */
  let flowKey = "";
  function showFlow(snapshot) {
    const { route, step, isolated, flowFocus, following, motion } = snapshot;
    // The desktop scene displays its own hover path. Its footer controls the pin.
    presentation?.previewPath?.(snapshot, current);
    const preview = presentation?.previewPath ? null : snapshot.preview;
    const shown = preview ?? route;
    const count = shown?.nodes.length ?? 0;
    $("flow-title").textContent = preview ? "Preview" : route ? "Pinned flow" : "No flow yet";
    $("flow-pos").textContent = route && !preview ? `${step + 1} / ${route.nodes.length}` : preview ? `${count} steps · click to pin` : "";
    $("flow-prev").disabled = !route || preview || step <= 0;
    $("flow-next").disabled = !route || preview || step >= route.nodes.length - 1;
    $("flow-isolate").setAttribute("aria-pressed", String(isolated));
    $("flow-isolate").textContent = isolated ? "Restore context" : "Isolate flow";
    $("flow-isolate").disabled = !route;
    $("flow-dim").setAttribute("aria-pressed", String(flowFocus));
    $("space-follow").textContent = following ? "Stop" : "Travel path";
    $("space-follow").disabled = !route || !motion;
    $("space-follow").title = motion ? "Fly along the pinned path, one step at a time" : "Motion is turned off in your system settings. Use the arrows to step through.";
    $("flow-note").textContent = route
      ? `Each step is a part of the conversation or an internal signal. Numbers are how much each link pushed the ${current?.targetLabel?.toLowerCase() ?? "answer"} (+ toward, − against).`
      : "Click a node in the scene to pin the path that runs through it.";
    const key = JSON.stringify([shown?.nodes, shown?.edges, step, Boolean(preview)]);
    if (key === flowKey) return;
    flowKey = key;
    const steps = [];
    (shown?.nodes ?? []).forEach((id, i) => {
      if (i > 0) {
        const w = snapshot.weight(shown.edges[i - 1]);
        const link = el("button", { type: "button", className: `link ${w < 0 ? "against" : ""}`, textContent: `${w > 0 ? "+" : "−"}${Math.abs(w).toPrecision(2)} →`, title: "Show this link" });
        link.addEventListener("click", () => space?.space.selectFlowEdge(i - 1));
        steps.push(el("li", {}, link));
      }
      const btn = el("button", { type: "button", className: "step" }, el("span", { className: "num", textContent: String(i + 1) }), el("span", { textContent: snapshot.name(id) }));
      if (!preview && i === step) btn.setAttribute("aria-current", "step");
      btn.addEventListener("click", () => space?.space.visitStep(i));
      steps.push(el("li", {}, btn));
    });
    $("flow-steps").replaceChildren(...steps);
    presentation?.flow(snapshot, current);
  }

  /** Keep the "few ... all" slider, its label and the node counts in step with what is drawn. */
  function syncDensity(s) {
    const { total, shown } = s.signals();
    const input = $("map-density");
    input.max = String(Math.max(1, total)); input.value = String(shown);
    $("map-density-out").textContent = `${shown} of ${total} signals`;
    $("density-wrap").hidden = total <= 1;
    $("map-count").textContent = `${s.nodeCount()} nodes · ${s.edgeCount()} links`;
  }

  function setView(next) {
    view = next;
    const three = next === "3d";
    root.querySelector(".stage-3d").hidden = !three; $("space-actions").hidden = !three; $("map").hidden = three;
    $("flow").hidden = !three;
    $("map-hint").textContent = three ? "Drag to move · scroll to zoom · hover a node to preview its path · click to pin it" : "Hover a turn to follow its links · click to jump to it";
    $("view-3d").setAttribute("aria-pressed", String(three)); $("view-flat").setAttribute("aria-pressed", String(!three));
    if (current) showMap();
  }
  async function showMap() {
    const c = current;
    if (!c) return;
    if (view === "3d") {
      const s = await ensureSpace();
      if (s) {
        if (current === c && view === "3d") { showSelected(null); flowKey = ""; s.show(c, { limit: density ?? Infinity }); syncDensity(s); }
        return;
      }
      if (view === "3d") setView("flat");
      return;
    }
    $("map-count").textContent = "";
    $("density-wrap").hidden = true;
    map.show(c, method);
    $("map").setAttribute("aria-label", map.summary());
  }

  $("view-3d").addEventListener("click", () => setView("3d"));
  $("view-flat").addEventListener("click", () => setView("flat"));
  let queued = false;
  $("map-density").addEventListener("input", () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      if (!space || !current || view !== "3d" || root.hidden) return;
      const input = $("map-density"), value = Number(input.value);
      density = value >= Number(input.max) ? null : value;
      showSelected(null); flowKey = "";
      space.show(current, { limit: density ?? Infinity, keepView: true });
      syncDensity(space);
    });
  });
  $("space-reset").addEventListener("click", () => space?.space.reset());
  $("space-frame").addEventListener("click", () => space?.space.focusPath());
  $("space-follow").addEventListener("click", () => space?.space.followPath());
  $("flow-prev").addEventListener("click", () => space?.space.visitStep(space.space.routeStep - 1));
  $("flow-next").addEventListener("click", () => space?.space.visitStep(space.space.routeStep + 1));
  $("flow-isolate").addEventListener("click", () => space?.space.setIsolation(!space.space.isolated));
  $("flow-dim").addEventListener("click", () => space?.space.setFlowFocus(!space.space.flowFocus));

  return {
    show(data, nextMethod = "synapse") {
      current = data;
      method = nextMethod;
      density = null;
      root.hidden = false;
      void showMap();
    },
    hide() {
      current = undefined;
      root.hidden = true;
    },
    preview(idx) { map.highlight(idx); space?.preview(idx); },
    select(idx) { space?.select(idx); },
    camera() { return space?.camera() ?? null; },
  };
}
