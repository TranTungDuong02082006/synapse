import { splitPane, graphModes } from "./desktop.mjs";
const $ = id => document.getElementById(id);
const make = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
};
const paths = {
  library: "M3 5h4v14H3z M10 5h3v14h-3z M16 6l3-1 3 13-3 1z",
  graph: "M5 16l6-10 8 10M5 16h14 M3 14h4v4H3z M9 4h4v4H9z M17 14h4v4h-4z",
  book: "M12 6v13 M12 6Q8 3 3 5v13q5-2 9 1 4-3 9-1V5q-5-2-9 1z",
  expand: "M8 3H3v5 M16 3h5v5 M3 16v5h5 M21 16v5h-5",
  close: "m6 6 12 12 M18 6 6 18",
  pin: "m7 4 10 0-2 4v4l3 3H6l3-3V8z M12 15v6",
  arrow: "M4 12h15m-6-6 6 6-6 6",
};
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "wb-icon");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("d", paths[name]);
  svg.append(path);
  return svg;
}
function button(label, name, action) {
  const node = make("button", "wb-action", label);
  node.type = "button";
  if (name) node.prepend(icon(name));
  node.onclick = action;
  return node;
}
function dialog(label, content) {
  const box = make("dialog", "wb-dialog");
  box.setAttribute("aria-label", label);
  const close = button("Close", "close", () => box.close());
  box.append(close, content);
  $("tab-debugger").append(box);
  box.addEventListener("click", e => { if (e.target === box) {
    const r = box.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) box.close();
  } });
  return box;
}

export function installWorkbench() {
  const css = make("link");
  css.rel = "stylesheet";
  css.href = "/debug-preview/workbench.css";
  document.head.append(css);
  const shellCSS = make("link");
  shellCSS.rel = "stylesheet";
  shellCSS.href = "/debug-preview/desktop.css";
  document.head.append(shellCSS);
  const tab = $("tab-debugger");
  const heading = tab.querySelector(".workspace-heading");
  const library = tab.querySelector(".case-list");
  const overview = tab.querySelector(".study-overview");
  const study = dialog("Study overview", overview);
  study.classList.add("desk-study");
  study.prepend(make("h2", "desk-study-title", "Study overview"));
  const evidenceLink = make("a", "desk-evidence-link", "Read study evidence →");
  evidenceLink.href = "#evidence";
  evidenceLink.onclick = () => study.close();
  overview.append(evidenceLink);
  overview.open = true;
  overview.querySelector("summary").hidden = true;
  const picker = dialog("Conversations", library);
  library.querySelector('label:has(#split)').firstChild.textContent = "Study split";
  const filterNote = make("p", "wb-filter-note");
  filterNote.setAttribute("role", "status");
  library.querySelector(".filters").after(filterNote);
  const choose = button("Conversations", "library", () => picker.showModal());
  picker.id = "conversation-picker";
  choose.classList.add("desk-case-picker");
  choose.setAttribute("aria-haspopup", "dialog");
  choose.setAttribute("aria-controls", picker.id);
  document.querySelector(".studio-header .wordmark").after(choose);
  const studyButton = button("Study overview", "book", () => study.showModal());
  studyButton.classList.add("desk-study-trigger");
  document.querySelector(".studio-header").append(studyButton);
  const breadcrumb = make("div", "wb-breadcrumb");
  const outcome = make("span", "case-outcome");
  breadcrumb.append($("case-identity"), outcome);
  heading.replaceChildren(breadcrumb);
  const head = tab.querySelector(".case-head");
  const model = make("div", "wb-model");
  overview.insertBefore(model, evidenceLink);
  const title = make("h1");
  title.id = "case-title";
  $("case-title").replaceWith(title);
  const caption = make("div", "wb-correction");
  $("case-sub").replaceWith(caption);
  caption.id = "case-sub";

  const graph = $("map-wrap");
  const graphKey = make("div", "wb-plot-key");
  graphKey.setAttribute("aria-label", "Signal direction relative to the answer");
  graphKey.append(make("span", "", "+ Toward answer"), make("span", "", "− Against answer"));
  graph.querySelector(".stage-3d").append(graphKey);
  const graphHead = graph.querySelector(".map-bar");
  const graphName = make("h2", "wb-graph-heading", "Tesseract");
  graphName.prepend(icon("graph"));
  graphHead.prepend(graphName);
  const controls = make("details", "desk-controls");
  controls.append(make("summary", "", "Graph tools"));
  const tools = make("div", "desk-tools");
  controls.append(tools);
  graphHead.append(controls);
  graphModes(graph, graphHead);
  const settings = graph.querySelector(".map-bar-density");
  settings.append($("space-actions"));
  tools.append($("map-count"), settings);
  $("density-wrap").firstElementChild.textContent = "Retained signals";
  $("map-density").setAttribute("aria-label", "Number of retained signals to draw");
  const help = make("details", "wb-guide");
  help.append(make("summary", "", "Graph guide"), $("map-hint"), graph.querySelector(".map-key"), $("flow-note"));
  tools.append(help);
  help.append(make("p", "", "WASD to move · Q/E down/up · arrow keys to look · F to focus a node · P to frame the path · Home to reset."));
  controls.addEventListener("keydown", event => {
    if (event.key === "Escape") { event.stopPropagation(); controls.open = false; controls.firstChild.focus(); }
  });
  document.addEventListener("pointerdown", e => { if (!controls.contains(e.target)) controls.open = false; });
  const pinned = make("p", "wb-route-note");
  $("flow").append(pinned);
  $("flow-title").before(icon("pin"));
  const selected = $("selected");
  $("flow").before(selected);
  const method = tab.querySelector(".method");
  tab.querySelector(".case-toolbar").remove();
  const inspector = tab.querySelector(".inspector");
  inspector.id = "desk-inspector";
  inspector.prepend(heading, head);
  splitPane(tab.querySelector(".workbench"), inspector, {
    label:"Resize case inspector", minimum:340, fraction:.278, primaryMin:480,
  });
  const inspect = button("Inspector", null, () => {
    const closed = tab.classList.toggle("inspector-closed");
    inspect.setAttribute("aria-expanded", String(!closed));
  });
  inspect.setAttribute("aria-controls", inspector.id);
  inspect.setAttribute("aria-expanded","true");
  inspect.classList.add("desk-inspect-control");
  graphHead.append(inspect);
  const disclosure = make("details", "desk-flow-details");
  const extraActions = make("div", "flow-actions");
  extraActions.append($("flow-isolate"), $("flow-dim"));
  disclosure.append(make("summary", "", "Flow details"), selected, pinned, extraActions);
  $("flow").append(disclosure);
  const flatScroll = make("div", "desk-flat-scroll");
  $("map").before(flatScroll);
  flatScroll.append($("map"), $("map-tip"));
  const switcher = inspector.querySelector(".inspector-switch");
  const repairs = make("div", "wb-repairs");
  repairs.id = "wb-repairs";
  repairs.hidden = true;
  repairs.append($("fixes"), $("similar"));
  inspector.append(repairs);
  const repairTab = button("Repairs", null, () => {
    $("show-evidence").click();
    $("case-verdict").hidden = true;
    $("show-evidence").setAttribute("aria-pressed", "false");
    repairTab.setAttribute("aria-pressed", "true");
    repairs.hidden = false;
  });
  repairTab.setAttribute("aria-controls", repairs.id);
  switcher.append(repairTab);
  function closeRepairs() {
    repairs.hidden = true;
    repairTab.setAttribute("aria-pressed", "false");
  }
  for (const id of ["show-evidence", "show-transcript"]) $(id).addEventListener("click", closeRepairs);
  const compare = make("div", "wb-comparison");
  const detailed = make("details", "wb-details");
  detailed.append(make("summary", "", "Read full diagnosis"), $("diagnosis-text"), $("lead-turn"));
  $("diagnosis").append(compare, detailed);
  const repairLink = button("", "arrow", () => repairTab.click());
  repairLink.hidden = repairTab.hidden = true;
  repairLink.classList.add("wb-repair-link");
  $("case-verdict").append(repairLink);
  $("case-transcript").prepend(method);
  let lastId;

  function syncLibrary(c) {
    if (!c) return;
    const outside = ($("outcome").value && $("outcome").value !== (c.chosen === "old" ? "stale" : "updated"))
      || ($("split").value && $("split").value !== c.split);
    filterNote.hidden = !outside;
    filterNote.textContent = outside ? `Open case ${c.id} is outside these filters.` : "";
    for (const row of $("cases").querySelectorAll("button")) row.setAttribute("aria-current", String(row.dataset.id === c.id));
  }
  $("cases").addEventListener("click", e => { if (e.target.closest("button")) picker.close(); });
  function list(rows, c) {
    const listed = new Map(rows.map(row => [row.id, row]));
    for (const item of $("cases").querySelectorAll("button")) {
      const row = listed.get(item.dataset.id);
      const state = row.chosen === "old" ? "Stale" : "Updated";
      item.replaceChildren(make("strong", "", `${row.old} → ${row.new}`),
        make("span", row.chosen === "old" ? "wb-old" : "wb-new", state),
        make("small", "", `${row.id} · replied “${row.reply}”`));
    }
    syncLibrary(c);
  }
  function render(c, summary, showDetail) {
    if (c.id !== lastId) {
      closeRepairs();
      showDetail(false);
      detailed.open = false;
      $("case-verdict").scrollTop = 0;
      repairs.scrollTop = 0;
    }
    lastId = c.id;
    syncLibrary(c);
    $("case-identity").textContent = c.id;
    const stale = c.chosen === "old";
    outcome.textContent = stale ? "Stale reply" : "Updated reply";
    outcome.classList.toggle("stale", stale);
    title.replaceChildren();
    for (const [label, value, color] of [["Expected", c.new, "wb-new"], ["Actual", c.reply, stale ? "wb-old" : "wb-new"]]) {
      const field = make("span", "case-result");
      field.append(make("span", "case-result-label", label), " ", make("span", "case-result-value " + color, value));
      title.append(field, " ");
    }
    model.replaceChildren(make("span", "", "Study model"), make("strong", "", summary.study.model.split("/").at(-1)));
    const rankMetric = $("headline").querySelector("li:nth-child(2) span");
    if (rankMetric?.textContent.includes("guilty turn")) {
      rankMetric.textContent = rankMetric.textContent.replace("how well Synapse finds the guilty turn (1 is perfect)", "rank correlation with the removal test on held-out failures (1 is perfect agreement)");
    }
    function readTurn(t) {
      if (!t) return;
      closeRepairs();
      showDetail(true);
      const item = $("turns").querySelector(`[data-idx="${t.idx}"]`);
      item.focus({ preventScroll: true });
      centerTurn(item);
    }
    const correction = c.turns.find(t => t.kind === "correction");
    caption.replaceChildren();
    if (correction) {
      const jump = button(`T${correction.idx + 1} · Correction`, null, () => readTurn(correction));
      caption.append(jump, make("span", "", `“${correction.text}”`));
    } else caption.textContent = `User correction: ${c.old} → ${c.new}`;
    const v = c.verdict;
    const tested = c.turns.find(t => t.idx === v.tested_turn);
    const lead = c.turns.find(t => t.idx === v.lead_turn);
    $("diagnosis").querySelector("h2").textContent = "Turn evidence";
    const reading = tested?.oracle > 0.5
      ? (v.agrees ? `Both tests point to turn ${lead.idx + 1}. Removing it weakens the answer most.`
        : `Synapse ranks turn ${lead.idx + 1} first. Removing turn ${tested.idx + 1} weakens the answer more.`)
      : v.text[2];
    const interpretation = make("p", "wb-interpretation", reading);
    compare.replaceChildren(interpretation);
    for (const [name, turn, kind] of [["Synapse attribution", lead, "attribution"], ["Removal test", tested, "removal"]]) {
      if (!turn) continue;
      const row = button("", null, () => readTurn(turn));
      row.className = `wb-evidence-row ${kind}`;
      row.setAttribute("aria-label", `${name}, read turn ${turn.idx + 1} in transcript`);
      const line = make("span", "wb-row-label", name);
      line.append(make("span", "wb-turn-no", `Turn ${turn.idx + 1}`), icon("arrow"));
      row.append(line, make("span", "wb-quote", `“${turn.text}”`));
      compare.append(row);
    }
    repairTab.hidden = repairLink.hidden = !stale;
    if (stale) {
      const fixed = c.repair_options.filter(o => o.fixed === true);
      repairLink.replaceChildren(make("strong", "", "Repairs on this case"),
        make("span", "", fixed.length ? "Fixed here · " + fixed.map(o => o.label).join(" · ") : "Inspect tested edits"), icon("arrow"));
      const rows = [...$("fix-list").children];
      const sorted = c.repair_options.map((option, i) => ({ option, row: rows[i] }));
      sorted.sort((a, b) => Number(b.option.fixed === true) - Number(a.option.fixed === true));
      $("fix-list").replaceChildren(...sorted.map(item => item.row));
      $("fixes").querySelector("h2").textContent = "Repairs on this case";
      const kit = $("fix-kit").firstElementChild;
      if (kit) {
        const disclosure = make("details", "wb-details");
        disclosure.append(make("summary", "", "Inspect the restatement prompt"), kit);
        kit.querySelector("h3").remove();
        $("fix-kit").append(disclosure);
      }
    }
    const turns = [...$("turns").querySelectorAll(".turn")];
    for (const [i, item] of turns.entries()) {
      const tags = item.querySelector(".tags");
      if (tags?.childElementCount) item.querySelector("p").after(tags);
      if (!item.querySelector(".meter")) continue;
      const details = make("details", "wb-turn-measure");
      details.append(make("summary", "", "Turn measurements"), item.querySelector(".meter"));
      details.onclick = e => e.stopPropagation();
      item.tabIndex = 0;
      item.addEventListener("keydown", e => {
        if (e.target === item && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          item.click();
        }
      });
      const select = button("Pin turn", null, e => { e.stopPropagation(); item.click(); });
      select.setAttribute("aria-label", `Pin turn ${c.turns[i].idx + 1} in the graph`);
      const tools = make("div", "wb-turn-tools");
      tools.append(details, select);
      item.append(tools);
    }
  }
  let annotate;
  function scene(space) {
    // Use the viewer's existing expansion control to fit its volume to a wide plot.
    space.setDepth(.45);
    space.flowFocus = false;
    space.routeLabelsOnly = true;
    const labelMode = make("label", "desk-label-mode");
    const all = make("input");
    all.type = "checkbox";
    all.onchange = () => {
      space.routeLabelsOnly = !all.checked;
      space.applyAppearance();
    };
    labelMode.append(all, "Show all 3D node labels");
    settings.after(labelMode);
    annotate = plotLabels(space, $("space-host"));
  }
  let labeledPath;
  function previewPath({ route, preview, graph }, c) {
    const path = preview ?? route;
    if (path === labeledPath) return;
    labeledPath = path;
    if (!path || !c) { annotate?.([]); return; }
    const nodes = path.nodes.map(id => graph.nodes.find(n => n.id === id));
    const source = c.turns.find(t => t.idx === nodes[0]?.turn_index);
    annotate?.(nodes.map(node => ({
      id: node.id, kind: node.kind,
      label: node.kind === "embedding" ? `T${node.turn_index + 1} · ${source?.kind === "correction" ? "Correction" : "Source"}`
        : node.kind === "feature" ? `L${node.layer} · F${node.feature_index}` : c.reply,
    })));
  }
  function flow({ route, graph }, c) {
    if (!route || !c) { pinned.textContent = ""; return; }
    const nodes = route.nodes.map(id => graph.nodes.find(n => n.id === id));
    const steps = $("flow-steps").querySelectorAll(".step");
    const source = c.turns.find(t => t.idx === nodes[0]?.turn_index);
    nodes.forEach((node, i) => {
      if (!node || !steps[i]) return;
      const label = steps[i].lastElementChild;
      if (node.kind === "embedding") label.textContent = `Turn ${node.turn_index + 1} · ${source?.kind === "correction" ? "Correction" : source?.role ?? "Source"}`;
      if (node.kind === "feature") label.textContent = `Layer ${node.layer} · F${node.feature_index}`;
      if (node.kind === "logit") label.textContent = `Answer · ${c.reply}`;
    });
    const edge = route.edges.length ? graph.edges[route.edges[0]] : null;
    pinned.replaceChildren();
    if (edge) pinned.append(make("strong", edge.weight < 0 ? "wb-old" : "wb-new", edge.weight < 0 ? "Against the answer" : "Toward the answer"));
    if (source) pinned.append(make("span", "", `“${source.text}”`));
  }
  return { list, render, scene, flow, previewPath, closeRepairs, centerTurn, activate(name) {
    const active = name === "debugger";
    document.body.classList.toggle("wb-preview", active);
    document.body.classList.toggle("chat-desk", name === "try");
    studyButton.hidden = !active;
    choose.hidden = !active;
    css.disabled = !active;
    if (!active) { picker.close(); study.close(); controls.open = false; }
  } };
}

function centerTurn(item) {
  if (!item) return;
  const transcript = $("case-transcript");
  transcript.scrollTop += item.getBoundingClientRect().top - transcript.getBoundingClientRect().top
    - (transcript.clientHeight - item.offsetHeight) / 2;
}

// Label only the active route. Anchors follow the real nodes through camera
// navigation and disappear as their nodes leave the viewport.
function plotLabels(space, host) {
  const ns = "http://www.w3.org/2000/svg";
  const overlay = document.createElementNS(ns, "svg");
  overlay.setAttribute("class", "wb-plot-labels");
  overlay.setAttribute("aria-hidden", "true");
  host.append(overlay);
  let marks = [];
  const lastView = space.camera.matrixWorldInverse.clone();
  const lastProjection = space.camera.projectionMatrix.clone();
  function position() {
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return;
    space.camera.updateMatrixWorld();
    lastView.copy(space.camera.matrixWorldInverse);
    lastProjection.copy(space.camera.projectionMatrix);
    const occupied = [];
    for (const mark of marks) {
      const center = space.positions?.get(mark.id);
      const p = center?.clone().project(space.camera);
      const visible = p && Math.abs(p.x) < 1 && Math.abs(p.y) < 1 && Math.abs(p.z) <= 1;
      mark.group.style.display = visible ? "" : "none";
      if (!visible) continue;
      const x = (p.x + 1) * w / 2, y = (1 - p.y) * h / 2;
      const side = mark.kind === "feature" || mark.kind === "logit" ? 1 : -1;
      const mesh = space.nodes.find(entry => entry.node.id === mark.id)?.mesh;
      const radius = (mesh?.geometry.boundingSphere?.radius ?? .25) * (mesh?.scale.x ?? 1);
      const right = center.clone().setFromMatrixColumn(space.camera.matrixWorld, 0);
      const edge = right.multiplyScalar(radius).add(center).project(space.camera);
      const offset = Math.max(18, Math.abs(edge.x - p.x) * w / 2 + 8);
      const left = Math.max(5, Math.min(w - mark.width - 5, side === 1 ? x + offset : x - offset - mark.width));
      let top = Math.max(5, Math.min(h - 29, mark.kind === "feature" ? y - 45 : y + 14));
      for (const other of occupied) {
        if (left < other.right + 4 && left + mark.width > other.left - 4 && Math.abs(top - other.top) < 28)
          top = other.top + 28 < h - 26 ? other.top + 28 : other.top - 28;
      }
      occupied.push({ left, right: left + mark.width, top });
      mark.tag.setAttribute("transform", `translate(${left},${top})`);
      mark.line.setAttribute("d", `M${x},${y}L${side === 1 ? left : left + mark.width},${top + 12}`);
    }
  }
  // Drag, fly and keyboard movement can update the camera without an OrbitControls event.
  space.updateScreenLabels = () => {
    if (!lastView.equals(space.camera.matrixWorldInverse) || !lastProjection.equals(space.camera.projectionMatrix)) position();
  };
  function measure() {
    if (!host.clientWidth) return;
    for (const mark of marks) {
      mark.group.style.display = "";
      mark.width = Math.ceil(mark.text.getComputedTextLength()) + 16;
      mark.rect.setAttribute("width", mark.width);
    }
    position();
  }
  new ResizeObserver(measure).observe(host);
  document.fonts.addEventListener("loadingdone", measure);
  return nodes => {
    marks = nodes.map(({ id, kind, label }) => {
      const group = document.createElementNS(ns, "g");
      group.setAttribute("class", kind);
      const tag = document.createElementNS(ns, "g"), line = document.createElementNS(ns, "path");
      const rect = document.createElementNS(ns, "rect"), text = document.createElementNS(ns, "text");
      text.textContent = label;
      text.setAttribute("x", "8");
      text.setAttribute("y", "17");
      tag.append(rect, text);
      group.append(line, tag);
      overlay.append(group);
      rect.setAttribute("height", "24");
      rect.setAttribute("rx", "3");
      return { id, kind, width: 0, group, tag, line, text, rect };
    });
    overlay.replaceChildren(...marks.map(mark => mark.group));
    measure();
  };
}
