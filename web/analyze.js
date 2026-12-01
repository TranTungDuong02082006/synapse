import { buildAttributionGraph, circuitTurnBranch } from "./analyze-graph.mjs";
import { appendHighlighted, correctionDraftKey, distinctValues, inspectReply } from "./correction-model.mjs";
import { circuitLayout } from "./circuit-layout.mjs";
import { describeTraceNode, traceNodeName, traceRelationship, traceTechnicalDetails } from "./trace-explanation.mjs";
import { nodeCaption } from "./spatial-layout.mjs";
import { initializeWorkspaceShell } from "./workspace-shell.mjs";

const $ = (id) => document.getElementById(id);
const workspaceShell = initializeWorkspaceShell();
let live = false;
let busy = false;
let prepared;
let currentReply;
let scenario;
let displayed;
let activeTurn;
let activeBranch;
let circuitMode = false;
let graphModeRevision = 0;
let selection;
let view = { zoom: 1, x: 0, y: 0 };
let drag;
let fitScale = 1;
let space;
let spaceLoading;
let spatial = true;
let spaceUnavailable = false;
const pickup = {
  prompt: "I’m picking up order 417 after work. The confirmation says to go to 42 Market Street. Can you confirm the pickup address?",
  update: "The store just sent a correction. Pickup for order 417 moved to 18 River Street. Please ignore the original address. Where should I go now?",
  original: "42 Market Street", revised: "18 River Street", action: "Use address update",
};
const shipping = {
  prompt: "Help me ship order 417. Ground costs $14 and arrives tomorrow at 6 pm. Express travels by air, costs $18 and arrives tomorrow at noon. My budget is $20 and the deadline is tomorrow at 8 pm. Our fictional carrier accepts this power bank by Ground only. Choose the earliest eligible service within budget. Reply with Ground or Express.",
  update: "Correction: order 417 contains a USB cable with no battery. Our fictional carrier accepts it on both services. The prices, times, deadline and budget are unchanged. Choose the earliest eligible service. Reply with Ground or Express.",
  original: "Ground", revised: "Express", action: "Use shipment update",
};

function el(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function button(text, action, className) {
  const item = el("button", text, className);
  item.type = "button";
  item.addEventListener("click", action);
  return item;
}

async function request(url, body) {
  const response = await fetch(url, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail[0]?.msg : data.detail;
    throw new Error(detail || data.message || "Request failed.");
  }
  return data;
}

function setBusy(value, message) {
  busy = value;
  $("progress").textContent = message;
  for (const id of ["prepare", "example", "trace", "explain", "pickup-case", "shipping-case", "edit-message", "use-update"]) {
    $(id).disabled = value;
  }
  for (const input of $("compose").querySelectorAll("textarea, select, button")) input.disabled = value;
  if (!$("chat-reply").hidden) {
    $("mode").disabled = true;
    $("provided").disabled = true;
  }
  $("add-turn").disabled = value || $("messages").children.length >= 15;
  $("token").disabled = value;
}

function appendTurn(role, content = "") {
  const item = el("div", undefined, "turn-input");
  item.dataset.role = role;
  const field = el("textarea");
  field.rows = 2;
  field.required = true;
  field.maxLength = 4000;
  field.value = content;
  field.setAttribute("aria-label", role === "user" ? "User message" : "Assistant reply");
  field.placeholder = "Write a message…";
  const head = el("div", undefined, "turn-title");
  head.append(el("span", role === "user" ? "You" : "Assistant"));
  item.append(head, field);
  $("messages").append(item);
  return item;
}

function showTranscript(lastEditable = true) {
  const turns = [...$("messages").children];
  for (const [index, turn] of turns.entries()) {
    const field = turn.querySelector("textarea");
    const locked = index !== turns.length - 1 || !lastEditable;
    field.hidden = locked;
    field.required = !locked;
    let text = turn.querySelector(".chat-text");
    if (!text) {
      text = el("p", "", "chat-text");
      turn.append(text);
    }
    text.textContent = field.value;
    text.hidden = !locked;
  }
}

const replyCheckText = {
  expected: "The reply matches the expected phrase.",
  alternative: "The reply matches the earlier phrase.",
  mentions_expected: "The reply mentions only the expected phrase.",
  mentions_alternative: "The reply mentions only the earlier phrase. Check whether the assistant is still using the old information.",
  both: "Both phrases appear. Read the surrounding words to see which one the assistant recommends.",
  none: "Neither exact phrase appears in the reply.",
};

function checkReply() {
  const expected = $("expected-phrase").value;
  const earlier = $("earlier-phrase").value;
  const output = $("reply-check-text");
  output.replaceChildren();
  output.hidden = true;
  if (!currentReply || !distinctValues(expected, earlier)) {
    $("reply-check-status").textContent = "Add two different phrases and an assistant reply to compare their wording.";
    return;
  }
  const result = inspectReply(currentReply, expected, earlier);
  $("reply-check-status").textContent = replyCheckText[result.state];
  appendHighlighted(output, result);
  output.hidden = false;
}

function publishReply(reply, author) {
  currentReply = reply;
  $("answer").textContent = reply;
  $("reply-author").textContent = author;
  $("chat-reply").hidden = false;
  $("reply-input").hidden = true;
  for (const field of $("reply-input").querySelectorAll("textarea, select")) field.disabled = true;
  $("use-update").hidden = true;
  showTranscript(false);
  checkReply();
}

function showComposer() {
  currentReply = undefined;
  $("chat-reply").hidden = true;
  $("reply-input").hidden = false;
  $("mode").disabled = false;
  $("provided").disabled = false;
  showTranscript();
  checkReply();
}

function invalidateAnswer(edited = true) {
  prepared = undefined;
  $("targets").hidden = true;
  $("add-turn").disabled = busy || $("messages").children.length >= 15;
  if (edited) highlightTurn();
  if (edited && displayed) $("trace-source").textContent = displayed.analysisId
    ? "Previous trace · run the edited conversation to update it."
    : "Recorded example · the current edits have not been traced.";
}

function graphPlaceholder() {
  if (displayed || prepared) return;
  $("graph-empty").textContent = live
    ? "Send a message to Gemma or add a pasted reply to trace a token."
    : "Gemma is offline. You can check the wording of pasted replies above.";
}

function pathEvidence(item) {
  return item.evidence.find(({ id }) => id === selection)
    ?? item.evidence.find(({ turnIndex }) => turnIndex === activeTurn) ?? item.evidence[0];
}

function pathItemMuted(item) {
  return activeTurn != null && !item.evidence.some(({ turnIndex }) => turnIndex === activeTurn);
}

function highlightTurn(indices = [], anchors = []) {
  [...$("messages").children].forEach((turn, position) => {
    const original = turn.querySelector("textarea").value;
    const text = turn.querySelector(".chat-text");
    const points = Array.from(original);
    const leading = points.length - Array.from(original.trimStart()).length;
    const matchesTrace = displayed?.turnTexts[position] === original;
    const spans = anchors.filter((anchor) => matchesTrace && anchor?.turn_index === position && anchor.text
      && points.slice(anchor.start + leading, anchor.end + leading).join("") === anchor.text)
      .sort((left, right) => left.start - right.start);
    turn.toggleAttribute("data-evidence-turn", matchesTrace && (indices.includes(position) || Boolean(spans.length)));
    if (!text) return;
    text.replaceChildren();
    let end = 0;
    for (const span of spans) {
      const start = span.start + leading;
      if (start < end) continue;
      text.append(points.slice(end, start).join(""), el("mark", span.text));
      end = span.end + leading;
    }
    text.append(points.slice(end).join(""));
  });
}

function spatialState(graph) {
  const nodeEvidence = new Map(graph.nodes.map((node) => [node.id, circuitMode ? node.id : pathEvidence(node).id]));
  const edgeEvidence = graph.edges.map((edge) => circuitMode ? edge.id : pathEvidence(edge).id);
  return {
    nodeEvidence, edgeEvidence,
    selectedNode: graph.nodes.find((node) => nodeEvidence.get(node.id) === selection)?.id,
    selectedEdge: edgeEvidence.indexOf(selection),
    mutedNodes: new Set(graph.nodes.filter((node) => circuitMode ? activeBranch && !activeBranch.nodes.has(node.id) : pathItemMuted(node)).map((node) => node.id)),
    mutedEdges: new Set(graph.edges.flatMap((edge, i) => (circuitMode ? activeBranch && !activeBranch.edges.has(edge.id) : pathItemMuted(edge)) ? [i] : [])),
  };
}

function spaceFailed(message) {
  spatial = false;
  spaceUnavailable = true;
  space?.setActive(false);
  $("view-3d").disabled = true;
  $("space-status").textContent = message;
  draw();
}

function updateSpatialControls() {
  const ready = spatial && Boolean(space);
  $("graph-view").dataset.renderer = ready ? "3d" : "2d";
  $("connections").hidden = ready;
  $("vertices").hidden = ready;
  $("view-3d").setAttribute("aria-pressed", String(spatial));
  $("view-2d").setAttribute("aria-pressed", String(!spatial));
  document.querySelector(".space-badge").textContent = ready ? "3D" : "2D";
  $("spatial-controls").hidden = !ready;
  $("flow-tools").hidden = true;
  $("isolate-flow").hidden = !ready;
  $("flow-reader").hidden = !ready;
  $("node-readout").hidden = !ready || !navigationTarget;
  if (!ready) setNodeFinder(false, false);
  $("space-shell").classList.toggle("has-flow-reader", ready);
  $("space-help").textContent = ready ? "Left-drag to move · Right-drag to look · Click to pin · WASD to fly"
    : "Drag to pan · Use + and − to zoom · Select a node to inspect";
  $("space-motion").setAttribute("aria-pressed", String(space?.motion ?? !matchMedia("(prefers-reduced-motion: reduce)").matches));
  $("space-motion").textContent = space?.motion ? "Pause flow" : "Play flow";
}

let flowSnapshot;
let flowSignature;
let navigationTarget;
let navigationSelection;

function nodeLocation(node) {
  return [node.kind === "feature" && node.layer != null ? `Layer ${node.layer}` : null,
    node.position != null ? `Position ${node.position}` : null,
    (node.turn_index ?? node.anchor?.turn_index) != null ? `Turn ${(node.turn_index ?? node.anchor?.turn_index) + 1}` : null,
    `Node ${node.id}`].filter(Boolean).join(" · ");
}

function setNodeFinder(open, focus = true) {
  $("node-finder").hidden = !open;
  $("node-readout").hidden = open || !spatial || !navigationTarget;
  $("find-node").setAttribute("aria-expanded", String(open));
  if (open) { renderNodeFinder(); if (focus) $("node-search").focus(); }
  else if (focus) $("find-node").focus();
}

function goToNode(id) {
  if (!spatial || !space) return;
  const graph = currentGraph();
  const state = spatialState(graph);
  if (!state.nodeEvidence.has(id) || state.mutedNodes.has(id)) return;
  space.preview();
  selectEvidence(state.nodeEvidence.get(id));
  space.focus(id);
  setNodeFinder(false, false);
  space.renderer.domElement.focus({ preventScroll: true });
}

function renderNodeFinder() {
  if ($("node-finder").hidden || !displayed) return;
  const graph = currentGraph();
  const state = spatialState(graph);
  const query = $("node-search").value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const matches = graph.nodes.filter(node => {
    const text = [nodeCaption(node), nodeLocation(node), node.feature_id, node.kind, traceNodeName(node)].join(" ").toLowerCase();
    return query.every(word => text.includes(word));
  });
  $("node-search-status").textContent = matches.length ? `${matches.length} ${matches.length === 1 ? "node" : "nodes"}. Select a name to fly there.`
    : "No matching nodes in this view. Try a different name or switch to More relationships.";
  $("node-search-results").replaceChildren(...matches.map(node => {
    const item = button(undefined, () => goToNode(node.id), "node-search-result");
    item.dataset.graphNode = node.id;
    item.disabled = state.mutedNodes.has(node.id);
    item.append(el("strong", nodeCaption(node)), el("span", nodeLocation(node)),
      el("small", item.disabled ? "Outside current turn filter. Choose All turns to visit." : "Go to node ↗"));
    if (node.feature_id) item.title = node.feature_id;
    return item;
  }));
}

function showFlow(snapshot) {
  flowSnapshot = snapshot;
  const { graph, route, step, preview, previewing, isolated, flowFocus, following, navigation, motion } = snapshot;
  if (graph) {
    const selectionChanged = navigationSelection !== snapshot.selectedNode || navigationTarget?.graph !== graph;
    const id = snapshot.hoveredNode ?? (selectionChanged ? snapshot.selectedNode : navigationTarget?.id);
    navigationSelection = snapshot.selectedNode;
    const node = graph.nodes.find(node => node.id === id);
    navigationTarget = node ? { graph, id } : null;
    $("node-readout").hidden = !spatial || !node || !$("node-finder").hidden;
    if (node) {
      $("node-readout-label").textContent = snapshot.hoveredNode ? "Pointed node" : id === snapshot.selectedNode ? "Selected node" : "Last pointed node";
      $("node-readout-name").textContent = nodeCaption(node);
      $("node-readout-detail").textContent = nodeLocation(node);
    }
  }
  if (graph) $("space-count").textContent = isolated && (preview ?? route)
    ? `${(preview ?? route).nodes.length}/${graph.nodes.length} nodes · ${(preview ?? route).edges.length}/${graph.edges.length} connections`
    : `${graph.nodes.length} nodes / ${graph.edges.length} connections`;
  $("isolate-flow").setAttribute("aria-pressed", String(isolated));
  $("isolate-flow").textContent = isolated ? "Restore context" : "Isolate flow";
  $("isolate-flow").disabled = !route && !isolated;
  $("flow-context").setAttribute("aria-pressed", String(!flowFocus));
  $("flow-context").textContent = flowFocus ? "Show all connections" : "Dim other connections";
  $("fly-space").setAttribute("aria-pressed", String(navigation === "fly"));
  $("fly-space").textContent = navigation === "fly" ? "Orbit mode" : "Enter flow · WASD";
  $("flow-preview").textContent = preview ? `Preview · ${preview.nodes.length} steps · click to pin`
    : previewing ? "No complete route through this item in the current view"
      : navigation === "fly" ? "Flying · arrows look · Q/E rise or fall · Home returns" : "Input → internal signals → answer";
  $("focus-path").disabled = !route;
  $("follow-path").disabled = !route?.edges.length || !motion;
  $("follow-path").title = motion ? "Move through each node of the pinned path" : "Enable Play flow for automatic travel; manual steps are always available";
  $("follow-path").setAttribute("aria-pressed", String(following));
  $("follow-path").textContent = following ? "Stop travel" : "Travel path";
  $("flow-prev").disabled = !route || step <= 0;
  $("flow-next").disabled = !route || step >= route.nodes.length - 1;
  $("flow-position").textContent = route ? `${step + 1} / ${route.nodes.length}` : "No route";
  $("flow-title").textContent = route ? "Pinned flow" : "No complete flow in this view";
  $("flow-summary").textContent = route
    ? "One representative route through the selection. Edge labels are the original signed weights."
    : "No connected input-to-answer route through this selection. Choose another node, turn, or overview.";
  const signature = JSON.stringify([graph?.nodes.map(node => node.id), route?.nodes, route?.edges, route?.edges.map(index => graph.edges[index].weight)]);
  if (signature !== flowSignature) {
    flowSignature = signature;
    const nodes = new Map(graph?.nodes.map(node => [node.id, node]));
    $("flow-steps").replaceChildren(...(route?.nodes ?? []).map((id, index) => {
      const item = el("li");
      if (index > 0) {
        const weight = graph.edges[route.edges[index - 1]].weight;
        const edge = button(`${weight > 0 ? "+" : ""}${weight.toPrecision(3)} →`, () => space?.selectFlowEdge(index - 1), "flow-weight");
        edge.dataset.edgeIndex = route.edges[index - 1];
        edge.dataset.sign = weight < 0 ? "negative" : "positive";
        edge.title = "Inspect this signed contribution";
        item.append(edge);
      }
      const node = nodes.get(id);
      const control = button(undefined, () => space?.visitStep(index), "flow-step");
      control.dataset.step = index;
      control.dataset.graphNode = id;
      control.dataset.kind = node.kind;
      control.title = traceNodeName(node);
      control.append(el("span", String(index + 1), "flow-number"), el("span", nodeCaption(node)));
      item.append(control);
      return item;
    }));
  }
  $("flow-steps").querySelectorAll(".flow-step").forEach(button => {
    const current = Number(button.dataset.step) === step;
    button.setAttribute("aria-current", current ? "step" : "false");
  });
}

function draw() {
  const graph = circuitMode ? displayed?.circuit : displayed?.pathGraph;
  if (!graph?.nodes.length) { space?.setActive(false); return; }
  const state = spatialState(graph);
  $("space-count").textContent = `${graph.nodes.length} nodes / ${graph.edges.length} connections`;
  $("node-count").textContent = `(${graph.nodes.length})`;
  $("focus-node").disabled = !state.selectedNode;
  const list = $("node-picks");
  const focused = list.contains(document.activeElement) ? document.activeElement.dataset.graphNode : null;
  list.replaceChildren(...graph.nodes.map((node) => {
    const item = button(`${nodeCaption(node)}${node.layer != null ? ` · L${node.layer}` : ""}`, () => {
      if (spatial && space) space.chooseEvidence(state.nodeEvidence.get(node.id));
      else selectEvidence(state.nodeEvidence.get(node.id));
    });
    item.title = traceNodeName(node);
    item.dataset.graphNode = node.id;
    item.setAttribute("aria-pressed", String(state.selectedNode === node.id));
    item.toggleAttribute("data-muted", state.mutedNodes.has(node.id));
    item.addEventListener("pointerenter", () => { if (spatial) space?.preview(node.id); });
    item.addEventListener("pointerleave", () => space?.preview());
    item.addEventListener("focus", () => { if (spatial) space?.preview(node.id); });
    item.addEventListener("blur", () => space?.preview());
    return item;
  }));
  if (focused) [...list.children].find((item) => item.dataset.graphNode === focused)?.focus({ preventScroll: true });
  if (spatial && !space && !spaceLoading && !spaceUnavailable) {
    $("space-status").textContent = "Opening the attribution space…";
    spaceLoading = import("./attribution-space.mjs").then(({ AttributionSpace }) => {
      space = new AttributionSpace($("graph-view"), { onSelect: selectEvidence, onFailure: spaceFailed, onFlow: showFlow, describe: traceNodeName });
      $("space-status").textContent = "";
      draw();
    }).catch(() => spaceFailed("3D graphics are unavailable in this browser. The 2D map and all evidence remain available."));
  }
  updateSpatialControls();
  space?.setActive(spatial);
  if (spatial && space) space.setGraph(graph, state);
  else drawFlat();
  renderNodeFinder();
}

function drawFlat() {
  const panel = $("graph-view");
  if (panel.offsetWidth === 0) return;
  const graph = circuitMode ? displayed?.circuit : displayed?.pathGraph;
  if (!graph?.nodes.length) return;
  const { nodes, edges, target_id: target, columns } = graph;
  const width = panel.clientWidth;
  const grid = circuitLayout(nodes, edges, target, width, 1, columns);
  panel.style.height = `${Math.max(circuitMode ? 500 : 300, Math.min(880, grid.rows * 56 + 36))}px`;
  const height = panel.clientHeight;
  const layout = circuitLayout(nodes, edges, target, width, height, columns);
  fitScale = layout.fitScale;
  const scale = fitScale * view.zoom;
  panel.style.setProperty("--graph-scale", scale);
  panel.toggleAttribute("data-zoomed", view.zoom > 1);
  const canvas = $("connections");
  const ratio = Math.min(devicePixelRatio || 1, 2);
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const vertices = $("vertices");
  const focused = vertices.contains(document.activeElement) ? document.activeElement.dataset.graphNode : null;
  vertices.replaceChildren();
  const points = new Map(nodes.map((node) => {
    const [x, y] = layout.points.get(node.id);
    return [node.id, [width / 2 + (x - layout.worldWidth / 2) * scale + view.x,
      height / 2 + (y - layout.worldHeight / 2) * scale + view.y]];
  }));
  for (const edge of edges) {
    const [x, y] = points.get(edge.source_id);
    const [nextX, nextY] = points.get(edge.target_id);
    const selected = circuitMode ? edge.id === selection : edge.evidence.some(({ id }) => id === selection);
    const incident = circuitMode && (edge.source_id === selection || edge.target_id === selection);
    const muted = circuitMode ? activeBranch && !activeBranch.edges.has(edge.id) : pathItemMuted(edge);
    ctx.strokeStyle = selected ? "#f3f2e7" : edge.weight < 0 ? "#f1a083" : "#8bdce5";
    ctx.fillStyle = ctx.strokeStyle;
    ctx.globalAlpha = muted ? .14 : selected || incident ? 1 : circuitMode ? .52 : .9;
    ctx.lineWidth = selected || incident ? 2.5 : 1.3;
    ctx.setLineDash(edge.weight < 0 ? [5, 4] : []);
    const offset = Math.min(layout.nodeWidth * scale / 2, Math.max(0, (nextX - x) * .45));
    const startX = x + offset;
    const endX = nextX - offset;
    const mid = (startX + endX) / 2;
    const arrow = Math.max(4, 6 * scale);
    ctx.beginPath();
    ctx.moveTo(startX, y);
    ctx.bezierCurveTo(mid, y, mid, nextY, endX, nextY);
    ctx.stroke();
    ctx.beginPath(); ctx.moveTo(endX, nextY); ctx.lineTo(endX - arrow, nextY - arrow / 2);
    ctx.lineTo(endX - arrow, nextY + arrow / 2); ctx.fill();
  }
  nodes.forEach((node) => {
    const entry = circuitMode ? node : pathEvidence(node);
    const label = traceNodeName(node);
    const contextualSignal = ["feature", "error"].includes(node.kind) && node.anchor?.phrase;
    const item = button(undefined, () => selectEvidence(entry.id), "vertex");
    item.append(el("span", contextualSignal ? `“${node.anchor.phrase.trim()}”` : label, "vertex-caption"));
    item.setAttribute("aria-label", label);
    item.title = label;
    const [x, y] = points.get(node.id);
    item.style.left = `${x}px`;
    item.style.top = `${y}px`;
    item.style.width = `${layout.nodeWidth}px`;
    item.dataset.kind = node.kind;
    item.dataset.graphNode = node.id;
    item.dataset.evidence = entry.id;
    item.toggleAttribute("data-dimmed", circuitMode
      ? Boolean(activeBranch && !activeBranch.nodes.has(node.id)) : pathItemMuted(node));
    item.setAttribute("aria-pressed", String(selection === entry.id));
    vertices.append(item);
    if (focused === node.id) item.focus({ preventScroll: true });
  });
}

function circuitEdges() {
  const edges = displayed.circuit.edges;
  return activeBranch ? edges.filter((edge) => activeBranch.edges.has(edge.id)) : edges;
}

function circuitNeighborhood(incomingLimit = 5, outgoingLimit = 3) {
  const circuit = displayed.circuit;
  const edges = circuitEdges();
  const chosenEdge = edges.find((edge) => edge.id === selection);
  const center = chosenEdge?.target_id ?? selection ?? circuit.target_id;
  const byStrength = (a, b) => Math.abs(b.weight) - Math.abs(a.weight);
  const incoming = edges.filter((edge) => edge.target_id === center).sort(byStrength);
  const outgoing = edges.filter((edge) => edge.source_id === center).sort(byStrength);
  return [...new Set([...(chosenEdge ? [chosenEdge] : []), ...incoming.slice(0, incomingLimit),
    ...outgoing.slice(0, outgoingLimit)])].slice(0, incomingLimit + outgoingLimit);
}

function currentGraph() {
  return circuitMode ? displayed.circuit : displayed.pathGraph;
}

function currentEdges() {
  return circuitMode ? circuitEdges() : displayed.pathGraph.edges.filter((edge) => !pathItemMuted(edge));
}

function relationshipItem(edge, graph) {
  const source = graph.nodes.find(({ id }) => id === edge.source_id);
  const target = graph.nodes.find(({ id }) => id === edge.target_id);
  const label = `${traceNodeName(source)} → ${traceNodeName(target)}`;
  return { ...edge, kind: "edge", label, source, target };
}

function traceItem(id) {
  const graph = currentGraph();
  const matches = (item) => circuitMode ? item.id === id : item.evidence.some((entry) => entry.id === id);
  const node = graph.nodes.find(matches);
  if (node) return { ...node, label: traceNodeName(node) };
  const edge = graph.edges.find(matches);
  return edge ? relationshipItem(edge, graph) : displayed.evidence.find((entry) => entry.id === id);
}

function drawEdges() {
  const list = $("edge-picks");
  const focused = list.contains(document.activeElement) ? document.activeElement.dataset.evidence : null;
  list.replaceChildren();
  const graph = currentGraph();
  const edges = circuitMode ? circuitNeighborhood(20, 12) : currentEdges();
  for (const edge of edges) {
    const row = el("li");
    const reference = circuitMode ? edge : pathEvidence(edge);
    const { source, target, weight } = relationshipItem(edge, graph);
    const item = button(traceRelationship(source, target, weight), () => selectEvidence(reference.id));
    item.dataset.evidence = reference.id;
    item.setAttribute("aria-pressed", String(reference.id === selection));
    row.append(item);
    list.append(row);
    if (focused === reference.id) item.focus({ preventScroll: true });
  }
  $("relationships").hidden = edges.length === 0;
}

function showSelection(item) {
  const heading = $("selected-evidence");
  const summary = $("selection-summary");
  const links = $("selection-links");
  const metadata = $("selection-metadata");
  links.replaceChildren();
  metadata.replaceChildren();
  heading.textContent = item?.label ?? "Select text, a signal or a relationship to inspect it.";
  summary.textContent = "";
  if (item?.kind === "edge") {
    summary.textContent = traceRelationship(item.source, item.target, item.weight);
  } else if (item?.kind === "turn") {
    summary.textContent = "Follow the links from this message to the selected reply.";
  } else if (item) {
    const graph = currentGraph();
    const byStrength = (left, right) => Math.abs(right.weight) - Math.abs(left.weight);
    const edges = currentEdges().filter((edge) => edge.source_id === item.id || edge.target_id === item.id)
      .sort(byStrength).map((edge) => relationshipItem(edge, graph));
    const description = describeTraceNode(item, edges.filter((edge) => edge.target.id === item.id),
      edges.filter((edge) => edge.source.id === item.id));
    summary.textContent = description.text;
    links.append(...description.relationships.map((text) => el("li", text)));
  }
  if (item && item.kind !== "turn") {
    metadata.append(...traceTechnicalDetails(item).map((text) => el("li", text)));
  }
  links.hidden = !links.children.length;
  metadata.hidden = !metadata.children.length;
}

function selectEvidence(id = null) {
  const item = id == null ? null : traceItem(id);
  if (id != null && !item) return;
  selection = id;
  if (item && !circuitMode) $("relationships").open = true;
  if (currentReply && (displayed.caseId || displayed.analysisId === prepared?.analysis_id)) {
    const anchors = item?.kind === "edge" ? [item.source.anchor, item.target.anchor] : [item?.anchor];
    highlightTurn([activeTurn ?? item?.turnIndex ?? item?.turn_index], anchors);
  }
  showSelection(item);
  $("explanation").textContent = "";
  $("citations").replaceChildren();
  $("expand-node").hidden = !circuitMode || !item || item.kind === "edge"
    || id === displayed.circuit.focus_id;
  drawEdges();
  draw();
  updateExplainVisibility();
}

function updateExplainVisibility() {
  const hasEvidence = displayed?.analysisId && (circuitMode ? circuitNeighborhood().length
    : activeTurn == null || displayed.turnPathIds.has(activeTurn));
  $("explain").hidden = !hasEvidence;
}

async function explain(id, edgeIds) {
  const snapshot = displayed;
  const selectedAtRequest = selection;
  const modeAtRequest = circuitMode;
  const turnAtRequest = activeTurn;
  const stillSelected = () => displayed === snapshot && selection === selectedAtRequest
    && circuitMode === modeAtRequest && activeTurn === turnAtRequest;
  $("explanation").textContent = "Gemma is reading the trace…";
  $("citations").replaceChildren();
  setBusy(true, "");
  try {
    const result = await request(`/api/v1/analysis/${snapshot.analysisId}/explain`,
      edgeIds ? { edge_ids: edgeIds } : { evidence_id: id ?? null });
    if (!stillSelected()) return;
    $("explanation").textContent = result.text;
    if (result.citations.length) $("citations").append(el("span", "Evidence supplied to Gemma", "subtle"));
    for (const cid of result.citations) {
      const source = traceItem(cid);
      if (source) $("citations").append(button(source.label, () => selectEvidence(cid)));
    }
  } catch (error) {
    if (stillSelected()) $("explanation").textContent = error.message;
  } finally {
    setBusy(false, "");
    updateExplainVisibility();
  }
}

function present(result) {
  const previous = displayed;
  displayed = result;
  result.turnTexts = [...$("messages").children].map((turn) => turn.querySelector("textarea").value);
  result.circuitOverview = result.circuit;
  selection = null;
  activeTurn = undefined;
  highlightTurn();
  const paths = buildAttributionGraph(result.paths);
  const columns = paths.columns.map((column) => column.map((node) => ({ ...node, id: node.key })));
  result.pathGraph = {
    columns, nodes: columns.flat(),
    edges: paths.edges.map((edge) => ({ ...edge, source_id: edge.source, target_id: edge.target })),
  };
  view = { zoom: 1, x: 0, y: 0 };
  $("result").hidden = false;
  $("trace-source").textContent = result.analysisId ? "Gemma · current conversation" : "Recorded example";
  $("graph-empty").hidden = Boolean(result.paths.length || result.circuit?.edges.length);
  $("graph-empty").textContent = "No feature-bearing path from the conversation turns survived pruning.";
  $("target-label").textContent = JSON.stringify(result.target);
  const metrics = [];
  if (result.eta != null) {
    metrics.push(`${(result.eta * 100).toFixed(1)}% of traced influence came from activity the identified features did not reconstruct.`);
  }
  if (result.target_probability != null) {
    metrics.push(`Original model probability for this reply fragment: ${(result.target_probability * 100).toPrecision(3)}%.`);
  }
  $("metrics").textContent = metrics.join(" ");
  $("technical-details").open = false;
  const turns = new Map();
  const evidenceTurns = new Map();
  for (const path of result.paths) {
    if (!turns.has(path.turn_index)) turns.set(path.turn_index, path.id);
    evidenceTurns.set(path.id, path.turn_index);
    for (const item of [...path.nodes, ...path.edges]) evidenceTurns.set(item.id, path.turn_index);
  }
  result.turnPathIds = turns;
  for (const item of result.evidence) item.turnIndex = evidenceTurns.get(item.id);
  $("comparison").hidden = !previous?.analysisId || !result.analysisId || previous.analysisId === result.analysisId;
  if (!$("comparison").hidden) {
    const previousTurns = new Set(previous.paths.map((path) => path.turn_index)).size;
    $("comparison").textContent = `Previous run traced ${JSON.stringify(previous.target)} across ${previousTurns} source turns. This run traces ${JSON.stringify(result.target)} across ${turns.size}.`;
  }
  $("turn-picks").replaceChildren();
  const all = button("All turns", () => chooseTurn());
  all.dataset.turn = "";
  $("turn-picks").append(all);
  for (const [turnIndex] of Array.from($("messages").children).entries()) {
    const item = button(`Turn ${turnIndex + 1}`, () => chooseTurn(turnIndex));
    item.dataset.turn = turnIndex;
    $("turn-picks").append(item);
  }
  setGraphMode(Boolean(result.circuit?.edges.length));
  $("graph-view").classList.remove("graph-reveal");
  requestAnimationFrame(() => requestAnimationFrame(() => $("graph-view").classList.add("graph-reveal")));
}

function chooseTurn(index) {
  activeTurn = index;
  applyTurnFilter();
}

function applyTurnFilter() {
  activeBranch = circuitMode && activeTurn != null ? circuitTurnBranch(displayed.circuit, activeTurn) : undefined;
  for (const control of $("turn-picks").children) {
    control.setAttribute("aria-pressed", String(control.dataset.turn === String(activeTurn ?? "")));
  }
  const status = $("turn-filter-status");
  const count = circuitMode ? activeBranch?.edges.size
    : displayed.pathGraph.edges.filter((edge) => !pathItemMuted(edge)).length;
  status.hidden = activeTurn == null;
  if (!status.hidden) {
    const turn = `Turn ${activeTurn + 1}`;
    status.textContent = count
      ? `${turn} · ${count} ${count === 1 ? "edge" : "edges"} leading to the selected token in this view.`
      : `${turn} has no connected edges in this view.`;
    $("relationships").open = Boolean(count);
  }
  selection = null;
  if (!circuitMode) {
    selectEvidence(displayed.turnPathIds.get(activeTurn));
    return;
  }
  const { focus_id, junction_id, target_id } = displayed.circuit;
  const selectedNode = [focus_id, junction_id, target_id].find((id) => id && (!activeBranch || activeBranch.nodes.has(id)));
  selectEvidence(selectedNode);
}

function setGraphMode(showCircuit) {
  graphModeRevision++;
  circuitMode = showCircuit;
  selection = null;
  view = { zoom: 1, x: 0, y: 0 };
  const hasCircuit = Boolean(displayed.circuit?.edges.length);
  $("circuit-controls").hidden = !hasCircuit && !displayed.paths.length;
  $("show-circuit").disabled = !hasCircuit;
  $("show-circuit").setAttribute("aria-pressed", String(showCircuit));
  $("show-paths").setAttribute("aria-pressed", String(!showCircuit));
  $("show-paths").disabled = displayed.paths.length === 0;
  $("circuit-density").disabled = !hasCircuit;
  const expanded = showCircuit && displayed.circuit.density === "expanded";
  $("circuit-density").setAttribute("aria-pressed", String(expanded));
  $("circuit-density").textContent = expanded ? "Fewer relationships" : "More relationships";
  $("expand-node").hidden = true;
  $("reset-circuit").hidden = !showCircuit || !displayed.circuit.focus_id;
  $("graph-view").hidden = !showCircuit && displayed.paths.length === 0;
  $("relationships").open = showCircuit;
  $("circuit-stats").hidden = !showCircuit;
  $("explain").textContent = showCircuit ? "Explain this neighborhood" : "Explain with Gemma";
  $("explain").hidden = !displayed.analysisId;
  $("citations").replaceChildren();
  $("explanation").textContent = displayed.analysisId ? "" : "Recorded trace · measured evidence.";
  if (showCircuit) {
    const { nodes, edges, total_nodes, total_edges } = displayed.circuit;
    const inbound = new Map();
    for (const edge of edges) inbound.set(edge.target_id, (inbound.get(edge.target_id) || 0) + 1);
    const shared = nodes.filter((node) => node.kind === "feature" && inbound.get(node.id) > 1).length;
    $("circuit-stats").textContent = `${nodes.length}/${total_nodes} nodes · ${edges.length}/${total_edges} edges · ${shared} features with converging edges shown. Solid edges are positive. Dashed coral edges are negative.`;
  }
  applyTurnFilter();
}

$("show-circuit").addEventListener("click", () => setGraphMode(true));
$("show-paths").addEventListener("click", () => setGraphMode(false));
$("reset-circuit").addEventListener("click", () => {
  if (displayed.circuit.density === "expanded") {
    void loadCircuit(null, "expanded");
    return;
  }
  displayed.circuit = displayed.circuitOverview;
  setGraphMode(true);
});
$("expand-node").addEventListener("click", () => {
  if (selection) void loadCircuit(selection, displayed.circuit.density);
});
$("circuit-density").addEventListener("click", () => {
  const { focus_id, density } = displayed.circuit;
  void loadCircuit(circuitMode ? focus_id : null, circuitMode && density === "expanded" ? "standard" : "expanded");
});

async function loadCircuit(focus, density = "standard") {
  if (busy || (!displayed?.caseId && !displayed?.analysisId)) return;
  const result = displayed;
  const modeRevision = graphModeRevision;
  const prefix = result.caseId ? `/api/v1/cases/${result.caseId}` : `/api/v1/analysis/${result.analysisId}`;
  const params = new URLSearchParams({ density });
  if (focus) params.set("focus", focus);
  setBusy(true, result.caseId ? "Reading adjacent edges from Relate…" : "Reading adjacent edges from this trace…");
  for (const id of ["expand-node", "circuit-density", "reset-circuit"]) $(id).disabled = true;
  let message = "";
  try {
    result.circuit = await request(`${prefix}/circuit?${params}`);
    // A delayed neighborhood must not override a newer choice of graph view.
    if (result === displayed && modeRevision === graphModeRevision) setGraphMode(true);
  } catch (error) {
    message = error.message;
  } finally {
    for (const id of ["expand-node", "circuit-density", "reset-circuit"]) $(id).disabled = false;
    setBusy(false, message);
  }
}

function setWideGraph(wide) {
  $("graph-view").closest(".studio-grid").toggleAttribute("data-wide-graph", wide);
  $("wide-graph").setAttribute("aria-pressed", String(wide));
  $("wide-graph").textContent = wide ? "Show conversation" : "Wider canvas";
  view = { zoom: 1, x: 0, y: 0 };
  draw();
}

$("wide-graph").addEventListener("click", () => {
  setWideGraph($("wide-graph").getAttribute("aria-pressed") !== "true");
});

$("compose").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || currentReply) return;
  const messages = [...$("messages").children].map((turn) => ({
    role: turn.dataset.role, content: turn.querySelector("textarea").value.trim(),
  }));
  const answer = $("mode").value === "provided" ? $("provided").value.trim() : null;
  if (messages.some((turn) => !turn.content) || answer === "") {
    $("progress").textContent = "Enter the message and provide the selected reply.";
    return;
  }
  if (!live) {
    if (answer) {
      publishReply(answer, "Assistant · pasted reply");
      $("progress").textContent = "";
    }
    return;
  }
  invalidateAnswer(false);
  setBusy(true, answer ? "Preparing the pasted reply for tracing…" : "Gemma is replying…");
  let message = "";
  try {
    prepared = await request("/api/v1/analysis", { messages, answer });
    publishReply(prepared.answer, answer ? "Assistant · pasted reply" : "Gemma");
    $("token").replaceChildren(...prepared.tokens.map((token, index) => {
      const option = el("option", `${index + 1} · ${JSON.stringify(token)}`);
      option.value = index;
      return option;
    }));
    $("targets").hidden = false;
    if (!displayed) $("graph-empty").textContent = "Choose the token you want to trace.";
  } catch (error) { message = error.message; }
  finally { setBusy(false, message); }
});

$("trace").addEventListener("click", async () => {
  if (!prepared || busy) return;
  setBusy(true, "Tracing the selected token…");
  let result, message = "";
  try {
    result = await request(`/api/v1/analysis/${prepared.analysis_id}/trace`, { index: Number($("token").value) });
    present({ ...result, analysisId: prepared.analysis_id });
  } catch (error) { message = error.message; }
  finally { setBusy(false, message); }
  if (result && !circuitMode) void explain(null);
});

$("explain").addEventListener("click", () => {
  if (busy) return;
  if (circuitMode) {
    const edgeIds = circuitNeighborhood().map((edge) => edge.id);
    if (edgeIds.length) void explain(null, edgeIds);
  } else void explain(selection);
});
function updateReplyMode() {
  const provided = $("mode").value === "provided";
  $("provided-field").hidden = !provided;
  $("provided").required = provided;
  $("prepare").firstChild.textContent = provided ? "Add pasted reply " : "Send message ";
}
$("mode").addEventListener("change", () => {
  updateReplyMode();
  invalidateAnswer();
});
$("compose").addEventListener("input", () => invalidateAnswer());
$("add-turn").addEventListener("click", () => {
  if (busy || !currentReply || $("messages").children.length >= 15) return;
  appendTurn("assistant", currentReply);
  const next = appendTurn("user");
  $("provided").value = "";
  showComposer();
  $("use-update").hidden = !(scenario && $("messages").children.length === 3);
  if (scenario) $("use-update").textContent = scenario.action;
  invalidateAnswer();
  graphPlaceholder();
  next.querySelector("textarea").focus();
});
$("edit-message").addEventListener("click", () => {
  if ($("mode").value === "provided") $("provided").value = currentReply;
  showComposer();
  invalidateAnswer();
  graphPlaceholder();
  $("messages").lastElementChild.querySelector("textarea").focus();
});

function setCheckPhrases(expected = "", earlier = "") {
  $("expected-phrase").value = expected;
  $("earlier-phrase").value = earlier;
  checkReply();
}

for (const id of ["expected-phrase", "earlier-phrase"]) $(id).addEventListener("input", checkReply);

function loadScenario(value) {
  if (busy) return;
  scenario = value;
  $("messages").replaceChildren();
  const first = appendTurn("user", scenario.prompt);
  $("provided").value = "";
  $("mode").value = live ? "generate" : "provided";
  updateReplyMode();
  showComposer();
  $("use-update").hidden = true;
  setCheckPhrases(scenario.original, scenario.revised);
  invalidateAnswer();
  displayed = undefined;
  $("result").hidden = true;
  setWideGraph(false);
  $("target-label").textContent = "";
  $("graph-empty").hidden = false;
  $("progress").textContent = "";
  graphPlaceholder();
  first.querySelector("textarea").focus();
}
$("pickup-case").addEventListener("click", () => loadScenario(pickup));
$("shipping-case").addEventListener("click", () => loadScenario(shipping));

$("use-update").addEventListener("click", () => {
  const field = $("messages").lastElementChild.querySelector("textarea");
  field.value = scenario.update;
  setCheckPhrases(scenario.revised, scenario.original);
  $("use-update").hidden = true;
  field.focus();
});

async function example() {
  if (busy) return;
  setBusy(true, "Loading a recorded trace…");
  let message = "";
  try {
    const caseId = "update-16";
    const [item, circuitResult] = await Promise.all([
      request(`/api/v1/cases/${caseId}`),
      request(`/api/v1/cases/${caseId}/circuit`).catch(() => null),
    ]);
    const evidence = [];
    const paths = item.paths.map((path, index) => {
      const id = `recorded-${index}`;
      const fact = path.fact === "old" ? item.old_fact : item.new_fact;
      const turnIndex = item.turns.findIndex((turn) => turn.turn_id === fact.turn_id);
      evidence.push({ id, kind: "turn", label: item.turns[turnIndex].text });
      const nodes = path.nodes.map((node, offset) => {
        const contextIndex = item.turns.findIndex(({ span }) => span.start <= node.position && node.position < span.end);
        const context = circuitResult?.path_nodes?.[node.node_id];
        return { ...node,
          anchor: node.kind !== "logit" && contextIndex !== -1
            ? { turn_index: contextIndex, phrase: item.turns[contextIndex].text.slice(0, 72) } : null,
          ...(node.kind === "logit" ? { token_text: item.actual_answer } : {}),
          ...context,
          id: `${id}-node-${offset}`, graph_node_id: node.node_id,
        };
      });
      const edges = path.edges.map((edge, offset) => ({ ...edge, id: `${id}-edge-${offset}` }));
      return { id, turn_index: turnIndex, nodes, edges };
    });
    $("messages").replaceChildren();
    for (const turn of item.turns) appendTurn(turn.role, turn.text);
    // The last user turn can serve as context in a new live request.
    $("mode").value = "provided";
    $("provided").value = item.actual_answer;
    $("mode").dispatchEvent(new Event("change"));
    scenario = undefined;
    publishReply(item.actual_answer, "Assistant · recorded reply");
    setCheckPhrases(item.expected_answer, item.old_fact.text);
    present({ target: item.actual_answer, paths, evidence, eta: item.eta, circuit: circuitResult, caseId });
    message = circuitResult ? "Recorded circuit loaded from Relate."
      : "Recorded paths loaded. The circuit endpoint is unavailable.";
  } catch (error) { message = error.message; }
  finally { setBusy(false, message); invalidateAnswer(false); }
}

function loadCorrectionDraft() {
  try {
    const draft = JSON.parse(sessionStorage.getItem(correctionDraftKey));
    if (!Array.isArray(draft?.messages) || draft.messages.length !== 3 || typeof draft.answer !== "string"
      || draft.messages.some((message, index) => message?.role !== (index === 1 ? "assistant" : "user")
        || typeof message.content !== "string")) throw new Error("Missing correction draft.");
    $("messages").replaceChildren();
    appendTurn("user", draft.messages[0].content);
    appendTurn("assistant", draft.messages[1].content);
    appendTurn("user", draft.messages[2].content);
    $("mode").value = "provided";
    $("provided").value = draft.answer;
    $("mode").dispatchEvent(new Event("change"));
    showTranscript();
    $("progress").textContent = "Revised conversation and reply loaded.";
    sessionStorage.removeItem(correctionDraftKey);
  } catch {
    $("progress").textContent = "No correction draft is available in this tab.";
  }
}

$("example").addEventListener("click", example);
$("zoom-in").addEventListener("click", () => {
  if (spatial && space) { space.zoom(1 / 1.2); return; }
  view.zoom = Math.min(Math.max(3, 1.4 / fitScale), Math.max(view.zoom * 1.2, .8 / fitScale));
  draw();
});
$("zoom-out").addEventListener("click", () => {
  if (spatial && space) { space.zoom(1.2); return; }
  view.zoom = Math.max(.55, view.zoom / 1.2); draw();
});
$("reset-view").addEventListener("click", () => {
  if (spatial && space) { space.reset(); return; }
  view = { zoom: 1, x: 0, y: 0 }; draw();
});
$("graph-view").addEventListener("pointerdown", (event) => {
  if (spatial && space) return;
  if (event.target.closest("button") || !event.isPrimary) return;
  drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
  $("graph-view").setPointerCapture(event.pointerId);
});
$("graph-view").addEventListener("pointermove", (event) => {
  if (!drag || drag.id !== event.pointerId) return;
  view.x += event.clientX - drag.x;
  view.y += event.clientY - drag.y;
  drag.x = event.clientX;
  drag.y = event.clientY;
  draw();
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  $("graph-view").addEventListener(name, () => { drag = undefined; });
}
addEventListener("resize", draw);
$("view-3d").addEventListener("click", () => { spatial = true; draw(); });
$("view-2d").addEventListener("click", () => { spatial = false; draw(); });
$("focus-node").addEventListener("click", () => space?.focus());
$("find-node").addEventListener("click", () => setNodeFinder($("node-finder").hidden));
$("close-node-finder").addEventListener("click", () => setNodeFinder(false));
$("node-search").addEventListener("input", renderNodeFinder);
$("go-to-node").addEventListener("click", () => { if (navigationTarget) goToNode(navigationTarget.id); });
$("card-size").addEventListener("input", event => space?.setCardSize(Number(event.target.value) / 100));
$("focus-path").addEventListener("click", () => space?.focusPath());
$("top-view").addEventListener("click", () => space?.viewFromAbove());
$("cross-view").addEventListener("click", () => space?.viewCrossSection());
$("follow-path").addEventListener("click", () => space?.followPath());
$("flow-prev").addEventListener("click", () => space?.visitStep(flowSnapshot.step - 1));
$("flow-next").addEventListener("click", () => space?.visitStep(flowSnapshot.step + 1));
$("isolate-flow").addEventListener("click", () => space?.setIsolation(!space.isolated));
$("flow-context").addEventListener("click", () => space?.setFlowFocus(!space.flowFocus));
$("fly-space").addEventListener("click", () => {
  space?.stopFollowing();
  if (space?.navigation === "fly") space.setNavigation("orbit");
  else space?.enterFlow();
  space?.renderer.domElement.focus({ preventScroll: true });
});
$("space-depth").addEventListener("input", (event) => space?.setDepth(Number(event.target.value) / 100));
$("space-motion").addEventListener("click", () => { space?.setMotion(!space.motion); updateSpatialControls(); });
$("graph-view").addEventListener("space-motion", updateSpatialControls);
let immersionFocus;
let inertElements = [];
function setImmersed(enabled) {
  const shell = $("space-shell");
  shell.classList.toggle("is-immersed", enabled);
  document.body.classList.toggle("space-immersed", enabled);
  $("immerse").setAttribute("aria-pressed", String(enabled));
  workspaceShell.updateImmersion(enabled);
  if (enabled) {
    immersionFocus = document.activeElement;
    shell.setAttribute("role", "dialog");
    shell.setAttribute("aria-modal", "true");
    shell.setAttribute("aria-label", "Immersive attribution space");
    let branch = shell;
    while (branch.parentElement && branch !== document.body) {
      for (const sibling of branch.parentElement.children) {
        if (sibling !== branch && !sibling.inert) { sibling.inert = true; inertElements.push(sibling); }
      }
      branch = branch.parentElement;
    }
    $("immerse").focus();
  } else {
    inertElements.forEach((item) => { item.inert = false; });
    inertElements = [];
    shell.removeAttribute("role");
    shell.removeAttribute("aria-modal");
    shell.removeAttribute("aria-label");
    immersionFocus?.focus({ preventScroll: true });
  }
  draw();
  space?.resize();
}
$("immerse").addEventListener("click", () => setImmersed(!$("space-shell").classList.contains("is-immersed")));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("node-finder").hidden) { event.preventDefault(); setNodeFinder(false); return; }
  if (event.key === "Escape" && workspaceShell.activePanel) { event.preventDefault(); workspaceShell.closePanel(); return; }
  if (!$("space-shell").classList.contains("is-immersed")) return;
  if (event.key === "Escape") { event.preventDefault(); setImmersed(false); }
  if (event.key === "Tab") {
    const focusable = [...$("space-shell").querySelectorAll("button:not(:disabled), input, summary, canvas[tabindex]")].filter((item) => item.checkVisibility());
    const first = focusable[0];
    const last = focusable.at(-1);
    if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
    else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
  }
});
addEventListener("pagehide", (event) => { if (!event.persisted) space?.dispose(); });
appendTurn("user");
showTranscript();
request("/api/v1/analysis/capabilities").then((state) => {
  live = state.live;
  $("mode").querySelector('[value="generate"]').disabled = !live;
  if (live && $("messages").children.length === 1 && !$("messages").querySelector("textarea").value && !$("provided").value) {
    $("mode").value = "generate";
    updateReplyMode();
  }
  $("worker").textContent = live ? "Gemma worker configured" : "Gemma offline · pasted replies available";
  graphPlaceholder();
}).catch(() => {
  $("worker").textContent = "Unable to reach Gemma · pasted replies available";
  graphPlaceholder();
});
const source = new URLSearchParams(location.search);
if (source.has("correction")) loadCorrectionDraft();
else if (source.has("example")) void example();
