import { buildAttributionGraph, circuitTurnBranch } from "./analyze-graph.mjs";
import { appendHighlighted, correctionDraftKey, distinctValues, inspectReply } from "./correction-model.mjs";
import { circuitLayout } from "./circuit-layout.mjs";

const $ = (id) => document.getElementById(id);
let live = false;
let busy = false;
let prepared;
let currentReply;
let scenario;
let displayed;
let activeTurn;
let activeBranch;
let circuitMode = false;
let selection;
let view = { zoom: 1, x: 0, y: 0 };
let drag;
let fitScale = 1;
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

function highlightTurn(...indices) {
  [...$("messages").children].forEach((turn, position) => {
    turn.toggleAttribute("data-evidence-turn", indices.includes(position));
  });
}

function draw() {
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
    ctx.strokeStyle = selected ? "#f3f2e7" : edge.weight < 0 ? "#e69a80" : "#bddc84";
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
    const item = button(node.label, () => selectEvidence(entry.id), "vertex");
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

function circuitItem(id) {
  const { nodes, edges } = displayed.circuit;
  const node = nodes.find((item) => item.id === id);
  if (node) return { ...node, detail: `${node.label} has ${node.incoming_count} incoming and ${node.outgoing_count} outgoing edges in the retained trace.` };
  const edge = edges.find((item) => item.id === id);
  if (!edge) return null;
  const source = nodes.find((item) => item.id === edge.source_id);
  const target = nodes.find((item) => item.id === edge.target_id);
  const label = `${source.label} → ${target.label}`;
  return { kind: "edge", label, turn_index: source.turn_index,
    detail: `${label}. Local weight ${edge.weight < 0 ? "" : "+"}${edge.weight.toPrecision(4)}.` };
}

function directCircuitTurns(id) {
  const circuit = displayed.circuit;
  const sourceIds = new Set(circuitEdges().filter((edge) => edge.target_id === id).map((edge) => edge.source_id));
  return [...new Set(circuit.nodes.filter((node) => sourceIds.has(node.id)
    && node.kind === "embedding" && node.turn_index != null).map((node) => node.turn_index))].sort((a, b) => a - b);
}

function describeNeighborhood(id, sourceTurns) {
  const circuit = displayed.circuit;
  if (!circuit.nodes.some((node) => node.id === id)) return "The sign describes the local contribution on this edge.";
  const edges = circuitEdges();
  const incoming = edges.filter((edge) => edge.target_id === id);
  const outgoing = edges.filter((edge) => edge.source_id === id);
  const turns = sourceTurns.map((position) => position + 1);
  const local = `This view includes ${incoming.length} incoming and ${outgoing.length} outgoing edges for this node.`;
  const sources = turns.length > 1 ? ` Direct input edges come from chat turns ${turns.join(" and ")}.` : "";
  const signs = incoming.some((edge) => edge.weight > 0) && incoming.some((edge) => edge.weight < 0)
    ? " The incoming edges include both positive and negative local contributions." : "";
  return local + sources + signs;
}

function drawEdges() {
  const list = $("edge-picks");
  const focused = list.contains(document.activeElement) ? document.activeElement.dataset.evidence : null;
  list.replaceChildren();
  const edges = circuitMode ? circuitNeighborhood(20, 12) : displayed.pathGraph.edges.filter((edge) => !pathItemMuted(edge));
  const labels = new Map(displayed.pathGraph.nodes.map((node) => [node.id, node.label]));
  for (const [index, edge] of edges.entries()) {
    const row = el("li");
    const reference = circuitMode ? edge : pathEvidence(edge);
    const weight = `${edge.weight > 0 ? "+" : ""}${edge.weight.toPrecision(3)}`;
    const label = circuitMode ? `Edge ${index + 1}` : `${labels.get(edge.source_id)} → ${labels.get(edge.target_id)}`;
    const item = button(`${label} · ${weight}`, () => selectEvidence(reference.id));
    item.dataset.evidence = reference.id;
    item.setAttribute("aria-pressed", String(reference.id === selection));
    if (circuitMode) item.title = circuitItem(edge.id).label;
    row.append(item);
    list.append(row);
    if (focused === reference.id) item.focus({ preventScroll: true });
  }
  $("relationships").hidden = edges.length === 0;
  $("relationships").firstElementChild.textContent = `Relationships (${edges.length})`;
}

function selectEvidence(id = null) {
  if (circuitMode) {
    const item = id == null ? null : circuitItem(id);
    if (id != null && !item) return;
    selection = id;
    const sourceTurns = item ? directCircuitTurns(id) : [];
    if (currentReply && displayed.analysisId === prepared?.analysis_id) {
      const turns = activeTurn != null ? [activeTurn] : sourceTurns.length ? sourceTurns : [item?.turn_index];
      highlightTurn(...turns);
    }
    $("selected-evidence").textContent = item?.detail ?? "";
    $("explanation").textContent = item ? describeNeighborhood(id, sourceTurns) : "";
    $("citations").replaceChildren();
    $("expand-node").hidden = !item || (!displayed.caseId && !displayed.analysisId)
      || item.kind === "edge" || id === displayed.circuit.focus_id;
    drawEdges();
    draw();
    updateExplainVisibility();
    return;
  }
  const item = displayed.evidence.find((entry) => entry.id === id);
  if (id != null && !item) return;
  selection = id;
  if (item) $("relationships").open = true;
  if (currentReply && displayed.analysisId === prepared?.analysis_id) highlightTurn(activeTurn ?? item?.turnIndex);
  drawEdges();
  draw();
  $("selected-evidence").textContent = item?.detail ?? "Select a turn, node, or edge to inspect it.";
  if (item?.kind === "edge") $("selected-evidence").textContent += " Weight is a local contribution.";
  $("explanation").textContent = displayed.analysisId ? "" : "Recorded trace · measured evidence.";
  $("citations").replaceChildren();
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
      const source = circuitMode ? circuitItem(cid) : displayed.evidence.find((item) => item.id === cid);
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
  const probability = result.target_probability == null
    ? "" : ` · Original model token probability ${(result.target_probability * 100).toPrecision(3)}%`;
  $("metrics").textContent = result.eta == null ? probability : `Reconstruction error share ${(result.eta * 100).toFixed(1)}%${probability}`;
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
    $("circuit-stats").textContent = `${nodes.length}/${total_nodes} nodes · ${edges.length}/${total_edges} edges · ${shared} features with converging edges shown. Solid green edges are positive. Dashed coral edges are negative.`;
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
  const prefix = result.caseId ? `/api/v1/cases/${result.caseId}` : `/api/v1/analysis/${result.analysisId}`;
  const params = new URLSearchParams({ density });
  if (focus) params.set("focus", focus);
  setBusy(true, result.caseId ? "Reading adjacent edges from Relate…" : "Reading adjacent edges from this trace…");
  for (const id of ["expand-node", "circuit-density", "reset-circuit"]) $(id).disabled = true;
  let message = "";
  try {
    result.circuit = await request(`${prefix}/circuit?${params}`);
    if (result === displayed) setGraphMode(true);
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
      evidence.push({ id, kind: "turn", label: `Turn ${turnIndex + 1}`, detail: item.turns[turnIndex].text });
      const nodes = path.nodes.map((node, offset) => {
        const key = `${id}-node-${offset}`;
        const label = node.kind === "feature" ? `Feature ${node.feature_index} · layer ${node.layer}`
          : node.kind === "logit" ? `Answer token ${item.actual_answer}` : `Input position ${node.position}`;
        evidence.push({ id: key, kind: "node", label, detail: `${label} on the recorded ${path.fact} fact path.` });
        return { id: key, kind: node.kind, label };
      });
      const edges = path.edges.map((edge, offset) => {
        const key = `${id}-edge-${offset}`;
        evidence.push({ id: key, kind: "edge", label: "Attribution edge",
          detail: `${nodes[offset].label} → ${nodes[offset + 1].label}. Local weight ${edge.weight.toPrecision(4)}.` });
        return { ...edge, id: key };
      });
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
  view.zoom = Math.min(Math.max(3, 1.4 / fitScale), Math.max(view.zoom * 1.2, .8 / fitScale));
  draw();
});
$("zoom-out").addEventListener("click", () => { view.zoom = Math.max(.55, view.zoom / 1.2); draw(); });
$("reset-view").addEventListener("click", () => { view = { zoom: 1, x: 0, y: 0 }; draw(); });
$("graph-view").addEventListener("pointerdown", (event) => {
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
