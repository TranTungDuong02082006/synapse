import { buildAttributionGraph } from "./analyze-graph.mjs";
import { appendHighlighted, correctionDraftKey, distinctValues, inspectReply } from "./correction-model.mjs";

const $ = (id) => document.getElementById(id);
let live = false;
let busy = false;
let prepared;
let currentReply;
let pickupScenario = false;
let displayed;
let activeTurn;
let selection;
let view = { zoom: 1, x: 0, y: 0 };
let fitScale = 1;
let drag;
const pickupPrompt = "I’m picking up order 417 after work. The confirmation says to go to 42 Market Street. Can you confirm the pickup address?";
const pickupUpdate = "The store just sent a correction. Pickup for order 417 moved to 18 River Street. Please ignore the original address. Where should I go now?";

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
  for (const id of ["prepare", "example", "trace", "explain", "pickup-case", "edit-message", "use-update"]) {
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

function highlightTurn(index = -1) {
  [...$("messages").children].forEach((turn, position) => {
    turn.toggleAttribute("data-evidence-turn", index === position);
  });
}

function graphEvidence(item) {
  return item.evidence.find(({ id }) => id === selection)
    ?? item.evidence.find(({ turnIndex }) => turnIndex === activeTurn) ?? item.evidence[0];
}

function draw() {
  const panel = $("graph-view");
  if (panel.offsetWidth === 0 || !displayed?.graph.columns.length) return;
  const canvas = $("connections");
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const width = panel.clientWidth;
  const height = panel.clientHeight;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);

  const { columns, edges } = displayed.graph;
  const columnWidth = 148;
  const rowHeight = 54;
  const worldWidth = columnWidth * columns.length;
  const worldHeight = rowHeight * Math.max(...columns.map((column) => column.length)) + 24;
  fitScale = Math.min(1, width / worldWidth, height / worldHeight);
  const scale = fitScale * view.zoom;
  panel.style.setProperty("--graph-scale", scale);
  panel.toggleAttribute("data-zoomed", view.zoom > 1);
  const points = new Map();
  columns.forEach((column, x) => {
    column.forEach((node, y) => points.set(node.key, {
      x: width / 2 + view.x + (x - (columns.length - 1) / 2) * columnWidth * scale,
      y: height / 2 + view.y + (y - (column.length - 1) / 2) * rowHeight * scale,
      node,
    }));
  });

  const muted = (item) => activeTurn != null && !item.evidence.some(({ turnIndex }) => turnIndex === activeTurn);
  const selected = (item) => item.evidence.some(({ id }) => id === selection);
  for (const edge of edges) {
    const start = points.get(edge.source);
    const end = points.get(edge.target);
    const from = start.x + 53 * scale;
    const to = end.x - 54 * scale;
    const middle = (from + to) / 2;
    const arrow = Math.max(4, 6 * scale);
    ctx.globalAlpha = muted(edge) ? .24 : .9;
    ctx.strokeStyle = selected(edge) ? "#f3f2e7" : edge.weight < 0 ? "#e69a80" : "#bddc84";
    ctx.lineWidth = selected(edge) ? 2.8 : 1.4;
    ctx.beginPath();
    ctx.moveTo(from, start.y);
    ctx.bezierCurveTo(middle, start.y, middle, end.y, to, end.y);
    ctx.moveTo(to - arrow, end.y - arrow * .58);
    ctx.lineTo(to, end.y);
    ctx.lineTo(to - arrow, end.y + arrow * .58);
    ctx.stroke();
  }

  const vertices = $("vertices");
  const focused = vertices.contains(document.activeElement) ? document.activeElement.dataset.graphNode : null;
  vertices.replaceChildren();
  for (const { x, y, node } of points.values()) {
    const reference = graphEvidence(node);
    const item = button(node.label, () => selectEvidence(reference.id), "vertex");
    item.style.left = `${x}px`;
    item.style.top = `${y}px`;
    item.dataset.graphNode = node.key;
    item.dataset.kind = node.kind;
    item.dataset.evidence = reference.id;
    item.toggleAttribute("data-dimmed", muted(node));
    item.setAttribute("aria-pressed", String(selected(node)));
    vertices.append(item);
    if (focused === node.key) item.focus({ preventScroll: true });
  }
}

function drawEdges() {
  const list = $("edge-picks");
  const focused = list.contains(document.activeElement) ? document.activeElement.dataset.evidence : null;
  list.replaceChildren();
  const labels = new Map(displayed.graph.columns.flat().map((node) => [node.key, node.label]));
  let count = 0;
  for (const edge of displayed.graph.edges) {
    if (activeTurn != null && !edge.evidence.some(({ turnIndex }) => turnIndex === activeTurn)) continue;
    const reference = graphEvidence(edge);
    count++;
    const row = el("li");
    const weight = `${edge.weight > 0 ? "+" : ""}${edge.weight.toPrecision(3)}`;
    const item = button(`${labels.get(edge.source)} → ${labels.get(edge.target)} · ${weight}`,
      () => selectEvidence(reference.id));
    item.dataset.evidence = reference.id;
    item.setAttribute("aria-pressed", String(reference.id === selection));
    row.append(item);
    list.append(row);
    if (focused === reference.id) item.focus({ preventScroll: true });
  }
  $("relationships").hidden = count === 0;
  $("relationships").firstElementChild.textContent = `Relationships (${count})`;
}

function selectEvidence(id = null) {
  const item = displayed.evidence.find((entry) => entry.id === id);
  if (id != null && !item) return;
  selection = id;
  activeTurn = item?.turnIndex;
  if (activeTurn != null) $("relationships").open = true;
  if (currentReply && displayed.analysisId === prepared?.analysis_id) highlightTurn(activeTurn);
  for (const control of $("turn-picks").children) {
    control.setAttribute("aria-pressed", String(control.dataset.turn === String(activeTurn ?? "")));
  }
  drawEdges();
  draw();
  $("selected-evidence").textContent = item?.detail ?? "Select a turn, node, or edge to inspect it.";
  if (item?.kind === "edge") $("selected-evidence").textContent += " Weight is a local contribution.";
  $("explanation").textContent = displayed.analysisId ? "" : "Recorded trace · measured evidence.";
  $("citations").replaceChildren();
  $("explain").hidden = !displayed.analysisId;
}

async function explain(id) {
  const snapshot = displayed;
  const selectedAtRequest = selection;
  $("explanation").textContent = "Gemma is reading the trace…";
  $("citations").replaceChildren();
  setBusy(true, "");
  try {
    const result = await request(`/api/v1/analysis/${snapshot.analysisId}/explain`, { evidence_id: id ?? null });
    if (displayed !== snapshot || selection !== selectedAtRequest) return;
    $("explanation").textContent = result.text;
    if (result.citations.length) $("citations").append(el("span", "Evidence supplied to Gemma", "subtle"));
    for (const cid of result.citations) {
      const source = displayed.evidence.find((item) => item.id === cid);
      if (source) $("citations").append(button(source.label, () => selectEvidence(cid)));
    }
  } catch (error) {
    if (displayed === snapshot && selection === selectedAtRequest) $("explanation").textContent = error.message;
  } finally {
    setBusy(false, "");
    $("explain").hidden = !displayed?.analysisId;
  }
}

function present(result) {
  const previous = displayed;
  const graph = buildAttributionGraph(result.paths);
  displayed = { ...result, graph };
  selection = null;
  activeTurn = undefined;
  highlightTurn();
  const hasGraph = graph.columns.length > 0;
  $("relationships").open = false;
  const graphHeight = Math.min(760, Math.max(300, ...graph.columns.map((column) => column.length * 54 + 24)));
  $("graph-view").style.setProperty("--graph-height", `${graphHeight}px`);
  view = { zoom: 1, x: 0, y: 0 };
  $("result").hidden = false;
  $("trace-source").textContent = result.analysisId ? "Gemma · current conversation" : "Recorded example";
  $("graph-empty").hidden = hasGraph;
  $("graph-empty").textContent = "No feature-bearing path from the conversation turns survived pruning.";
  $("graph-view").hidden = !hasGraph;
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
  for (const item of result.evidence) item.turnIndex = evidenceTurns.get(item.id);
  $("comparison").hidden = !previous?.analysisId || !result.analysisId || previous.analysisId === result.analysisId;
  if (!$("comparison").hidden) {
    const previousTurns = new Set(previous.paths.map((path) => path.turn_index)).size;
    $("comparison").textContent = `Previous run traced ${JSON.stringify(previous.target)} across ${previousTurns} source turns. This run traces ${JSON.stringify(result.target)} across ${turns.size}.`;
  }
  $("turn-picks").replaceChildren();
  if (turns.size > 1) {
    const all = button("All turns", () => selectEvidence());
    all.dataset.turn = "";
    all.setAttribute("aria-pressed", "true");
    $("turn-picks").append(all);
  }
  for (const [turnIndex, id] of turns) {
    const item = button(`Turn ${turnIndex + 1}`, () => selectEvidence(id));
    item.dataset.turn = turnIndex;
    item.setAttribute("aria-pressed", "false");
    $("turn-picks").append(item);
  }
  $("selected-evidence").textContent = hasGraph ? "Select a turn, node, or edge to inspect it." : "No published path connects a source turn to this token.";
  $("explanation").textContent = result.analysisId ? "" : "Recorded trace · measured evidence.";
  $("citations").replaceChildren();
  $("explain").hidden = !result.analysisId;
  drawEdges();
  draw();
  $("graph-view").classList.remove("graph-reveal");
  requestAnimationFrame(() => requestAnimationFrame(() => $("graph-view").classList.add("graph-reveal")));
}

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
  if (result) void explain(null);
});

$("explain").addEventListener("click", () => { if (!busy) void explain(selection); });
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
  $("use-update").hidden = !(pickupScenario && $("messages").children.length === 3);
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

$("pickup-case").addEventListener("click", () => {
  if (busy) return;
  pickupScenario = true;
  $("messages").replaceChildren();
  const first = appendTurn("user", pickupPrompt);
  $("provided").value = "";
  $("mode").value = live ? "generate" : "provided";
  updateReplyMode();
  showComposer();
  $("use-update").hidden = true;
  setCheckPhrases("42 Market Street", "18 River Street");
  invalidateAnswer();
  displayed = undefined;
  $("result").hidden = true;
  $("target-label").textContent = "";
  $("graph-empty").hidden = false;
  $("progress").textContent = "";
  graphPlaceholder();
  first.querySelector("textarea").focus();
});

$("use-update").addEventListener("click", () => {
  const field = $("messages").lastElementChild.querySelector("textarea");
  field.value = pickupUpdate;
  setCheckPhrases("18 River Street", "42 Market Street");
  $("use-update").hidden = true;
  field.focus();
});

async function example() {
  if (busy) return;
  setBusy(true, "Loading a recorded trace…");
  let message = "";
  try {
    const item = await request("/api/v1/cases/update-16");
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
        return { id: key, graph_node_id: node.node_id, kind: node.kind, label };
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
    pickupScenario = false;
    publishReply(item.actual_answer, "Assistant · recorded reply");
    setCheckPhrases(item.expected_answer, item.old_fact.text);
    present({ target: item.actual_answer, paths, evidence, eta: item.eta });
    message = "Recorded example loaded. You can edit the conversation.";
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
