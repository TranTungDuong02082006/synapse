const $ = (id) => document.getElementById(id);
let live = false;
let busy = false;
let prepared;
let displayed;
let activePath;
let selection;
let view = { zoom: 1, x: 0, y: 0 };
let drag;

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
  for (const id of ["prepare", "example", "trace", "explain"]) $(id).disabled = value || (id === "prepare" && !live);
  for (const input of $("compose").querySelectorAll("textarea, select")) input.disabled = value;
  $("add-turn").disabled = value;
  for (const remove of $("messages").querySelectorAll("button")) remove.disabled = value;
  $("token").disabled = value;
}

function appendTurn(role, content = "", pair = null) {
  const item = el("div", undefined, "turn-input");
  item.dataset.role = role;
  const field = el("textarea");
  field.rows = 2;
  field.required = true;
  field.maxLength = 4000;
  field.value = content;
  field.setAttribute("aria-label", role === "user" ? "User message" : "Assistant reply");
  const head = el("div", undefined, "turn-title");
  head.append(el("span", role === "user" ? "User" : "Assistant"));
  if (pair) head.append(button("Remove exchange", () => {
    pair.remove(); item.remove(); invalidateAnswer();
  }));
  item.append(head, field);
  $("messages").append(item);
  return item;
}

function invalidateAnswer() {
  prepared = undefined;
  $("targets").hidden = true;
  $("add-turn").disabled = busy || $("messages").children.length >= 15;
}

function chosenPath() {
  return displayed?.paths.find((path) => path.id === activePath);
}

function draw() {
  const panel = $("graph-view");
  if (panel.offsetWidth === 0) return;
  const canvas = $("connections");
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const width = panel.clientWidth;
  const height = panel.clientHeight;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const vertices = $("vertices");
  const focused = vertices.contains(document.activeElement) ? document.activeElement.dataset.evidence : null;
  vertices.replaceChildren();
  const path = chosenPath();
  if (!path) return;
  const points = path.nodes.map((node, index) => {
    const factor = index / Math.max(1, path.nodes.length - 1);
    return [width * .5 + (width * (.13 + .74 * factor) - width * .5) * view.zoom + view.x,
      height * .5 - Math.sin(factor * Math.PI * 2) * height * .21 * view.zoom + view.y];
  });
  for (let i = 1; i < points.length; i++) {
    const [x, y] = points[i - 1], [nextX, nextY] = points[i];
    const edge = path.edges[i - 1];
    ctx.strokeStyle = edge.id === selection ? "#f3f2e7" : edge.weight < 0 ? "#e69a80" : "#bddc84";
    ctx.lineWidth = edge.id === selection ? 3 : 1.3;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(nextX, nextY); ctx.stroke();
  }
  path.nodes.forEach((node, index) => {
    const item = button(node.label, () => selectEvidence(node.id), "vertex");
    item.style.left = `${points[index][0]}px`;
    item.style.top = `${points[index][1]}px`;
    item.dataset.kind = node.kind;
    item.dataset.evidence = node.id;
    item.setAttribute("aria-pressed", String(selection === node.id));
    vertices.append(item);
    if (focused === node.id) item.focus({ preventScroll: true });
  });
}

function drawEdges() {
  $("edge-picks").replaceChildren();
  for (const [index, edge] of (chosenPath()?.edges || []).entries()) {
    const row = el("li");
    const prefix = edge.weight > 0 ? "+" : "";
    const item = button(`Edge ${index + 1} · ${prefix}${edge.weight.toPrecision(3)}`, () => selectEvidence(edge.id));
    item.dataset.evidence = edge.id;
    row.append(item);
    $("edge-picks").append(row);
  }
}

function selectEvidence(id) {
  const item = displayed.evidence.find((entry) => entry.id === id);
  if (!item) return;
  if (activePath !== item.path && item.path) {
    activePath = item.path;
    view = { zoom: 1, x: 0, y: 0 };
    drawEdges();
    draw();
  }
  selection = id;
  for (const control of document.querySelectorAll("[data-evidence]")) {
    control.setAttribute("aria-pressed", String(control.dataset.evidence === id));
  }
  // Repaint the selected edge without replacing a focused canvas-overlay button.
  if (item.kind === "edge") draw();
  $("selected-evidence").textContent = item.detail;
  if (item.kind === "edge") $("selected-evidence").textContent += " Weight is a local contribution.";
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
  displayed = result;
  selection = null;
  activePath = result.paths[0]?.id;
  view = { zoom: 1, x: 0, y: 0 };
  $("result").hidden = false;
  $("graph-empty").hidden = Boolean(activePath);
  $("graph-empty").textContent = "No feature-bearing path from the conversation turns survived pruning.";
  $("graph-view").hidden = !activePath;
  $("target-label").textContent = JSON.stringify(result.target);
  const probability = result.target_probability == null
    ? "" : ` · Original model token probability ${(result.target_probability * 100).toPrecision(3)}%`;
  $("metrics").textContent = result.eta == null ? probability : `Reconstruction error share ${(result.eta * 100).toFixed(1)}%${probability}`;
  $("comparison").hidden = !previous?.analysisId || !result.analysisId || previous.analysisId === result.analysisId;
  if (!$("comparison").hidden) {
    $("comparison").textContent = `Previous run traced ${JSON.stringify(previous.target)} across ${previous.paths.length} source turns. This run traces ${JSON.stringify(result.target)} across ${result.paths.length}.`;
  }
  for (const item of result.evidence) {
    item.path = result.paths.find((path) => item.id === path.id || path.nodes.some((node) => node.id === item.id)
      || path.edges.some((edge) => edge.id === item.id))?.id;
  }
  $("turn-picks").replaceChildren();
  for (const path of result.paths) {
    const item = button(`Turn ${path.turn_index + 1}`, () => selectEvidence(path.id));
    item.dataset.evidence = path.id;
    item.setAttribute("aria-pressed", "false");
    $("turn-picks").append(item);
  }
  $("selected-evidence").textContent = activePath ? "Select a turn, node, or edge to inspect it." : "No published path connects a source turn to this token.";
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
  if (busy || !live) return;
  invalidateAnswer();
  setBusy(true, "Preparing answer…");
  let message = "";
  try {
    const messages = [...$("messages").children].map((turn) => ({
      role: turn.dataset.role, content: turn.querySelector("textarea").value,
    }));
    prepared = await request("/api/v1/analysis", {
      messages, answer: $("mode").value === "provided" ? $("provided").value : null,
    });
    $("answer").textContent = prepared.answer;
    $("token").replaceChildren(...prepared.tokens.map((token, index) => {
      const option = el("option", `${index + 1} · ${JSON.stringify(token)}`);
      option.value = index;
      return option;
    }));
    $("targets").hidden = false;
    message = "Choose the token you want to trace.";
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
$("mode").addEventListener("change", () => {
  const provided = $("mode").value === "provided";
  $("provided-field").hidden = !provided;
  $("provided").required = provided;
  invalidateAnswer();
});
$("compose").addEventListener("input", invalidateAnswer);
$("add-turn").addEventListener("click", () => {
  if (busy || $("messages").children.length >= 15) return;
  const reply = appendTurn("assistant");
  appendTurn("user", "", reply);
  invalidateAnswer();
  reply.querySelector("textarea").focus();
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
    present({ target: item.actual_answer, paths, evidence, eta: item.eta });
    message = "Recorded example loaded. You can edit the conversation.";
  } catch (error) { message = error.message; }
  finally { setBusy(false, message); invalidateAnswer(); }
}

$("example").addEventListener("click", example);
$("zoom-in").addEventListener("click", () => { view.zoom = Math.min(3, view.zoom * 1.2); draw(); });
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
request("/api/v1/analysis/capabilities").then((state) => {
  live = state.live;
  $("worker").textContent = live ? "Gemma worker configured" : "Live worker offline · recorded example available";
  $("prepare").disabled = busy || !live;
}).catch(() => { $("worker").textContent = "Unable to reach the analysis API"; });
if (new URLSearchParams(location.search).has("example")) void example();
