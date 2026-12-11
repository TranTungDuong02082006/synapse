import { correctionDraftKey } from "./correction-model.mjs";
import { createGraphPanel } from "./ctx-panel.mjs";
import { desktop } from "./debug-preview/desktop.mjs";
import { installChat } from "./debug-preview/chat.mjs";
import { parseTranscript } from "./transcript.mjs";
import {
  comparisonPair, contextFor, decodeTrySession, encodeTrySession, forkThread, graphCase, MAX_PROMPTS,
  signalChanges, transcriptThread,
} from "./try-model.mjs";

const $ = (id) => document.getElementById(`try-${id}`);
const API = "/api/v1/analysis";
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const button = (text, action) => {
  const node = el("button", { type: "button", textContent: text, disabled: busy });
  node.addEventListener("click", action);
  return node;
};
let original = [], variant, active = "original", edit, busy = false, live = false, serial = 0;
let preview, comparison, focusedTurn, explanations = {};
let currentOperation, stopping = false;
const selected = { original: null, variant: null };
const traces = { original: null, variant: null };
const entryOptions = new URLSearchParams(location.hash.split("?")[1]);
const nextId = () => ++serial;
const thread = () => active === "original" ? original : variant;
const say = (text = "", error = false) => {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
};

const sessionKey = "synapse-try-session-v1";
function chatIdentifier() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}
let chatId = chatIdentifier(), lastSessionSnapshot;

const panel = document.getElementById("map-wrap").cloneNode(true);
panel.id = "try-map-wrap";
for (const node of panel.querySelectorAll("[id]")) {
  node.dataset.graphControl = node.id;
  node.id = `try-${node.id}`;
}
panel.querySelector("output").htmlFor = "try-map-density";
for (const label of panel.querySelectorAll(".map-key span")) {
  const text = label.lastChild;
  if (text?.nodeType === Node.TEXT_NODE) {
    text.data = text.data.replace("the answer given", "the traced token").replace("the answer", "the traced token");
  }
}
$("graph").append(panel);
const chatUI = desktop ? installChat(panel, saveSession) : null;
const viewer = createGraphPanel(panel, (idx, how) => {
  for (const node of $("thread").querySelectorAll("[data-idx]")) {
    node.toggleAttribute("data-hot", Number(node.dataset.idx) === idx);
  }
  if (how === "click") {
    focusedTurn = idx;
    $("thread").querySelector(`[data-idx="${idx}"]`)?.scrollIntoView({ block: "nearest" });
  }
});

function saveSession() {
  try {
    const snapshot = encodeTrySession({
      chatId, original, variant, active, serial, selected, traces, comparison, explanations,
      analysisOpen: chatUI?.analysisOpen ?? Boolean(visibleTrace()),
    });
    sessionStorage.setItem(sessionKey, snapshot);
    lastSessionSnapshot = snapshot;
  } catch { /* Keep the current workspace usable if tab storage is unavailable. */ }
}

function resumeSession() {
  let snapshot;
  try { snapshot = sessionStorage.getItem(sessionKey); }
  catch { return false; }
  if (!snapshot || snapshot === lastSessionSnapshot) return false;
  const saved = decodeTrySession(snapshot);
  if (!saved) return false;

  currentOperation?.abort();
  currentOperation = preview = null;
  busy = false;
  ({ chatId, original, variant, active, serial, comparison, explanations } = saved);
  Object.assign(selected, saved.selected);
  Object.assign(traces, saved.traces);
  lastSessionSnapshot = snapshot;
  closeEditor();
  say();
  drawChat();
  drawTraceTools();
  chatUI?.setOpen(Boolean(saved.analysisOpen && (selected[active] || variant)));
  displayGraph();
  drawComparison();
  return true;
}

async function request(path, payload, { owner, signal } = {}) {
  signal?.throwIfAborted();
  const headers = {};
  if (owner) headers["X-Synapse-Chat"] = owner;
  const options = { headers, signal };
  if (payload !== undefined) {
    options.method = "POST";
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(API + path, options);
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}));
    const error = new Error((Array.isArray(detail) ? detail[0]?.msg : detail) || `Request failed (${response.status}).`);
    error.status = response.status;
    throw error;
  }
  if (path === "/chat") return response;
  const result = await response.json();
  signal?.throwIfAborted();
  return result;
}

async function streamReply(messages, run, signal, liveReply) {
  const response = await run("/chat", { messages });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "", result;
  try {
    while (true) {
      const { value, done } = await reader.read();
      signal.throwIfAborted();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        if (event.text) {
          liveReply.textContent += event.text;
          scrollThread();
        }
        if (event.result) result = event.result;
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (!result) throw new Error("The connection ended before Gemma finished its reply.");
  return { reply: result.answer, tokens: result.tokens, analysisId: result.analysis_id,
    replyLimitReached: result.reply_limit_reached };
}

function scrollThread() {
  const host = $("thread");
  host.scrollTop = host.scrollHeight;
}

function message(role, text, idx, ...actions) {
  const body = el("p", { textContent: text });
  const speaker = el("div", { className: "turn-top", textContent: role === "user" ? "You" : "Assistant" });
  const article = el("article", { className: `turn ${role}` }, speaker, body);
  if (idx != null) {
    article.dataset.idx = idx;
    article.addEventListener("pointerenter", () => viewer.preview(idx));
    article.addEventListener("pointerleave", () => viewer.preview(null));
  }
  if (actions.length) article.append(el("div", { className: "try-actions" }, ...actions));
  return { article, body };
}

function drawChat() {
  const list = [];
  const visible = preview?.prefix ?? thread();
  for (const [index, entry] of visible.entries()) {
    const revise = button("Edit", () => openEditor(index, false));
    revise.disabled ||= !live;
    const insert = button("Insert before", () => openEditor(index, true));
    insert.disabled ||= !live || thread().length >= MAX_PROMPTS;
    list.push(message("user", entry.prompt, index * 2, revise, insert).article);
    if (entry.reply) {
      const inspect = button("Analyze reply", () => void selectReply(index));
      inspect.disabled ||= !live;
      inspect.setAttribute("aria-pressed", String(selected[active]?.id === entry.id));
      const reply = message("assistant", entry.reply, index * 2 + 1, inspect);
      if (entry.replyLimitReached) {
        reply.body.after(el("p", { className: "note", textContent: "Gemma reached the reply length limit." }));
      }
      list.push(reply.article);
    } else {
      const generate = button("Generate reply", () => void send(entry.prompt, true));
      generate.disabled ||= !live;
      list.push(generate);
    }
  }
  if (preview) list.push(...preview.nodes);
  if (!list.length) {
    if (chatUI) list.push(el("div", {className:"chat-empty"},
      el("h2", {textContent:"Inspect a conversation"}),
      el("p", {textContent:live ? "Start with a prompt or a saved exchange. Select a reply to trace a token or compare a variant." : "Load the study example or paste a transcript to read it turn by turn."})));
    else list.push(el("p", { className: "note", textContent: "Start a conversation or load one to inspect." }));
  }
  // The empty state temporarily hosts these same controls; keep them connected
  // while the next set of message nodes replaces the old one.
  if (chatUI && $("thread").contains($("load"))) $("compose").before($("load").parentElement);
  $("thread").replaceChildren(...list);
  chatUI?.numberTurns();
  $("versions").hidden = !variant;
  $("append").hidden = !live || !thread().at(-1)?.reply || thread().length >= MAX_PROMPTS;
  $("append").disabled = busy;
  for (const version of ["original", "variant"]) {
    $(version).setAttribute("aria-pressed", String(active === version));
  }
  const blocked = !live || thread().length >= MAX_PROMPTS || Boolean(thread().at(-1) && !thread().at(-1).reply);
  $("prompt").disabled = busy || blocked;
  $("compose").querySelector('[type="submit"]').disabled = busy || stopping || blocked;
  for (const name of ["original", "variant", "keep", "discard", "load", "upload"]) $(name).disabled = busy || stopping;
  $("new").disabled = stopping;
  $("editor").querySelector('[type="submit"]').disabled = busy || !live;
  $("revision").readOnly = busy;
  $("cancel").disabled = busy;
  $("import").querySelector("button").disabled = busy;
}

function defaultToken(tokens) {
  return Math.max(0, tokens.findIndex((token) => /[\p{L}\p{N}]/u.test(token)));
}

function visibleTrace() {
  const stored = comparison ? (active === "original" ? comparison.before : comparison.after) : traces[active];
  return stored && stored.replyId === selected[active]?.id ? stored : null;
}

function displayGraph() {
  const result = visibleTrace();
  focusedTurn = null;
  if (result) viewer.show(result.graph);
  else viewer.hide();
  const hasSignals = result?.graph.turns.some((turn) => turn.features.length);
  $("graph-note").textContent = result
    ? `Token ${JSON.stringify(result.target)} · model probability ${percent(result.probability)}. ${hasSignals
      ? "The map groups retained model signals by conversation turn."
      : "No conversation-turn signal survived pruning for this token."}`
    : "Select an assistant reply and trace a token to see which turns contributed.";
  const text = result ? (comparison?.explanations ?? explanations)[active] : "";
  $("explanation").textContent = text ?? "";
  $("explanation").hidden = !text;
}

function drawTraceTools() {
  const picked = selected[active];
  const pair = comparisonPair(original, variant, picked?.id);
  chatUI?.update({entries:thread(), picked, comparable:Boolean(variant), active});
  $("token-control").hidden = !picked;
  $("trace").hidden = !picked;
  $("trace").textContent = active === "variant" ? "Trace variant token" : "Trace token";
  $("explain").hidden = !visibleTrace();
  $("compare").hidden = !pair;
  $("compare").textContent = pair?.matched ? "Compare graphs" : "Compare latest replies";
  for (const name of ["token", "trace", "compare", "explain"]) $(name).disabled = busy || stopping || !live;
  if (picked) {
    $("token").replaceChildren(...picked.tokens.map((token, index) => el("option", {
      value: String(index), textContent: `${index + 1} · ${JSON.stringify(token)}`, selected: index === picked.index,
    })));
  }
}

async function during(operation) {
  if (busy || stopping) return;
  const controller = new AbortController();
  currentOperation = controller;
  const { signal } = controller;
  const owner = chatId;
  const run = (path, payload) => request(path, payload, { owner, signal });
  busy = true;
  say();
  drawChat();
  drawTraceTools();
  try { await operation(run, signal); }
  catch (error) {
    if (!signal.aborted) say(error.message, true);
  }
  finally {
    if (currentOperation === controller) {
      currentOperation = null;
      busy = false;
      preview = null;
      drawChat();
      drawTraceTools();
      drawComparison();
      saveSession();
    }
  }
}

async function generateReply(target, index, run, signal, { showPrompt = true, showPrefix = false } = {}) {
  const response = message("assistant", "");
  const pendingPreview = { nodes: showPrompt ? [message("user", target[index].prompt).article, response.article] : [response.article],
    prefix: showPrefix ? target.slice(0, index) : undefined };
  preview = pendingPreview;
  drawChat();
  scrollThread();
  try { return await streamReply(contextFor(target, index), run, signal, response.body); }
  finally { if (preview === pendingPreview) preview = null; }
}

async function send(prompt, pending = false) {
  if (!prompt || !live || (!pending && thread().length >= MAX_PROMPTS)) return;
  await during(async (run, signal) => {
    const editThread = thread();
    const index = pending ? editThread.length - 1 : editThread.length;
    const entry = pending ? editThread[index] : { id: nextId(), prompt };
    say("Gemma is replying…");
    const result = await generateReply([...editThread.slice(0, index), entry], index, run, signal, { showPrompt: !pending });
    editThread[index] = { ...entry, ...result };
    $("prompt").value = "";
    selected[active] = { id: entry.id, index: defaultToken(result.tokens), tokens: result.tokens };
    traces[active] = null;
    comparison = null;
    explanations[active] = "";
    displayGraph();
    drawComparison();
    say();
  });
  scrollThread();
}

async function ensureReply(target, position, run) {
  const entry = target[position];
  if (!entry.analysisId) {
    const result = await run("", { messages: contextFor(target, position), answer: entry.reply });
    Object.assign(entry, { analysisId: result.analysis_id, tokens: result.tokens });
  }
  return entry;
}

async function selectReply(index) {
  await during(async (run) => {
    const entry = await ensureReply(thread(), index, run);
    selected[active] = { id: entry.id, index: defaultToken(entry.tokens), tokens: entry.tokens };
    if (comparison && comparison.pair[active] !== index) comparison = null;
    chatUI?.setOpen(true);
    displayGraph();
    say("Select the reply token to trace.");
  });
  if (selected[active]?.id === thread()[index]?.id) chatUI?.anchor(index);
}

async function measure(target, position, index, run, referenceId) {
  const entry = target[position];
  let id = (await ensureReply(target, position, run)).analysisId;
  const traceToken = () => run(`/${id}/trace`, { index, reference_id: referenceId });
  let trace;
  try { trace = await traceToken(); }
  catch (error) {
    if (error.status !== 404) throw error;
    entry.analysisId = undefined;
    id = (await ensureReply(target, position, run)).analysisId;
    trace = await traceToken();
  }
  // The worker keeps only the latest trace for each analysis session.
  for (const version of ["original", "variant"]) {
    if (traces[version]?.id === id) {
      traces[version] = null;
      explanations[version] = "";
    }
  }
  if (comparison?.before.id === id || comparison?.after.id === id) comparison = null;
  if (!trace.influence_turns) throw new Error("This worker did not return a turn influence map.");
  return {
    id, graph: graphCase(trace, target), replyId: entry.id,
    target: trace.target, probability: trace.target_probability,
    evidenceIds: trace.evidence.map((item) => item.id),
    edgeIds: trace.circuit?.edges.filter((edge) => edge.target_id === trace.circuit.target_id)
      .slice(0, 5).map((edge) => edge.id) ?? [],
  };
}

function openEditor(index, insert) {
  edit = { index, insert, id: insert ? nextId() : undefined };
  $("revision").value = insert ? "" : thread()[index].prompt;
  $("edit-label").textContent = insert
    ? index === thread().length ? "Insert a prompt after the conversation" : `Insert a prompt before prompt ${index + 1}`
    : `Edit prompt ${index + 1}`;
  $("editor").hidden = false;
  $("compose").hidden = true;
  $("revision").focus();
}

function closeEditor() {
  edit = null;
  $("editor").hidden = true;
  $("compose").hidden = false;
}

async function runVariant(prompt) {
  if (!edit || !prompt || !live) return;
  await during(async (run, signal) => {
    const next = forkThread(thread(), edit, prompt);
    const start = edit.index;
    for (let index = start; index < next.length; index++) {
      say(`Regenerating variant reply ${index + 1} of ${next.length}…`);
      // Only the regenerated suffix is sent to the model again.
      const result = await generateReply(next, index, run, signal, { showPrefix: true });
      Object.assign(next[index], result);
    }
    variant = next;
    active = "variant";
    const last = next.at(-1);
    selected.variant = { id: last.id, index: defaultToken(last.tokens), tokens: last.tokens };
    traces.variant = null;
    explanations.variant = "";
    comparison = null;
    closeEditor();
    displayGraph();
    $("graph-note").textContent = "The variant is ready. Select a token in its reply and trace it here.";
    say("Variant ready.");
  });
}

function percent(value) {
  return Number.isFinite(value) ? `${(100 * value).toPrecision(3)}%` : "unavailable";
}

async function compareGraphs(run) {
  const pair = comparisonPair(original, variant, selected[active]?.id);
  if (!pair) return;
  const entry = await ensureReply(original, pair.original, run);
  const variantEntry = variant[pair.variant];
  const index = selected.original?.id === entry.id ? selected.original.index : defaultToken(entry.tokens);
  say("Tracing the original reply…");
  const before = await measure(original, pair.original, index, run);
  let after = before;
  if (entry !== variantEntry) {
    say("Tracing the same target in the variant…");
    after = await measure(variant, pair.variant, index, run, before.id);
  }
  if (before.target !== after.target) throw new Error("The reply token changed at the prompt boundary. Choose a different token to compare.");
  selected.original = { id: entry.id, index, tokens: entry.tokens };
  if (selected.variant?.id !== variantEntry.id) {
    selected.variant = { id: variantEntry.id, index: defaultToken(variantEntry.tokens), tokens: variantEntry.tokens };
  }
  comparison = { before, after, index, pair, explanations: {} };
  displayGraph();
}

const signalScore = (value) => value === undefined ? "—" : value.toPrecision(3);

function drawComparison() {
  const box = $("comparison");
  box.hidden = !comparison;
  if (!comparison) return;
  const { before, after, index, pair } = comparison;
  const replies = [
    ["Original", pair.original, original],
    ["Variant", pair.variant, variant],
  ];
  const graphButtons = el("div", { className: "try-actions" }, ...["original", "variant"].map((version) => {
    const control = button(`Show ${version} graph`, () => switchVersion(version));
    control.setAttribute("aria-pressed", String(active === version));
    return control;
  }));
  const changes = signalChanges(before.graph, after.graph);
  const list = el("ul", { className: "try-deltas" }, ...changes.slice(0, 8).map((change) => el("li", {
    textContent: `Turn ${change.turn.idx + 1} · layer ${change.layer}, feature ${change.index} · ${signalScore(change.before)} → ${signalScore(change.after)}`,
  })));
  const extra = [graphButtons, el("h3", { textContent: "Largest signal changes" }),
    changes.length ? list : el("p", { textContent: "No retained signal weights changed for this target." })];
  box.replaceChildren(
    el("h3", { textContent: "Original and variant" }),
    el("div", { className: "try-replies" }, ...replies.map(([label, position, entries]) => el("div", {},
      el("strong", { textContent: `${label} reply ${position + 1}` }),
      el("p", { textContent: entries[position].reply })))),
    el("p", { textContent: `Same target in both graphs · token ${index + 1} ${JSON.stringify(before.target)} · probability ${percent(before.probability)} → ${percent(after.probability)}` }),
    el("p", { className: "note", textContent: "Both traces use the original reply prefix up to the selected token. The variant reply above was generated separately." }),
    ...(chatUI ? [el("details", {className:"chat-comparison-details"}, el("summary", {textContent:"Graph selection and signal changes"}), ...extra)] : extra),
  );
}

function switchVersion(version) {
  if (busy || (version === "variant" && !variant)) return;
  active = version;
  closeEditor();
  drawChat();
  drawTraceTools();
  displayGraph();
  drawComparison();
  saveSession();
}

function reset(next = []) {
  original = next;
  variant = undefined;
  traces.original = traces.variant = null;
  selected.original = selected.variant = null;
  comparison = null;
  explanations = {};
  $("prompt").value = "";
  $("import").hidden = true;
  $("upload").setAttribute("aria-expanded", "false");
  say();
  switchVersion("original");
}

async function newChat() {
  if (stopping) return;
  const owner = chatId;
  chatId = chatIdentifier();
  stopping = true;
  currentOperation?.abort();
  currentOperation = null;
  preview = null;
  busy = false;
  reset();
  $("prompt").focus();
  say("Stopping work from the previous chat…");
  try {
    let result;
    do {
      result = await request("/cancel", {}, { owner });
    } while (result.stopping);
    say();
  } catch (error) {
    say(error.message, true);
  } finally {
    stopping = false;
    drawChat();
    drawTraceTools();
  }
}

const sample = [
  { role: "user", text: "My pickup address is 42 Market Street. Remember it." },
  { role: "assistant", text: "I’ll remember 42 Market Street." },
  { role: "user", text: "The pickup moved to 18 River Street. Where should I go? Reply with just the address." },
];

$("compose").addEventListener("submit", (event) => {
  event.preventDefault();
  void send($("prompt").value.trim());
});
$("editor").addEventListener("submit", (event) => {
  event.preventDefault();
  void runVariant($("revision").value.trim());
});
$("cancel").addEventListener("click", closeEditor);
$("append").addEventListener("click", () => openEditor(thread().length, true));
$("original").addEventListener("click", () => switchVersion("original"));
$("variant").addEventListener("click", () => switchVersion("variant"));
$("discard").addEventListener("click", () => {
  variant = traces.variant = selected.variant = comparison = null;
  explanations.variant = "";
  say();
  switchVersion("original");
});
$("keep").addEventListener("click", () => {
  original = variant;
  traces.original = traces.variant;
  selected.original = selected.variant;
  variant = traces.variant = selected.variant = comparison = null;
  explanations = {};
  say();
  switchVersion("original");
});
$("new").addEventListener("click", () => void newChat());
$("load").addEventListener("click", () => reset(transcriptThread(sample, nextId)));
$("upload").addEventListener("click", () => {
  const form = $("import");
  form.hidden = !form.hidden;
  $("upload").setAttribute("aria-expanded", String(!form.hidden));
  if (chatUI) drawTraceTools();
  if (!form.hidden) $("transcript").focus();
});
$("import").addEventListener("submit", (event) => {
  event.preventDefault();
  if (busy) return;
  try { reset(transcriptThread(parseTranscript($("transcript").value, { omitSystem: false }), nextId)); }
  catch (error) { say(error.message, true); }
});
$("token").addEventListener("change", () => {
  selected[active].index = Number($("token").value);
  saveSession();
});
$("trace").addEventListener("click", () => void during(async (run, signal) => {
  const picked = selected[active];
  const status = active === "variant" ? "Tracing the selected variant token…" : "Tracing the selected token…";
  say(status);
  $("graph-note").textContent = status;
  try {
    traces[active] = await measure(thread(), thread().findIndex(({ id }) => id === picked.id), picked.index, run);
  } catch (error) {
    if (!signal.aborted) $("graph-note").textContent = error.message;
    throw error;
  }
  comparison = null;
  explanations[active] = "";
  displayGraph();
  drawComparison();
  say();
}));
$("compare").addEventListener("click", () => void during(async (run, signal) => {
  try {
    await compareGraphs(run);
  } catch (error) {
    if (!signal.aborted) displayGraph();
    throw error;
  }
  say();
}));
$("explain").addEventListener("click", () => void during(async (run) => {
  const result = visibleTrace();
  const id = `turn-${focusedTurn}`;
  const selection = result.evidenceIds.includes(id)
    ? { evidence_id: id } : result.edgeIds.length ? { edge_ids: result.edgeIds } : {};
  say("Gemma is reading the trace…");
  const response = await run(`/${result.id}/explain`, selection);
  const notes = comparison?.explanations ?? explanations;
  notes[active] = response.text;
  $("explanation").hidden = false;
  $("explanation").textContent = response.text;
  say();
}));

const resumed = resumeSession();
if (entryOptions.has("correction")) {
  try {
    const { messages, answer } = JSON.parse(sessionStorage.getItem(correctionDraftKey));
    reset(transcriptThread([...messages, { role: "assistant", content: answer }].map(({ role, content }) =>
      ({ role, text: content })), nextId));
    sessionStorage.removeItem(correctionDraftKey);
  } catch { if (!resumed) say("No correction draft is available in this tab.", true); }
} else if (entryOptions.has("example") && !resumed) reset(transcriptThread(sample, nextId));

addEventListener("pageshow", (event) => { if (event.persisted) resumeSession(); });
drawChat();
drawTraceTools();
request("/capabilities").then((state) => {
  live = state.live;
  chatUI?.worker(live);
  if (live) {
    const device = state.device ? ` on ${state.device.toUpperCase()} (${state.dtype})` : "";
    const trace = state.trace === "loads_on_first_use" ? " Trace weights load on first use." : "";
    $("worker").textContent = `Gemma ready${device}.${trace}`;
  } else {
    $("worker").textContent = state.reason ?? "Gemma is offline. Start the server with ./run.sh.";
  }
  drawChat();
  drawTraceTools();
}).catch(() => { $("worker").textContent = "The model service could not be reached."; chatUI?.worker(false); });
