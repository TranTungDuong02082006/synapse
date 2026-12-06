// "Try yours": paste a conversation, replay it through the open model, see which fixes work on it.
import { fixKit } from "./fix-kit.mjs";
import { parseTranscript, toTranscript } from "./transcript.mjs";

const $ = (id) => document.getElementById(id);
let status = { available: false }, examples = [], running = false;
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const kid of kids.flat()) if (kid != null) node.append(kid);
  return node;
};
function say(message, error = false) { const s = $("try-status"); s.textContent = message; s.classList.toggle("error", error); }

async function post(body) {
  const response = await fetch("/api/ctx/replay", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status}).`);
  return data;
}

async function run(correction = null) {
  if (running) return;
  let turns;
  try { turns = parseTranscript($("try-text").value); } catch (e) { say(e.message, true); return; }
  const old = $("try-old").value.trim(), neu = $("try-new").value.trim();
  running = true; $("try-run").disabled = true;
  say(status.available ? "Replaying through the open model…" : "Looking for a recorded result…");
  try {
    let result, recorded = false;
    if (status.available) result = await post({ turns, old, new: neu, correction });
    else {
      const hit = examples.find((e) => e.old === old && e.new === neu && JSON.stringify(e.turns) === JSON.stringify(turns));
      if (!hit) throw new Error(`${status.reason} The examples still show recorded results.`);
      result = hit.result; recorded = true;
    }
    say("");
    render(result, recorded);
  } catch (e) { say(e.message, true); } finally { running = false; $("try-run").disabled = false; }
}

const EFFECT = (share, effect) => (effect < -0.5 ? "the answer gets stronger" : share >= 0.66 ? "the answer weakens a lot" : share >= 0.25 ? "the answer weakens somewhat" : "barely changes");

function render(r, recorded) {
  const out = [];
  if (recorded) out.push(el("p", { className: "finding warn" }, el("span", { textContent: "This is a recorded result. This server cannot run the model, so only the examples can be shown. Run the demo locally with `make demo-live` to replay your own conversation." })));
  // verdict
  if (r.label === "old") out.push(finding(`The model still answers “${r.answer}”. The user had already changed it to “${r.new}”.`));
  else if (r.label === "new") out.push(finding(`The model answers “${r.answer}”, which follows the correction. This conversation does not fail on the open model, so there is nothing to fix here. Your own model may still behave differently.`));
  else out.push(finding(`The model answered “${r.answer}”, which is neither “${r.old}” nor “${r.new}”. Read the results below with care.`, true));
  if (r.fragile) out.push(finding(`The open model is shaky on this conversation: taking out almost any single turn (${r.flipped} of ${r.removal.length}) changes its answer. The turn ranking below says little.${r.fixes.length ? " Rely on the fixes instead." : ""}`, true));

  // fixes
  if (r.fixes.length) {
    const rows = r.fixes.map((f) => el("li", {}, el("span", {}, f.title, el("small", { textContent: ` → answers “${f.reply}”` })),
      el("span", { className: `mark ${f.fixed ? "yes" : "no"}`, textContent: f.fixed ? "fixed" : "not fixed" })));
    out.push(el("h2", { textContent: "What fixes it" }),
      el("p", { className: "note", textContent: "Each edit was applied to your conversation and the model was asked again." }),
      el("ul", { className: "fix-list" }, rows));
    const restate = r.fixes.find((f) => f.key === "restate_correction" && f.fixed), note = r.fixes.find((f) => f.key === "generic_note" && f.fixed);
    const pick = restate ?? note;
    if (pick) out.push(fixKit({ kind: restate ? "restate" : "note", message: pick.question,
      evidence: restate ? "This worked on your conversation. In the study, repeating the correction fixed 42% of unseen failures [31%, 54%], so test it on yours before relying on it." : "This worked on your conversation, though repeating the correction was not enough here. In the study the note fixed 36% [26%, 48%]." }));
    else out.push(finding("None of the edits fixed it on the open model. That happens often: even deleting every old-value turn rarely works in the study.", true));
  }

  // turns
  out.push(el("h2", { textContent: "Which turns matter" }),
    el("p", { className: "note", textContent: r.correction == null ? "No correction turn was found. Choose one below to test the repair." : "Bars show what happens to the answer if that turn is removed and the conversation is replayed." }));
  const top = r.removal.reduce((best, x) => (x.effect > best.effect ? x : best), r.removal[0]);
  const cards = r.turns.map((t) => {
    const x = r.removal[t.idx];
    const isQuestion = t.idx === r.turns.length - 1;
    const tags = [];
    if (t.idx === r.correction) tags.push(el("span", { className: "tag fix", textContent: "correction" }));
    if (!r.fragile && x && x.idx === top.idx && top.effect > 0.5) tags.push(el("span", { className: "tag", textContent: "biggest effect when removed" }));
    if (isQuestion) tags.push(el("span", { className: "tag", textContent: "question" }));
    const parts = [el("div", { className: "turn-top" }, el("span", { textContent: `${t.idx + 1} · ${t.role === "user" ? "User" : "Assistant"}` }), el("span", { className: "tags" }, tags)), el("p", { textContent: t.text })];
    if (x) parts.push(el("div", { className: "meter" }, el("div", { className: "effect", title: `Answer margin change ${x.effect.toFixed(1)}` }, el("i", { style: `width:${Math.max(0, x.share) * 100}%` })),
      el("span", { className: "num" }, el("span", { textContent: `if removed: ${EFFECT(x.share, x.effect)}` }))));
    return el("li", { className: `turn ${t.role} ${t.idx === r.correction ? "correction" : ""}` }, parts);
  });
  const candidates = r.turns.filter((t) => t.role === "user" && t.idx > 0 && t.idx < r.turns.length - 1);
  if (status.available && candidates.length) {
    const select = el("select", { id: "try-correction", "aria-label": "Which turn is the correction" },
      candidates.map((t) => el("option", { value: String(t.idx), selected: t.idx === r.correction, textContent: `${t.idx + 1}: ${t.text.length > 56 ? `${t.text.slice(0, 55)}…` : t.text}` })));
    if (r.correction == null) select.prepend(el("option", { value: "", selected: true, textContent: "Choose the correction turn" }));
    select.addEventListener("change", () => select.value && run(Number(select.value)));
    out.push(el("label", { className: "try-pick" }, "Correction turn (used by the “repeat the correction” fix)", select));
  }
  out.push(el("ol", { className: "turns" }, cards),
    el("p", { className: "note", textContent: `Measured on ${r.model} (${r.device}) in ${r.seconds}s. This is an open stand-in. It shows what this model does with your conversation, not what your production model would do.` }));
  $("try-result").replaceChildren(...out);
  $("try-result").scrollIntoView({ behavior: "smooth", block: "start" });
}
const finding = (text, warn) => el("div", { className: `finding ${warn ? "warn" : ""}` }, el("p", { textContent: text }));

function load(example) {
  $("try-text").value = toTranscript(example.turns);
  $("try-old").value = example.old; $("try-new").value = example.new;
  $("try-result").replaceChildren(); say("");
}

async function init() {
  try { status = await (await fetch("/api/ctx/replay/status")).json(); } catch { status = { available: false, reason: "The replay service is not reachable." }; }
  try { examples = await (await fetch("/api/ctx/replay/examples")).json(); } catch { examples = []; }
  const banner = $("try-banner");
  banner.hidden = status.available;
  if (!status.available) banner.textContent = `${status.reason} You can still open the examples below and see a recorded result.`;
  $("try-examples").replaceChildren(...examples.map((e) => {
    const b = el("button", { type: "button", textContent: e.title });
    b.addEventListener("click", () => load(e));
    return b;
  }));
  $("try-run").addEventListener("click", () => run());
  $("try-clear").addEventListener("click", () => { $("try-text").value = ""; $("try-old").value = ""; $("try-new").value = ""; $("try-result").replaceChildren(); say(""); });
}
init();
