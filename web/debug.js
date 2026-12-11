// Context debugger: reads /api/ctx/*, shows which turn misled the assistant and which fix worked.
import { createGraphPanel } from "./ctx-panel.mjs";
import { fixKit } from "./fix-kit.mjs";
import { desktop } from "./debug-preview/desktop.mjs";
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const kid of kids.flat()) if (kid != null) node.append(kid);
  return node;
};
const pct = (x) => `${Math.round(x * 100)}%`;
const signed = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)}`;
const ci = (v, f = signed) => (v ? `${f(v[0])} [${f(v[1])}, ${f(v[2])}]` : "—");
const KIND = { fact: "User states a fact", ack: "Assistant confirms", distract_user: "User, unrelated", distract_asst: "Assistant, unrelated",
  recap: "Assistant recap", correction: "User corrects", correction_ack: "Assistant confirms the fix", question: "User asks" };
const METHODS = { synapse: "Synapse (model internals)", attention: "Attention", gradient: "Gradient", lexical: "Word match" };

const RULES = { n_after: "counting the turns between the correction and the question", n_before: "counting the turns before the correction", recap_before: "whether a recap repeated the old value", ack_mentions_old: "whether the first reply repeated the old value", correction_ack_mentions_new: "whether the reply to the correction named the new value" };
let summary = null, current = null, firstCase, method = "synapse", graph;
const workbench = desktop
  ? await import("./debug-preview/workbench.mjs").catch((error) => {
    console.warn("Desktop Debugger enhancement unavailable.", error);
    return null;
  })
  : null;
const preview = workbench?.installWorkbench();
let caseRequest = 0, listRequest = 0;

async function api(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(response.status === 503 ? "The study store is not ready. Start the demo with `make demo`." : `Request failed (${response.status}).`);
  return response.json();
}
function say(message, error = false) { const s = $("status"); s.textContent = message; s.classList.toggle("error", error); }

/* ---------- headline ---------- */
function headline() {
  const b = summary.behavior, d = summary.diagnosis, rep = summary.repair.all_cases.holdout;
  const readable = b.discovery.readable + b.holdout.readable, stale = b.discovery.stale + b.holdout.stale;
  const syn = d["holdout/stale/all_cases"]?.methods;
  const items = [];
  items.push(card(pct(stale / readable), "of conversations end with the old answer, even after the user corrected it"));
  if (syn) {
    const rivals = Object.entries(syn).filter(([k]) => !k.startsWith("synapse") && k !== "random" && k !== "recency");
    const best = rivals.sort((a, c) => c[1].rho[0] - a[1].rho[0])[0];
    items.push(card(signed(syn.synapse_feature.rho[0]).replace("+", ""), `how well Synapse finds the guilty turn (1 is perfect). Next best, ${best[1].label.toLowerCase()}: ${signed(best[1].rho[0]).replace("+", "")}`));
  }
  if (rep) {
    const r = rep.policies;
    items.push(card(pct(r.restate_correction[0]), `fixed by repeating the correction right before the question. A generic reminder fixes ${pct(r.generic_note[0])}`));
    const del = r["delete_top1:synapse_feature"];
    if (del) items.push(card(pct(del[0]), "fixed by deleting the turn Synapse blames. Not better than the simple fix, so we do not recommend it", true));
  }
  const list = $("headline");
  list.replaceChildren(...items);
}
const card = (big, text, caveat) => el("li", { className: caveat ? "caveat" : "" }, el("strong", { textContent: big }), el("span", { textContent: text }));

/* ---------- case list ---------- */
async function loadCases() {
  const request = ++listRequest;
  const q = new URLSearchParams({ limit: "120" });
  if ($("outcome").value) q.set("outcome", $("outcome").value);
  if ($("split").value) q.set("split", $("split").value);
  const rows = await api(`/api/ctx/cases?${q}`);
  if (request !== listRequest) return;
  firstCase = rows[0]?.id;
  const list = $("cases");
  list.replaceChildren(...rows.map((c) => {
    const button = el("button", { type: "button" }, el("span", {}, c.family.replaceAll("_", " "), el("span", { className: `badge ${c.chosen === "old" ? "stale" : "ok"}`, textContent: c.chosen === "old" ? "stale" : "updated" })),
      el("small", { textContent: `${c.id} · replied “${c.reply}”` }));
    button.dataset.id = c.id;
    button.addEventListener("click", () => openCase(c.id));
    return el("li", {}, button);
  }));
  if (!rows.length) list.replaceChildren(el("li", { textContent: "No conversations match." }));
  preview?.list(rows, current);
  return rows;
}

/* ---------- case view ---------- */
async function openCase(id) {
  const request = ++caseRequest;
  say("Loading…");
  try {
    const data = await api(`/api/ctx/cases/${encodeURIComponent(id)}`);
    if (request !== caseRequest) return;
    current = data;
  } catch (e) { if (request === caseRequest) say(e.message, true); return; }
  say("");
  if (!$("tab-debugger").hidden) {
    history.replaceState(null, "", `#debugger?case=${encodeURIComponent(id)}`);
    window.dispatchEvent(new Event("synapse-case-url"));
  }
  document.querySelectorAll("#cases button").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === id)));
  renderCase();
}

function renderCase() {
  const c = current, v = c.verdict;
  $("case-identity").textContent = `${c.family.replaceAll("_", " ")} · ${c.id}`;
  $("case-title").textContent = c.chosen === "old"
    ? `Expected “${c.new}”. Answered “${c.reply}”.`
    : `The reply follows the correction: “${c.reply}”.`;
  $("case-sub").textContent = `User correction: “${c.old}” → “${c.new}”`;
  $("legend").hidden = false;
  graph.show(c, method);
  const turns = c.turns.map((t) => turnCard(t, v));
  turns.push(el("li", { className: "answer" }, el("div", { className: "turn-top" }, el("span", { textContent: "Assistant reply" }),
    el("span", { className: `tag ${c.chosen === "old" ? "old" : "fix"}`, textContent: c.chosen === "old" ? `old value · should be “${c.new}”` : "new value" })),
    el("p", { textContent: c.reply })));
  $("turns").replaceChildren(...turns);

  $("diagnosis").hidden = false;
  $("lead-turn").textContent = `Read turn ${v.lead_turn + 1} in transcript`;
  $("diagnosis").querySelector("h2").textContent = c.chosen === "old" ? "What went wrong" : "Why the update worked";
  $("diagnosis-text").replaceChildren(...v.text.map((line) => el("p", { textContent: line })));

  const fixes = $("fixes");
  fixes.hidden = c.chosen !== "old";
  $("fix-kit").replaceChildren();
  if (c.chosen === "old") {
    const pooled = summary.repair.all_cases.holdout;
    $("fix-note").textContent = `Each edit was tried on this conversation and the model asked again. Across ${pooled?.n ?? "the"} unseen failures, repeating the correction fixed ${pooled ? pct(pooled.policies.restate_correction[0]) : "many"}.`;
    $("fix-list").replaceChildren(...c.repair_options.map((o) => el("li", {}, el("span", { textContent: o.label }),
      el("span", { className: `mark ${o.fixed === true ? "yes" : o.fixed === false ? "no" : "na"}`, textContent: o.fixed === true ? "fixed" : o.fixed === false ? "not fixed" : "not run" }))));
    const fix = c.repair_options.find((o) => o.policy === "restate_correction");
    const correction = c.turns.find((t) => t.group === "correction"), question = c.turns.find((t) => t.group === "question");
    if (correction && question) {
      const rate = summary.repair.all_cases.holdout?.policies.restate_correction;
      $("fix-kit").replaceChildren(fixKit({ kind: "restate", message: `${correction.text} ${question.text}`,
        evidence: `${fix?.fixed === true ? "On this conversation it worked." : "On this conversation it did not work, so test it before relying on it."}${rate ? ` Across unseen failures it fixed ${pct(rate[0])} [${pct(rate[1])}, ${pct(rate[2])}].` : ""}` }));
    }
  }
  const sim = $("similar");
  sim.hidden = c.chosen !== "old";
  if (c.chosen === "old") {
    $("similar-list").replaceChildren(...(c.similar.length ? c.similar.map((s) => {
      const open = el("button", { type: "button", textContent: "Open" });
      open.addEventListener("click", () => openCase(s.id));
      return el("li", {}, el("span", { textContent: `${s.id} · ${s.shared_features} shared signals` }), open);
    }) : [el("li", { textContent: "No other failing conversation looks like this one." })]));
    $("similar-fixes").replaceChildren(...c.similar_repairs.map((r) => el("li", {}, el("span", { textContent: r.label }), el("span", { className: "mark na", textContent: `${r.fixed}/${r.tried} fixed` }))));
  }
  preview?.render(c, summary, showDetail);
}

function turnCard(t, v) {
  const scored = t.group !== "question";
  const classes = ["turn", t.role, t.group === "correction" ? "correction" : "", t.idx === v.lead_turn ? "lead" : ""].join(" ");
  const tags = [];
  if (t.group === "old_source") tags.push(el("span", { className: "tag old", textContent: "repeats the old value" }));
  if (t.group === "correction") tags.push(el("span", { className: "tag fix", textContent: "correction" }));
  if (t.idx === v.lead_turn) tags.push(el("span", { className: "tag", textContent: "most relied on" }));
  if (t.idx === v.tested_turn) tags.push(el("span", { className: "tag", textContent: "biggest effect when removed" }));
  const parts = [el("div", { className: "turn-top" }, el("span", { textContent: `${t.idx + 1} · ${KIND[t.kind] ?? t.kind}` }), el("span", { className: "tags" }, tags)), el("p", { textContent: t.text })];
  if (scored && t.norm) {
    const s = t.norm[method], o = t.norm.oracle;
    const shift = t.oracle;
    const effect = shift < -0.5 ? "the answer gets stronger" : o >= 0.66 ? "the answer weakens a lot" : o >= 0.25 ? "the answer weakens somewhat" : "barely changes";
    parts.push(el("div", { className: "meter" },
      el("div", { className: "support", title: `Model reliance ${signed(s)}` }, el("i", { style: `width:${Math.max(0, s) * 100}%` })),
      el("div", { className: "effect", title: `Answer margin change ${shift >= 0 ? "+" : "−"}${Math.abs(shift).toFixed(1)} logits` }, el("i", { style: `width:${Math.max(0, o) * 100}%` })),
      el("span", { className: "num" }, el("span", { textContent: s >= 0.5 ? "leaned on a lot" : s >= 0.15 ? "leaned on a little" : "barely used" }), el("span", { textContent: `if removed: ${effect}` }))));
  }
  const card = el("li", { className: classes }, parts);
  card.dataset.idx = t.idx;
  card.tabIndex = -1;
  if (scored) {
    card.addEventListener("pointerenter", () => { graph.preview(t.idx); flag(t.idx); });
    card.addEventListener("pointerleave", () => { graph.preview(null); flag(null); });
    card.addEventListener("click", () => graph.select(t.idx));
  }
  return card;
}

/* ---------- evidence ---------- */
function table(headers, rows, highlight) {
  return el("table", { className: "data" }, el("thead", {}, el("tr", {}, headers.map((h) => el("th", { textContent: h })))),
    el("tbody", {}, rows.map((r, i) => el("tr", { className: highlight?.(r, i) ?? "" }, r.map((cell, j) => el("td", { className: j ? "num" : "", textContent: cell }))))));
}
function finding(text, warn) { return el("div", { className: `finding ${warn ? "warn" : ""}` }, el("p", { textContent: text })); }

function renderEvidence() {
  const s = summary, root = $("evidence"), out = [];
  const hold = s.diagnosis["holdout/stale/all_cases"], disc = s.diagnosis["discovery/stale/all_cases"], rep = s.repair.all_cases;
  out.push(el("h2", { textContent: "What the study found" }));
  out.push(el("p", { textContent: "Scores below compare each method's turn ranking with a removal check: take a turn out, replay the conversation, and see how far the answer moves. 1 means the same order, 0 means unrelated." }));
  if (hold) {
    const m = hold.methods, rivals = Object.entries(m).filter(([k]) => !k.startsWith("synapse") && !["random", "recency"].includes(k)).sort((a, b) => b[1].rho[0] - a[1].rho[0]);
    const best = rivals[0], gap = hold.gap_vs_headline[best[0]];
    out.push(finding(`On conversation types it never saw, Synapse ranks the turns most like the removal check: ${signed(m.synapse_feature.rho[0])} across ${hold.n} failures, against ${signed(best[1].rho[0])} for the next best (${best[1].label.toLowerCase()}). ${gap[1] > 0 ? "The gap is clear." : "The gap is not clear-cut."}`));
    const top = Object.entries(m).sort((a, b) => b[1].top1[0] - a[1].top1[0])[0];
    if (top[0] !== "synapse_feature") out.push(finding(`For naming just the single guilty turn, ${top[1].label.toLowerCase()} does better (${pct(top[1].top1[0])} against ${pct(m.synapse_feature.top1[0])}). Synapse is strongest at ordering all the turns.`, true));
    const flat = rivals.filter(([, v]) => v.rho[1] <= 0 && v.rho[2] >= 0).map(([, v]) => v.label.toLowerCase());
    if (flat.length) out.push(finding(`${flat.join(" and ")} do no better than chance here.`));
  }
  if (rep.holdout) {
    const p = rep.holdout.policies;
    out.push(finding(`Repeating the correction right before the question fixed ${pct(p.restate_correction[0])} of failures on unseen conversation types. A generic “use the latest information” reminder fixed ${pct(p.generic_note[0])}.`));
    const del = p["delete_top1:synapse_feature"], old = p["delete_old_source(labels)"];
    if (del) out.push(finding(`Deleting the turn Synapse blames fixed ${pct(del[0])}. Deleting every turn that mentions the old value fixed ${pct(old[0])}. So the old fact is not simply too strong: the correction is too weak. We do not claim a fix based on deletion.`, true));
  }
  out.push(finding(`Limits: one small model (${s.study.model.split("/").pop()}), made-up conversations from 9 templates, ${s.study.traced} of them traced inside the model. “Unseen” means templates the study never tuned on.`, true));

  const diagRows = (key) => {
    const g = s.diagnosis[key];
    return g ? table(["Method", "Agreement with the removal check [95% range]", "Picks the same top turn"],
      Object.values(g.methods).map((m) => [m.label, ci(m.rho), ci(m.top1, pct)]), (r) => (r[0].startsWith("Synapse (attr") ? "me" : /Random|recent/.test(r[0]) ? "dim" : "")) : null;
  };
  out.push(el("h2", { textContent: "Turn rankings" }));
  for (const [key, title] of [["holdout/stale/all_cases", "Unseen conversation types, failures only"], ["discovery/stale/all_cases", "Types used for tuning, failures only"],
    ["holdout/all/all_cases", "Unseen conversation types, all conversations"], ["holdout/stale/fresh", "Unseen types, conversations made after the method was fixed"]]) {
    const t = diagRows(key);
    if (t) out.push(el("h3", { textContent: `${title} (n=${s.diagnosis[key].n})` }), t);
  }
  out.push(el("h2", { textContent: "Repairs" }));
  for (const split of ["holdout", "discovery"]) {
    const r = rep[split];
    if (!r) continue;
    const rows = Object.entries(s.repair_labels).map(([k, label]) => r.policies[k] ? [label, ci(r.policies[k], pct)] : null).filter(Boolean);
    out.push(el("h3", { textContent: `${split === "holdout" ? "Unseen conversation types" : "Types used for tuning"} · ${r.n} failures` }), table(["Edit", "Fixed [95% range]"], rows));
  }
  out.push(el("h2", { textContent: "How the model behaved" }),
    table(["Types", "Conversations", "Clear to read", "Old answer", "Correct"], ["discovery", "holdout"].map((k) => [k === "holdout" ? "unseen" : "tuning", s.behavior[k].conversations, s.behavior[k].readable, s.behavior[k].stale, s.behavior[k].updated])),
    el("p", { textContent: "“Clear to read” means the model gets both control versions right: the old value when nothing was corrected, and the new value when only it was ever mentioned. Only these conversations count." }),
    el("h2", { textContent: "Provenance" }),
    el("p", { textContent: `Model ${s.study.model} · transcoder ${s.study.transcoder} · ${s.study.dtype} on ${s.study.device} · seed ${s.study.seed}. The headline method was chosen before looking at the unseen types.` }));
  root.replaceChildren(...out);
  const nav = $("report-nav");
  const headings = [...root.querySelectorAll("h2")];
  let clicked, clickedAt, frame;
  const links = headings.map((heading, index) => {
    const jump = el("button", { type: "button", textContent: heading.textContent });
    heading.id = `study-section-${index + 1}`;
    heading.tabIndex = -1;
    jump.setAttribute("aria-controls", heading.id);
    jump.addEventListener("click", () => {
      heading.focus({ preventScroll: true });
      heading.scrollIntoView({ block: "start", behavior: "instant" });
      // Short sections near the end can share the same maximum scroll offset.
      clicked = index;
      clickedAt = window.scrollY;
      updateLocation();
    });
    nav.append(jump);
    return jump;
  });
  function updateLocation() {
    frame = 0;
    if ($("tab-evidence").hidden) { clicked = undefined; return; }
    if (window.scrollY !== clickedAt) clicked = undefined;
    const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
    const readingLine = Math.min(220, window.innerHeight * .3);
    const current = clicked ?? (atEnd ? headings.length - 1 :
      Math.max(0, headings.findLastIndex(h => h.getBoundingClientRect().top <= readingLine)));
    links.forEach((link, i) => {
      if (i === current) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  function scheduleLocation() {
    if (!frame) frame = requestAnimationFrame(updateLocation);
  }
  window.addEventListener("scroll", scheduleLocation, { passive: true });
  window.addEventListener("resize", scheduleLocation);
  new ResizeObserver(scheduleLocation).observe(root);
  scheduleLocation();
}

/* ---------- mechanism ---------- */
async function renderMechanism() {
  const root = $("mechanism");
  const data = await api("/api/ctx/mechanism?limit=15");
  const sig = summary.signature, notes = [];
  if (sig) {
    const best = Object.entries(sig.structural_best_auroc).filter(([, v]) => v != null).sort((a, b) => b[1] - a[1])[0];
    const verdict = sig.ci[1] < best[1] ? "does not beat" : sig.ci[0] > best[1] ? "clearly beats" : "is only a little better than";
    const metrics = el("dl", { className: "atlas-measures" });
    for (const [label, value] of [
      ["Signature AUROC", sig.auroc.toFixed(2)],
      ["Estimated range", sig.ci.map(x => x.toFixed(2)).join(" – ")],
      ["Best simple rule", best[1].toFixed(2)],
    ]) {
      metrics.append(el("div", {}, el("dt", { textContent: label }), el("dd", { textContent: value })));
    }
    notes.push(metrics);
    notes.push(finding(`Relate learned, from some conversation types, which internal signals sit in old-value turns when the answer goes stale. On types it never saw, that pattern tells stale from correct answers with a score of ${sig.auroc.toFixed(2)} (0.5 is a coin flip, 1 is perfect; range ${sig.ci[0].toFixed(2)} to ${sig.ci[1].toFixed(2)}). That ${verdict} the simplest rule, ${RULES[best[0]] ?? best[0].replaceAll("_", " ")}, at ${best[1].toFixed(2)}.`));
    notes.push(finding("This is not a ready-made alarm. It shows that stale answers share internal signals across very different conversations, which only a database linking many conversations can show.", true));
  }
  root.replaceChildren(el("h2", { textContent: "Internal signals that show up in stale answers" }), ...notes,
    el("p", { textContent: `Relate links ${data.conversations.stale} failing and ${data.conversations.updated} correct conversations through the internal signals they share. These signals appear in turns that repeat the old value far more often when the answer goes stale. They are patterns found in this study. We do not claim to know what they mean.` }),
    table(["Signal", "Layer", "Failing conversations", "Conversation types", "In failing", "In correct", "How much more often"],
      data.features.map((f) => [`F${f.feature.split("F")[1]}`, f.layer, f.stale_conversations, f.families, pct(f.stale_rate), pct(f.updated_rate), `${f.lift.toFixed(1)}×`])));
}

/* ---------- tabs and boot ---------- */
function showTab(name) {
  document.body.classList.toggle("chat-desk", desktop && name === "try");
  preview?.activate(name);
  for (const tab of ["debugger", "try", "evidence", "mechanism"]) $(`tab-${tab}`).hidden = tab !== name;
  document.querySelectorAll("[data-tab-link]").forEach((a) => (a.dataset.tabLink === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
}
async function route() {
  const [name, query] = location.hash.slice(1).split("?");
  const tab = ["try", "evidence", "mechanism"].includes(name) ? name : "debugger";
  showTab(tab);
  if (tab === "mechanism" && !$("mechanism").children.length) { try { await renderMechanism(); } catch (e) { say(e.message, true); } }
  const id = new URLSearchParams(query || "").get("case");
  if (tab === "debugger" && id && current?.id !== id) openCase(id);
  else if (tab === "debugger" && !id && !current && firstCase) openCase(firstCase);
}

function showDetail(transcript) {
  preview?.closeRepairs();
  $("case-transcript").hidden = !transcript;
  $("case-verdict").hidden = transcript;
  $("show-transcript").setAttribute("aria-pressed", String(transcript));
  $("show-evidence").setAttribute("aria-pressed", String(!transcript));
}

function flag(idx) {
  document.querySelectorAll("#turns .turn").forEach((n) => n.toggleAttribute("data-hot", idx != null && Number(n.dataset.idx) === idx));
}
async function boot() {
  $("lead-turn").onclick = () => {
    if (!current) return;
    showDetail(true);
    const turn = $("turns").querySelector(`[data-idx="${current.verdict.lead_turn}"]`);
    turn?.focus();
  };
  $("show-transcript").onclick = () => showDetail(true);
  $("show-evidence").onclick = () => showDetail(false);
  graph = createGraphPanel($("map-wrap"), (idx, how) => {
    flag(idx);
    if (how === "click" && idx != null) {
      showDetail(true);
      const turn = document.querySelector(`#turns .turn[data-idx="${idx}"]`);
      if (preview) {
        if (!$("map-wrap").contains(document.activeElement) && $("case-transcript").offsetWidth)
          turn?.focus({ preventScroll: true });
        preview.centerTurn(turn);
      } else turn?.scrollIntoView({ block: "nearest" });
    }
  }, preview);
  const select = $("method");
  select.replaceChildren(...Object.entries(METHODS).map(([k, label]) => el("option", { value: k, textContent: label })));
  select.addEventListener("change", () => { method = select.value; if (current) renderCase(); });
  for (const id of ["outcome", "split"]) $(id).addEventListener("change", () => loadCases().catch(e => say(e.message, true)));
  window.addEventListener("hashchange", route);
  showTab(location.hash.slice(1).split("?")[0] === "try" ? "try" : "debugger");
  try {
    summary = await api("/api/ctx/summary");
    headline(); renderEvidence();
    await loadCases();
    await route();
  } catch (e) { say(e.message, true); $("headline").replaceChildren(); }
}
// Read-only hook so the page can be checked from outside (the camera is otherwise private to the 3D view).
window.synapseDebug = { camera: () => graph.camera() };
boot();
