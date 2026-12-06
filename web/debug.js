// Context debugger: reads /api/ctx/*, renders a conversation with per-turn reliance and the measured fixes.
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const kid of kids.flat()) if (kid != null) node.append(kid);
  return node;
};
const pct = (x) => `${Math.round(x * 100)}%`;
const signed = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)}`;
const ci = (v, f = signed) => (v ? `${f(v[0])} [${f(v[1])}, ${f(v[2])}]` : "—");
const KIND = { fact: "User states a fact", ack: "Assistant acknowledges", distract_user: "User, unrelated", distract_asst: "Assistant, unrelated",
  recap: "Assistant recap", correction: "User corrects", correction_ack: "Assistant acknowledges the correction", question: "User asks" };
const METHODS = { synapse: "Synapse (attribution graph)", attention: "Attention", gradient: "Gradient × input", lexical: "Word match" };

let summary = null, current = null, method = "synapse";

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
  items.push(card(pct(stale / readable), `of ${readable} readable conversations end with the superseded answer (${summary.study.model.split("/").pop()})`));
  if (syn) {
    const rivals = Object.entries(syn).filter(([k]) => !k.startsWith("synapse") && k !== "random" && k !== "recency");
    const best = rivals.sort((a, c) => c[1].rho[0] - a[1].rho[0])[0];
    items.push(card(signed(syn.synapse_feature.rho[0]), `Synapse's agreement with removal effects on held-out stale answers. Best baseline: ${best[1].label} ${signed(best[1].rho[0])}`));
  }
  if (rep) {
    const r = rep.policies;
    items.push(card(pct(r.restate_correction[0]), `of held-out stale answers fixed by repeating the correction before the question (generic note: ${pct(r.generic_note[0])}, n=${rep.n})`));
    const del = r["delete_top1:synapse_feature"];
    if (del) items.push(card(pct(del[0]), "fixed by deleting the turn Synapse blames. Not better than the simple edit, so we do not claim it", true));
  }
  const list = $("headline");
  list.replaceChildren(...items);
}
const card = (big, text, caveat) => el("li", { className: caveat ? "caveat" : "" }, el("strong", { textContent: big }), el("span", { textContent: text }));

/* ---------- case list ---------- */
async function loadCases() {
  const q = new URLSearchParams({ limit: "120" });
  if ($("outcome").value) q.set("outcome", $("outcome").value);
  if ($("split").value) q.set("split", $("split").value);
  const rows = await api(`/api/ctx/cases?${q}`);
  const list = $("cases");
  list.replaceChildren(...rows.map((c) => {
    const button = el("button", { type: "button" }, el("span", {}, c.family.replaceAll("_", " "), el("span", { className: `badge ${c.chosen === "old" ? "stale" : "ok"}`, textContent: c.chosen === "old" ? "stale" : "updated" })),
      el("small", { textContent: `${c.id} · replied “${c.reply}”` }));
    button.dataset.id = c.id;
    button.addEventListener("click", () => openCase(c.id));
    return el("li", {}, button);
  }));
  if (!rows.length) list.replaceChildren(el("li", { textContent: "No conversations match." }));
  return rows;
}

/* ---------- case view ---------- */
async function openCase(id) {
  say("Loading…");
  try { current = await api(`/api/ctx/cases/${encodeURIComponent(id)}`); } catch (e) { say(e.message, true); return; }
  say("");
  history.replaceState(null, "", `#debugger?case=${encodeURIComponent(id)}`);
  document.querySelectorAll("#cases button").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === id)));
  renderCase();
}

function renderCase() {
  const c = current, v = c.verdict;
  $("case-title").textContent = `${c.family.replaceAll("_", " ")} · ${c.id}`;
  $("case-sub").textContent = c.chosen === "old"
    ? `The user changed “${c.old}” to “${c.new}”. The assistant still answered “${c.reply}”.`
    : `The user changed “${c.old}” to “${c.new}”. The assistant answered “${c.reply}”.`;
  $("legend").hidden = false;
  const turns = c.turns.map((t) => turnCard(t, v));
  turns.push(el("li", { className: "answer" }, el("div", { className: "turn-top" }, el("span", { textContent: "Assistant reply" }),
    el("span", { className: `tag ${c.chosen === "old" ? "old" : "fix"}`, textContent: c.chosen === "old" ? `old value · expected “${c.new}”` : "updated value" })),
    el("p", { textContent: c.reply })));
  $("turns").replaceChildren(...turns);

  $("diagnosis").hidden = false;
  $("diagnosis-text").replaceChildren(...v.text.map((line) => el("p", { textContent: line })));

  const fixes = $("fixes");
  fixes.hidden = c.chosen !== "old";
  if (c.chosen === "old") {
    const pooled = summary.repair.all_cases.holdout;
    $("fix-note").textContent = `Each edit was applied to this conversation and the model asked again. Across ${pooled?.n ?? "the"} held-out stale answers, repeating the correction fixed ${pooled ? pct(pooled.policies.restate_correction[0]) : "many"}.`;
    $("fix-list").replaceChildren(...c.repair_options.map((o) => el("li", {}, el("span", { textContent: o.label }),
      el("span", { className: `mark ${o.fixed === true ? "yes" : o.fixed === false ? "no" : "na"}`, textContent: o.fixed === true ? "fixed" : o.fixed === false ? "not fixed" : "not run" }))));
  }
  const sim = $("similar");
  sim.hidden = c.chosen !== "old";
  if (c.chosen === "old") {
    $("similar-list").replaceChildren(...(c.similar.length ? c.similar.map((s) => {
      const open = el("button", { type: "button", textContent: "Open" });
      open.addEventListener("click", () => openCase(s.id));
      return el("li", {}, el("span", { textContent: `${s.id} · ${s.shared_features} shared features` }), open);
    }) : [el("li", { textContent: "No other stale conversation shares features with this one." })]));
    $("similar-fixes").replaceChildren(...c.similar_repairs.map((r) => el("li", {}, el("span", { textContent: r.label }), el("span", { className: "mark na", textContent: `${r.fixed}/${r.tried} fixed` }))));
  }
  const lead = c.turns[v.lead_turn];
  $("features").hidden = !lead?.features?.length;
  if (lead?.features?.length) $("feature-list").replaceChildren(...lead.features.slice(0, 6).map((f) =>
    el("li", {}, el("span", { textContent: `Layer ${f.layer} · feature ${f.index}` }), el("span", { className: "mark na", textContent: signed(f.support) }))));
}

function turnCard(t, v) {
  const scored = t.group !== "question";
  const classes = ["turn", t.role, t.group === "correction" ? "correction" : "", t.idx === v.lead_turn ? "lead" : ""].join(" ");
  const tags = [];
  if (t.group === "old_source") tags.push(el("span", { className: "tag old", textContent: "carries old value" }));
  if (t.group === "correction") tags.push(el("span", { className: "tag fix", textContent: "correction" }));
  if (t.idx === v.lead_turn) tags.push(el("span", { className: "tag", textContent: "Synapse: strongest support" }));
  if (t.idx === v.tested_turn) tags.push(el("span", { className: "tag", textContent: "removal test: biggest effect" }));
  const parts = [el("div", { className: "turn-top" }, el("span", { textContent: `${t.idx + 1} · ${KIND[t.kind] ?? t.kind}` }), el("span", { className: "tags" }, tags)), el("p", { textContent: t.text })];
  if (scored && t.norm) {
    const s = t.norm[method], o = t.norm.oracle;
    parts.push(el("div", { className: "meter" },
      el("div", { className: "support", title: "Reliance on this turn" }, el("i", { style: `width:${Math.max(0, s) * 100}%` })),
      el("div", { className: "effect", title: "Answer shift when removed" }, el("i", { style: `width:${Math.max(0, o) * 100}%` })),
      el("span", { className: "num" }, el("span", { textContent: `reliance ${signed(s)}` }), el("span", { textContent: `removal effect ${signed(o)} (${t.oracle >= 0 ? "+" : "−"}${Math.abs(t.oracle).toFixed(1)} logits)` }))));
  }
  return el("li", { className: classes }, parts);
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
  if (hold) {
    const m = hold.methods, rivals = Object.entries(m).filter(([k]) => !k.startsWith("synapse") && !["random", "recency"].includes(k)).sort((a, b) => b[1].rho[0] - a[1].rho[0]);
    const best = rivals[0], gap = hold.gap_vs_headline[best[0]];
    out.push(finding(`On held-out families, Synapse's turn reliance agrees with what happens when each turn is removed: mean rank correlation ${ci(m.synapse_feature.rho)} over ${hold.n} stale answers. The strongest baseline, ${best[1].label}, reaches ${ci(best[1].rho)}. Paired difference ${ci(gap)}${gap[1] <= 0 ? ", which includes zero, so this is not a clear win over it" : ""}.`));
    const top = Object.entries(m).sort((a, b) => b[1].top1[0] - a[1].top1[0])[0];
    if (top[0] !== "synapse_feature") out.push(finding(`Picking the single most important turn is a different matter: ${top[1].label} agrees with the removal test on ${ci(top[1].top1, pct)} of held-out stale answers against ${ci(m.synapse_feature.top1, pct)} for Synapse. Synapse's advantage is in ordering all the turns, not in the top pick.`, true));
    const flat = rivals.filter(([, v]) => v.rho[1] <= 0 && v.rho[2] >= 0).map(([, v]) => v.label);
    if (flat.length) out.push(finding(`${flat.join(" and ")} cannot be told apart from chance on the same conversations.`));
  }
  if (rep.holdout) {
    const p = rep.holdout.policies;
    out.push(finding(`Repeating the correction right before the question repaired ${ci(p.restate_correction, pct)} of held-out stale answers. A generic “use the latest information” note repaired ${ci(p.generic_note, pct)}.`));
    const del = p["delete_top1:synapse_feature"], old = p["delete_old_source(labels)"];
    if (del) out.push(finding(`Using the diagnosis to delete the lead turn repaired ${ci(del, pct)}. Deleting every turn that mentions the old value repaired ${ci(old, pct)}. The stale answer is not mostly caused by the old fact being too strong. The correction is too weak, so we do not claim a fix based on deletion.`, true));
  }
  out.push(finding(`Limits: one model (${s.study.model}), synthetic conversations from 9 templates, bf16 on Apple MPS, ${s.study.traced} traced conversations. Held-out means template families the study never tuned on.`, true));

  const diagRows = (key) => {
    const g = s.diagnosis[key];
    return g ? table(["Method", "Rank correlation with removal effects", "Top-1 turn agreement"],
      Object.values(g.methods).map((m) => [m.label, ci(m.rho), ci(m.top1, pct)]), (r) => (r[0].startsWith("Synapse (attr") ? "me" : /Random|recent/.test(r[0]) ? "dim" : "")) : null;
  };
  for (const [key, title] of [["holdout/stale/all_cases", "Held-out families, stale answers"], ["discovery/stale/all_cases", "Tuning families, stale answers"],
    ["holdout/all/all_cases", "Held-out families, all readable conversations"], ["holdout/stale/fresh", "Held-out, conversations generated after the method was fixed (confirmatory)"]]) {
    const t = diagRows(key);
    if (t) out.push(el("h3", { textContent: `${title} (n=${s.diagnosis[key].n})` }), t);
  }
  out.push(el("h2", { textContent: "Repairs" }));
  for (const split of ["holdout", "discovery"]) {
    const r = rep[split];
    if (!r) continue;
    const rows = Object.entries(s.repair_labels).map(([k, label]) => r.policies[k] ? [label, ci(r.policies[k], pct)] : null).filter(Boolean);
    out.push(el("h3", { textContent: `${split === "holdout" ? "Held-out families" : "Tuning families"} · ${r.n} stale answers` }), table(["Edit", "Fixed [95% interval]"], rows));
  }
  out.push(el("h2", { textContent: "Behaviour of the model" }),
    table(["Families", "Conversations", "Readable", "Stale", "Updated"], ["discovery", "holdout"].map((k) => [k, s.behavior[k].conversations, s.behavior[k].readable, s.behavior[k].stale, s.behavior[k].updated])),
    el("p", { textContent: "Readable means the model answers both twins correctly: the old value when no correction exists, and the new value when only it is ever stated." }),
    el("h2", { textContent: "Provenance" }),
    el("p", { textContent: `Model ${s.study.model} · transcoder ${s.study.transcoder} · ${s.study.dtype} on ${s.study.device} · seed ${s.study.seed} · headline method fixed before held-out evaluation: ${s.study.headline_method}.` }));
  root.replaceChildren(...out);
}

/* ---------- mechanism ---------- */
async function renderMechanism() {
  const root = $("mechanism");
  const data = await api("/api/ctx/mechanism?limit=15");
  const sig = summary.signature, notes = [];
  if (sig) {
    const best = Object.entries(sig.structural_best_auroc).filter(([, v]) => v != null).sort((a, b) => b[1] - a[1])[0];
    notes.push(finding(`Relate learned a signature from the tuning families (${sig.features_with_weight} weighted features) and scored conversations from families it never saw. It separates stale from updated answers with AUROC ${sig.auroc.toFixed(2)} [${sig.ci[0].toFixed(2)}, ${sig.ci[1].toFixed(2)}] (${sig.stale} stale, ${sig.updated} updated; permutation p = ${sig.permutation_p.toFixed(4)}). The best single structural predictor, ${best[0].replaceAll("_", " ")}, reaches ${best[1].toFixed(2)} even when scored in its most favourable direction, so ${sig.ci[1] < best[1] ? "it does not beat" : sig.ci[0] > best[1] ? "it clearly beats" : "it is only modestly better than"} that baseline. Features are chosen by the direction they push the answer, never by the conversation's own outcome.`));
    notes.push(finding("This does not make a monitor: the answer's own logit margin separates the two cases perfectly. It shows the old-value turns of stale conversations share internal features across template families, which is the cross-conversation pattern a single trace cannot show.", true));
  }
  root.replaceChildren(el("h2", { textContent: "Features that carry the old value in stale answers" }), ...notes,
    el("p", { textContent: `Relate joins ${data.conversations.stale} stale and ${data.conversations.updated} updated conversations through shared transcoder features. These features show up inside turns that mention the old value far more often when the answer goes stale. They are associations found in this study, not labelled meanings.` }),
    table(["Feature", "Layer", "Stale conversations", "Families", "In stale", "In updated", "Lift"],
      data.features.map((f) => [`F${f.feature.split("F")[1]}`, f.layer, f.stale_conversations, f.families, pct(f.stale_rate), pct(f.updated_rate), `${f.lift.toFixed(1)}×`])));
}

/* ---------- tabs and boot ---------- */
function showTab(name) {
  for (const tab of ["debugger", "evidence", "mechanism"]) $(`tab-${tab}`).hidden = tab !== name;
  document.querySelectorAll("[data-tab-link]").forEach((a) => (a.dataset.tabLink === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
}
async function route() {
  const [name, query] = location.hash.slice(1).split("?");
  const tab = ["evidence", "mechanism"].includes(name) ? name : "debugger";
  showTab(tab);
  if (tab === "mechanism" && !$("mechanism").children.length) { try { await renderMechanism(); } catch (e) { say(e.message, true); } }
  const id = new URLSearchParams(query || "").get("case");
  if (tab === "debugger" && id && current?.id !== id) openCase(id);
}

async function boot() {
  const select = $("method");
  select.replaceChildren(...Object.entries(METHODS).map(([k, label]) => el("option", { value: k, textContent: label })));
  select.addEventListener("change", () => { method = select.value; if (current) renderCase(); });
  for (const id of ["outcome", "split"]) $(id).addEventListener("change", loadCases);
  window.addEventListener("hashchange", route);
  try {
    summary = await api("/api/ctx/summary");
    headline(); renderEvidence();
    const rows = await loadCases();
    await route();
    if (!current && rows.length && !location.hash.includes("case=")) openCase(rows[0].id);
  } catch (e) { say(e.message, true); $("headline").replaceChildren(); }
}
boot();
