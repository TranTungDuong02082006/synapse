// What the 3D scene shows for one case, kept apart from three.js so it can be tested on its own.
// A case becomes a graph: turns of the conversation -> the strongest internal signals measured
// inside them -> the assistant's answer. Positions are display coordinates only.
const MIN_SHARE = 0.01; // a signal under 1% of the strongest one is not drawn at all
const short = (text, n) => (text.length > n ? `${text.slice(0, n - 1)}…` : text);
const ABOUT = { old_source: "repeats the old value", correction: "the correction", other: "other turn" };
const strength = (f) => Math.abs(f.support);

/** Every measured signal worth drawing, strongest first. */
export function rankSignals(turns) {
  const all = turns.flatMap((t) => (t.features || []).map((f) => ({ t, f, s: strength(f) })));
  const strongest = Math.max(1e-9, ...all.map((x) => x.s));
  return { ranked: all.filter((x) => x.s / strongest >= MIN_SHARE).sort((a, b) => b.s - a.s), strongest };
}

/** How many signals this case has, so the interface can offer "a few" up to "all". */
export function signalCount(c) {
  return rankSignals(c.turns.filter((t) => t.group !== "question")).ranked.length;
}

/** Display columns, left to right: the turns in conversation order, the signals grouped by how deep in the model they sit, the answer. */
export function layerColumns(nodes, bands = 5, turnColumns = 6) {
  const turns = nodes.filter((n) => n.kind === "embedding").sort((a, b) => a.turn_index - b.turn_index);
  const size = Math.max(2, Math.ceil(turns.length / turnColumns));
  const early = [];
  for (let i = 0; i < turns.length; i += size) early.push(turns.slice(i, i + size));
  const signals = nodes.filter((n) => n.kind === "feature");
  const groups = Array.from({ length: bands }, () => []);
  if (signals.length) {
    const low = Math.min(...signals.map((n) => n.layer)), span = Math.max(...signals.map((n) => n.layer)) - low + 1;
    for (const n of signals) groups[Math.min(bands - 1, Math.floor(((n.layer - low) / span) * bands))].push(n);
  }
  return [...early, ...groups.filter((g) => g.length), nodes.filter((n) => n.kind === "logit")];
}

/**
 * limit: how many of the strongest signals to draw (default: all of them).
 * With every signal shown the whole conversation is drawn; with fewer, only the turns those signals sit in.
 * `influence` (0..1) on each node is its share of the strongest measured signal, for sizing.
 */
export function caseGraph(c, { limit = Infinity } = {}) {
  const turns = c.turns.filter((t) => t.group !== "question");
  const { ranked, strongest } = rankSignals(turns);
  const shown = ranked.slice(0, Math.max(1, limit));
  const showAll = shown.length >= ranked.length;
  const chosen = new Set(shown.map((x) => x.f));
  const hasSignal = new Set(shown.map((x) => x.t.idx));
  const nodes = [], edges = [], meta = new Map();
  for (const t of turns) {
    if (!showAll && !hasSignal.has(t.idx)) continue;
    const id = `t${t.idx}`;
    const best = Math.max(0, ...shown.filter((x) => x.t.idx === t.idx).map((x) => x.s / strongest));
    nodes.push({ id, kind: "embedding", turn_index: t.idx, position: t.idx, influence: best || 0.12,
      caption: `${t.idx + 1} · ${short(t.text, 24)}`, subtitle: ABOUT[t.group] });
    meta.set(id, { type: "turn", turn: t });
  }
  nodes.push({ id: "answer", kind: "logit", turn_index: 1e6, influence: 1, caption: `“${short(c.reply, 20)}”`,
    subtitle: c.targetLabel ?? "the assistant's answer", token_text: c.reply });
  meta.set("answer", { type: "answer" });
  for (const t of turns) {
    (t.features || []).filter((f) => chosen.has(f)).sort((a, b) => strength(b) - strength(a)).forEach((f, j) => {
      const id = `f${t.idx}_${j}`;
      const toward = f.support > 0, share = strength(f) / strongest;
      nodes.push({ id, kind: "feature", turn_index: t.idx, position: t.idx, layer: f.layer, feature_index: f.index, influence: share,
        caption: `Signal · layer ${f.layer}`, subtitle: `turn ${t.idx + 1} · ${toward ? "toward" : "against"} the answer` });
      meta.set(id, { type: "signal", turn: t, layer: f.layer, toward, share });
      edges.push({ source_id: `t${t.idx}`, target_id: id, weight: f.support });
      edges.push({ source_id: id, target_id: "answer", weight: f.support });
    });
  }
  return { graph: { nodes, edges, target_id: "answer", columns: layerColumns(nodes) }, meta, total: ranked.length, shown: shown.length };
}

/** One readable sentence about a node, for the "selected" card. */
export function describeNode(entry, c) {
  if (!entry) return null;
  if (entry.type === "answer") return { title: c.targetLabel ?? "The assistant's answer", text: `“${c.reply}”${c.chosen === "old" ? `. The user had changed it to “${c.new}”.` : ""}` };
  if (entry.type === "turn") return { title: `Turn ${entry.turn.idx + 1} · ${entry.turn.role === "user" ? "user" : "assistant"}`, text: entry.turn.text };
  const target = c.targetLabel ? "the traced token" : "the answer the assistant gave";
  return { title: `A signal in turn ${entry.turn.idx + 1}`, text: `Layer ${entry.layer}. It ${entry.toward ? "pushes toward" : "pushes against"} ${target}, at ${Math.round(entry.share * 100)}% of the strongest signal in this conversation.` };
}
