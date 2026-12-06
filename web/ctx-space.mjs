// Adapter between the context debugger and the 3D attribution space built by the frontend branch.
// A case becomes a small graph: turns of the conversation -> the strongest internal signals measured
// inside them -> the assistant's answer. Positions are display coordinates only.
import { AttributionSpace } from "./attribution-space.mjs";

const TOP_PER_TURN = 2;
const TOP_TOTAL = 9;
const MIN_SHARE = 0.04;
const short = (text, n) => (text.length > n ? `${text.slice(0, n - 1)}…` : text);
const ABOUT = { old_source: "repeats the old value", correction: "the correction", other: "other turn" };

export function caseGraph(c) {
  const turns = c.turns.filter((t) => t.group !== "question");
  const strongest = Math.max(1e-9, ...turns.flatMap((t) => (t.features || []).map((f) => Math.abs(f.support))));
  const nodes = [], edges = [];
  const keep = new Set(turns.flatMap((t) => (t.features || []).filter((f) => Math.abs(f.support) / strongest >= MIN_SHARE)
    .sort((a, b) => Math.abs(b.support) - Math.abs(a.support)).slice(0, TOP_PER_TURN).map((f) => f.key))
    .sort((a, b) => Math.abs(turns.flatMap((t) => t.features || []).find((f) => f.key === b).support)
      - Math.abs(turns.flatMap((t) => t.features || []).find((f) => f.key === a).support)).slice(0, TOP_TOTAL));
  for (const t of turns) {
    nodes.push({ id: `t${t.idx}`, kind: "embedding", turn_index: t.idx, position: t.idx,
      caption: `${t.idx + 1} · ${short(t.text, 24)}`, subtitle: ABOUT[t.group] });
  }
  nodes.push({ id: "answer", kind: "logit", turn_index: 1e6, caption: `“${short(c.reply, 20)}”`, subtitle: "the assistant's answer", token_text: c.reply });
  for (const t of turns) {
    (t.features || []).filter((f) => keep.has(f.key))
      .sort((a, b) => Math.abs(b.support) - Math.abs(a.support)).slice(0, TOP_PER_TURN).forEach((f, j) => {
        const id = `f${t.idx}_${j}`;
        nodes.push({ id, kind: "feature", turn_index: t.idx, position: t.idx, layer: f.layer, feature_index: f.index,
          caption: f.support > 0 ? "Pushes toward the answer" : "Pushes against the answer", subtitle: `signal in turn ${t.idx + 1}` });
        edges.push({ source_id: `t${t.idx}`, target_id: id, weight: f.support });
        edges.push({ source_id: id, target_id: "answer", weight: f.support });
      });
  }
  return { nodes, edges, target_id: "answer" };
}

export function createSpace(host, { onTurn, onFailure, onRoute }) {
  let graph = null, state = null;
  const space = new AttributionSpace(host, {
    onSelect: (evidence) => {
      if (!graph || !evidence) return;
      if (evidence.startsWith("n:")) {
        const id = evidence.slice(2);
        state = { ...state, selectedNode: id, selectedEdge: -1 };
        const turn = /^t(\d+)$/.test(id) ? Number(id.slice(1)) : /^f(\d+)_/.test(id) ? Number(id.match(/^f(\d+)_/)[1]) : null;
        onTurn?.(turn);
      } else {
        state = { ...state, selectedNode: null, selectedEdge: Number(evidence.slice(2)) };
      }
      space.setGraph(graph, state);
    },
    onFailure,
    onFlow: ({ route }) => {
      if (!graph || !route) return onRoute?.("");
      const name = (id) => graph.nodes.find((n) => n.id === id)?.caption ?? id;
      onRoute?.(route.nodes.map(name).join("  →  "));
    },
    describe: (node) => `${node.caption}${node.subtitle ? ` — ${node.subtitle}` : ""}`,
  });
  return {
    space,
    show(c) {
      graph = caseGraph(c);
      state = { mutedNodes: new Set(), mutedEdges: new Set(), selectedNode: null, selectedEdge: -1,
        nodeEvidence: new Map(graph.nodes.map((n) => [n.id, `n:${n.id}`])), edgeEvidence: graph.edges.map((_, i) => `e:${i}`) };
      space.setGraph(graph, state);
      space.focusPath();
    },
    preview(idx) { if (graph) space.preview(idx == null ? undefined : `t${idx}`); },
    select(idx) {
      if (!graph || idx == null) return;
      state = { ...state, selectedNode: `t${idx}`, selectedEdge: -1 };
      space.setGraph(graph, state);
      space.focus(`t${idx}`);
    },
    dispose() { space.dispose(); },
  };
}
