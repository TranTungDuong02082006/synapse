import { circuitLayout } from "./circuit-layout.mjs";

// Preserve the existing causal ranks. Each rank occupies a two-dimensional
// cross-section of the chamber, so the graph fills a volume along x. It is a
// display coordinate, never an additional measurement or causal relationship.
export function spatialLayout(graph) {
  if (!graph.nodes.length) return { points: new Map(), radius: 8 };
  const flat = circuitLayout(graph.nodes, graph.edges, graph.target_id, 800, 500, graph.columns);
  const ranks = new Map();
  for (const node of graph.nodes) {
    const x = flat.points.get(node.id)[0];
    if (!ranks.has(x)) ranks.set(x, []);
    ranks.get(x).push(node);
  }
  const ordered = [...ranks.entries()].sort(([a], [b]) => a - b);
  const groups = ordered.map(([, nodes]) => [...nodes].sort((a, b) => (a.turn_index ?? a.anchor?.turn_index ?? -1)
      - (b.turn_index ?? b.anchor?.turn_index ?? -1)
      || (a.position ?? -1) - (b.position ?? -1) || a.id.localeCompare(b.id)));
  // Allocate transverse slots across the entire graph. Allocating them inside
  // each rank alone collapses sparse feature ranks onto the central spine.
  // Transcript order groups nearby context; layer/identity breaks ties.
  const transverse = [...graph.nodes].sort((a, b) =>
    (a.turn_index ?? a.anchor?.turn_index ?? Infinity) - (b.turn_index ?? b.anchor?.turn_index ?? Infinity)
    || (a.position ?? Infinity) - (b.position ?? Infinity)
    || (a.layer ?? -1) - (b.layer ?? -1) || a.id.localeCompare(b.id));
  const slots = new Map(transverse.map((node, index) => [node.id, index]));
  const columns = Math.ceil(Math.sqrt(graph.nodes.length));
  const rows = Math.ceil(graph.nodes.length / columns);
  const points = new Map();
  groups.forEach((group, rank) => {
    group.forEach(node => {
      const i = slots.get(node.id);
      const row = Math.floor(i / columns) - (rows - 1) / 2;
      const column = i % columns - (columns - 1) / 2;
      // Independent row and column coordinates, not z derived from y. The
      // small cross-stagger keeps front and top projections distinguishable.
      points.set(node.id, [(rank - (groups.length - 1) / 2) * 6,
        -row * 7.5 + column * .65,
        column * 7.5 + row * .65]);
    });
  });
  const radius = Math.max(7, ...[...points.values()].map(([x, y, z]) => Math.hypot(x, y, z) + 2));
  return { points, radius };
}

// A representative route, not a newly inferred causal finding. Rank candidate
// walks by the product of each edge's normalized absolute incoming weight.
// Signs and original weights are retained on the original graph edges.
export function traceFlow(graph, { nodeId, edgeIndex = -1, mutedNodes = new Set(), mutedEdges = new Set() } = {}) {
  const allowed = new Set(graph.nodes.filter(node => !mutedNodes.has(node.id)).map(node => node.id));
  const edges = graph.edges.map((edge, index) => ({ ...edge, index })).filter(edge =>
    allowed.has(edge.source_id) && allowed.has(edge.target_id) && !mutedEdges.has(edge.index) && Number.isFinite(edge.weight) && edge.weight !== 0);
  const totals = new Map();
  const outgoing = new Map();
  edges.forEach(edge => {
    totals.set(edge.target_id, (totals.get(edge.target_id) || 0) + Math.abs(edge.weight));
    if (!outgoing.has(edge.source_id)) outgoing.set(edge.source_id, []);
    outgoing.get(edge.source_id).push(edge);
  });
  outgoing.forEach(list => list.sort((a, b) => a.target_id.localeCompare(b.target_id) || a.index - b.index));
  const sources = graph.nodes.filter(node => allowed.has(node.id) && node.kind === "embedding").map(node => node.id).sort();
  const targets = new Set(graph.target_id ? [graph.target_id] : graph.nodes.filter(node => node.kind === "logit").map(node => node.id));
  const forced = edges.find(edge => edge.index === edgeIndex);
  if (edgeIndex >= 0 && !forced) return null;
  const pivot = forced?.source_id ?? nodeId;
  if (pivot != null && !allowed.has(pivot)) return null;
  const walk = (starts, goals, blocked = new Set()) => {
    const distance = new Map(starts.filter(id => allowed.has(id) && !blocked.has(id)).map(id => [id, 0]));
    const previous = new Map();
    const visited = new Set();
    while (true) {
      const candidate = [...distance].filter(([id]) => !visited.has(id)).sort(([a, da], [b, db]) => da - db || a.localeCompare(b))[0];
      if (!candidate) return null;
      const [id, cost] = candidate;
      if (goals.has(id)) {
        const path = [];
        let current = id;
        while (previous.has(current)) { const edge = previous.get(current); path.unshift(edge.index); current = edge.source_id; }
        return { nodes: [current, ...path.map(index => graph.edges[index].target_id)], edges: path };
      }
      visited.add(id);
      for (const edge of outgoing.get(id) ?? []) {
        if (blocked.has(edge.target_id) || visited.has(edge.target_id)) continue;
        const next = cost - Math.log(Math.max(Number.MIN_VALUE, Math.abs(edge.weight) / totals.get(edge.target_id))) + .000001;
        if (next < (distance.get(edge.target_id) ?? Infinity)) { distance.set(edge.target_id, next); previous.set(edge.target_id, edge); }
      }
    }
  };
  if (pivot == null) return walk(sources, targets);
  const before = walk(sources, new Set([pivot]), new Set(forced ? [forced.target_id] : []));
  if (!before) return null;
  const after = walk([forced?.target_id ?? pivot], targets, new Set(before.nodes.slice(0, forced ? undefined : -1)));
  if (!after) return null;
  return { nodes: [...before.nodes, ...after.nodes.slice(forced ? 0 : 1)],
    edges: [...before.edges, ...(forced ? [forced.index] : []), ...after.edges] };
}

export function nodeCaption(node) {
  if (node.caption) return node.caption; // callers with their own wording (the context debugger)
  if (node.kind === "logit") return node.token_text?.trim() || "Answer";
  if (node.kind === "feature") return `Feature ${node.feature_index ?? "?"}`;
  if (node.kind === "error") return "Reconstruction error";
  return node.token_text?.trim() || (node.position != null ? `Input ${node.position}` : "Input token");
}
