export function buildAttributionGraph(paths) {
  const nodes = new Map();
  const edges = new Map();
  for (const { id, turn_index: turnIndex, nodes: steps, edges: links } of paths) {
    const keys = steps.map((step) => step.graph_node_id ?? (step.kind === "logit" ? "answer" : step.id));
    steps.forEach((step, index) => {
      const key = keys[index];
      if (!nodes.has(key)) nodes.set(key, { key, label: step.label, kind: step.kind, evidence: [] });
      nodes.get(key).evidence.push({ id: step.id, pathId: id, turnIndex });
    });
    links.forEach((link, index) => {
      const source = keys[index];
      const target = keys[index + 1];
      const key = JSON.stringify([source, target]);
      if (!edges.has(key)) edges.set(key, { source, target, weight: link.weight, evidence: [] });
      edges.get(key).evidence.push({ id: link.id, pathId: id, turnIndex });
    });
  }

  const parents = new Map([...nodes.keys()].map((key) => [key, []]));
  const remaining = new Map([...nodes.keys()].map((key) => [key, 0]));
  for (const { source, target } of edges.values()) {
    parents.get(target).push(source);
    remaining.set(source, remaining.get(source) + 1);
  }

  // Place nodes by longest distance to the answer so edges point toward it.
  const ranks = new Map([...nodes.keys()].map((key) => [key, 0]));
  const queue = [...nodes.keys()].filter((key) => remaining.get(key) === 0);
  for (const target of queue) {
    for (const source of parents.get(target)) {
      ranks.set(source, Math.max(ranks.get(source), ranks.get(target) + 1));
      remaining.set(source, remaining.get(source) - 1);
      if (remaining.get(source) === 0) queue.push(source);
    }
  }
  const columns = [];
  for (const node of nodes.values()) {
    const rank = ranks.get(node.key);
    (columns[rank] ??= []).push(node);
  }
  return { columns: columns.reverse(), edges: [...edges.values()] };
}
