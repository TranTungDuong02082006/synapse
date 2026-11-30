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

export function circuitTurnBranch({ nodes, edges, target_id: target }, turnIndex) {
  const incoming = new Map();
  const outgoing = new Map();
  for (const edge of edges) {
    if (!incoming.has(edge.target_id)) incoming.set(edge.target_id, []);
    if (!outgoing.has(edge.source_id)) outgoing.set(edge.source_id, []);
    incoming.get(edge.target_id).push(edge);
    outgoing.get(edge.source_id).push(edge);
  }
  const upstream = new Set([target]);
  const parents = [target];
  for (const node of parents) {
    for (const edge of incoming.get(node) ?? []) {
      if (upstream.has(edge.source_id)) continue;
      upstream.add(edge.source_id);
      parents.push(edge.source_id);
    }
  }

  const queue = nodes.filter((node) => node.kind === "embedding"
    && node.turn_index === turnIndex && upstream.has(node.id)).map((node) => node.id);
  const branchNodes = new Set(queue);
  const branchEdges = new Set();
  for (const node of queue) {
    for (const edge of outgoing.get(node) ?? []) {
      if (!upstream.has(edge.target_id)) continue;
      branchEdges.add(edge.id);
      if (branchNodes.has(edge.target_id)) continue;
      branchNodes.add(edge.target_id);
      queue.push(edge.target_id);
    }
  }
  return { nodes: branchNodes, edges: branchEdges };
}
