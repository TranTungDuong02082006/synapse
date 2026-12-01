// Assign nodes to columns by their longest displayed route to the target.
function circuitColumns(nodes, edges, target) {
  const parents = new Map(nodes.map((node) => [node.id, []]));
  const outdegree = new Map(nodes.map((node) => [node.id, 0]));
  for (const edge of edges) {
    parents.get(edge.target_id)?.push(edge.source_id);
    outdegree.set(edge.source_id, (outdegree.get(edge.source_id) || 0) + 1);
  }
  const distance = new Map([[target, 0]]);
  const queue = [target];
  for (let index = 0; index < queue.length; index++) {
    const child = queue[index];
    for (const parent of parents.get(child) || []) {
      distance.set(parent, Math.max(distance.get(parent) || 0, distance.get(child) + 1));
      outdegree.set(parent, outdegree.get(parent) - 1);
      if (outdegree.get(parent) === 0) queue.push(parent);
    }
  }
  const maxDepth = Math.max(1, ...distance.values());
  const columns = Array.from({ length: maxDepth + 1 }, () => []);
  for (const node of nodes) {
    const column = node.kind === "embedding" ? 0 : maxDepth - (distance.get(node.id) || 0);
    columns[column].push(node);
  }
  return columns;
}

export function circuitLayout(nodes, edges, target, width, height, pathColumns) {
  const columns = pathColumns ?? circuitColumns(nodes, edges, target);
  const rows = Math.max(...columns.map((column) => column.length));
  const worldWidth = Math.max(width, columns.length * 112 + 24);
  const worldHeight = Math.max(height, rows * 56 + 36);
  const fitScale = Math.min(1, width / worldWidth, height / worldHeight);
  const laneWidth = (worldWidth - 24) / columns.length;
  const nodeWidth = Math.min(132, laneWidth - 10);
  const points = new Map();
  columns.forEach((column, lane) => {
    const group = [...column].sort((a, b) => (a.turn_index ?? Infinity) - (b.turn_index ?? Infinity)
      || (a.layer ?? -1) - (b.layer ?? -1) || a.id.localeCompare(b.id));
    group.forEach((node, index) => {
      points.set(node.id, [12 + (lane + .5) * laneWidth, worldHeight * (index + 1) / (group.length + 1)]);
    });
  });
  return { points, nodeWidth, rows, worldWidth, worldHeight, fitScale };
}
