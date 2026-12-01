import assert from "node:assert/strict";
import test from "node:test";
import { spatialLayout, traceFlow } from "../spatial-layout.mjs";

const graph = {
  target_id: "answer",
  nodes: [
    { id: "old", kind: "embedding", turn_index: 0 }, { id: "new", kind: "embedding", turn_index: 2 },
    { id: "shared", kind: "feature" }, { id: "branch", kind: "feature" },
    { id: "dead", kind: "feature" }, { id: "answer", kind: "logit" },
  ],
  edges: [
    { source_id: "old", target_id: "shared", weight: -.8 },
    { source_id: "new", target_id: "shared", weight: .2 },
    { source_id: "shared", target_id: "answer", weight: .6 },
    { source_id: "new", target_id: "branch", weight: .4 },
    { source_id: "branch", target_id: "answer", weight: .4 },
    { source_id: "old", target_id: "dead", weight: 100 },
  ],
};

test("representative flow follows real directed edges through the selection without changing signed weights", () => {
  const before = structuredClone(graph);
  const route = traceFlow(graph, { nodeId: "shared" });
  assert.deepEqual(route, { nodes: ["old", "shared", "answer"], edges: [0, 2] });
  for (const [i, edgeIndex] of route.edges.entries()) {
    assert.equal(graph.edges[edgeIndex].source_id, route.nodes[i]);
    assert.equal(graph.edges[edgeIndex].target_id, route.nodes[i + 1]);
  }
  assert.equal(graph.edges[route.edges[0]].weight, -.8);
  assert.deepEqual(graph, before);
});

test("hovering an edge forces that exact edge, while filters forbid excluded paths", () => {
  assert.deepEqual(traceFlow(graph, { edgeIndex: 1 }), { nodes: ["new", "shared", "answer"], edges: [1, 2] });
  assert.deepEqual(traceFlow(graph, { nodeId: "shared", mutedNodes: new Set(["old"]), mutedEdges: new Set([0, 5]) }),
    { nodes: ["new", "shared", "answer"], edges: [1, 2] });
  assert.equal(traceFlow(graph, { edgeIndex: 1, mutedEdges: new Set([1]) }), null);
  assert.equal(traceFlow(graph, { nodeId: "dead" }), null);
  assert.equal(traceFlow(graph, { nodeId: "shared", mutedEdges: new Set([2]) }), null);
});

test("cycles, missing inputs and zero weights cannot fabricate a complete flow", () => {
  const cyclic = { ...graph, edges: [...graph.edges, { source_id: "shared", target_id: "old", weight: 4 }] };
  const route = traceFlow(cyclic, { nodeId: "shared" });
  assert.equal(route.nodes.length, new Set(route.nodes).size);
  assert.equal(traceFlow(cyclic, { edgeIndex: 6 }), null);
  assert.equal(traceFlow({ nodes: graph.nodes.filter(node => node.kind !== "embedding"), edges: [] }), null);
  assert.equal(traceFlow({ ...graph, edges: graph.edges.map(edge => ({ ...edge, weight: 0 })) }), null);
});

test("path views without target_id use the actual logit and the layout has no overlapping flat projections", () => {
  const { target_id, ...pathGraph } = graph;
  assert.equal(traceFlow(pathGraph).nodes.at(-1), target_id);
  const inputs = Array.from({ length: 120 }, (_, i) => ({ id: String(i), kind: "embedding" }));
  const layout = spatialLayout({ nodes: inputs, edges: [], columns: [inputs] });
  assert.equal(new Set([...layout.points.values()].map(([x, y]) => `${x},${y}`)).size, inputs.length);
});
