import assert from "node:assert/strict";
import test from "node:test";
import { buildAttributionGraph, circuitTurnBranch } from "../analyze-graph.mjs";

function path(id, turn, graphIds) {
  return {
    id, turn_index: turn,
    nodes: graphIds.map((graphId, index) => ({
      id: `${id}-node-${index}`, graph_node_id: graphId,
      kind: index === graphIds.length - 1 ? "logit" : index ? "feature" : "embedding",
      label: index === graphIds.length - 1 ? "Answer" : index ? "Same feature label" : graphId,
    })),
    edges: graphIds.slice(1).map((_, index) => ({ id: `${id}-edge-${index}`, weight: index ? 2 : -1 })),
  };
}

test("measured paths converge at shared nodes and retain both turns and signed relationships", () => {
  const graph = buildAttributionGraph([
    path("first", 0, ["a", "shared", "answer"]),
    path("second", 2, ["b", "separate", "shared", "answer"]),
  ]);
  assert.deepEqual(graph.columns.map((column) => column.map((node) => node.key)), [
    ["b"], ["a", "separate"], ["shared"], ["answer"],
  ]);
  assert.deepEqual(graph.edges.map(({ source, target, weight }) => [source, target, weight]), [
    ["a", "shared", -1], ["shared", "answer", 2],
    ["b", "separate", -1], ["separate", "shared", 2],
  ]);
  assert.deepEqual(graph.edges[1].evidence.map(({ turnIndex }) => turnIndex), [0, 2]);
  assert.equal(graph.columns[2][0].evidence.length, 2);
});

test("older paths share the target without conflating similarly labeled features", () => {
  const paths = [path("a", 0, ["first", "feature1", "target"]), path("b", 1, ["second", "feature2", "target"])];
  for (const path of paths) for (const node of path.nodes) delete node.graph_node_id;
  assert.deepEqual(buildAttributionGraph(paths).columns.map((column) => column.length), [2, 2, 1]);
});

test("turn filters preserve shared downstream edges and exclude disconnected inputs", () => {
  const nodes = [
    { id: "old", kind: "embedding", turn_index: 0 },
    { id: "new", kind: "embedding", turn_index: 2 },
    { id: "feature", kind: "feature", turn_index: 1 },
    { id: "answer", kind: "logit" },
    { id: "dead", kind: "embedding", turn_index: 0 },
    { id: "detour", kind: "feature", turn_index: 0 },
  ];
  const edges = [
    ["old-edge", "old", "feature"],
    ["new-edge", "new", "feature"],
    ["shared-edge", "feature", "answer"],
    ["dead-edge", "dead", "detour"],
    ["detour-edge", "old", "detour"],
  ].map(([id, source_id, target_id]) => ({ id, source_id, target_id }));
  const circuit = { nodes, edges, target_id: "answer" };
  assert.deepEqual([...circuitTurnBranch(circuit, 0).nodes], ["old", "feature", "answer"]);
  assert.deepEqual([...circuitTurnBranch(circuit, 0).edges], ["old-edge", "shared-edge"]);
  assert.deepEqual([...circuitTurnBranch(circuit, 2).edges], ["new-edge", "shared-edge"]);
  assert.equal(circuitTurnBranch(circuit, 1).edges.size, 0);
});
