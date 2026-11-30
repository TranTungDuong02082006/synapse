import assert from "node:assert/strict";
import test from "node:test";
import { buildAttributionGraph } from "../analyze-graph.mjs";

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
