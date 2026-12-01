import assert from "node:assert/strict";
import test from "node:test";
import { circuitLayout } from "../circuit-layout.mjs";

test("converging input branches stay distinct and arrows point toward the target", () => {
  const nodes = [{ id: "answer" }, { id: "merge" }, { id: "old", turn_index: 0 }, { id: "new", turn_index: 2 }];
  const edges = [
    { source_id: "old", target_id: "merge" }, { source_id: "new", target_id: "merge" },
    { source_id: "merge", target_id: "answer" }, { source_id: "old", target_id: "answer" },
  ];
  const { points, rows } = circuitLayout(nodes, edges, "answer", 700, 400);
  assert.equal(points.get("old")[0], points.get("new")[0]);
  assert.notEqual(points.get("old")[1], points.get("new")[1]);
  assert.equal(rows, 2);
  for (const edge of edges) assert.ok(points.get(edge.source_id)[0] < points.get(edge.target_id)[0]);
});

test("a narrow viewport fits the same ranked columns without overlapping nodes", () => {
  const nodes = [{ id: "input" }, { id: "feature" }, { id: "answer" }];
  const edges = [{ source_id: "input", target_id: "feature" }, { source_id: "feature", target_id: "answer" }];
  const columns = nodes.map((node) => [node]);
  const layout = circuitLayout(nodes, edges, "answer", 260, 300, columns);

  assert.ok(layout.fitScale < 1);
  for (const node of nodes) {
    const [x] = layout.points.get(node.id);
    const center = 130 + (x - layout.worldWidth / 2) * layout.fitScale;
    const half = layout.nodeWidth * layout.fitScale / 2;
    assert.ok(center - half >= 0 && center + half <= 260);
  }
  const spacing = layout.points.get("feature")[0] - layout.points.get("input")[0];
  assert.ok(spacing > layout.nodeWidth);
});
