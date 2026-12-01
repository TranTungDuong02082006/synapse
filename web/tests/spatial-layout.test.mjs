import assert from "node:assert/strict";
import test from "node:test";
import { spatialLayout, nodeCaption } from "../spatial-layout.mjs";

test("3D placement preserves causal ranks and every measured node without mutating evidence", () => {
  const graph = {
    target_id: "answer",
    nodes: [{ id: "a", kind: "embedding", turn_index: 0 }, { id: "b", kind: "embedding", turn_index: 2 },
      { id: "feature", kind: "feature", layer: 3 }, { id: "answer", kind: "logit" }],
    edges: [{ source_id: "a", target_id: "feature", weight: -.3 }, { source_id: "b", target_id: "feature", weight: .8 },
      { source_id: "feature", target_id: "answer", weight: .1 }],
  };
  const before = structuredClone(graph);
  const layout = spatialLayout(graph);
  assert.equal(layout.points.size, graph.nodes.length);
  for (const edge of graph.edges) assert.ok(layout.points.get(edge.source_id)[0] < layout.points.get(edge.target_id)[0]);
  assert.notDeepEqual(layout.points.get("a"), layout.points.get("b"));
  assert.deepEqual(graph, before);
  assert.deepEqual(layout, spatialLayout({ ...graph, nodes: [...graph.nodes].reverse() }));
});

test("dense ranks have distinct finite coordinates and preserve supplied path columns", () => {
  const inputs = Array.from({ length: 120 }, (_, i) => ({ id: `input-${i}`, kind: "embedding", turn_index: i % 8 }));
  const answer = { id: "answer", kind: "logit" };
  const graph = { nodes: [...inputs, answer], edges: [], columns: [inputs, [answer]] };
  const { points, radius } = spatialLayout(graph);
  assert.equal(new Set([...points.values()].map(JSON.stringify)).size, 121);
  assert.ok([...points.values()].flat().every(Number.isFinite));
  for (const node of inputs) assert.ok(points.get(node.id)[0] < points.get("answer")[0]);
  assert.ok(radius > 0 && Number.isFinite(radius));
});

test("empty graphs and captions do not fabricate semantic feature names", () => {
  assert.equal(spatialLayout({ nodes: [], edges: [] }).points.size, 0);
  assert.equal(nodeCaption({ kind: "feature", feature_index: 4532 }), "Feature 4532");
  assert.equal(nodeCaption({ kind: "logit", token_text: " Purple " }), "Purple");
  assert.equal(nodeCaption({ kind: "embedding", token_text: " blue" }), "blue");
  assert.equal(nodeCaption({ kind: "error" }), "Reconstruction error");
});

test("ordinary ranks spread across depth so nodes remain distinct from above", () => {
  const inputs = Array.from({ length: 10 }, (_, i) => ({ id: `input-${i}`, kind: "embedding" }));
  const features = inputs.map((node, i) => ({ id: `feature-${i}`, kind: "feature" }));
  const answer = { id: "answer", kind: "logit" };
  const graph = { nodes: [...inputs, ...features, answer], edges: [], columns: [inputs, features, [answer]] };
  const { points } = spatialLayout(graph);
  const inputDepths = inputs.map(node => points.get(node.id)[2]);
  assert.ok(Math.max(...inputDepths) - Math.min(...inputDepths) >= 20);
  assert.equal(new Set([...points.values()].map(([x, , z]) => `${x},${z}`)).size, graph.nodes.length);
});

test("a causal column occupies an area in height/depth, not a rotated line", () => {
  const nodes = Array.from({ length: 16 }, (_, i) => ({ id: `node-${i}`, kind: "feature" }));
  const { points } = spatialLayout({ nodes, edges: [], columns: [nodes] });
  const coordinates = [...points.values()];
  const meanY = coordinates.reduce((sum, [, y]) => sum + y, 0) / nodes.length;
  const meanZ = coordinates.reduce((sum, [, , z]) => sum + z, 0) / nodes.length;
  let yy = 0, zz = 0, yz = 0;
  for (const [, y, z] of coordinates) {
    yy += (y - meanY) ** 2;
    zz += (z - meanZ) ** 2;
    yz += (y - meanY) * (z - meanZ);
  }
  // A tilted plane running along x has a line as its yz cross-section:
  // its correlation approaches +/-1 and this area measure approaches zero.
  assert.ok(1 - yz ** 2 / (yy * zz) > .8);
  assert.ok(Math.max(...coordinates.map(([, y]) => y)) - Math.min(...coordinates.map(([, y]) => y)) > 20);
  assert.ok(Math.max(...coordinates.map(([, , z]) => z)) - Math.min(...coordinates.map(([, , z]) => z)) > 20);
});

test("sparse internal ranks do not collapse into a central spine", () => {
  const nodes = Array.from({ length: 16 }, (_, i) => ({ id: `feature-${i}`, kind: "feature", layer: i }));
  const { points } = spatialLayout({ nodes, edges: [], columns: nodes.map(node => [node]) });
  const ys = [...points.values()].map(([, y]) => y);
  const zs = [...points.values()].map(([, , z]) => z);
  assert.ok(Math.max(...ys) - Math.min(...ys) > 20);
  assert.ok(Math.max(...zs) - Math.min(...zs) > 20);
  assert.equal(new Set([...points.values()].map(([, y, z]) => `${y},${z}`)).size, nodes.length);
});
