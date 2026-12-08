import assert from "node:assert/strict";
import test from "node:test";
import { caseGraph, rankSignals, signalCount, describeNode } from "../ctx-scene.mjs";

const feature = (layer, index, support) => ({ key: `L${layer}F${index}`, layer, index, support }); // the API's shape
function bigCase() {
  const turns = Array.from({ length: 16 }, (_, idx) => ({
    idx, role: idx % 2 ? "assistant" : "user", group: idx === 8 ? "correction" : "other", text: `turn ${idx}`,
    features: Array.from({ length: 8 }, (_, j) => feature(5 + j, idx * 10 + j, (idx % 3 ? 1 : -1) * (1 - j * 0.1) / (1 + idx))),
  }));
  turns.push({ idx: 16, role: "user", group: "question", text: "Which?" });
  return { id: "c", chosen: "old", old: "A", new: "B", reply: "A", turns };
}

test("with no limit every measured signal is drawn, with a few it is only the strongest ones", () => {
  const c = bigCase();
  const all = caseGraph(c), few = caseGraph(c, { limit: 5 });
  assert.equal(all.graph.nodes.filter((n) => n.kind === "feature").length, all.total);
  assert.equal(few.graph.nodes.filter((n) => n.kind === "feature").length, 5);
  assert.equal(signalCount(c), all.total);
  const weights = (g) => g.graph.edges.filter((e) => e.target_id === "answer").map((e) => Math.abs(e.weight));
  assert.ok(Math.min(...weights(few)) >= Math.max(...weights(all).sort((a, b) => a - b).slice(0, all.total - 5)), "the few are the strongest");
  assert.ok(all.graph.nodes.filter((n) => n.kind === "embedding").length === 16, "all signals: the whole conversation");
  assert.ok(few.graph.nodes.filter((n) => n.kind === "embedding").length < 16, "a few: only the turns they sit in");
});

test("every node carries its share of the strongest signal, for sizing", () => {
  const { graph } = caseGraph(bigCase());
  assert.ok(graph.nodes.every((n) => n.influence >= 0 && n.influence <= 1));
  assert.equal(Math.max(...graph.nodes.filter((n) => n.kind === "feature").map((n) => n.influence)), 1);
});

test("the graph is turns -> signals -> one answer, with signed weights and no stray nodes", () => {
  const { graph, meta } = caseGraph(bigCase());
  const ids = new Set(graph.nodes.map((n) => n.id));
  assert.equal(graph.target_id, "answer");
  assert.equal(graph.nodes.filter((n) => n.kind === "logit").length, 1);
  assert.equal(graph.nodes.filter((n) => n.kind === "embedding").length, 16); // the question is not scored
  assert.ok(graph.edges.every((e) => ids.has(e.source_id) && ids.has(e.target_id) && e.weight !== 0));
  for (const n of graph.nodes.filter((x) => x.kind === "feature")) {
    const into = graph.edges.filter((e) => e.target_id === n.id), out = graph.edges.filter((e) => e.source_id === n.id);
    assert.equal(into.length, 1); assert.equal(out.length, 1); assert.equal(out[0].target_id, "answer");
    assert.equal(Math.sign(into[0].weight), Math.sign(out[0].weight));
  }
  assert.equal(meta.size, graph.nodes.length);
});

test("nodes are described in plain words", () => {
  const c = bigCase();
  const { meta } = caseGraph(c);
  assert.match(describeNode(meta.get("answer"), c).text, /changed it to “B”/);
  assert.equal(describeNode(meta.get("t8"), c).title, "Turn 9 · user");
  const signal = [...meta.entries()].find(([, v]) => v.type === "signal")[1];
  assert.match(describeNode(signal, c).text, /pushes (toward|against) the answer/);
});

test("columns run the turns in order, then signals from shallow to deep layers, then the answer, with every node once", () => {
  const { graph } = caseGraph(bigCase());
  const ids = graph.columns.flat().map((n) => n.id);
  assert.equal(ids.length, graph.nodes.length);
  assert.equal(new Set(ids).size, graph.nodes.length);
  const kinds = graph.columns.map((column) => new Set(column.map((n) => n.kind)));
  assert.ok(kinds.every((k) => k.size === 1), "no column mixes turns, signals and the answer");
  const firstSignal = kinds.findIndex((k) => k.has("feature")), answer = kinds.findIndex((k) => k.has("logit"));
  assert.ok(kinds.slice(0, firstSignal).every((k) => k.has("embedding")) && firstSignal >= 3, "turns spread over several columns");
  assert.equal(answer, graph.columns.length - 1);
  const turnOrder = graph.columns.slice(0, firstSignal).flat().map((n) => n.turn_index);
  assert.deepEqual(turnOrder, [...turnOrder].sort((a, b) => a - b));
  graph.columns.slice(firstSignal, answer).reduce((previousDeepest, column) => {
    assert.ok(Math.min(...column.map((n) => n.layer)) >= previousDeepest, "a later column never holds a shallower layer");
    return Math.max(...column.map((n) => n.layer));
  }, -1);
});
test("several signals on the same layer of one turn are all kept, not merged", () => {
  const turns = [{ idx: 0, role: "user", group: "other", text: "a", features: [feature(0, 1, 0.9), feature(0, 2, 0.8), feature(0, 3, 0.7), feature(0, 4, 0.6)] }];
  assert.equal(rankSignals(turns).ranked.length, 4);
  const { graph } = caseGraph({ chosen: "old", old: "A", new: "B", reply: "A", turns: [...turns, { idx: 1, role: "user", group: "question", text: "?" }] });
  assert.equal(graph.nodes.filter((n) => n.kind === "feature").length, 4);
});
