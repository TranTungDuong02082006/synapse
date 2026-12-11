import assert from "node:assert/strict";
import { test } from "node:test";
import {
  comparisonPair, contextFor, decodeTrySession, encodeTrySession, forkThread, graphCase, signalChanges, transcriptThread,
} from "../try-model.mjs";
import { caseGraph } from "../ctx-scene.mjs";
import { parseTranscript } from "../transcript.mjs";

const thread = [
  { id: 1, prompt: "First", reply: "One" },
  { id: 2, prompt: "Second", reply: "Two" },
  { id: 3, prompt: "Third", reply: "Three" },
];

test("editing an earlier prompt keeps its identity and regenerates the suffix", () => {
  const run = forkThread(thread, { index: 1, insert: false }, "Revision");
  assert.deepEqual(run, [thread[0], { id: 2, prompt: "Revision" }, { id: 3, prompt: "Third" }]);
  assert.deepEqual(contextFor(run, 1), [
    { role: "user", content: "First" }, { role: "assistant", content: "One" }, { role: "user", content: "Revision" },
  ]);
  assert.equal(thread[1].reply, "Two");
});

test("inserting before the first prompt, between prompts, and after the last prompt creates a branch", () => {
  for (const index of [0, 1, thread.length]) {
    const run = forkThread(thread, { index, insert: true, id: 4 }, "Inserted");
    assert.deepEqual(run.slice(0, index), thread.slice(0, index));
    assert.deepEqual(run[index], { id: 4, prompt: "Inserted" });
    assert.deepEqual(run.slice(index + 1), thread.slice(index).map(({ id, prompt }) => ({ id, prompt })));
  }
});

test("graph changes follow the same prompt identity when a new turn shifts its index", () => {
  const feature = (support, index = 6) => ({ support, index, layer: 2 });
  const turn = (idx, features) => ({ idx, role: "user", text: "Prompt", features });
  const before = graphCase({ target: "Monday", influence_turns: [turn(2, [feature(.2), feature(.1, 7)])] }, thread);
  const inserted = forkThread(thread, { index: 0, insert: true, id: 4 }, "Inserted");
  const after = graphCase({ target: "Monday", influence_turns: [turn(0, [feature(.3, 9)]), turn(4, [feature(.2)])] }, inserted);
  const changes = signalChanges(before, after);
  assert.deepEqual(changes.map(({ index, before: old, after: next }) => [index, old, next]), [
    [9, undefined, .3], [7, .1, undefined],
  ]);
  assert.equal(caseGraph(after).graph.edges.length, 4);
});

test("comparison pairs the selected reply by prompt identity after an insertion", () => {
  const variant = [{ id: 4, reply: "Inserted" }, ...thread];
  assert.deepEqual(comparisonPair(thread, variant, 1), { original: 0, variant: 1, matched: true });
  assert.deepEqual(comparisonPair(thread, variant, 2), { original: 1, variant: 2, matched: true });
});

test("comparison uses the latest completed replies when the selection has no counterpart", () => {
  const variant = [...thread, { id: 4, reply: "Appended" }, { id: 5, prompt: "Draft" }];
  assert.deepEqual(comparisonPair(thread, variant, 4), { original: 2, variant: 3, matched: false });
  assert.equal(comparisonPair(thread, undefined, 1), null);
  assert.equal(comparisonPair(thread, [{ id: 1, prompt: "Draft" }], 1), null);
});

test("a resumed session retains the graph, variant and shared prompt identity", () => {
  const variant = forkThread(thread, { index: 1, insert: false }, "Revision");
  variant[1].reply = "Revised reply";
  const result = { target: "Two", probability: .7, replyId: 2, graph: { turns: [] } };
  const state = {
    chatId: "a".repeat(32), serial: 3, original: thread, variant, active: "variant", analysisOpen: true,
    selected: { variant: { id: 2, index: 0, tokens: ["Revised"] } },
    traces: { original: result },
    comparison: { before: result, after: { ...result, probability: .2 }, pair: { original: 1, variant: 1 } },
    explanations: { original: "A trace explanation." },
  };
  const resumed = decodeTrySession(encodeTrySession(state));
  assert.deepEqual(resumed, state);
  assert.equal(resumed.variant[0], resumed.original[0]);
  assert.notEqual(resumed.variant[1], resumed.original[1]);
});

test("an empty saved chat stays empty and malformed snapshots are ignored", () => {
  const empty = {
    chatId: "b".repeat(32), serial: 0, original: [], active: "original", selected: {}, traces: {}, explanations: {},
  };
  assert.deepEqual(decodeTrySession(encodeTrySession(empty)), empty);
  assert.equal(decodeTrySession("broken JSON"), null);
  const broken = { ...JSON.parse(encodeTrySession(empty)), sharedPrefix: 2 };
  assert.equal(decodeTrySession(JSON.stringify(broken)), null);
});

test("imports a complete reply or a draft ending with a user turn and rejects invalid roles", () => {
  let id = 0;
  const turns = [{ role: "user", text: "First" }, { role: "assistant", text: "One" }, { role: "user", text: "Next" }];
  assert.deepEqual(transcriptThread(turns, () => ++id), [thread[0], { id: 2, prompt: "Next" }]);
  const withSystem = parseTranscript(JSON.stringify([{ role: "system", content: "Context" }, ...turns]), { omitSystem: false });
  assert.throws(() => transcriptThread(withSystem, () => ++id), /system message/);
});

test("shared density control distinguishes repeated feature occurrences", () => {
  const graph = caseGraph({ reply: "Monday", turns: [
    { idx: 0, text: "Prompt", group: "other", features: [
      { layer: 1, index: 2, support: .5 }, { layer: 1, index: 2, support: .25 },
    ] },
  ] }, { limit: 1 });
  assert.equal(graph.graph.nodes.filter(({ kind }) => kind === "feature").length, graph.shown);
});
