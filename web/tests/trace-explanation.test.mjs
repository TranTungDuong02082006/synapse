import assert from "node:assert/strict";
import test from "node:test";
import { describeTraceNode, traceNodeName, traceRelationship, traceTechnicalDetails } from "../trace-explanation.mjs";

const word = { id: "n3148", kind: "embedding", position: 6, token_id: 2258, token_text: " color",
  anchor: { phrase: "My favorite color is purple." } };
const feature = { id: "n13", kind: "feature", feature_index: 1711,
  anchor: { phrase: "What is my current favorite color?" } };
const answer = { id: "n3253", kind: "logit", token_text: "Purple" };

test("uses conversation words and direction in node and relationship explanations", () => {
  assert.equal(traceNodeName(word), "“color”");
  assert.equal(traceNodeName(feature), "Internal signal near “What is my current favorite color?”");
  const relationship = traceRelationship(feature, answer, -5.659158229827881);
  assert.match(relationship, /lowers the score for “Purple” in this trace/);
  assert.doesNotMatch(relationship, /1711|5\.66|Edge \d/);
  const details = traceTechnicalDetails({ kind: "edge", source: feature, target: answer, weight: -5.659158229827881 });
  assert.ok(details.includes("Local contribution weight: -5.65916"));
});

test("uses measured connections for an unnamed feature and explains the remaining signal", () => {
  const inputs = [
    { source: word, target: feature, weight: 2 },
    { source: { ...word, token_text: "What", anchor: { phrase: "What is my" } }, target: feature, weight: -1 },
  ];
  const description = describeTraceNode(feature, inputs, [{ source: feature, target: answer, weight: 1 }]);
  assert.match(description.text, /meaning has not been verified/);
  assert.match(description.relationships[0], /“color” in “My favorite color is purple\.” adds to/);
  assert.match(description.relationships[1], /“What” in “What is my” subtracts from/);
  assert.match(description.relationships[2], /raises the score for “Purple”/);
  assert.match(describeTraceNode({ kind: "error" }, [], []).text, /could not be reconstructed/);
});

test("keeps real numbers in a conversation while hiding model indices", () => {
  const address = { kind: "embedding", token_text: "42", anchor: { phrase: "42 Market Street" }, position: 9 };
  const relationship = traceRelationship(address, answer, 1);
  assert.match(relationship, /“42” in “42 Market Street”/);
  assert.doesNotMatch(relationship, /position|token 9/);
});
