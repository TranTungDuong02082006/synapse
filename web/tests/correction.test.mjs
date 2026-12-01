import assert from "node:assert/strict";
import test from "node:test";
import { buildConversation, comparison, distinctValues, inspectReply } from "../correction-model.mjs";

test("a user's own before and after replies identify which value stuck", () => {
  const before = inspectReply("Monday.", "Monday", "Thursday");
  const stale = inspectReply("Monday.", "Thursday", "Monday");
  const revised = inspectReply("Thursday.", "Thursday", "Monday");
  assert.equal(before.state, "expected");
  assert.equal(stale.state, "alternative");
  assert.match(comparison(before, stale).title, /repeats the original/);
  assert.match(comparison(before, revised).title, /changes to the updated/);
});

test("a mention or negation stays separate from an exact reply", () => {
  const result = inspectReply("Not Monday. It is Thursday.", "Thursday", "Monday");
  assert.equal(result.state, "both");
  assert.deepEqual(result.matches.map((match) => match.text), ["Monday", "Thursday"]);
  assert.equal(inspectReply("Not Thursday.", "Thursday", "Monday").state, "mentions_expected");
});

test("matches respect boundaries, escaped punctuation, and Unicode", () => {
  assert.equal(inspectReply("X12", "12", "21").state, "none");
  assert.equal(inspectReply("I found v1.2.3 instead", "v1.2.3", "v1.2.4").state, "mentions_expected");
  assert.equal(inspectReply("THỨ NĂM", "thứ năm", "thứ ba").state, "expected");
  assert.equal(inspectReply("Tuesday morning", "Tuesday morning", "Tuesday").state, "expected");
  assert.equal(distinctValues("thứ  năm", "THỨ NĂM"), false);
});

test("the revised prompt reuses the first question and preserves the prior reply", () => {
  const values = { subject: "dispatch", original: "3 May", revised: "8 May", question: "When is dispatch?", correction: "" };
  const [first] = buildConversation(values);
  const turns = buildConversation(values, "3 May");
  assert.deepEqual(turns.map((turn) => turn.role), ["user", "assistant", "user"]);
  assert.deepEqual(turns[0], first);
  assert.equal(turns[1].content, "3 May");
  assert.match(turns[2].content, /use 8 May instead of 3 May/);
  assert.ok(turns[2].content.endsWith(values.question));
  assert.ok(buildConversation({ ...values, correction: "Use the date from the updated schedule." }, "3 May")[2].content
    .startsWith("Use the date from the updated schedule."));
});
