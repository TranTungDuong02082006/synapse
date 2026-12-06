import assert from "node:assert/strict";
import test from "node:test";
import { parseTranscript, toTranscript } from "../transcript.mjs";

test("reads User/Assistant lines and joins wrapped lines", () => {
  const turns = parseTranscript("User: Book it for Sunday.\nAssistant: Done,\n  Sunday it is.\nHuman: Make it Monday.");
  assert.deepEqual(turns, [
    { role: "user", text: "Book it for Sunday." },
    { role: "assistant", text: "Done, Sunday it is." },
    { role: "user", text: "Make it Monday." },
  ]);
});

test("reads chat-style JSON, skips system turns and handles content parts", () => {
  const turns = parseTranscript(JSON.stringify([
    { role: "system", content: "Be brief." },
    { role: "user", content: "Hi" },
    { role: "assistant", content: [{ type: "text", text: "Hello" }, { type: "text", text: "there" }] },
  ]));
  assert.deepEqual(turns, [{ role: "user", text: "Hi" }, { role: "assistant", text: "Hello there" }]);
});

test("round-trips through the transcript form", () => {
  const turns = [{ role: "user", text: "a" }, { role: "assistant", text: "b" }];
  assert.deepEqual(parseTranscript(toTranscript(turns)), turns);
});

test("explains what is wrong with unusable input", () => {
  assert.throws(() => parseTranscript("   "), /Paste a conversation/);
  assert.throws(() => parseTranscript("hello there"), /User:/);
  assert.throws(() => parseTranscript("[{broken"), /JSON/);
});
