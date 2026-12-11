export const MAX_PROMPTS = 8;

export function encodeTrySession(state) {
  // Comparing unchanged replies relies on the two threads sharing those entries.
  let sharedPrefix = 0;
  while (sharedPrefix < state.original.length && state.original[sharedPrefix] === state.variant?.[sharedPrefix]) {
    sharedPrefix++;
  }
  return JSON.stringify({ ...state, sharedPrefix, variant: state.variant?.slice(sharedPrefix) });
}

export function decodeTrySession(encoded) {
  try {
    const { sharedPrefix, ...state } = JSON.parse(encoded);
    if (!/^[0-9a-f]{32}$/.test(state.chatId) || !Array.isArray(state.original)
      || !Number.isSafeInteger(state.serial) || !Number.isInteger(sharedPrefix)
      || sharedPrefix < 0 || sharedPrefix > state.original.length
      || (state.variant !== undefined && !Array.isArray(state.variant))
      || !state.selected || !state.traces || !state.explanations) return null;
    if (state.variant) state.variant = [...state.original.slice(0, sharedPrefix), ...state.variant];
    state.active = state.variant && state.active === "variant" ? "variant" : "original";
    return state;
  } catch { return null; }
}

export function contextFor(thread, index) {
  return thread.slice(0, index + 1).flatMap(({ prompt, reply }, i) => {
    const user = { role: "user", content: prompt };
    return i === index ? [user] : [user, { role: "assistant", content: reply }];
  });
}

export function forkThread(thread, edit, prompt) {
  const before = thread.slice(0, edit.index);
  const current = thread[edit.index];
  const replacement = { id: edit.insert ? edit.id : current.id, prompt };
  const after = thread.slice(edit.index + (edit.insert ? 0 : 1));
  return [...before, replacement, ...after.map(({ id, prompt }) => ({ id, prompt }))];
}

export function comparisonPair(original, variant, selectedId) {
  if (!variant) return null;
  const matchingReply = (thread) => thread.findIndex(({ id, reply }) => id === selectedId && reply);
  const originalIndex = matchingReply(original), variantIndex = matchingReply(variant);
  if (originalIndex >= 0 && variantIndex >= 0) {
    return { original: originalIndex, variant: variantIndex, matched: true };
  }
  const latestReply = (thread) => thread.findLastIndex(({ reply }) => reply);
  const latestOriginal = latestReply(original), latestVariant = latestReply(variant);
  if (latestOriginal < 0 || latestVariant < 0) return null;
  return { original: latestOriginal, variant: latestVariant, matched: false };
}

export function graphCase(trace, thread) {
  return {
    reply: trace.target.trim() || JSON.stringify(trace.target),
    targetLabel: "Traced token",
    chosen: "new",
    verdict: {},
    turns: trace.influence_turns.map((turn) => ({
      ...turn, group: "other",
      key: `${thread[Math.floor(turn.idx / 2)].id}:${turn.role}`,
    })),
  };
}

export function signalChanges(before, after) {
  const signals = (graph) => graph.turns.flatMap((turn) => turn.features.map((feature) => ({
    ...feature, turn, key: `${turn.key}:${feature.layer}:${feature.index}`,
  })));
  const original = new Map(signals(before).map((entry) => [entry.key, entry]));
  const variant = new Map(signals(after).map((entry) => [entry.key, entry]));
  return [...new Set([...original.keys(), ...variant.keys()])].map((key) => {
    const left = original.get(key), right = variant.get(key);
    return { ...(right ?? left), before: left?.support, after: right?.support,
      delta: (right?.support ?? 0) - (left?.support ?? 0) };
  }).filter((entry) => entry.delta).sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
}

export function transcriptThread(turns, nextId) {
  const thread = [];
  for (const [index, turn] of turns.entries()) {
    if (turn.role === "system") throw new Error("This worker accepts user and assistant messages. Remove the system message before importing.");
    const text = typeof turn.text === "string" ? turn.text.trim() : "";
    if (!text || turn.role !== (index % 2 ? "assistant" : "user")) {
      throw new Error("Use alternating nonempty user and assistant messages, starting with the user.");
    }
    if (index % 2) thread.at(-1).reply = text;
    else thread.push({ id: nextId(), prompt: text });
  }
  if (!thread.length || thread.length > MAX_PROMPTS) throw new Error(`Import between 1 and ${MAX_PROMPTS} prompts.`);
  return thread;
}
