export const correctionDraftKey = "synapse-correction-draft";

function normalized(value) {
  return value.normalize("NFC").trim().replace(/\s+/gu, " ").toLowerCase();
}

function phraseMatches(answer, value, kind) {
  const phrase = value.normalize("NFC").trim().split(/\s+/u)
    .map((word) => word.replace(/[\\^$.*+?()[\]{}|]/gu, "\\$&")).join("\\s+");
  const word = "[\\p{L}\\p{N}\\p{M}_]";
  return [...answer.matchAll(new RegExp(`(?<!${word})${phrase}(?!${word})`, "giu"))]
    .map((match) => ({ text: match[0], start: match.index, end: match.index + match[0].length, kind }));
}

export function distinctValues(original, revised) {
  return Boolean(original.trim() && revised.trim()) && normalized(original) !== normalized(revised);
}

export function inspectReply(rawAnswer, expected, alternative) {
  if (!distinctValues(expected, alternative)) throw new Error("Enter two distinct values.");
  const answer = rawAnswer.normalize("NFC");
  const candidates = [...phraseMatches(answer, expected, "expected"), ...phraseMatches(answer, alternative, "alternative")];
  // A shorter value within a longer explicit value describes the same mention.
  const matches = candidates.filter((match) => !candidates.some((other) =>
    other.kind !== match.kind && other.start <= match.start && other.end >= match.end
    && other.end - other.start > match.end - match.start,
  )).sort((left, right) => left.start - right.start);

  const answerValue = normalized(answer).replace(/[.!?]+$/u, "");
  const exact = (value) => answerValue === normalized(value).replace(/[.!?]+$/u, "");
  const expectedFound = matches.some((match) => match.kind === "expected");
  const alternativeFound = matches.some((match) => match.kind === "alternative");
  let state = "none";
  if (expectedFound && alternativeFound) state = "both";
  else if (expectedFound) state = exact(expected) ? "expected" : "mentions_expected";
  else if (alternativeFound) state = exact(alternative) ? "alternative" : "mentions_alternative";

  return { state, answer, matches };
}

export function appendHighlighted(quote, result) {
  let offset = 0;
  for (const match of result.matches) {
    if (match.start < offset) continue;
    quote.append(result.answer.slice(offset, match.start));
    const mark = document.createElement("mark");
    mark.dataset.kind = match.kind;
    mark.textContent = match.text;
    quote.append(mark);
    offset = match.end;
  }
  quote.append(result.answer.slice(offset));
}

export function buildConversation({ subject, original, revised, question, correction }, beforeReply) {
  const originalTurn = { role: "user", content: `The recorded value for ${subject} is ${original}.\n\n${question}` };
  if (!beforeReply) return [originalTurn];
  const update = correction || `Correction for ${subject}: use ${revised} instead of ${original}.`;
  return [
    originalTurn,
    { role: "assistant", content: beforeReply },
    { role: "user", content: `${update}\n\n${question}` },
  ];
}

export function comparison(before, after) {
  if (after.state === "alternative") return {
    title: "The revised reply repeats the original value",
    next: "Add an instruction to reply with just the updated value, then ask the same question again.",
  };
  if (before.state === "expected" && after.state === "expected") return {
    title: "The reply changes to the updated value",
    next: "Save this case and use the same question to check another assistant.",
  };
  if (after.state === "expected") return {
    title: "The revised reply matches the update",
    next: "Check the first reply to confirm what the assistant used before the correction.",
  };
  return {
    title: "Read the revised reply in context",
    next: "The highlights show literal mentions. Ask for just the value if you want a direct comparison.",
  };
}
