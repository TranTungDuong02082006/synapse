// "Use this fix": the edited message for one conversation plus a small helper to apply the same edit in an app.
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const kid of kids.flat()) if (kid != null) node.append(kid);
  return node;
};

export const RESTATE_PY = `def restate_correction(messages, correction):
    """Repeat the user's latest correction right before their question."""
    *history, question = messages
    return [*history, {**question, "content": f"{correction} {question['content']}"}]`;

export const RESTATE_JS = `function restateCorrection(messages, correction) {
  const history = messages.slice(0, -1);
  const question = messages[messages.length - 1];
  return [...history, { ...question, content: \`\${correction} \${question.content}\` }];
}`;

export const NOTE_PY = `def add_recency_note(messages):
    *history, question = messages
    return [*history, {**question, "content": "Use the most recent information. " + question["content"]}]`;

export const NOTE_JS = `function addRecencyNote(messages) {
  const history = messages.slice(0, -1);
  const question = messages[messages.length - 1];
  return [...history, { ...question, content: "Use the most recent information. " + question.content }];
}`;

export function copyButton(label, text) {
  const button = el("button", { type: "button", textContent: label });
  button.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(text); } catch {
      const area = el("textarea", { value: text });
      area.style.position = "fixed"; area.style.opacity = "0";
      document.body.append(area); area.select(); document.execCommand("copy"); area.remove();
    }
    button.textContent = "Copied";
    setTimeout(() => { button.textContent = label; }, 1400);
  });
  return button;
}

/** kind: "restate" or "note". message is the edited final message for this conversation. */
export function fixKit({ kind, message, evidence }) {
  const restate = kind === "restate";
  const py = restate ? RESTATE_PY : NOTE_PY, js = restate ? RESTATE_JS : NOTE_JS;
  return el("div", { className: "kit" },
    el("h3", { textContent: restate ? "Use this fix: repeat the correction" : "Use this fix: add a recency note" }),
    evidence ? el("p", { className: "note", textContent: evidence }) : null,
    el("p", { className: "kit-label", textContent: "Send this as the last user message instead:" }),
    el("pre", { className: "kit-message", textContent: message }),
    el("div", { className: "kit-actions" }, copyButton("Copy message", message), copyButton("Copy Python", py), copyButton("Copy JavaScript", js)),
    restate ? el("p", { className: "note", textContent: "In your app, keep the user's latest correction (the sentence where they changed the value, or the new field value) and send it again with the next question." }) : null);
}
