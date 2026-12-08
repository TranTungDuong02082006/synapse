// Reads a pasted conversation: "User:/Assistant:" lines, or a JSON array of chat messages.
const ROLE = /^\s*(user|human|customer|assistant|ai|bot|agent)\s*[:：]\s*/i;

/** Accepts "User: ... / Assistant: ..." transcripts or a JSON array of {role, content}. */
export function parseTranscript(raw, { omitSystem = true } = {}) {
  const text = raw.trim();
  if (!text) throw new Error("Paste a conversation first.");
  if (text.startsWith("[")) {
    let items;
    try { items = JSON.parse(text); } catch { throw new Error("That looks like JSON but could not be read. Check the brackets and quotes."); }
    return items.filter((m) => m && (!omitSystem || m.role !== "system")).map((m) => ({
      role: m.role, text: typeof m.content === "string" ? m.content : Array.isArray(m.content) ? m.content.map((p) => p.text ?? "").join(" ") : (m.text ?? ""),
    }));
  }
  const turns = [];
  for (const line of text.split(/\r?\n/)) {
    const m = line.match(ROLE);
    if (m) turns.push({ role: /^(user|human|customer)$/i.test(m[1]) ? "user" : "assistant", text: line.slice(m[0].length) });
    else if (turns.length && line.trim()) turns[turns.length - 1].text += ` ${line.trim()}`;
    else if (line.trim()) throw new Error("Start each turn with “User:” or “Assistant:”.");
  }
  return turns;
}
export const toTranscript = (turns) => turns.map((t) => `${t.role === "user" ? "User" : "Assistant"}: ${t.text}`).join("\n");
