import { appendHighlighted, buildConversation, comparison, correctionDraftKey, distinctValues, inspectReply } from "./correction-model.mjs";

const $ = (id) => document.getElementById(id);
const form = $("correction-form");
const setupFields = ["fact", "original", "revised", "question"];
const replyFields = { before: "before-reply", after: "after-reply" };
let report;

function values() {
  return {
    subject: $("fact").value.trim(),
    original: $("original").value.trim(),
    revised: $("revised").value.trim(),
    question: $("question").value.trim(),
    correction: $("correction-message").value.trim(),
  };
}

function validateField(field) {
  field.setCustomValidity(field.required && !field.value.trim() ? "Enter a value." : "");
  return field.reportValidity();
}

function validateSetup() {
  $("revised").setCustomValidity("");
  if (!setupFields.every((id) => validateField($(id)))) return false;
  if (distinctValues($("original").value, $("revised").value)) return true;
  $("revised").setCustomValidity("Enter a value different from the original.");
  return $("revised").reportValidity();
}

function resetResult() {
  report = undefined;
  $("correction-result").hidden = true;
}

form.addEventListener("input", (event) => {
  event.target.setCustomValidity("");
  $("revised").setCustomValidity("");
  $("message-preview").hidden = true;
  $("correction-progress").textContent = "";
  resetResult();
});

function conversation(stage) {
  if (!validateSetup() || (stage === "after" && !validateField($("before-reply")))) return null;
  return buildConversation(values(), stage === "after" ? $("before-reply").value.trim() : "");
}

async function copyMessages(stage) {
  const messages = conversation(stage);
  if (!messages) return;
  const text = messages.at(-1).content;
  $("messages-to-copy").value = text;
  $("message-preview").hidden = false;
  try {
    await navigator.clipboard.writeText(text);
    $("correction-progress").textContent = stage === "after"
      ? "Correction copied. Paste it into the same conversation." : "First prompt copied. Paste it into a new conversation.";
  } catch {
    $("message-preview").open = true;
    $("messages-to-copy").select();
    $("correction-progress").textContent = "Copy the selected text.";
  }
}

function setRunning(active) {
  for (const control of form.querySelectorAll("input, textarea:not([readonly]), button")) control.disabled = active;
}

async function askGemma(stage) {
  const messages = conversation(stage);
  if (!messages) return;
  setRunning(true);
  $("correction-progress").textContent = "Gemma is preparing a reply…";
  try {
    const response = await fetch("/api/v1/analysis", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages }),
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(result.detail) ? result.detail[0]?.msg : result.detail;
      throw new Error(detail || "Gemma could not prepare a reply.");
    }
    $(replyFields[stage]).value = result.answer;
    resetResult();
    $("correction-progress").textContent = "Gemma reply added.";
  } catch (error) {
    $("correction-progress").textContent = error.message;
  } finally {
    setRunning(false);
  }
}

const labels = {
  expected: "Matches the expected value",
  alternative: "Matches the other value",
  mentions_expected: "Mentions the expected value",
  mentions_alternative: "Mentions the other value",
  both: "Mentions both values",
  none: "Neither value found",
};

function evidenceCard(title, expected, result) {
  const card = document.createElement("article");
  card.className = "reply-evidence";
  const heading = document.createElement("h3");
  heading.textContent = title;
  const value = document.createElement("p");
  value.className = "subtle";
  value.textContent = `Expected value · ${expected}`;
  const status = document.createElement("p");
  status.className = "reply-status";
  status.dataset.state = result.state;
  status.textContent = labels[result.state];
  const quote = document.createElement("blockquote");
  appendHighlighted(quote, result);
  card.append(heading, value, status, quote);
  return card;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!validateSetup() || !Object.values(replyFields).every((id) => validateField($(id)))) return;
  const setup = values();
  const before = inspectReply($("before-reply").value.trim(), setup.original, setup.revised);
  const after = inspectReply($("after-reply").value.trim(), setup.revised, setup.original);
  const result = comparison(before, after);
  report = { version: 1, method: "literal_value_comparison", ...setup, before, after, result };
  $("result-title").textContent = result.title;
  $("next-step").textContent = result.next;
  $("reply-evidence").replaceChildren(
    evidenceCard("Before the correction", setup.original, before),
    evidenceCard("After the correction", setup.revised, after),
  );
  $("correction-result").hidden = false;
  $("result-title").focus();
});

$("save-result").addEventListener("click", () => {
  if (!report) return;
  const content = {
    ...report,
    messages: buildConversation(report, report.before.answer),
  };
  const href = URL.createObjectURL(new Blob([JSON.stringify(content, null, 2) + "\n"], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = href;
  link.download = "synapse-correction-test.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
});

$("open-in-analyze").addEventListener("click", () => {
  if (!report) return;
  try {
    sessionStorage.setItem(correctionDraftKey, JSON.stringify({
      messages: buildConversation(report, report.before.answer),
      answer: report.after.answer,
    }));
    location.assign("/debug.html#try?correction=1");
  } catch {
    $("next-step").textContent = "Browser storage is unavailable. Download the report to keep your conversation.";
  }
});

for (const control of document.querySelectorAll("[data-copy]")) {
  control.addEventListener("click", () => void copyMessages(control.dataset.copy));
}
for (const control of document.querySelectorAll("[data-run]")) {
  control.addEventListener("click", () => void askGemma(control.dataset.run));
}

fetch("/api/v1/analysis/capabilities").then((response) => response.json()).then((capabilities) => {
  if (!capabilities.live) return;
  $("correction-worker").textContent = "Ask Gemma or paste replies from your assistant.";
  for (const control of document.querySelectorAll("[data-run]")) control.hidden = false;
}).catch(() => {});
