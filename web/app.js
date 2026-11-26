const byId = (id) => document.getElementById(id);
const select = byId("cases");
const retry = byId("retry");
let detailRequest;
let relatedRequest;
let retryAction;
const number = new Intl.NumberFormat("en", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function get(path, signal) {
  let response;
  try { response = await fetch(path, { signal }); }
  catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Could not connect. Check your connection and try again.");
  }
  let body;
  try { body = await response.json(); }
  catch { throw new Error("The server returned an unreadable response. Please try again."); }
  if (!response.ok) throw new Error(body.message || "The request failed.");
  return body;
}

function badge(text, tone) { return element("span", text, `badge${tone ? ` badge--${tone}` : ""}`); }
function empty(title, description) {
  const node = element("div", undefined, "empty-state");
  node.append(element("strong", title), element("p", description));
  return node;
}
function label(name, value, className) {
  const item = element("span", undefined, className);
  item.append(element("span", name, "metadata"), element("strong", value));
  return item;
}
function status(message, action) {
  byId("status").textContent = message;
  retryAction = action;
  retry.hidden = !action;
}
retry.addEventListener("click", () => retryAction?.());

async function showRelated(id, feature, button) {
  relatedRequest?.abort();
  const controller = new AbortController();
  relatedRequest = controller;
  document.querySelectorAll(".trace-feature").forEach((node) => node.setAttribute("aria-pressed", String(node === button)));
  const target = byId("related");
  target.setAttribute("aria-busy", "true");
  target.replaceChildren(element("p", "Loading related conversations…", "quiet"));
  try {
    const cases = await get(`/api/v1/cases/${encodeURIComponent(id)}/features/${encodeURIComponent(feature)}/related`, controller.signal);
    target.replaceChildren(element("h3", "Related conversations"), element("p", feature, "metadata mono"));
    if (!cases.length) target.append(empty("No related conversations", "No other published path contains this feature in the current dataset."));
    const list = element("div", undefined, "related-list");
    for (const item of cases) {
      const link = element("button", undefined, "button");
      link.type = "button";
      link.append(element("span", item.title), badge(item.correct ? "Correct" : "Incorrect", item.correct ? "success" : "danger"));
      link.addEventListener("click", () => { select.value = item.case_id; showCase(item.case_id); });
      list.append(link);
    }
    target.append(list);
  } catch (error) {
    if (error.name !== "AbortError") {
      const message = element("div", undefined, "callout callout--danger");
      const again = element("button", "Try again", "button");
      again.type = "button";
      again.addEventListener("click", () => showRelated(id, feature, button));
      message.append(element("p", error.message), again);
      target.replaceChildren(message);
    }
  } finally {
    if (relatedRequest === controller) target.removeAttribute("aria-busy");
  }
}

function renderEvidence(item) {
  const evidence = byId("evidence");
  evidence.replaceChildren();
  if (!item.evidence.length) {
    evidence.append(empty("No measurement available", "A turn knockout has not been measured for this conversation."));
    return;
  }
  for (const entry of item.evidence) {
    const block = element("div", undefined, "evidence-entry");
    const heading = element("div", undefined, "inline evidence-heading");
    heading.append(badge("Measured offline"), badge(entry.conclusion === "inconclusive" ? "Inconclusive" : entry.conclusion, "warning"), element("span", `Attention blocked to turn ${entry.turn_id}`, "metadata"));
    const region = element("div", undefined, "table-region");
    region.tabIndex = 0;
    region.setAttribute("role", "region");
    region.setAttribute("aria-label", `Knockout scores for turn ${entry.turn_id}`);
    const table = element("table", undefined, "data-table");
    const caption = element("caption", "Candidate logits before and after turn knockout", "sr-only");
    const head = element("thead");
    const headers = element("tr");
    ["Candidate", "Before", "After"].forEach((text, index) => {
      const cell = element("th", text, index ? "numeric" : undefined);
      cell.scope = "col";
      headers.append(cell);
    });
    head.append(headers);
    const body = element("tbody");
    const rows = [
      [`Original · ${item.old_fact.text}`, entry.before.old, entry.after.old],
      [`Corrected · ${item.new_fact.text}`, entry.before.new, entry.after.new],
      ["Margin · new − old", entry.before.new - entry.before.old, entry.after.new - entry.after.old],
    ];
    rows.forEach(([name, before, after]) => {
      const row = element("tr");
      const rowHeading = element("th", name);
      rowHeading.scope = "row";
      row.append(rowHeading, element("td", number.format(before), "numeric"), element("td", number.format(after), "numeric"));
      body.append(row);
    });
    table.append(caption, head, body);
    region.append(table);
    const delta = element("div", undefined, "delta");
    const value = element("span", `${entry.delta > 0 ? "+" : ""}${number.format(entry.delta)}`, "delta-value numeric");
    if (entry.delta < 0) value.dataset.direction = "negative";
    delta.append(value, element("span", "Change in new-versus-old margin", "quiet"));
    const explanation = element("div", undefined, "callout callout--warning");
    explanation.append(element("strong", "A measurement, not a confirmed mechanism", "callout-title"), element("p", "A positive change favors the corrected answer relative to the original. This single intervention is not enough to establish a general causal conclusion."));
    block.append(heading, region, delta, explanation, element("p", `Source: ${entry.log_ref}`, "metadata mono evidence-source"));
    evidence.append(block);
  }
}

function renderCase(item) {
  byId("case-title").textContent = item.title;
  const outcome = byId("case-outcome");
  outcome.textContent = item.correct ? "Correct answer" : "Incorrect answer";
  outcome.className = `badge badge--${item.correct ? "success" : "danger"}`;
  byId("answers").replaceChildren(label("Model answer", item.actual_answer, item.correct ? "" : "answer--incorrect"), label("Expected answer", item.expected_answer, "answer--expected"));
  const turns = byId("turns");
  turns.replaceChildren();
  for (const turn of item.turns) {
    const isOld = turn.turn_id === item.old_fact.turn_id;
    const isNew = turn.turn_id === item.new_fact.turn_id;
    const line = element("li", undefined, `turn${isOld ? " turn--old" : isNew ? " turn--new" : ""}`);
    const heading = element("div", undefined, "turn-heading");
    heading.append(element("span", turn.role, "turn-role"), element("span", turn.turn_id, "metadata mono"));
    if (isOld) heading.append(badge("Original fact", "warning"));
    if (isNew) heading.append(badge("Corrected fact", "success"));
    line.append(heading, element("p", turn.text));
    turns.append(line);
  }
  byId("error-share").textContent = item.eta === null ? "Attribution error share unavailable" : `Attribution error share · ${(item.eta * 100).toFixed(1)}%`;
  const paths = byId("paths");
  paths.replaceChildren();
  if (!item.paths.length) paths.append(empty("No path available", "No attribution path was published for this conversation."));
  for (const path of item.paths) {
    const group = element("div", undefined, "path-group");
    group.append(element("h3", path.fact === "old" ? "From original fact" : "From corrected fact"));
    const chain = element("ol", undefined, "trace-list");
    path.nodes.forEach((node, index) => {
      const line = element("li", undefined, "trace-step");
      if (index > 0) line.append(element("span", `Weight ${path.edges[index - 1].weight.toPrecision(3)}`, "trace-edge"));
      if (node.feature_id) {
        const feature = element("button", undefined, "button trace-feature");
        feature.type = "button";
        feature.setAttribute("aria-pressed", "false");
        feature.title = node.feature_id;
        feature.append(element("span", `Feature ${node.feature_index}`), element("span", `Layer ${node.layer}`, "metadata mono"));
        feature.addEventListener("click", () => showRelated(item.case_id, node.feature_id, feature));
        line.append(feature);
      } else {
        const content = element("div", undefined, "trace-node");
        const description = node.kind === "logit" ? "Answer logit" : node.kind === "embedding" ? "Input token" : "Reconstruction error";
        content.append(element("strong", description), element("span", `Position ${node.position}${node.token_id != null ? ` · token ${node.token_id}` : ""}`, "metadata mono"));
        line.append(content);
      }
      chain.append(line);
    });
    group.append(chain);
    paths.append(group);
  }
  renderEvidence(item);
}

async function showCase(id) {
  detailRequest?.abort();
  relatedRequest?.abort();
  const controller = new AbortController();
  detailRequest = controller;
  byId("case").hidden = true;
  byId("related").replaceChildren();
  byId("related").removeAttribute("aria-busy");
  status("Loading conversation…");
  try {
    const item = await get(`/api/v1/cases/${encodeURIComponent(id)}`, controller.signal);
    renderCase(item);
    byId("case").hidden = false;
    status("");
  } catch (error) {
    if (error.name !== "AbortError") status(error.message, () => showCase(id));
  }
}

async function showDataset() {
  try { byId("dataset").textContent = (await get("/healthz")).dataset_id; }
  catch { byId("dataset").textContent = "Dataset identity unavailable"; }
}
async function initialize() {
  select.disabled = true;
  status("Loading conversations…");
  try {
    const cases = await get("/api/v1/cases");
    select.replaceChildren();
    byId("case-count").textContent = `${cases.length} conversation${cases.length === 1 ? "" : "s"} in this dataset`;
    if (!cases.length) { status("No conversations are available in this dataset.", initialize); return; }
    for (const item of cases) {
      const option = element("option", `${item.title} · ${item.correct ? "Correct" : "Incorrect"}`);
      option.value = item.case_id;
      select.append(option);
    }
    select.disabled = false;
    void showDataset();
    await showCase(select.value);
  } catch (error) {
    byId("case-count").textContent = "Dataset unavailable";
    status(error.message, initialize);
  }
}
select.addEventListener("change", () => showCase(select.value));
initialize();
