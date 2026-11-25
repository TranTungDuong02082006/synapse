const byId = (id) => document.getElementById(id);
const select = byId("cases");
let detailRequest;
let relatedRequest;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function get(path, signal) {
  const response = await fetch(path, { signal });
  const body = await response.json();
  if (!response.ok) throw new Error(body.message || "The request failed.");
  return body;
}

function label(name, value) {
  const item = element("span");
  item.append(element("span", name, "quiet"), element("strong", value));
  return item;
}

async function showRelated(id, feature) {
  relatedRequest?.abort();
  const controller = new AbortController();
  relatedRequest = controller;
  const target = byId("related");
  target.replaceChildren(element("p", "Loading related cases…"));
  try {
    const url = `/api/v1/cases/${encodeURIComponent(id)}/features/${encodeURIComponent(feature)}/related`;
    const cases = await get(url, controller.signal);
    const heading = element("h3", "Related conversations");
    target.replaceChildren(heading);
    if (cases.length === 0) target.append(element("p", "No other published path contains this feature.", "quiet"));
    for (const item of cases) {
      const link = element("button", item.title);
      link.type = "button";
      link.addEventListener("click", () => {
        select.value = item.case_id;
        showCase(item.case_id);
      });
      target.append(link);
    }
  } catch (error) {
    if (error.name !== "AbortError") target.replaceChildren(element("p", error.message));
  }
}

function renderCase(item) {
  byId("case-title").textContent = item.title;
  byId("answers").replaceChildren(
    label("Model answer", item.actual_answer),
    label("Expected answer", item.expected_answer),
  );
  const turns = byId("turns");
  turns.replaceChildren();
  for (const turn of item.turns) {
    const line = element("li");
    let role = turn.role;
    if (turn.turn_id === item.old_fact.turn_id) role += " · original fact";
    if (turn.turn_id === item.new_fact.turn_id) role += " · corrected fact";
    line.append(element("span", role, "role"), element("p", turn.text));
    turns.append(line);
  }

  byId("error-share").textContent = item.eta === null
    ? "Attribution error share unavailable"
    : `Attribution error share: ${(item.eta * 100).toFixed(1)}%`;
  const paths = byId("paths");
  paths.replaceChildren();
  if (!item.paths.length) paths.append(element("p", "No attribution path is available.", "quiet"));
  for (const path of item.paths) {
    paths.append(element("h3", path.fact === "old" ? "Original fact" : "Corrected fact"));
    const chain = element("ol", undefined, "chain");
    path.nodes.forEach((node, index) => {
      const line = element("li");
      if (index > 0) line.append(element("span", `Edge weight ${path.edges[index - 1].weight.toPrecision(3)}`, "quiet"));
      if (node.feature_id) {
        const feature = element("button", `Feature ${node.feature_index} · layer ${node.layer}`);
        feature.type = "button";
        feature.title = node.feature_id;
        feature.addEventListener("click", () => showRelated(item.case_id, node.feature_id));
        line.append(feature);
      } else {
        const description = node.kind === "logit"
          ? `Answer logit · token ${node.token_id}`
          : `${node.kind} · position ${node.position}`;
        line.append(element("strong", description));
      }
      chain.append(line);
    });
    paths.append(chain);
  }

  const evidence = byId("evidence");
  evidence.replaceChildren();
  if (!item.evidence.length) evidence.append(element("p", "No knockout has been measured for this case.", "quiet"));
  for (const entry of item.evidence) {
    evidence.append(element("p", `Measured offline · turn ${entry.turn_id} · ${entry.conclusion}`));
    evidence.append(element("p", `Before (old / new): ${entry.before.old} / ${entry.before.new}`));
    evidence.append(element("p", `After (old / new): ${entry.after.old} / ${entry.after.new} · Δ ${entry.delta}`));
    evidence.append(element("p", `Source: ${entry.log_ref}`, "quiet"));
  }
}

async function showCase(id) {
  detailRequest?.abort();
  relatedRequest?.abort();
  const controller = new AbortController();
  detailRequest = controller;
  byId("case").hidden = true;
  byId("related").replaceChildren();
  byId("status").textContent = "Loading case…";
  try {
    const item = await get(`/api/v1/cases/${encodeURIComponent(id)}`, controller.signal);
    renderCase(item);
    byId("case").hidden = false;
    byId("status").textContent = "";
  } catch (error) {
    if (error.name !== "AbortError") byId("status").textContent = error.message;
  }
}

async function initialize() {
  try {
    const cases = await get("/api/v1/cases");
    if (!cases.length) {
      byId("status").textContent = "No conversations are available.";
      return;
    }
    for (const item of cases) {
      const option = element("option", item.title);
      option.value = item.case_id;
      select.append(option);
    }
    select.disabled = false;
    select.addEventListener("change", () => showCase(select.value));
    showCase(select.value);
  } catch (error) {
    byId("status").textContent = error.message;
  }
}

initialize();
