// Progressive disclosure for Analyze. Existing controls are moved, not cloned,
// so the graph, composer, selection and API behavior keep one source of state.
export function initializeWorkspaceShell() {
  const $ = id => document.getElementById(id);
  const shell = $("space-shell");
  const studio = document.querySelector(".studio");
  const result = $("result");
  const icons = {
    conversation: '<path d="M4 4h16v12H9l-5 4V4Z"/>',
    settings: '<path d="M4 7h16M4 17h16"/><circle cx="9" cy="7" r="3"/><circle cx="16" cy="17" r="3"/>',
    inspector: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7v1"/>',
    search: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
    close: '<path d="m6 6 12 12M6 18 18 6"/>',
    expand: '<path d="M9 3H3v6m12-6h6v6M3 15v6h6m12-6v6h-6"/>',
    previous: '<path d="m14 5-7 7 7 7"/>',
    next: '<path d="m10 5 7 7-7 7"/>',
  };
  const icon = name => `<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">${icons[name]}</svg>`;
  const toolbar = document.createElement("div");
  toolbar.className = "workspace-toolbar";
  toolbar.innerHTML = `<div class="workspace-identity"><span class="workspace-live" aria-hidden="true"></span><span>Attribution space</span><span class="workspace-dataset">Recorded trace</span></div><div class="workspace-tool-actions"><button type="button" data-open-panel="conversation" aria-controls="panel-conversation" aria-expanded="false">${icon("conversation")}<span>Conversation</span></button><span id="search-slot"></span><button type="button" data-open-panel="settings" aria-controls="panel-settings" aria-expanded="false">${icon("settings")}<span>View settings</span></button><button type="button" data-open-panel="inspector" aria-controls="panel-inspector" aria-expanded="false">${icon("inspector")}<span>Inspector</span></button></div>`;
  shell.prepend(toolbar);
  const heading = $("graph-title");
  toolbar.querySelector(".workspace-identity > span:nth-child(2)").replaceWith(heading);
  const find = $("find-node");
  find.innerHTML = `${icon("search")}<span>Find node</span>`;
  toolbar.querySelector("#search-slot").replaceWith(find);
  toolbar.querySelectorAll("button").forEach(button => {
    button.setAttribute("aria-label", button.textContent.trim());
    button.title = button.textContent.trim();
  });
  const panels = document.createElement("div");
  panels.className = "workspace-panels";
  panels.innerHTML = [
    ["conversation", "Conversation", "Read the context. Follow what changed."],
    ["settings", "View settings", "Shape the space around your investigation."],
    ["inspector", "Inspector", "The evidence behind your selection."],
  ].map(([id, name, description]) => `<section class="workspace-panel" id="panel-${id}" aria-labelledby="panel-${id}-title" hidden><div class="workspace-panel-heading"><div><h2 id="panel-${id}-title">${name}</h2><p>${description}</p></div><button type="button" data-close-panel aria-label="Close ${name.toLowerCase()}">${icon("close")}</button></div><div class="workspace-panel-content" id="panel-${id}-content"></div></section>`).join("");
  studio.append(panels);
  const section = (parent, title, items) => {
    const group = document.createElement("section");
    group.className = "settings-group";
    const heading = document.createElement("h3");
    heading.textContent = title;
    group.append(heading, ...items.filter(Boolean));
    parent.append(group);
    return group;
  };
  const settings = $("panel-settings-content");
  section(settings, "Graph", [$("circuit-controls"), $("turn-picks"), $("turn-filter-status"), document.querySelector(".space-switch")]);
  section(settings, "Camera", [document.querySelector(".graph-toolbar"), $("top-view"), $("cross-view"), $("focus-node")]);
  $("wide-graph").hidden = true; // The scene already spans the workspace.
  section(settings, "Appearance & motion", [document.querySelector(".card-size-control"), document.querySelector(".depth-control"), $("space-motion"), $("flow-context")]);
  const weights = document.createElement("label");
  weights.className = "settings-check";
  weights.innerHTML = '<input type="checkbox" id="show-flow-weights"> Show contribution weights in the flow';
  settings.append(weights);
  weights.querySelector("input").addEventListener("change", event => shell.toggleAttribute("data-show-weights", event.target.checked));
  section(settings, "Navigation guide", [document.querySelector(".flight-help"), document.querySelector(".space-caption")]);
  section(settings, "Worker & tools", [document.querySelector(".studio-actions")]);
  const inspector = $("panel-inspector-content");
  inspector.append(document.querySelector(".explanation"));
  section(inspector, "Current view", [$("trace-source"), $("circuit-stats"), $("comparison"), $("flow-summary")]);
  section(inspector, "Legend", [document.querySelector(".space-legend")]);
  inspector.append($("node-index"), $("relationships"), document.querySelector(".reply-check"));
  $("panel-conversation-content").append(document.querySelector(".composer"));
  const flowFooter = document.querySelector(".flow-reader-footer");
  document.querySelector(".flow-reader-heading").append(document.querySelector(".flow-step-controls"));
  $("flow-prev").innerHTML = icon("previous");
  $("flow-next").innerHTML = icon("next");
  flowFooter.remove();
  const immerse = $("immerse");
  immerse.innerHTML = `${icon("expand")}<span>Immerse</span>`;
  const updateImmersion = enabled => { immerse.innerHTML = `${icon("expand")}<span>${enabled ? "Exit immersion" : "Immerse"}</span>`; immerse.setAttribute("aria-label", enabled ? "Exit immersion" : "Immerse"); };
  updateImmersion(false);
  document.querySelector(".space-bottom").append($("isolate-flow"));
  document.querySelector(".flow-tools").hidden = true;
  const flowStatus = $("flow-preview");
  flowStatus.classList.add("workspace-flow-status");
  inspector.append(flowStatus);
  const globalActions = document.createElement("div");
  globalActions.className = "workspace-start-actions";
  globalActions.innerHTML = `<button class="primary" type="button" data-open-panel="conversation" aria-controls="panel-conversation" aria-expanded="false">${icon("conversation")} Open conversation</button><button type="button" data-open-panel="inspector" aria-controls="panel-inspector" aria-expanded="false">Check a reply</button>`;
  document.querySelector(".studio-heading").append(globalActions);
  const answer = document.createElement("div");
  answer.className = "workspace-answer";
  answer.innerHTML = '<span>Answer token</span>';
  answer.append($("target-label"));
  document.querySelector(".studio-heading").append(answer);
  const composerClose = document.createElement("button");
  composerClose.type = "button";
  composerClose.className = "conversation-back";
  composerClose.textContent = "Back to the graph";
  composerClose.setAttribute("data-close-panel", "");
  $("panel-conversation-content").append(composerClose);

  let active;
  let opener;
  function setPanel(name, focus = true, trigger) {
    const next = name === active ? null : name;
    if (trigger) opener = trigger;
    active = next;
    for (const id of ["conversation", "settings", "inspector"]) {
      $("panel-" + id).hidden = active !== id;
      document.querySelectorAll(`[data-open-panel="${id}"]`).forEach(button => button.setAttribute("aria-expanded", String(active === id)));
    }
    shell.toggleAttribute("data-panel-open", Boolean(active));
    if (focus) {
      if (active) $("panel-" + active).querySelector("[data-close-panel]").focus();
      else if (opener?.checkVisibility()) opener.focus({ preventScroll: true });
    }
  }
  const closePanel = (focus = true) => { if (active) setPanel(active, focus); };
  document.addEventListener("click", event => {
    const button = event.target.closest("[data-open-panel]");
    if (button) {
      $("node-finder").hidden = true;
      $("find-node").setAttribute("aria-expanded", "false");
      setPanel(button.dataset.openPanel, true, button);
    } else if (event.target.closest("[data-close-panel]")) closePanel();
  });
  find.addEventListener("click", () => closePanel(false));
  $("graph-view").addEventListener("pointerdown", event => {
    if (!event.target.closest("button, input")) closePanel(false);
  });
  const placePanels = () => {
    if (result.hidden) studio.insertBefore(panels, document.querySelector(".studio-grid"));
    else shell.append(panels);
    document.body.toggleAttribute("data-trace-ready", !result.hidden);
    if (result.hidden && !active) setPanel("conversation", false);
    if (!result.hidden && active === "conversation") closePanel(false);
    document.querySelector(".workspace-dataset").textContent = $("trace-source").textContent || "Attribution trace";
  };
  new MutationObserver(placePanels).observe(result, { attributes: true, attributeFilter: ["hidden"] });
  new MutationObserver(() => { document.querySelector(".workspace-dataset").textContent = $("trace-source").textContent || "Attribution trace"; })
    .observe($("trace-source"), { childList: true, characterData: true, subtree: true });
  placePanels();
  return { closePanel, setPanel, updateImmersion, get activePanel() { return active; } };
}
