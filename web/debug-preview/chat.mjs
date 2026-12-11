import { control, graphModes, splitPane } from "./desktop.mjs";

export function installChat(graph, onToggleAnalysis) {
  const $ = id => document.getElementById("try-" + id);
  const tab = document.getElementById("tab-try");
  const header = tab.querySelector(".try-heading");
  const layout = tab.querySelector(".try-layout");
  const analysis = tab.querySelector(".try-analysis");
  analysis.id = "try-analysis-pane";
  const buttons = document.createElement("div");
  buttons.className = "chat-file-actions";
  const imports = document.createElement("div");
  imports.className = "chat-import-actions";
  imports.append($("load"), $("upload"));
  const toggle = control("Reply analysis", () => {
    setOpen(analysis.hidden);
    onToggleAnalysis();
  });
  toggle.setAttribute("aria-controls", analysis.id);
  buttons.append(imports, $("new"), toggle);
  header.append(buttons);
  $("title").textContent = "Conversation Lab";
  const count = document.createElement("span");
  count.className = "chat-turn-count";
  $("title").after(count);
  const workerInfo = document.createElement("details");
  workerInfo.className = "chat-worker";
  const workerSummary = document.createElement("summary");
  workerSummary.textContent = "Model status";
  $("worker").before(workerInfo);
  workerInfo.append(workerSummary, $("worker"));
  const target = document.createElement("p");
  target.className = "chat-analysis-target";
  $("graph-title").after(target);
  $("graph-title").textContent = "Reply analysis";
  splitPane(layout, analysis, {label:"Resize reply analysis", minimum:390, primaryMin:510, fraction:.45});
  const closeImport = control("Cancel", () => { $("upload").click(); $("upload").focus(); });
  $("import").querySelector(".try-actions").append(closeImport);
  const toolbar = graph.querySelector(".map-bar");
  const options = document.createElement("details");
  options.className = "desk-controls";
  const summary = document.createElement("summary");
  summary.textContent = "Graph tools";
  const tools = document.createElement("div");
  tools.className = "desk-tools";
  tools.append($("map-count"), $("space-actions"), graph.querySelector(".map-bar-density"), $("map-hint"), graph.querySelector(".map-key"));
  options.append(summary, tools);
  toolbar.append(options);
  graphModes(graph, toolbar);
  document.addEventListener("pointerdown", e => { if (!options.contains(e.target)) options.open = false; });
  options.addEventListener("keydown", e => {
    if (e.key === "Escape") { e.stopPropagation(); options.open = false; summary.focus(); }
  });
  const flowTools = document.createElement("details");
  flowTools.className = "chat-flow-details";
  const flowSummary = document.createElement("summary");
  flowSummary.textContent = "Flow details";
  flowTools.append(flowSummary, $("flow-isolate"), $("flow-dim"), $("flow-note"));
  $("flow").append(flowTools);
  function setOpen(on) {
    analysis.hidden = !on;
    layout.classList.toggle("analysis-open", on);
    toggle.setAttribute("aria-expanded", String(on));
    toggle.textContent = on ? "Close analysis" : "Reply analysis";
  }
  setOpen(false);
  return {
    setOpen,
    get analysisOpen() { return !analysis.hidden; },
    worker(live) { workerSummary.textContent = live ? "Gemma connected" : "Gemma offline"; },
    numberTurns() {
      const speakers = $("thread").querySelectorAll("article .turn-top");
      count.hidden = !speakers.length;
      count.textContent = speakers.length === 1 ? "1 turn" : `${speakers.length} turns`;
      speakers.forEach((speaker, index) => {
        const number = speaker.querySelector(".chat-turn-index") ?? document.createElement("span");
        number.className = "chat-turn-index";
        number.textContent = String(index + 1).padStart(2, "0");
        speaker.prepend(number);
      });
    },
    update({ entries, picked, comparable, active }) {
      const pos = picked ? entries.findIndex(entry => entry.id === picked.id) : -1;
      toggle.hidden = !picked && !comparable;
      if (toggle.hidden) setOpen(false);
      target.hidden = pos < 0;
      if (pos >= 0) target.textContent = `Reply ${pos + 1}${comparable ? " · " + active : ""} — “${entries[pos].reply}”`;
      const empty = $("thread").querySelector(".chat-empty");
      if (empty && $("import").hidden) empty.append(imports);
      else buttons.prepend(imports);
    },
    anchor(index) {
      const item = $("thread").querySelector(`[data-idx="${index * 2 + 1}"]`);
      item?.scrollIntoView({block:"nearest"});
    }
  };
}
