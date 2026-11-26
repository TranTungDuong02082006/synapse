/* Interactive catalogue examples only; never presented as measured model data. */
(() => {
  const picker = document.getElementById("state-picker");
  const preview = document.getElementById("state-preview");
  const feature = document.getElementById("sample-trace-feature");
  const related = document.getElementById("sample-related");
  function node(tag, text, className) {
    const item = document.createElement(tag);
    if (text) item.textContent = text;
    if (className) item.className = className;
    return item;
  }
  function renderState() {
    preview.replaceChildren();
    preview.removeAttribute("aria-busy");
    if (picker.value === "loading") {
      preview.setAttribute("aria-busy", "true");
      const lines = node("div");
      lines.setAttribute("aria-hidden", "true");
      lines.append(node("div", null, "skeleton skeleton--short"), node("div", null, "skeleton skeleton--long"));
      preview.append(lines, node("p", "Loading related conversations…", "state-label"));
    } else if (picker.value === "error") {
      const box = node("div", null, "callout callout--danger");
      const retry = node("button", "Try again", "button");
      retry.type = "button";
      retry.addEventListener("click", () => {
        picker.value = "ready";
        renderState();
        picker.focus();
      });
      box.append(node("strong", "The dataset is not ready", "callout-title"), node("p", "Illustrative error. Retry this example to see the recovered state."), retry);
      preview.append(box);
    } else if (picker.value === "ready") {
      const box = node("div", null, "callout");
      box.append(node("span", "Ready", "badge badge--success"), node("p", "The example recovered. In the Timeline, this area shows results returned by the API.", "state-label"));
      preview.append(box);
    } else {
      const box = node("div", null, "empty-state");
      box.append(node("strong", "No related conversations"), node("p", "No other published path contains this feature in the current dataset. Try a different feature or conversation."));
      preview.append(box);
    }
  }
  picker.addEventListener("change", renderState);
  renderState();
  feature.addEventListener("click", () => {
    const selected = feature.getAttribute("aria-pressed") !== "true";
    feature.setAttribute("aria-pressed", String(selected));
    related.replaceChildren();
    if (!selected) {
      related.append(node("p", "Select a feature to inspect related context.", "metadata"));
      return;
    }
    const box = node("div", null, "callout");
    box.append(node("strong", "Feature 42 selected", "callout-title"), node("p", "The Timeline queries related conversations through the API and Relate. This catalogue example does not query a model or database."));
    related.append(box);
  });
  document.getElementById("inspect-example").addEventListener("click", () => {
    feature.focus();
    if (feature.getAttribute("aria-pressed") !== "true") feature.click();
  });
  document.getElementById("reset-example").addEventListener("click", () => {
    if (feature.getAttribute("aria-pressed") === "true") feature.click();
    picker.value = "empty";
    renderState();
    document.getElementById("sample-case").value = "update-16";
    document.getElementById("sample-feature").value = "feature.42";
  });

  function showTokens() {
    const style = getComputedStyle(document.documentElement);
    document.querySelectorAll("[data-token]").forEach((item) => {
      item.textContent = style.getPropertyValue(item.dataset.token).trim();
    });
  }
  new MutationObserver(showTokens).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", showTokens);
  showTokens();

  const links = [...document.querySelectorAll(".ds-nav a")];
  links.forEach((link) => link.addEventListener("click", () => {
    links.forEach((item) => item.removeAttribute("aria-current"));
    link.setAttribute("aria-current", "location");
  }));
})();
