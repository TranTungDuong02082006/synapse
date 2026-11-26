/* Apply appearance before CSS loads; no framework or remote dependencies. */
(() => {
  const key = "synapse-appearance";
  const allowed = ["system", "light", "dark"];
  let preference = "system";
  try {
    const saved = localStorage.getItem(key);
    if (allowed.includes(saved)) preference = saved;
  } catch { /* A blocked storage API must not prevent rendering. */ }

  function apply(value) {
    preference = allowed.includes(value) ? value : "system";
    if (preference === "system") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.dataset.theme = preference;
    document.querySelectorAll("[data-theme-select]").forEach((select) => {
      select.value = preference;
    });
  }
  apply(preference);

  function initialize() {
    document.querySelectorAll("[data-theme-control]").forEach((control) => { control.hidden = false; });
    document.querySelectorAll("[data-theme-select]").forEach((select) => {
      select.value = preference;
      select.addEventListener("change", () => {
        apply(select.value);
        try { localStorage.setItem(key, preference); } catch { /* Session-only appearance. */ }
      });
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initialize);
  else initialize();

  window.addEventListener("storage", (event) => {
    if (event.key === key || event.key === null) apply(event.newValue || "system");
  });
})();
