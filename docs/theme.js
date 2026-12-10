/* Shared light/dark theme controller across all BioEM-RS pages (Light default) */
(function () {
  const KEY = "bioem-theme";
  function getInitial() {
    try {
      const saved = localStorage.getItem(KEY);
      if (saved === "light" || saved === "dark") return saved;
    } catch (_) {}
    return "light";
  }
  function apply(theme, persist) {
    const t = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", t);
    if (persist) {
      try { localStorage.setItem(KEY, t); } catch (_) {}
    }
    const btn = document.getElementById("themeToggle");
    if (btn) btn.textContent = t === "dark" ? "Light mode" : "Dark mode";
    window.dispatchEvent(new CustomEvent("bioem-theme-change", { detail: { theme: t } }));
    return t;
  }
  window.BioemTheme = {
    get: () => document.documentElement.getAttribute("data-theme") || "light",
    set: (t) => apply(t, true),
    toggle: () => apply(window.BioemTheme.get() === "dark" ? "light" : "dark", true),
  };
  apply(getInitial(), false);
  document.addEventListener("DOMContentLoaded", () => {
    const cur = window.BioemTheme.get();
    const btn = document.getElementById("themeToggle");
    if (btn) {
      btn.textContent = cur === "dark" ? "Light mode" : "Dark mode";
      btn.addEventListener("click", () => window.BioemTheme.toggle());
    }
  });
})();
