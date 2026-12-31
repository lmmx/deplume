/* Zero-dependency progressive enhancements for Deplume's documentation cabinet. */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  function initStudio(root) {
    if (root.dataset.dpReady === "1") return;
    root.dataset.dpReady = "1";

    const dataUrl = root.dataset.src;
    if (!dataUrl) return;

    fetch(dataUrl)
      .then((res) => {
        if (!res.ok) throw new Error("Failed to load studio_data.json");
        return res.json();
      })
      .then((data) => mountStudio(root, data))
      .catch((err) => {
        console.warn("Deplume studio fallback active:", err);
      });
  }

  function mountStudio(root, data) {
    const stage = root.querySelector(".dp-studio-stage");
    const carrierGroup = root.querySelector('[data-group="carrier"]');
    const loopsGroup = root.querySelector('[data-group="loops"]');
    const pressureGroup = root.querySelector('[data-group="pressure"]');
    const spineBtn = root.querySelector('[data-action="spine"]');
    const specBtn = root.querySelector('[data-action="spec"]');
    const dlBtn = root.querySelector('[data-action="download"]');
    const metricsEl = root.querySelector(".dp-studio-metrics");
    const specEl = root.querySelector(".dp-studio-spec");

    const defaults = (data.default_state || "arched|8|1.00").split("|");
    const state = {
      carrier: defaults[0] || "arched",
      loops: Number(defaults[1] || 8),
      pressure: defaults[2] || "1.00",
    };

    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Interactive calligraphic flourish rendered by Deplume");
    svg.setAttribute("xmlns", SVG_NS);

    function syncPressed(group, activeValue) {
      if (!group) return;
      group.querySelectorAll("button").forEach((btn) => {
        const match = String(btn.dataset.value) === String(activeValue);
        btn.setAttribute("aria-pressed", match ? "true" : "false");
      });
    }

    function render() {
      const key = `${state.carrier}|${state.loops}|${state.pressure}`;
      const entry = data.states[key];
      if (!entry) return;

      svg.setAttribute("viewBox", entry.viewBox);
      svg.replaceChildren();
      (entry.paths || []).forEach((d) => {
        const p = document.createElementNS(SVG_NS, "path");
        p.setAttribute("d", d);
        p.setAttribute("class", "dp-ink-path");
        p.setAttribute("fill-rule", "nonzero");
        svg.appendChild(p);
      });
      if (entry.spine) {
        const sp = document.createElementNS(SVG_NS, "path");
        sp.setAttribute("d", entry.spine);
        sp.setAttribute("class", "dp-spine-path");
        svg.appendChild(sp);
      }

      if (stage) {
        stage.replaceChildren(svg);
      }
      syncPressed(carrierGroup, state.carrier);
      syncPressed(loopsGroup, state.loops);
      syncPressed(pressureGroup, state.pressure);

      if (metricsEl) {
        metricsEl.innerHTML =
          `<span><b>${entry.loops}</b> loops</span>` +
          `<span><b>${entry.length_px}</b> px arc</span>` +
          `<span><b>${entry.max_width_px}</b> px max shade</span>` +
          `<span><b>${entry.n_cubics}</b> cubic segments</span>`;
      }
      if (specEl) {
        specEl.textContent = JSON.stringify(entry.spec, null, 2);
      }
    }

    function bindGroup(group, key, transform) {
      if (!group) return;
      group.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          state[key] = transform ? transform(btn.dataset.value) : btn.dataset.value;
          render();
        });
      });
    }

    bindGroup(carrierGroup, "carrier");
    bindGroup(loopsGroup, "loops", Number);
    bindGroup(pressureGroup, "pressure");

    if (spineBtn) {
      spineBtn.addEventListener("click", () => {
        const next = !root.classList.contains("show-spine");
        root.classList.toggle("show-spine", next);
        spineBtn.setAttribute("aria-pressed", next ? "true" : "false");
      });
    }
    if (specBtn && specEl) {
      specBtn.addEventListener("click", () => {
        const willShow = specEl.hasAttribute("hidden");
        if (willShow) specEl.removeAttribute("hidden");
        else specEl.setAttribute("hidden", "");
        specBtn.setAttribute("aria-pressed", willShow ? "true" : "false");
      });
    }
    if (dlBtn) {
      dlBtn.addEventListener("click", () => {
        const key = `${state.carrier}|${state.loops}|${state.pressure}`;
        const entry = data.states[key];
        if (!entry) return;
        const isDark = document.body.getAttribute("data-md-color-scheme") === "slate";
        const ink = isDark ? "#FAF7F0" : "#141316";
        const pathsXml = (entry.paths || [])
          .map((d) => `  <path d="${d}" fill="${ink}" fill-rule="nonzero"/>`)
          .join("\n");
        const outSvg =
          `<?xml version="1.0" encoding="UTF-8"?>\n` +
          `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${entry.viewBox}">\n${pathsXml}\n</svg>\n`;
        const blob = new Blob([outSvg], { type: "image/svg+xml" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `deplume-${state.carrier}-${state.loops}loops.svg`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
    }

    render();
  }

  function initPipeline(root) {
    if (root.dataset.dpReady === "1") return;
    root.dataset.dpReady = "1";

    const tabs = Array.from(root.querySelectorAll('.dp-stage-tabs button[role="tab"]'));
    const panels = Array.from(root.querySelectorAll(".dp-stage-panel"));
    const caption = root.querySelector(".dp-pipeline-caption");
    const refBtn = root.querySelector('[data-action="toggle-ref"]');

    function selectStage(idx) {
      tabs.forEach((btn, i) => {
        btn.setAttribute("aria-selected", i === idx ? "true" : "false");
      });
      panels.forEach((panel, i) => {
        if (i === idx) panel.removeAttribute("hidden");
        else panel.setAttribute("hidden", "");
      });
      const activePanel = panels[idx];
      if (caption && activePanel && activePanel.dataset.caption) {
        caption.innerHTML = activePanel.dataset.caption;
      }
      if (refBtn && activePanel) {
        const supportsRef = activePanel.dataset.refOverlay === "true";
        refBtn.disabled = !supportsRef;
        refBtn.style.opacity = supportsRef ? "1" : "0.45";
      }
    }

    tabs.forEach((btn, i) => {
      btn.addEventListener("click", () => selectStage(i));
    });

    if (refBtn) {
      refBtn.addEventListener("click", () => {
        if (refBtn.disabled) return;
        const next = !root.classList.contains("show-ref");
        root.classList.toggle("show-ref", next);
        refBtn.setAttribute("aria-pressed", next ? "true" : "false");
      });
    }

    selectStage(0);
  }

  function initCompare(root) {
    if (root.dataset.dpReady === "1") return;
    root.dataset.dpReady = "1";

    const tabs = Array.from(root.querySelectorAll('.dp-compare-tabs button[role="tab"]'));
    const panels = Array.from(root.querySelectorAll(".dp-compare-panel"));

    function select(idx) {
      tabs.forEach((btn, i) => btn.setAttribute("aria-selected", i === idx ? "true" : "false"));
      panels.forEach((panel, i) => {
        if (i === idx) panel.removeAttribute("hidden");
        else panel.setAttribute("hidden", "");
      });
    }

    tabs.forEach((btn, i) => btn.addEventListener("click", () => select(i)));
    select(0);
  }

  function initGallery(root) {
    if (root.dataset.dpReady === "1") return;
    root.dataset.dpReady = "1";

    const filterBtns = Array.from(root.querySelectorAll(".dp-filter-btn"));
    const plates = Array.from(root.querySelectorAll(".dp-plate"));
    const spineBtn = root.querySelector('[data-action="gallery-spines"]');
    const countEl = root.querySelector("[data-gallery-count]");

    function applyFilter(cat) {
      let shown = 0;
      plates.forEach((el) => {
        const cats = (el.dataset.category || "").split(/\s+/);
        const match = cat === "all" || cats.includes(cat);
        if (match) {
          el.removeAttribute("hidden");
          shown += 1;
        } else {
          el.setAttribute("hidden", "");
        }
      });
      filterBtns.forEach((btn) => {
        btn.setAttribute("aria-pressed", btn.dataset.filter === cat ? "true" : "false");
      });
      if (countEl) {
        countEl.textContent = `${shown} plate${shown === 1 ? "" : "s"}`;
      }
    }

    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => applyFilter(btn.dataset.filter || "all"));
    });

    if (spineBtn) {
      spineBtn.addEventListener("click", () => {
        const next = !root.classList.contains("show-spines");
        root.classList.toggle("show-spines", next);
        spineBtn.setAttribute("aria-pressed", next ? "true" : "false");
      });
    }

    applyFilter("all");
  }

  function boot() {
    document.querySelectorAll(".dp-studio").forEach(initStudio);
    document.querySelectorAll(".dp-pipeline").forEach(initPipeline);
    document.querySelectorAll(".dp-compare").forEach(initCompare);
    document.querySelectorAll(".dp-gallery").forEach(initGallery);
  }

  if (typeof window.document$ !== "undefined" && window.document$.subscribe) {
    window.document$.subscribe(boot);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
