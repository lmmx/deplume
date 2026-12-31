/* Zero-dependency progressive enhancements for Deplume's living documentation cabinet. */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const REDUCED_MOTION_MQ = window.matchMedia
    ? window.matchMedia("(prefers-reduced-motion: reduce)")
    : { matches: false };

  function prefersReducedMotion() {
    return Boolean(REDUCED_MOTION_MQ && REDUCED_MOTION_MQ.matches);
  }

  function initHero(root) {
    if (root.dataset.dpReady === "1") return;
    root.dataset.dpReady = "1";

    const animUrl = root.dataset.anim;
    const stage = root.querySelector(".dp-hero-stage");
    const replayBtn = root.querySelector('[data-action="replay"]');
    if (!animUrl || !stage || !window.DeplumePlayer) return;

    fetch(animUrl)
      .then((res) => {
        if (!res.ok) throw new Error("Failed to load hero_animation.json");
        return res.json();
      })
      .then((animSpec) => {
        const player = window.DeplumePlayer.mountDocumentPlayer(stage, animSpec, {
          svgClass: "dp-hero-svg",
          ariaLabel: "Opposed double-whorl cartouche flourish drawn along its intrinsic centreline by Deplume",
          onStateChange(status) {
            root.dataset.animState = status;
            if (replayBtn) {
              replayBtn.setAttribute("aria-disabled", "false");
              replayBtn.dataset.state = status;
            }
          },
        });
        root._dpPlayer = player;
        root.classList.add("is-hydrated");

        if (prefersReducedMotion()) {
          player.showFinished();
        } else {
          // Subtle initial settle beat on arrival, draw once, then rest as finished artwork
          setTimeout(() => {
            if (!root._dpUserInteracted && document.contains(stage)) {
              player.play();
            }
          }, 160);
        }

        if (replayBtn) {
          replayBtn.addEventListener("click", () => {
            root._dpUserInteracted = true;
            if (prefersReducedMotion()) {
              player.showFinished();
            } else {
              player.play();
            }
          });
        }
      })
      .catch((err) => {
        console.warn("Deplume hero static fallback active:", err);
      });
  }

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
    const P = window.DeplumePlayer;
    const stage = root.querySelector(".dp-studio-stage");
    const carrierGroup = root.querySelector('[data-group="carrier"]');
    const loopsGroup = root.querySelector('[data-group="loops"]');
    const pressureGroup = root.querySelector('[data-group="pressure"]');
    const spineBtn = root.querySelector('[data-action="spine"]');
    const specBtn = root.querySelector('[data-action="spec"]');
    const redrawBtn = root.querySelector('[data-action="redraw"]');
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

    const inkPath = document.createElementNS(SVG_NS, "path");
    inkPath.setAttribute("class", "dp-ink-path");
    inkPath.setAttribute("fill-rule", "nonzero");
    svg.appendChild(inkPath);

    const spinePath = document.createElementNS(SVG_NS, "path");
    spinePath.setAttribute("class", "dp-spine-path");
    svg.appendChild(spinePath);

    const nibDot = document.createElementNS(SVG_NS, "circle");
    nibDot.setAttribute("class", "dp-nib-dot");
    nibDot.setAttribute("r", "3.2");
    nibDot.setAttribute("opacity", "0");
    svg.appendChild(nibDot);

    if (stage) stage.replaceChildren(svg);

    let rafId = 0;
    let activeKey = null;
    let transitionMode = "idle";

    function cancelAnim() {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      nibDot.setAttribute("opacity", "0");
      transitionMode = "idle";
      root.dataset.studioState = "idle";
    }

    function syncPressed(group, activeValue) {
      if (!group) return;
      group.querySelectorAll("button").forEach((btn) => {
        const match = String(btn.dataset.value) === String(activeValue);
        btn.setAttribute("aria-pressed", match ? "true" : "false");
      });
    }

    function getStateEntry(key) {
      return data.states[key] || null;
    }

    function getSpineEntry(entry) {
      if (!entry || !data.spines) return null;
      return data.spines[entry.spine_key] || null;
    }

    function applyFinished(entry) {
      const sp = getSpineEntry(entry);
      svg.setAttribute("viewBox", entry.viewBox);
      inkPath.setAttribute("d", (entry.paths && entry.paths[0]) || "");
      const spineD = sp ? sp.spine_d : entry.spine || "";
      spinePath.setAttribute("d", spineD);
      nibDot.setAttribute("opacity", "0");
      const nibR = Math.max(2.2, Math.min(4.0, (entry.vb ? entry.vb[2] : 500) * 0.0052));
      nibDot.setAttribute("r", nibR.toFixed(2));
    }

    function updateMeta(entry) {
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

    function computeRibbonCoords(spine, entry) {
      const cx = spine.cx;
      const cy = spine.cy;
      const ang = spine.ang;
      const hl = entry.hl;
      const hr = entry.hr;
      const n = cx.length;
      const nSeg = ang.length;
      const lx = new Float64Array(n);
      const ly = new Float64Array(n);
      const rx = new Float64Array(n);
      const ry = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const aPrev = i > 0 ? ang[i - 1] : ang[0];
        const aNext = i < nSeg ? ang[i] : ang[nSeg - 1];
        const aTan = 0.5 * (aPrev + aNext);
        const nx = -Math.sin(aTan);
        const ny = Math.cos(aTan);
        lx[i] = cx[i] + nx * hl[i];
        ly[i] = cy[i] + ny * hl[i];
        rx[i] = cx[i] - nx * hr[i];
        ry[i] = cy[i] - ny * hr[i];
      }
      return { lx, ly, rx, ry, cx, cy };
    }

    function animatePressureMorph(fromEntry, toEntry) {
      const spine = getSpineEntry(toEntry);
      if (!P || !spine || !fromEntry.hl || !toEntry.hl) {
        applyFinished(toEntry);
        return;
      }
      cancelAnim();
      transitionMode = "pressure_morph";
      root.dataset.studioState = "morphing-pressure";
      svg.setAttribute("viewBox", toEntry.viewBox);
      spinePath.setAttribute("d", spine.spine_d);
      const durMs = 360;
      let startTs = 0;

      function frame(ts) {
        if (!startTs) startTs = ts;
        const u = P.clamp((ts - startTs) / durMs, 0, 1);
        const e = P.easeInOutCubic(u);
        if (u >= 1) {
          applyFinished(toEntry);
          rafId = 0;
          transitionMode = "idle";
          root.dataset.studioState = "idle";
          return;
        }
        const d = P.buildWidthMorph(spine, fromEntry.hl, fromEntry.hr, toEntry.hl, toEntry.hr, e);
        inkPath.setAttribute("d", d);
        rafId = requestAnimationFrame(frame);
      }
      rafId = requestAnimationFrame(frame);
    }

    function animateCarrierMorph(fromEntry, toEntry) {
      const spineA = getSpineEntry(fromEntry);
      const spineB = getSpineEntry(toEntry);
      if (!P || !spineA || !spineB || !spineA.ch || !spineB.ch) {
        applyFinished(toEntry);
        return;
      }
      cancelAnim();
      transitionMode = "carrier_morph";
      root.dataset.studioState = "morphing-carrier";
      const durMs = 520;
      let startTs = 0;

      function frame(ts) {
        if (!startTs) startTs = ts;
        const u = P.clamp((ts - startTs) / durMs, 0, 1);
        const e = P.easeInOutCubic(u);
        if (u >= 1) {
          applyFinished(toEntry);
          rafId = 0;
          transitionMode = "idle";
          root.dataset.studioState = "idle";
          return;
        }
        const m = P.integrateIntrinsicMorph(spineA, fromEntry, spineB, toEntry, e);
        svg.setAttribute("viewBox", m.viewBox);
        inkPath.setAttribute("d", m.inkD);
        spinePath.setAttribute("d", m.spineD);
        rafId = requestAnimationFrame(frame);
      }
      rafId = requestAnimationFrame(frame);
    }

    function animateRedraw(entry) {
      const spine = getSpineEntry(entry);
      if (!P || !spine || !entry.hl || !entry.t) {
        applyFinished(entry);
        return;
      }
      cancelAnim();
      transitionMode = "redraw";
      root.dataset.studioState = "redrawing";
      svg.setAttribute("viewBox", entry.viewBox);
      spinePath.setAttribute("d", spine.spine_d);
      inkPath.setAttribute("d", "");

      const coords = computeRibbonCoords(spine, entry);
      const nibR = Math.max(2.2, Math.min(4.0, (entry.vb ? entry.vb[2] : 500) * 0.0052));
      nibDot.setAttribute("r", nibR.toFixed(2));
      const durMs = Math.max(950, (entry.duration_s || 1.25) * 1000);
      let startTs = 0;

      function frame(ts) {
        if (!startTs) startTs = ts;
        const u = P.clamp((ts - startTs) / durMs, 0, 1);
        if (u >= 1) {
          applyFinished(entry);
          rafId = 0;
          transitionMode = "idle";
          root.dataset.studioState = "idle";
          return;
        }
        const p = P.timeToProgress(entry.t, u);
        const res = P.buildRibbonPath(coords.lx, coords.ly, coords.rx, coords.ry, coords.cx, coords.cy, p);
        inkPath.setAttribute("d", res.d);
        if (res.d) {
          nibDot.setAttribute("cx", res.tipX.toFixed(2));
          nibDot.setAttribute("cy", res.tipY.toFixed(2));
          const op = u < 0.06 ? u / 0.06 : u > 0.93 ? (1 - u) / 0.07 : 0.92;
          nibDot.setAttribute("opacity", op.toFixed(2));
        }
        rafId = requestAnimationFrame(frame);
      }
      rafId = requestAnimationFrame(frame);
    }

    function transitionTo(nextKey, forceRedraw) {
      const nextEntry = getStateEntry(nextKey);
      if (!nextEntry) return;
      const prevEntry = activeKey ? getStateEntry(activeKey) : null;
      activeKey = nextKey;
      updateMeta(nextEntry);

      if (!prevEntry || prefersReducedMotion()) {
        cancelAnim();
        applyFinished(nextEntry);
        return;
      }

      if (forceRedraw || prevEntry.loops !== nextEntry.loops) {
        animateRedraw(nextEntry);
      } else if (prevEntry.carrier !== nextEntry.carrier) {
        animateCarrierMorph(prevEntry, nextEntry);
      } else if (prevEntry.pressure !== nextEntry.pressure) {
        animatePressureMorph(prevEntry, nextEntry);
      } else {
        cancelAnim();
        applyFinished(nextEntry);
      }
    }

    function bindGroup(group, key, transform) {
      if (!group) return;
      group.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          state[key] = transform ? transform(btn.dataset.value) : btn.dataset.value;
          transitionTo(`${state.carrier}|${state.loops}|${state.pressure}`, false);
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
    if (redrawBtn) {
      redrawBtn.addEventListener("click", () => {
        if (!activeKey) return;
        transitionTo(activeKey, true);
      });
    }
    if (dlBtn) {
      dlBtn.addEventListener("click", () => {
        const entry = getStateEntry(`${state.carrier}|${state.loops}|${state.pressure}`);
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

    // Initial render rests cleanly in the finished default state
    transitionTo(`${state.carrier}|${state.loops}|${state.pressure}`, false);

    // Verification & debugging handle
    root._dpStudio = {
      getState() {
        return {
          activeKey,
          transitionMode,
          viewBox: svg.getAttribute("viewBox"),
          inkD: inkPath.getAttribute("d") || "",
          spineD: spinePath.getAttribute("d") || "",
          finishedD: activeKey && data.states[activeKey] ? data.states[activeKey].paths[0] : "",
        };
      },
      previewCarrierMorph(fromKey, toKey, tau) {
        cancelAnim();
        const a = getStateEntry(fromKey);
        const b = getStateEntry(toKey);
        if (!a || !b || !P) return;
        const m = P.integrateIntrinsicMorph(getSpineEntry(a), a, getSpineEntry(b), b, tau);
        svg.setAttribute("viewBox", m.viewBox);
        inkPath.setAttribute("d", m.inkD);
        spinePath.setAttribute("d", m.spineD);
      },
      previewRedraw(key, u) {
        cancelAnim();
        const entry = getStateEntry(key);
        const sp = getSpineEntry(entry);
        if (!entry || !sp || !P) return;
        const coords = computeRibbonCoords(sp, entry);
        const p = P.timeToProgress(entry.t, u);
        const res = P.buildRibbonPath(coords.lx, coords.ly, coords.rx, coords.ry, coords.cx, coords.cy, p);
        svg.setAttribute("viewBox", entry.viewBox);
        inkPath.setAttribute("d", res.d);
        spinePath.setAttribute("d", sp.spine_d);
        nibDot.setAttribute("cx", res.tipX.toFixed(2));
        nibDot.setAttribute("cy", res.tipY.toFixed(2));
        nibDot.setAttribute("opacity", "0.92");
      },
      finishCurrent() {
        if (!activeKey) return;
        cancelAnim();
        applyFinished(getStateEntry(activeKey));
      },
    };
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
    document.querySelectorAll(".dp-hero-player").forEach(initHero);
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
