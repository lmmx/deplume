/* Zero-dependency procedural penmanship animation engine for deplume.animation.v1 specs.
 *
 * Reveals variable-width strokes directly along their intrinsic Frenet–Serret centreline
 * using progressive closed ink ribbons (L[0..p] -> tangent-aligned nib tip -> R[p..0] Z),
 * never stroke-dasharray perimeter tracing. Upon completion, each stroke swaps verbatim to
 * Deplume's exact curvature-aware cubic Bézier finished_d silhouette.
 */
(function (global) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function fmt(v) {
    return (Math.round(v * 100) / 100).toString();
  }

  function easeInOutCubic(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  /**
   * Find fractional sample index p ∈ [0, n - 1] corresponding to normalized draw time u ∈ [0, 1].
   */
  function timeToProgress(tArr, u) {
    const n = tArr.length;
    if (n <= 1 || u <= 0) return 0;
    if (u >= 1) return n - 1;
    let lo = 0;
    let hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (tArr[mid] <= u) lo = mid;
      else hi = mid;
    }
    const span = tArr[hi] - tArr[lo];
    const frac = span > 1e-9 ? clamp((u - tArr[lo]) / span, 0, 1) : 0;
    return lo + frac;
  }

  /**
   * Build a smooth progressive closed Frenet–Serret ink ribbon from station 0 to fractional
   * index `progress` ∈ [0, n - 1], capped at the live pen tip by a tangent-aligned quadratic
   * pointed-nib meniscus. Self-crossings never leak ink onto future passes.
   */
  function buildRibbonPath(lx, ly, rx, ry, cx, cy, progress) {
    const n = cx.length;
    if (n < 2 || progress <= 0.02) {
      return { d: "", tipX: cx[0] || 0, tipY: cy[0] || 0 };
    }
    const p = clamp(progress, 0, n - 1);
    const k = Math.min(n - 2, Math.floor(p));
    const f = p - k;

    const ltx = lerp(lx[k], lx[k + 1], f);
    const lty = lerp(ly[k], ly[k + 1], f);
    const rtx = lerp(rx[k], rx[k + 1], f);
    const rty = lerp(ry[k], ry[k + 1], f);
    const ctx = lerp(cx[k], cx[k + 1], f);
    const cty = lerp(cy[k], cy[k + 1], f);

    // Local unit tangent from spine chord for smooth pointed-nib tip cap
    const tdx = cx[k + 1] - cx[k];
    const tdy = cy[k + 1] - cy[k];
    const tlen = Math.hypot(tdx, tdy) || 1;
    const ux = tdx / tlen;
    const uy = tdy / tlen;
    const halfW = 0.5 * Math.hypot(ltx - rtx, lty - rty);
    const capExt = Math.min(Math.max(halfW * 0.85, 0.35), 4.5);
    const apexX = ctx + ux * capExt;
    const apexY = cty + uy * capExt;

    const lastIdx = f > 1e-4 ? k : k;
    const parts = new Array(2 * (lastIdx + 2) + 4);
    let m = 0;

    parts[m++] = "M" + fmt(lx[0]) + " " + fmt(ly[0]);
    for (let i = 1; i <= lastIdx; i++) {
      parts[m++] = "L" + fmt(lx[i]) + " " + fmt(ly[i]);
    }
    if (f > 1e-4) {
      parts[m++] = "L" + fmt(ltx) + " " + fmt(lty);
    }
    // Smooth quadratic nib cap around the moving apex
    parts[m++] = "Q" + fmt(apexX + (ltx - ctx) * 0.35) + " " + fmt(apexY + (lty - cty) * 0.35) + " " + fmt(apexX) + " " + fmt(apexY);
    parts[m++] = "Q" + fmt(apexX + (rtx - ctx) * 0.35) + " " + fmt(apexY + (rty - cty) * 0.35) + " " + fmt(rtx) + " " + fmt(rty);

    for (let i = lastIdx; i >= 0; i--) {
      parts[m++] = "L" + fmt(rx[i]) + " " + fmt(ry[i]);
    }
    parts[m++] = "Z";

    return { d: parts.slice(0, m).join(""), tipX: ctx, tipY: cty };
  }

  /**
   * Integrate an interpolated intrinsic spine from chord lengths & unwrapped chord angles
   * between two canonical uniform-u spine tracks sharing the same loop count.
   * Centers the integrated bounding box onto the interpolated target viewBox center so the
   * flourish bends organically in place without sliding across the stage.
   */
  function integrateIntrinsicMorph(spineA, stateA, spineB, stateB, tau) {
    const e = clamp(tau, 0, 1);
    const chA = spineA.ch;
    const chB = spineB.ch;
    const angA = spineA.ang;
    const angB = spineB.ang;
    const hlA = stateA.hl;
    const hlB = stateB.hl;
    const hrA = stateA.hr;
    const hrB = stateB.hr;
    const nSeg = chA.length;
    const n = nSeg + 1;

    const cx = new Float64Array(n);
    const cy = new Float64Array(n);
    const lx = new Float64Array(n);
    const ly = new Float64Array(n);
    const rx = new Float64Array(n);
    const ry = new Float64Array(n);

    // Align global mean angle cleanly to avoid unnecessary whole-figure spinning if identical
    let x = 0;
    let y = 0;
    cx[0] = 0;
    cy[0] = 0;
    for (let i = 0; i < nSeg; i++) {
      const ch = lerp(chA[i], chB[i], e);
      const a = lerp(angA[i], angB[i], e);
      x += ch * Math.cos(a);
      y += ch * Math.sin(a);
      cx[i + 1] = x;
      cy[i + 1] = y;
    }

    // Offset along local unit normals (-sin θ, cos θ) using interpolated half-widths
    let xmin = Infinity;
    let xmax = -Infinity;
    let ymin = Infinity;
    let ymax = -Infinity;

    for (let i = 0; i < n; i++) {
      const aPrev = i > 0 ? lerp(angA[i - 1], angB[i - 1], e) : lerp(angA[0], angB[0], e);
      const aNext = i < nSeg ? lerp(angA[i], angB[i], e) : lerp(angA[nSeg - 1], angB[nSeg - 1], e);
      const aTan = 0.5 * (aPrev + aNext);
      const nx = -Math.sin(aTan);
      const ny = Math.cos(aTan);
      const hl = lerp(hlA[i], hlB[i], e);
      const hr = lerp(hrA[i], hrB[i], e);

      const pxl = cx[i] + nx * hl;
      const pyl = cy[i] + ny * hl;
      const pxr = cx[i] - nx * hr;
      const pyr = cy[i] - ny * hr;
      lx[i] = pxl;
      ly[i] = pyl;
      rx[i] = pxr;
      ry[i] = pyr;

      if (pxl < xmin) xmin = pxl;
      if (pxl > xmax) xmax = pxl;
      if (pxr < xmin) xmin = pxr;
      if (pxr > xmax) xmax = pxr;
      if (pyl < ymin) ymin = pyl;
      if (pyl > ymax) ymax = pyl;
      if (pyr < ymin) ymin = pyr;
      if (pyr > ymax) ymax = pyr;
    }

    // Interpolate framing box and center integrated shape cleanly inside it
    const vbA = stateA.vb;
    const vbB = stateB.vb;
    const vx = lerp(vbA[0], vbB[0], e);
    const vy = lerp(vbA[1], vbB[1], e);
    const vw = lerp(vbA[2], vbB[2], e);
    const vh = lerp(vbA[3], vbB[3], e);

    const shiftX = vx + 0.5 * vw - 0.5 * (xmin + xmax);
    const shiftY = vy + 0.5 * vh - 0.5 * (ymin + ymax);

    const inkParts = new Array(2 * n + 2);
    const spParts = new Array(n);
    let m = 0;

    for (let i = 0; i < n; i++) {
      const slx = lx[i] + shiftX;
      const sly = ly[i] + shiftY;
      inkParts[m++] = (i === 0 ? "M" : "L") + fmt(slx) + " " + fmt(sly);
      spParts[i] = (i === 0 ? "M" : "L") + fmt(cx[i] + shiftX) + " " + fmt(cy[i] + shiftY);
    }
    for (let i = n - 1; i >= 0; i--) {
      inkParts[m++] = "L" + fmt(rx[i] + shiftX) + " " + fmt(ry[i] + shiftY);
    }
    inkParts[m++] = "Z";

    return {
      viewBox: fmt(vx) + " " + fmt(vy) + " " + fmt(vw) + " " + fmt(vh),
      inkD: inkParts.slice(0, m).join(""),
      spineD: spParts.join(""),
    };
  }

  /**
   * Build a clean standalone width morph directly along a fixed spine (no re-integration).
   */
  function buildWidthMorph(spine, hlA, hrA, hlB, hrB, tau) {
    const e = clamp(tau, 0, 1);
    const cx = spine.cx;
    const cy = spine.cy;
    const ang = spine.ang;
    const n = cx.length;
    const nSeg = ang.length;

    const parts = new Array(2 * n + 2);
    const rxArr = new Float64Array(n);
    const ryArr = new Float64Array(n);
    let m = 0;

    for (let i = 0; i < n; i++) {
      const aPrev = i > 0 ? ang[i - 1] : ang[0];
      const aNext = i < nSeg ? ang[i] : ang[nSeg - 1];
      const aTan = 0.5 * (aPrev + aNext);
      const nx = -Math.sin(aTan);
      const ny = Math.cos(aTan);
      const hl = lerp(hlA[i], hlB[i], e);
      const hr = lerp(hrA[i], hrB[i], e);
      parts[m++] = (i === 0 ? "M" : "L") + fmt(cx[i] + nx * hl) + " " + fmt(cy[i] + ny * hl);
      rxArr[i] = cx[i] - nx * hr;
      ryArr[i] = cy[i] - ny * hr;
    }
    for (let i = n - 1; i >= 0; i--) {
      parts[m++] = "L" + fmt(rxArr[i]) + " " + fmt(ryArr[i]);
    }
    parts[m++] = "Z";
    return parts.slice(0, m).join("");
  }

  /**
   * Mount a reusable document animation player inside `container` for any
   * `deplume.animation.v1` JSON payload. Preserves z_order and cutout `<mask>` layers.
   */
  function mountDocumentPlayer(container, animSpec, opts) {
    const options = opts || {};
    const vb = animSpec.view_box || [0, 0, 640, 360];
    const vbStr = vb.map((v) => fmt(v)).join(" ");
    const totalDur = Number(animSpec.total_duration_s || 0);
    const strokes = animSpec.strokes || [];

    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("xmlns", SVG_NS);
    svg.setAttribute("viewBox", vbStr);
    svg.setAttribute("class", options.svgClass || "dp-hero-svg");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", options.ariaLabel || "Procedural calligraphy drawn by Deplume");

    const hasCutouts = strokes.some((s) => s.polarity === "cutout");
    const pathEls = new Array(strokes.length);

    if (hasCutouts) {
      const defs = document.createElementNS(SVG_NS, "defs");
      svg.appendChild(defs);
      let bodyNodes = [];
      let maskIdx = 0;
      let i = 0;
      while (i < strokes.length) {
        if (strokes[i].polarity === "cutout") {
          const maskPaths = [];
          while (i < strokes.length && strokes[i].polarity === "cutout") {
            const st = strokes[i];
            const p = document.createElementNS(SVG_NS, "path");
            p.setAttribute("data-stroke-id", st.id);
            p.setAttribute("fill", "#000000");
            p.setAttribute("fill-rule", st.fill_rule || "nonzero");
            pathEls[i] = p;
            maskPaths.push(p);
            i++;
          }
          if (maskPaths.length && bodyNodes.length) {
            const mid = "dp-anim-mask-" + Math.random().toString(36).slice(2, 8) + "-" + maskIdx++;
            const mask = document.createElementNS(SVG_NS, "mask");
            mask.setAttribute("id", mid);
            mask.setAttribute("maskUnits", "userSpaceOnUse");
            mask.setAttribute("x", String(vb[0]));
            mask.setAttribute("y", String(vb[1]));
            mask.setAttribute("width", String(vb[2]));
            mask.setAttribute("height", String(vb[3]));
            const bgRect = document.createElementNS(SVG_NS, "rect");
            bgRect.setAttribute("x", String(vb[0]));
            bgRect.setAttribute("y", String(vb[1]));
            bgRect.setAttribute("width", String(vb[2]));
            bgRect.setAttribute("height", String(vb[3]));
            bgRect.setAttribute("fill", "#ffffff");
            mask.appendChild(bgRect);
            maskPaths.forEach((mp) => mask.appendChild(mp));
            defs.appendChild(mask);

            const g = document.createElementNS(SVG_NS, "g");
            g.setAttribute("mask", "url(#" + mid + ")");
            bodyNodes.forEach((n) => g.appendChild(n));
            bodyNodes = [g];
          }
        } else {
          const st = strokes[i];
          const p = document.createElementNS(SVG_NS, "path");
          p.setAttribute("data-stroke-id", st.id);
          p.setAttribute("class", "dp-anim-ink");
          p.setAttribute("fill", "currentColor");
          p.setAttribute("fill-rule", st.fill_rule || "nonzero");
          pathEls[i] = p;
          bodyNodes.push(p);
          i++;
        }
      }
      bodyNodes.forEach((n) => svg.appendChild(n));
    } else {
      strokes.forEach((st, idx) => {
        const p = document.createElementNS(SVG_NS, "path");
        p.setAttribute("data-stroke-id", st.id);
        p.setAttribute("class", "dp-anim-ink");
        p.setAttribute("fill", "currentColor");
        p.setAttribute("fill-rule", st.fill_rule || "nonzero");
        pathEls[idx] = p;
        svg.appendChild(p);
      });
    }

    // Subtle live nib indicator (shown only during active ink contact)
    const nibDot = document.createElementNS(SVG_NS, "circle");
    nibDot.setAttribute("class", "dp-nib-dot");
    const nibR = Math.max(2.0, Math.min(3.6, vb[2] * 0.0046));
    nibDot.setAttribute("r", fmt(nibR));
    nibDot.setAttribute("opacity", "0");
    svg.appendChild(nibDot);

    container.appendChild(svg);

    let rafId = 0;
    let startTs = 0;
    let isPlaying = false;
    let currentTime = 0;

    function notify(state) {
      if (typeof options.onStateChange === "function") {
        options.onStateChange(state);
      }
    }

    function applyTime(timeSec) {
      currentTime = clamp(timeSec, 0, totalDur);
      let activeTip = null;
      let activeOp = 0;

      for (let i = 0; i < strokes.length; i++) {
        const st = strokes[i];
        const el = pathEls[i];
        const t0 = st.start_time_s;
        const t1 = t0 + st.duration_s;

        if (currentTime <= t0 + 1e-5) {
          if (el.getAttribute("d") !== "") el.setAttribute("d", "");
        } else if (currentTime >= t1 - 1e-5) {
          if (el.dataset.done !== "1") {
            el.setAttribute("d", st.finished_d);
            el.dataset.done = "1";
          }
        } else {
          el.dataset.done = "0";
          const u = clamp((currentTime - t0) / Math.max(st.duration_s, 1e-6), 0, 1);
          const p = timeToProgress(st.t, u);
          const res = buildRibbonPath(st.lx, st.ly, st.rx, st.ry, st.cx, st.cy, p);
          el.setAttribute("d", res.d);
          if (res.d) {
            activeTip = { x: res.tipX, y: res.tipY };
            activeOp = u < 0.05 ? u / 0.05 : u > 0.94 ? (1 - u) / 0.06 : 0.92;
          }
        }
      }

      if (activeTip && currentTime < totalDur - 1e-4) {
        nibDot.setAttribute("cx", fmt(activeTip.x));
        nibDot.setAttribute("cy", fmt(activeTip.y));
        nibDot.setAttribute("opacity", fmt(activeOp));
      } else {
        nibDot.setAttribute("opacity", "0");
      }
    }

    function cancel() {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      isPlaying = false;
    }

    function step(ts) {
      if (!startTs) startTs = ts;
      const elapsed = (ts - startTs) / 1000;
      if (elapsed >= totalDur) {
        applyTime(totalDur);
        isPlaying = false;
        rafId = 0;
        notify("finished");
        return;
      }
      applyTime(elapsed);
      rafId = requestAnimationFrame(step);
    }

    function play() {
      cancel();
      strokes.forEach((_, i) => {
        pathEls[i].dataset.done = "0";
        pathEls[i].setAttribute("d", "");
      });
      startTs = 0;
      isPlaying = true;
      currentTime = 0;
      notify("playing");
      rafId = requestAnimationFrame(step);
    }

    function showFinished() {
      cancel();
      applyTime(totalDur);
      notify("finished");
    }

    function seekTo(timeSec) {
      cancel();
      applyTime(timeSec);
      notify(currentTime >= totalDur - 1e-4 ? "finished" : "paused");
    }

    function getState() {
      return {
        isPlaying,
        currentTime,
        totalDuration: totalDur,
        paths: pathEls.map((el) => el.getAttribute("d") || ""),
        finishedPaths: strokes.map((s) => s.finished_d),
      };
    }

    function destroy() {
      cancel();
      svg.remove();
    }

    return { svg, play, showFinished, seekTo, cancel, getState, destroy };
  }

  global.DeplumePlayer = {
    clamp,
    lerp,
    easeInOutCubic,
    timeToProgress,
    buildRibbonPath,
    integrateIntrinsicMorph,
    buildWidthMorph,
    mountDocumentPlayer,
  };
})(window);
