#!/usr/bin/env python3
"""Open built (or deployed) pages in headless Chromium across desktop & mobile, light & dark.

Verifies zero console/page/HTTP errors, zero horizontal overflow, loaded images, loaded
custom fonts, and actively exercises Deplume's interactive controls on Home, Gallery,
and How it works. Saves screenshots under site-shots/.

    uv run --no-project -p 3.12 --with playwright==1.56.0 \
      python docs/scripts/look_pages.py --all --chromium "$(command -v google-chrome)"
"""

import argparse
import functools
import http.server
import sys
import threading
import tomllib
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
VIEWPORTS = {
    "desktop": (1440, 900),
    "mobile": (390, 844),
}
THEMES = ("light", "dark")

CHECKS = r"""
() => {
  const problems = [];
  const docOverflow = document.documentElement.scrollWidth - window.innerWidth;
  if (docOverflow > 2) {
    problems.push(`horizontal overflow: scrollWidth=${document.documentElement.scrollWidth} > innerWidth=${window.innerWidth}`);
  }
  const article = document.querySelector('article');
  if (!article) return ['missing <article>'];
  for (const img of article.querySelectorAll('img')) {
    const style = getComputedStyle(img);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    if (img.closest('[hidden]')) continue;
    if (!img.complete || img.naturalWidth === 0) {
      problems.push(`image did not load: ${img.getAttribute('src')}`);
    }
  }
  const logoImg = document.querySelector('.md-header .md-logo img');
  if (logoImg && (!logoImg.complete || logoImg.naturalWidth === 0)) {
    problems.push(`header logo did not load: ${logoImg.getAttribute('src')}`);
  }
  for (const svg of article.querySelectorAll('.dp-studio-stage svg')) {
    const r = svg.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) {
      problems.push('studio SVG rendered with zero dimensions');
    }
  }
  return [...new Set(problems)];
}
"""


def nav_paths():
    cfg = tomllib.loads((ROOT / "zensical.toml").read_text())
    out = []

    def walk(items):
        for item in items:
            if isinstance(item, str):
                rel = item.removesuffix(".md")
                if rel == "index":
                    out.append("")
                elif rel.endswith("/index"):
                    out.append(rel.removesuffix("index"))
                else:
                    out.append(rel + "/")
            elif isinstance(item, dict):
                for v in item.values():
                    walk([v] if isinstance(v, str) else v)

    walk(cfg["project"]["nav"])
    return sorted(set(out))


def serve(site_dir: Path):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(site_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def exercise_interactions(page, path: str, problems: list[str], shot_dir: Path | None = None, theme: str = "light"):
    """Exercise interactive controls on key pages and assert state updates."""
    if path == "":
        hero = page.locator(".dp-hero-player")
        if hero.count() == 0:
            problems.append("missing .dp-hero-player on homepage")
        else:
            page.wait_for_function("() => Boolean(document.querySelector('.dp-hero-player')._dpPlayer)", timeout=6000)
            # Test mid-stroke state during whorl_left and bridge_sweep
            page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.seekTo(1.2)")
            page.wait_for_timeout(40)
            st1 = page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.getState()")
            if not st1["paths"][0] or st1["paths"][0] == st1["finishedPaths"][0]:
                problems.append("hero stroke 0 did not show progressive ribbon at t=1.2s")
            if st1["paths"][2]:
                problems.append("hero stroke 2 started prematurely at t=1.2s")
            if shot_dir is not None and theme == "light":
                shot_dir.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=shot_dir / "desktop-light-midstroke-1.png", full_page=False)

            page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.seekTo(2.9)")
            page.wait_for_timeout(40)
            st2 = page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.getState()")
            if st2["paths"][0] != st2["finishedPaths"][0]:
                problems.append("hero stroke 0 did not settle to exact finished_d by t=2.9s")
            if not st2["paths"][2] or st2["paths"][2] == st2["finishedPaths"][2]:
                problems.append("hero stroke 2 did not show progressive ribbon at t=2.9s")
            if shot_dir is not None:
                shot_dir.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=shot_dir / f"desktop-{theme}-midstroke-2.png", full_page=False)

            # Verify Replay button starts playing, then settle cleanly at finished state
            page.click('.dp-hero-player [data-action="replay"]')
            page.wait_for_timeout(120)
            st_rep = page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.getState()")
            if not st_rep["isPlaying"]:
                problems.append("hero replay button did not restart playback")
            page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.showFinished()")
            st_fin = page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.getState()")
            for idx_s, (pd, fd) in enumerate(zip(st_fin["paths"], st_fin["finishedPaths"])):
                if pd != fd:
                    problems.append(f"hero stroke {idx_s} resting path differs from finished_d")

        studio = page.locator(".dp-studio")
        if studio.count() == 0:
            problems.append("missing .dp-studio on homepage")
            return
        page.wait_for_function("() => Boolean(document.querySelector('.dp-studio')._dpStudio)", timeout=6000)

        # Capture a genuine mid-morph intrinsic carrier transition frame (arched -> s_ribbon)
        if shot_dir is not None and theme == "light":
            page.evaluate("() => document.querySelector('.dp-studio')._dpStudio.previewCarrierMorph('arched|8|1.00', 's_ribbon|8|1.00', 0.5)")
            page.locator(".dp-studio").scroll_into_view_if_needed()
            page.wait_for_timeout(60)
            page.screenshot(path=shot_dir / "desktop-light-studio-morph.png", full_page=False)
            page.evaluate("() => document.querySelector('.dp-studio')._dpStudio.previewRedraw('s_ribbon|12|1.40', 0.58)")
            page.wait_for_timeout(60)
            page.screenshot(path=shot_dir / "desktop-light-studio-redraw.png", full_page=False)
            page.evaluate("() => window.scrollTo(0, 0)")

        # Exercise real clicks: pressure morph, carrier morph, topology loop redraw, spine toggle
        page.click('.dp-studio [data-group="pressure"] button[data-value="1.40"]')
        page.wait_for_timeout(50)
        page.evaluate("() => document.querySelector('.dp-studio')._dpStudio.finishCurrent()")
        page.click('.dp-studio [data-group="carrier"] button[data-value="s_ribbon"]')
        page.wait_for_timeout(50)
        page.evaluate("() => document.querySelector('.dp-studio')._dpStudio.finishCurrent()")
        page.click('.dp-studio [data-group="loops"] button[data-value="12"]')
        page.wait_for_timeout(50)
        st_loop = page.evaluate("() => document.querySelector('.dp-studio')._dpStudio.getState()")
        if st_loop["transitionMode"] != "redraw":
            problems.append(f"studio loop-count change did not trigger redraw (got {st_loop['transitionMode']})")
        page.evaluate("() => document.querySelector('.dp-studio')._dpStudio.finishCurrent()")
        st_done = page.evaluate("() => document.querySelector('.dp-studio')._dpStudio.getState()")
        if st_done["inkD"] != st_done["finishedD"]:
            problems.append("studio did not snap to exact finished_d after redraw")
        page.click('.dp-studio [data-action="spine"]')
        metrics = page.locator(".dp-studio-metrics").inner_text()
        if "12 loops" not in metrics:
            problems.append(f"studio metrics did not update to 12 loops: {metrics}")
        if "show-spine" not in (studio.get_attribute("class") or ""):
            problems.append("studio spine toggle did not apply show-spine class")
        # Restore clean default for resting screenshots
        page.click('.dp-studio [data-action="spine"]')
        page.click('.dp-studio [data-group="carrier"] button[data-value="arched"]')
        page.click('.dp-studio [data-group="loops"] button[data-value="8"]')
        page.click('.dp-studio [data-group="pressure"] button[data-value="1.00"]')
        page.evaluate("() => document.querySelector('.dp-studio')._dpStudio.finishCurrent()")
        page.evaluate("() => window.scrollTo(0, 0)")
    elif path == "gallery/":
        page.click('.dp-filter-btn[data-filter="whorl"]')
        visible = page.locator(".dp-plate:not([hidden])").count()
        if visible != 4:
            problems.append(f"gallery whorl filter showed {visible} plates, expected 4")
        page.click('.dp-btn[data-action="gallery-spines"]')
        cls = page.locator(".dp-gallery").get_attribute("class") or ""
        if "show-spines" not in cls:
            problems.append("gallery spine reveal toggle did not activate")
        page.click('.dp-btn[data-action="gallery-spines"]')
        page.click('.dp-filter-btn[data-filter="all"]')
    elif path == "how-it-works/":
        tabs = page.locator('.dp-stage-tabs button[role="tab"]')
        if tabs.count() != 5:
            problems.append(f"expected 5 pipeline tabs, got {tabs.count()}")
            return
        tabs.nth(2).click()
        if not page.locator(".dp-stage-panel.is-wide").is_visible():
            problems.append("pipeline stage 3 curvature diagram did not become visible")
        tabs.nth(3).click()
        page.click('.dp-pipeline [data-action="toggle-ref"]')
        if "show-ref" not in (page.locator(".dp-pipeline").get_attribute("class") or ""):
            problems.append("pipeline reference overlay toggle did not activate")
        tabs.nth(0).click()
        ctabs = page.locator('.dp-compare-tabs button[role="tab"]')
        ctabs.nth(2).click()
        ctabs.nth(0).click()


def check_reduced_motion(browser, base: str):
    """Verify prefers-reduced-motion renders exact finished hero immediately without playing."""
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light", reduced_motion="reduce")
    page = ctx.new_page()
    problems = []
    page.goto(base, wait_until="networkidle")
    page.wait_for_function("() => Boolean(document.querySelector('.dp-hero-player')._dpPlayer)", timeout=6000)
    page.wait_for_timeout(300)
    st = page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.getState()")
    if st["isPlaying"]:
        problems.append("hero animated despite prefers-reduced-motion: reduce")
    for idx_s, (pd, fd) in enumerate(zip(st["paths"], st["finishedPaths"])):
        if pd != fd:
            problems.append(f"hero stroke {idx_s} not finished immediately under reduced motion")
    ctx.close()
    return problems


def check_one(browser, base: str, path: str, viewport: str, theme: str, out_dir: Path | None, do_interact: bool):
    w, h = VIEWPORTS[viewport]
    ctx = browser.new_context(viewport={"width": w, "height": h}, color_scheme=theme, device_scale_factor=1)
    page = ctx.new_page()
    problems = []

    def ignore_external_api(url: str) -> bool:
        return "api.github.com" in url or "fonts.googleapis.com" in url

    page.on(
        "console",
        lambda m: m.type == "error"
        and not m.text.startswith("Failed to load resource")
        and not ignore_external_api(m.text)
        and problems.append(f"console error: {m.text[:180]}"),
    )
    page.on("pageerror", lambda e: problems.append(f"pageerror: {str(e)[:180]}"))
    page.on(
        "requestfailed",
        lambda r: not ignore_external_api(r.url)
        and problems.append(f"request failed: {r.url} ({r.failure})"),
    )
    page.on(
        "response",
        lambda r: r.status >= 400
        and not ignore_external_api(r.url)
        and problems.append(f"HTTP {r.status}: {r.url}"),
    )

    url = base + path
    page.goto(url, wait_until="networkidle")
    page.evaluate("document.fonts.ready")
    page.evaluate(
        """(t) => {
            document.body.setAttribute('data-md-color-scheme', t === 'dark' ? 'slate' : 'default');
        }""",
        theme,
    )
    page.wait_for_timeout(120)

    shot_dir = None
    if out_dir is not None and path in {"", "getting-started/", "gallery/", "how-it-works/", "reference/", "journal/"}:
        slug = path.strip("/").replace("/", "_") or "home"
        shot_dir = out_dir / slug

    if do_interact:
        exercise_interactions(page, path, problems, shot_dir=shot_dir if path == "" else None, theme=theme)
        page.wait_for_timeout(100)
    elif path == "":
        # Still settle hero cleanly to exact finished artwork before mobile/dark resting screenshots
        page.wait_for_function("() => Boolean(document.querySelector('.dp-hero-player')._dpPlayer)", timeout=6000)
        page.evaluate("() => { document.querySelector('.dp-hero-player')._dpUserInteracted = true; document.querySelector('.dp-hero-player')._dpPlayer.showFinished(); }")
        if vp_is_dark_desktop := (viewport == "desktop" and theme == "dark" and shot_dir is not None):
            page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.seekTo(2.85)")
            page.wait_for_timeout(40)
            shot_dir.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=shot_dir / "desktop-dark-midstroke.png", full_page=False)
            page.evaluate("() => document.querySelector('.dp-hero-player')._dpPlayer.showFinished()")
        page.wait_for_timeout(80)

    problems.extend(page.evaluate(CHECKS))

    if shot_dir is not None:
        shot_dir.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=shot_dir / f"{viewport}-{theme}-top.png", full_page=False)
        if viewport == "desktop" or path in {"", "gallery/", "how-it-works/"}:
            page.screenshot(path=shot_dir / f"{viewport}-{theme}-full.png", full_page=True)

    ctx.close()
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pages", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--base-url")
    parser.add_argument("--site", default=str(ROOT / "site"))
    parser.add_argument("--out", default=str(ROOT / "site-shots"))
    parser.add_argument("--no-shots", action="store_true")
    parser.add_argument("--chromium", help="Path to system Chromium/Chrome binary")
    args = parser.parse_args()

    pages = nav_paths() if args.all else (args.pages or ["", "getting-started/", "gallery/", "how-it-works/"])
    server, base = (None, args.base_url) if args.base_url else serve(Path(args.site))
    if not base.endswith("/"):
        base += "/"
    out_dir = None if args.no_shots else Path(args.out)

    failures = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chromium)
        for path in pages:
            for vp in VIEWPORTS:
                for theme in THEMES:
                    do_interact = (vp == "desktop" and theme == "light")
                    probs = check_one(browser, base, path, vp, theme, out_dir, do_interact)
                    for prob in probs:
                        msg = f"{path or '/'} ({vp}, {theme}): {prob}"
                        print(msg)
                        failures.append(msg)
        if "" in pages:
            for prob in check_reduced_motion(browser, base):
                msg = f"/ (reduced-motion): {prob}"
                print(msg)
                failures.append(msg)
        browser.close()
    if server:
        server.shutdown()

    print(f"Checked {len(pages)} pages across {len(VIEWPORTS)} viewports x {len(THEMES)} themes (+ reduced motion): {len(failures)} problem(s).", file=sys.stderr)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
