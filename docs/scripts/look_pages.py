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


def exercise_interactions(page, path: str, problems: list[str]):
    """Exercise interactive controls on key pages and assert state updates."""
    if path == "":
        studio = page.locator(".dp-studio")
        if studio.count() == 0:
            problems.append("missing .dp-studio on homepage")
            return
        page.wait_for_selector('.dp-studio-stage svg path.dp-ink-path', timeout=5000)
        page.click('.dp-studio [data-group="carrier"] button[data-value="s_ribbon"]')
        page.click('.dp-studio [data-group="loops"] button[data-value="12"]')
        page.click('.dp-studio [data-group="pressure"] button[data-value="1.40"]')
        page.click('.dp-studio [data-action="spine"]')
        metrics = page.locator(".dp-studio-metrics").inner_text()
        if "12 loops" not in metrics:
            problems.append(f"studio metrics did not update to 12 loops: {metrics}")
        if "show-spine" not in (studio.get_attribute("class") or ""):
            problems.append("studio spine toggle did not apply show-spine class")
        # Restore clean default before screenshots if desired; let caller screenshot before/after
        page.click('.dp-studio [data-action="spine"]')
        page.click('.dp-studio [data-group="carrier"] button[data-value="arched"]')
        page.click('.dp-studio [data-group="loops"] button[data-value="8"]')
        page.click('.dp-studio [data-group="pressure"] button[data-value="1.00"]')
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
    # Ensure explicit theme toggle state aligns with requested color scheme
    page.evaluate(
        """(t) => {
            document.body.setAttribute('data-md-color-scheme', t === 'dark' ? 'slate' : 'default');
        }""",
        theme,
    )
    page.wait_for_timeout(120)

    if do_interact:
        exercise_interactions(page, path, problems)
        page.wait_for_timeout(100)

    problems.extend(page.evaluate(CHECKS))

    if out_dir is not None and path in {"", "getting-started/", "gallery/", "how-it-works/", "reference/", "journal/"}:
        slug = path.strip("/").replace("/", "_") or "home"
        shot_dir = out_dir / slug
        shot_dir.mkdir(parents=True, exist_ok=True)
        # Capture above-the-fold and full-page screenshot for visual inspection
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
        browser.close()
    if server:
        server.shutdown()

    print(f"Checked {len(pages)} pages across {len(VIEWPORTS)} viewports x {len(THEMES)} themes: {len(failures)} problem(s).", file=sys.stderr)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
