#!/usr/bin/env python3
"""Check Deplume's documentation site sources and built output.

    python docs/scripts/check_site.py [--site DIR]

- Every page under docs/site/ is in the nav of zensical.toml, and every nav entry exists.
- Every internal link, image, stylesheet, and preview URL in the built site resolves under
  the base path of site_url (/deplume/ on GitHub Pages) with its #anchor present.
- Every nav page has a front-matter description listed once in llmstxt with the same text,
  and llms.txt, llms-full.txt, and each page's Markdown copy exist in the build.
- No private reference paths appear in docs/site/ or the built site.
"""

import argparse
import re
import sys
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

ROOT = Path(__file__).resolve().parents[2]
PREVIEW_URLS = {"og:image", "og:url", "twitter:image"}
PRIVATE_RE = re.compile(r"(journal/private-references|journal/private-renders|data/private|/home/[^/]+/upload)")


def nav_pages(nav):
    for entry in nav:
        if isinstance(entry, str):
            yield entry
        elif isinstance(entry, dict):
            for value in entry.values():
                yield from nav_pages([value] if isinstance(value, str) else value)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.ids = [], set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "a" and attrs.get("name"):
            self.ids.add(attrs["name"])
        if tag == "meta" and (attrs.get("property") or attrs.get("name")) in PREVIEW_URLS:
            if attrs.get("content"):
                self.links.append(attrs["content"])
        for key in ("href", "src", "data-src", "data-anim"):
            value = attrs.get(key)
            if value and not (tag == "link" and attrs.get("rel") in ("preconnect", "dns-prefetch")):
                self.links.append(value)


def check_nav(config, problems):
    docs = ROOT / config["project"]["docs_dir"]
    pages = {p.relative_to(docs).as_posix() for p in docs.rglob("*.md")}
    listed = set(nav_pages(config["project"]["nav"]))
    for page in sorted(pages - listed):
        problems.append(f"not in the nav: {page}")
    for page in sorted(listed - pages):
        problems.append(f"in the nav but missing: {page}")


def check_links(config, site, problems):
    base = urlparse(config["project"]["site_url"]).path
    parsed = {}
    for html_file in site.rglob("*.html"):
        p = Links()
        p.feed(html_file.read_text(errors="replace"))
        parsed[html_file] = p

    def target(url_path):
        if not url_path.startswith(base):
            return None
        rel = unquote(url_path[len(base) :])
        path = site / rel
        if url_path.endswith("/") or path.is_dir():
            path = path / "index.html"
        return path

    checked = 0
    for html_file, p in sorted(parsed.items()):
        page_url = base + html_file.relative_to(site).as_posix()
        if page_url.endswith("index.html"):
            page_url = page_url[: -len("index.html")]
        for link in p.links:
            if (
                urlparse(link).scheme
                and urlparse(link).netloc
                and not link.startswith(config["project"]["site_url"])
            ):
                continue
            if link.startswith(("mailto:", "javascript:", "data:")):
                continue
            url = urlparse(urljoin("https://host" + page_url, link))
            path = target(url.path)
            checked += 1
            where = html_file.relative_to(site).as_posix()
            if path is None:
                problems.append(f"{where}: {link} leaves the base path {base}")
            elif not path.exists():
                problems.append(f"{where}: {link} -> missing {path.relative_to(site)}")
            elif url.fragment and path.suffix == ".html":
                ids = parsed[path].ids if path in parsed else set()
                if url.fragment not in ids:
                    problems.append(f"{where}: {link} -> no #{url.fragment}")
    return checked


def md_copy(site, page):
    if page == "index.md" or page.endswith("/index.md"):
        return site / page
    return site / page.removesuffix(".md") / "index.md"


def check_llms(config, site, problems):
    docs = ROOT / config["project"]["docs_dir"]
    sections = config["project"]["plugins"]["llmstxt"]["sections"]
    listed = [entry for entries in sections.values() for item in entries for entry in item.items()]
    paths = [path for path, _ in listed]
    for page in sorted({p for p in paths if paths.count(p) > 1}):
        problems.append(f"listed more than once in llmstxt sections: {page}")
    for page in nav_pages(config["project"]["nav"]):
        text = (docs / page).read_text() if (docs / page).exists() else ""
        m = re.match(r'---\n(?:.*\n)*?description: "(.*)"\n(?:.*\n)*?---\n', text)
        if not m:
            problems.append(f"no front-matter description: {page}")
        if page not in paths:
            problems.append(f"not in llmstxt sections of zensical.toml: {page}")
        elif m and dict(listed)[page] != m.group(1):
            problems.append(f"llmstxt description differs from front matter: {page}")
    if (site / "index.html").exists():
        for name in ("llms.txt", "llms-full.txt"):
            if not (site / name).exists():
                problems.append(f"no {name} in built site")
        for page in paths:
            md = md_copy(site, page)
            if not md.exists():
                problems.append(f"no Markdown copy of {page} at {md.relative_to(site)}")
        expected = {md_copy(site, page) for page in paths}
        for md in sorted(set(site.rglob("*.md")) - expected):
            problems.append(f"unexpected Markdown copy: {md.relative_to(site)}")


def check_private_leaks(config, site, problems):
    docs = ROOT / config["project"]["docs_dir"]
    for src in docs.rglob("*"):
        if src.is_file() and src.suffix in {".md", ".html", ".css", ".js", ".json", ".svg"}:
            m = PRIVATE_RE.search(src.read_text(errors="replace"))
            if m:
                problems.append(f"private path reference in source {src.relative_to(ROOT)}: {m.group(0)}")
    if site.exists():
        for built in site.rglob("*"):
            if built.is_file() and built.suffix in {".html", ".md", ".txt", ".json", ".svg"}:
                m = PRIVATE_RE.search(built.read_text(errors="replace"))
                if m:
                    problems.append(f"private path reference in build {built.relative_to(site)}: {m.group(0)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", default=str(ROOT / "site"))
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "zensical.toml").read_text())
    problems = []
    check_nav(config, problems)
    site = Path(args.site)
    if (site / "index.html").exists():
        checked = check_links(config, site, problems)
        print(f"{checked} internal links checked", file=sys.stderr)
    else:
        problems.append(f"no built site at {site}")
    check_llms(config, site, problems)
    check_private_leaks(config, site, problems)
    for problem in problems:
        print(problem)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
