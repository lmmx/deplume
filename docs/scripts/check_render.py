#!/usr/bin/env python3
"""Check built HTML pages for unrendered Markdown leaks, heading errors, and missing alt text."""

import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BLOCKS = {"p", "li", "td", "th", "dd", "dt", "blockquote", "figcaption"} | {f"h{n}" for n in range(1, 7)}
OPAQUE = {"code", "pre", "kbd", "samp", "script", "style", "svg", "math", "textarea"}
OPAQUE_CLASSES = {"highlight", "mermaid", "dp-studio-spec", "dp-compare-code"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}

LIST_MARKER = re.compile(r"\n[ \t]*(?:[-*+]|\d+[.)])[ \t]+\S")
LEAKS = [
    (re.compile(r"\*\*|(?<![\w/])__\w"), "unrendered emphasis (** or __)"),
    (re.compile(r"`"), "unrendered code (backtick)"),
    (re.compile(r"\]\(|\]\[[^\]]*\]"), "unrendered link (]( or ][)"),
    (LIST_MARKER, "list marker inside prose block"),
    (re.compile(r"(?:^|\n)[ \t]*\|.*\|[ \t]*(?:\n|$)"), "table row inside prose block"),
    (re.compile(r"(?:^|\n)[ \t]*(?:!!!|\?\?\?\+?)[ \t]"), "unrendered admonition"),
    (re.compile(r"\{:[ \t]*[.#\w]"), "unrendered attribute list"),
    (re.compile(r"\[\^[^\]]+\]"), "unrendered footnote"),
    (re.compile(r"</?(?:div|span|p|a|img|figure|figcaption|details|summary|table|br|em|strong)\b[^<>]*>"), "HTML tag shown as text"),
    (re.compile(r"\$\$|\\\[|\\\("), "raw LaTeX math delimiter in prose"),
]


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.blocks = []
        self.open_blocks = []
        self.headings = []
        self.images = []
        self.in_article = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img":
            if self.in_article:
                self.images.append(attrs)
            return
        if tag in VOID:
            return
        classes = set((attrs.get("class") or "").split())
        opaque = tag in OPAQUE or bool(classes & OPAQUE_CLASSES) or bool(self.stack and self.stack[-1][1])
        if tag == "article":
            self.in_article += 1
        self.stack.append((tag, opaque))
        if tag in BLOCKS and not opaque and self.in_article:
            self.open_blocks.append([tag, []])

    def handle_endtag(self, tag):
        if tag in VOID or all(open_tag != tag for open_tag, _ in self.stack):
            return
        while self.stack:
            open_tag, _ = self.stack.pop()
            if open_tag == "article":
                self.in_article -= 1
            if open_tag in BLOCKS and self.open_blocks and self.open_blocks[-1][0] == open_tag:
                block_tag, parts = self.open_blocks.pop()
                text = "".join(parts)
                self.blocks.append((block_tag, text))
                if block_tag[0] == "h" and block_tag[1:].isdigit():
                    self.headings.append((int(block_tag[1]), text.strip()))
            if open_tag == tag:
                break

    def handle_data(self, data):
        if self.stack and self.stack[-1][1]:
            return
        if self.open_blocks:
            self.open_blocks[-1][1].append(data)


def check_page(path, label, problems):
    page = Page()
    page.feed(path.read_text())
    for tag, text in page.blocks:
        shown = text.replace("¶", "").strip()
        if not shown:
            continue
        for pattern, what in LEAKS:
            m = pattern.search(shown)
            if m:
                start = max(0, m.start() - 35)
                excerpt = shown[start : m.end() + 45].replace("\n", "⏎")
                problems.append(f"{label}: <{tag}> {what}: …{excerpt}…")
    h1s = [t for lvl, t in page.headings if lvl == 1]
    if len(h1s) != 1:
        problems.append(f"{label}: {len(h1s)} H1 headings, expected 1 ({'; '.join(h1s) or 'none'})")
    prev = 1
    for lvl, t in page.headings:
        if lvl > prev + 1:
            problems.append(f"{label}: H{lvl} '{t[:50]}' follows H{prev} (skipped heading level)")
        prev = lvl
    for attrs in page.images:
        if not attrs.get("src"):
            problems.append(f"{label}: image without src")
        if "alt" not in attrs:
            problems.append(f"{label}: image {attrs.get('src', '')[:70]} missing alt attribute")


def iter_pages(site):
    for path in sorted(site.rglob("*.html")):
        rel = path.relative_to(site)
        if rel.parts[0] in {"assets", "pr-preview"} or path.name == "404.html":
            continue
        yield path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", default=str(ROOT / "site"))
    args = parser.parse_args()
    site = Path(args.site)
    problems = []
    checked = 0
    for path in iter_pages(site):
        check_page(path, str(path.parent.relative_to(site)) + "/", problems)
        checked += 1
    print(f"{checked} pages checked for render quality", file=sys.stderr)
    for problem in problems:
        print(problem)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
