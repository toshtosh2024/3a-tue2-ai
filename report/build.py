"""Build report.pdf from report/sections/*.md via HTML + headless Chrome/Chromium.

Markdown is parsed with markdown-it-py (CommonMark + GFM tables, so 2/3-space
nested lists and lists directly after a paragraph work), $...$ / $$...$$ math is
rendered by KaTeX in the browser.

usage: .venv/bin/python report/build.py [--html-only] [--chrome PATH] [--out-html PATH] [--out-pdf PATH]
"""
import argparse
import glob
import html as htmllib
import os
import pathlib
import re
import shutil
import subprocess
import sys

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from mdit_py_plugins.footnote import footnote_plugin

ROOT = pathlib.Path(__file__).resolve().parent
SECTIONS = sorted((ROOT / "sections").glob("*.md"))
OUT_HTML = ROOT / "report.html"
OUT_PDF = ROOT / "report.pdf"


def find_chrome(explicit: str | None = None) -> str | None:
    """Locate Chrome/Chromium across macOS, Linux, and Playwright caches."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("CHROME"):
        candidates.append(os.environ["CHROME"])
    candidates.extend([
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ])
    for binary in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(binary)
        if found:
            candidates.append(found)
    pw_globs = [
        os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux/chrome"),
        os.path.expanduser("~/Library/Caches/ms-playwright/chromium-*/chrome-mac/Chromium.app/Contents/MacOS/Chromium"),
    ]
    for pattern in pw_globs:
        candidates.extend(sorted(glob.glob(pattern), reverse=True))
    for path in candidates:
        if path and pathlib.Path(path).is_file() and os.access(path, os.X_OK):
            try:
                probe = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=5)
                if probe.returncode == 0:
                    return path
            except OSError:
                continue
    return None


CSS = """
@page { size: A4; margin: 17mm 15mm 17mm 15mm; }
body { font-family: 'Hiragino Mincho ProN', 'Noto Serif CJK JP', 'Noto Serif JP', 'IPAexMincho', 'Hiragino Sans', 'Noto Sans CJK JP', 'Noto Sans JP', serif; font-size: 10.3pt; line-height: 1.6; color: #111; }
h1 { font-family: 'Hiragino Sans', 'Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic', sans-serif; font-size: 17pt; border-bottom: 2px solid #333; padding-bottom: 4px; margin-top: 0; break-before: page; }
h1.title { break-before: avoid; border: none; text-align: center; font-size: 20pt; }
h2 { font-family: 'Hiragino Sans', 'Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic', sans-serif; font-size: 13.5pt; border-left: 5px solid #446; padding-left: 8px; margin-top: 1.3em; break-after: avoid; }
h3 { font-family: 'Hiragino Sans', 'Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic', sans-serif; font-size: 11.5pt; margin-top: 1.1em; break-after: avoid; }
h4 { font-family: 'Hiragino Sans', 'Noto Sans CJK JP', 'Noto Sans JP', 'IPAexGothic', sans-serif; font-size: 10.5pt; break-after: avoid; }
p { margin: 0.45em 0; }
table { border-collapse: collapse; margin: 0.6em auto; font-size: 8.8pt; line-height: 1.4; break-inside: auto; }
tr { break-inside: avoid; }
th, td { border: 1px solid #999; padding: 2px 5px; vertical-align: top; }
th { background: #eef; }
td.nw, th.nw { white-space: nowrap; }
code { font-family: Menlo, 'DejaVu Sans Mono', monospace; font-size: 8.4pt; background: #f4f4f4; padding: 0 2px; }
pre { background: #f6f6f6; border: 1px solid #ddd; padding: 6px 8px; font-size: 7.8pt; line-height: 1.35; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 100%; display: block; margin: 0.4em auto; }
figure { margin: 0.7em 0; break-inside: avoid; text-align: center; }
figcaption { font-size: 8.8pt; color: #333; margin-top: 2px; text-align: left; padding: 0 4%; }
blockquote { border-left: 3px solid #aaa; margin: 0.6em 0; padding: 0.1em 10px; color: #222; background: #fafafa; }
.math-d { text-align: center; margin: 0.5em 0; }
.small { font-size: 8.8pt; }
li { margin: 0.1em 0; }
.footnotes { font-size: 8.8pt; }
"""

KATEX = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;700&family=Noto+Serif+JP:wght@400;700&display=swap">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script>
document.addEventListener("DOMContentLoaded", function () {
  for (const el of document.querySelectorAll(".math-i, .math-d")) {
    try {
      katex.render(el.textContent, el, {displayMode: el.classList.contains("math-d"), throwOnError: false, strict: false});
    } catch (e) { el.style.color = "red"; }
  }
});
</script>
"""


def make_md() -> MarkdownIt:
    md = (MarkdownIt("commonmark", {"html": True, "typographer": False})
          .enable(["table", "strikethrough"])
          .use(dollarmath_plugin, allow_space=True, allow_digits=True, double_inline=True)
          .use(footnote_plugin))

    def inline(self, tokens, idx, options, env):
        return f'<span class="math-i">{htmllib.escape(tokens[idx].content)}</span>'

    def block(self, tokens, idx, options, env):
        return f'<div class="math-d">{htmllib.escape(tokens[idx].content.strip())}</div>\n'

    md.add_render_rule("math_inline", inline)
    md.add_render_rule("math_inline_double", block)
    md.add_render_rule("math_block", block)
    md.add_render_rule("math_block_label", block)
    return md


FIG_RE = re.compile(r'!\[([^\]]*)\]\(([^)\s]+)\)(?:\{width=([0-9]+%)\})?')


def figures(text: str) -> str:
    """![caption](path){width=60%} on its own line -> <figure> (caption may contain markdown/math)."""
    def fig(m):
        cap, src, width = m.group(1), m.group(2), m.group(3) or "92%"
        return (f'\n<figure><img src="{src}" style="width:{width}"/>'
                f'<figcaption>\n\n{cap}\n\n</figcaption></figure>\n')
    return FIG_RE.sub(fig, text)


CELL_RE = re.compile(r'<(td|th)([^>]*)>(.*?)</\1>', re.S)


def nowrap_short_cells(html: str) -> str:
    """Short cells (<= 7 visible chars, e.g. '主食', '70円', '15点') must not wrap."""
    def sub(m):
        tag, attrs, inner = m.group(1), m.group(2), m.group(3)
        visible = re.sub(r'<[^>]+>', '', inner)
        if '$' in visible or 'math-' in inner:
            return m.group(0)
        if len(visible.strip()) <= 7:
            attrs = attrs + ' class="nw"' if 'class=' not in attrs else attrs
        return f'<{tag}{attrs}>{inner}</{tag}>'
    return CELL_RE.sub(sub, html)


def main():
    parser = argparse.ArgumentParser(description="Build report.html / report.pdf from report/sections/*.md")
    parser.add_argument("--html-only", action="store_true", help="Only write HTML without invoking Chrome")
    parser.add_argument("--chrome", type=str, default=None, help="Path to Chrome/Chromium executable")
    parser.add_argument("--out-html", type=pathlib.Path, default=OUT_HTML, help="Output HTML path")
    parser.add_argument("--out-pdf", type=pathlib.Path, default=OUT_PDF, help="Output PDF path")
    args = parser.parse_args()

    md = make_md()
    parts = []
    for p in SECTIONS:
        text = p.read_text(encoding="utf-8")
        # <figcaption> content must be a separate markdown block
        body = md.render(figures(text))
        parts.append(f'<section id="{p.stem}">{body}</section>')
    html = ("<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
            f"<title>人工知能 第一回レポート</title><style>{CSS}</style>{KATEX}</head><body>"
            + "\n".join(parts) + "</body></html>")
    html = nowrap_short_cells(html)
    out_html = args.out_html.resolve()
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    if args.html_only:
        print("wrote", out_html)
        return

    chrome = find_chrome(args.chrome)
    if chrome is None:
        print(
            "Chrome/Chromium executable not found. Set CHROME=/path/to/chrome, pass --chrome, or use --html-only.",
            file=sys.stderr,
        )
        sys.exit(1)

    out_pdf = args.out_pdf.resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    base_flags = [
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--virtual-time-budget=20000",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={out_pdf}",
        out_html.as_uri(),
    ]
    r = subprocess.run([chrome, *base_flags], capture_output=True, text=True)
    if (r.returncode != 0 or not out_pdf.exists()) and sys.platform != "darwin":
        # Headless Chromium on Linux containers/VMs often requires --no-sandbox
        r = subprocess.run([chrome, "--no-sandbox", *base_flags], capture_output=True, text=True)
    if r.returncode != 0 or not out_pdf.exists():
        print(r.stdout, r.stderr, file=sys.stderr)
        sys.exit(1)
    print("wrote", out_pdf, out_pdf.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
