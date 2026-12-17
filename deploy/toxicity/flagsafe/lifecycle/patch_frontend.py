#!/usr/bin/env python3
"""Patch the existing frontend in place without replacing its data or styles."""
from pathlib import Path
import re
import sys


def patch_js(text, helper):
    if "/* toxicity async v1:" in text:
        return text
    pattern = re.compile(
        r'const response = await fetch\(apiURL\(["\']/?api/run["\']\),\s*'
        r'\{\s*method:\s*["\']POST["\'].*?body:\s*JSON\.stringify\(payload\)\s*\}\);\s*'
        r'const data = await response\.json\(\);\s*if\s*\(!response\.ok\)\s*'
        r'throw new Error\(data\.detail\s*\|\|\s*["\']推理失败["\']\);\s*renderAnalysis\(data\);',
        re.S,
    )
    result, count = pattern.subn('const data = await toxicityRunWithPolling(payload); renderAnalysis(data);', text)
    if count != 1:
        raise ValueError("Existing app.js request block differs; no assets were written. Inspect it before patching.")
    return result + "\n" + helper


def patch_html(text):
    result, count = re.subn(r'(<script\b[^>]*\bsrc=["\'])([^"\']*\bapp\.js)(?:\?[^"\']*)?(["\'])',
                            r'\1\2?lifecycle=1.0.1\3', text)
    if count != 1:
        raise ValueError("Expected one app.js script reference; no assets were written.")
    return result


def main():
    js_source, js_target, html_source, html_target = map(Path, sys.argv[1:])
    helper = Path(__file__).with_name("async_frontend.js").read_text()
    js = patch_js(js_source.read_text(), helper)
    html = patch_html(html_source.read_text())
    js_target.write_text(js)
    html_target.write_text(html)
    print("Prepared asynchronous frontend assets; existing examples, text and styles preserved")


if __name__ == "__main__":
    main()
