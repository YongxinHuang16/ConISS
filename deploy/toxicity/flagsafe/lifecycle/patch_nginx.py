#!/usr/bin/env python3
"""Patch only toxicity's current nginx config, preserving routes and assets."""
from pathlib import Path
import re
import sys

source, destination = map(Path, sys.argv[1:])
text = source.read_text()
old, new = "http://127.0.0.1:7863", "http://127.0.0.1:8091"
if old not in text and new not in text:
    raise SystemExit("Expected B-channel proxy_pass on 7863; inspect nginx config before changing it")
text = text.replace(old, new)
for directive in ("proxy_read_timeout", "proxy_send_timeout"):
    pattern = rf"\b{directive}\s+[^;]+;"
    if re.search(pattern, text):
        text = re.sub(pattern, f"{directive} 3600s;", text)
    else:
        text, count = re.subn(r"\bserver\s*\{", lambda m: m[0] + f"\n    {directive} 3600s;", text, count=1)
        if count != 1:
            raise SystemExit("No nginx server block found")
destination.write_text(text)
print("Prepared nginx config: API -> lifecycle:8091; route prefix preserved")
