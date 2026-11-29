"""Fake external tool: one sentence per line, splits on [.?!] + space + capital."""
import re, sys
text = sys.stdin.read().strip()
for s in re.split(r"(?<=[.?!])\s+(?=[A-Z\"])", text):
    print(s)
