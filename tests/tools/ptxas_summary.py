#!/usr/bin/env python3
"""Summarize a ptxas -v log: one line per entry function (registers, stack, spill stores/loads, smem)."""
import re, sys
cur = None; rows = {}
for line in open(sys.argv[1]):
    m = re.search(r"Compiling entry function '([^']+)'", line)
    if m: cur = m.group(1); rows[cur] = {}; continue
    if cur is None: continue
    m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
    if m: rows[cur].update(stack=int(m.group(1)), spill_st=int(m.group(2)), spill_ld=int(m.group(3)))
    m = re.search(r"Used (\d+) registers", line)
    if m:
        rows[cur]['regs'] = int(m.group(1))
        s = re.search(r"(\d+) bytes smem", line); rows[cur]['smem'] = int(s.group(1)) if s else 0
for k, v in rows.items():
    print(k, v.get('regs'), v.get('stack'), v.get('spill_st'), v.get('spill_ld'), v.get('smem'))
