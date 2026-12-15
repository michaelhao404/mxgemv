#!/usr/bin/env python3
"""PLAN_6 T9 acceptance (R6): claim-to-evidence check. stdlib only, run with `python3 -I` from the repository root.
Usage: check_claims.py notes/claim_evidence_map.md <doc.md>...
1. Every row of the map table `| claim_id | claim | file | locator | produced by | status |` must point to an existing file.
   Locator: `;`-separated items. `row_id=R0001` or `where=col:val,col:val` selects CSV rows ('#' comment lines skipped);
   `col=name` must be a column of that CSV; `val=x` (optional) must equal the cell of the selected row(s) (all of them);
   `has=text` (text files) must occur in the file; `empty=yes`: file size 0; `file=path` overrides the file for one
   sub-locator; sub-locators are joined by `&&`. A locator of `-` means "whole file".
2. Every claim tag [C-..] used in the docs must exist in the map, and every map row must be used by at least one doc.
3. Every paragraph block of the docs (heading, table row, list item, or prose paragraph) that contains a number (digits
   not part of an identifier, path, hash or row id) must carry a claim tag [C-..], or [def] (definitional design numbers
   from the plan/source, e.g. "128-bit load", "R = 2, 4, 8"), or [no-number] (no evidence number); else it fails.
4. No paper-prose section headings (Abstract, Introduction, Methodology, Experiments, Related Work, Conclusion).
Exit 0 iff all checks pass."""
import csv, os, re, sys

mp, docs = sys.argv[1], sys.argv[2:]
fails = []
rows = []
for l in open(mp):
    if not l.startswith("| C-"): continue
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if len(c) < 6: fails.append("map row malformed: " + l.strip()); continue
    rows.append(c)
ids = {}
for cid, claim, path, loc, prod, status in rows:
    if cid in ids: fails.append("duplicate claim id " + cid)
    ids[cid] = 0
    path = path.strip("`")
    if not os.path.exists(path): fails.append("%s: file missing: %s" % (cid, path)); continue
    if loc in ("-", ""): continue
    for sub in loc.split("&&"):   # several sub-locators; `file=path` switches the file for that sub-locator
        items = dict()
        for it in sub.split(";"):
            it = it.strip().strip("`")
            if "=" in it:
                k, v = it.split("=", 1); items[k.strip()] = v.strip()
        fp = items.get("file", path)
        if not os.path.exists(fp): fails.append("%s: file missing: %s" % (cid, fp)); continue
        if items.get("empty") == "yes" and os.path.getsize(fp) != 0: fails.append("%s: %s not empty" % (cid, fp))
        if "has" in items:
            if items["has"] not in open(fp, errors="replace").read(): fails.append("%s: text not found in %s: %r" % (cid, fp, items["has"]))
        if any(k in items for k in ("row_id", "where", "col", "val")):
            rd = list(csv.DictReader(l for l in open(fp) if not l.startswith("#")))
            hdr = rd[0].keys() if rd else []
            sel = rd
            if "row_id" in items:
                sel = [r for r in rd if r.get("row_id") == items["row_id"]]
            if "where" in items:
                for cond in items["where"].split(","):
                    k, v = cond.split(":", 1)
                    if k not in hdr: fails.append("%s: where-column %s not in %s" % (cid, k, fp))
                    sel = [r for r in sel if r.get(k) == v]
            if ("row_id" in items or "where" in items) and not sel: fails.append("%s: no row selected in %s by %s" % (cid, fp, sub))
            if "col" in items:
                for col in items["col"].split(","):
                    if col not in hdr: fails.append("%s: column %s not in %s" % (cid, col, fp))
                if "val" in items and sel:
                    vals = items["val"].split(",")
                    for col, v in zip(items["col"].split(","), vals):
                        bad = [r.get(col) for r in sel if r.get(col) != v]
                        if bad: fails.append("%s: %s=%r expected, found %r in %s" % (cid, col, v, sorted(set(bad))[:5], fp))
NUM = re.compile(r"(?<![\w./#-])\d+(?:[.,]\d+)*(?![\w/])")
STRIP = [r"`[^`]*`", r"\[C-[0-9a-z.-]+\]", r"\b[RM]\d{3,4}\b", r"\b[0-9a-f]{7,40}\b", r"\b[A-Za-z]+[-_][A-Za-z0-9_.-]*\d[\w.-]*",
         r"https?://\S+", r"\bsec\. ?\d+(\.\d+)*", r"\bT\d+\b", r"\bF-\d+\b", r"\bL\d'?\b", r"\bK-\d\b", r"\bQ\d\b", r"\bP\d\b",
         r"\bV\d\w*", r"\bR\d\b", r"\bB=\d+", r"\bR=\d+", r"\bBD=?\d+", r"\bout\[\d+\]"]
def blocks(path):
    """Paragraph blocks: a heading, a table row and a list item ("- ") each start a block; prose continues a block until a
    blank line. Yields (first_line_no, text)."""
    cur, start = [], 0
    for i, l in enumerate(open(path), 1):
        st = l.strip()
        newb = (not st) or st.startswith("#") or st.startswith("|") or st.startswith("- ")
        if newb and cur:
            yield start, "".join(cur); cur = []
        if not st: continue
        if not cur: start = i
        cur.append(l)
        if st.startswith("#") or st.startswith("|"):
            yield start, "".join(cur); cur = []
    if cur: yield start, "".join(cur)


for d in docs:
    for i, l in enumerate(open(d), 1):
        for t in re.findall(r"\[C-[0-9a-z.-]+\]", l):
            t = t[1:-1]
            if t not in ids: fails.append("%s:%d uses unknown claim %s" % (d, i, t))
            else: ids[t] += 1
        if re.match(r"\s*#+\s*(Abstract|Introduction|Methodology|Experiments|Related Work|Conclusion)\b", l, re.I):
            fails.append("%s:%d paper-prose heading: %s" % (d, i, l.strip()))
    for i, b in blocks(d):
        if "[C-" in b or "[no-number]" in b or "[def]" in b: continue
        s2 = b
        for rx in STRIP: s2 = re.sub(rx, " ", s2)
        if NUM.search(s2): fails.append("%s:%d number without claim tag in block: %s" % (d, i, b.strip()[:160].replace("\n", " ")))
for cid, n in ids.items():
    if n == 0: fails.append("map row %s not used by any doc" % cid)
print("claims in map: %d; docs: %s" % (len(rows), ", ".join(docs)))
for f in fails: print("FAIL " + f)
print("result: %s (%d failures)" % ("PASS" if not fails else "FAIL", len(fails)))
sys.exit(0 if not fails else 1)
