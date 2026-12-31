#!/usr/bin/env python3
"""Traceability gate for the docs-as-code requirements (Week 13; CI step after the strict docs build).

Reads the needs.json that sphinx-needs writes (needs_build_json) and fails if:
  1. a requirement has no ASIL,
  2. a requirement above QM satisfies no safety goal, or claims a higher ASIL than any goal it satisfies,
  3. a safety goal is satisfied by no requirement,
  4. a requirement is verified by no test (any status: planned tests count as a defined verification; their
     status is reported, and the DVP&R lists them as open),
  5. a test verifies a need that is not a requirement,
  6. a SOTIF scenario (sot) has no decision, affects no safety goal, links a requirement that does not exist, or is
     'mitigated' without naming the requirement that mitigates it.
Open SOTIF scenarios are listed (not a failure: an open item is a recorded decision).
Prints a matrix and the open (not passed) verifications. Exit code 1 on any violation.
Example: python tools/docs/check_traceability.py docs/_build/html/needs.json
"""
import json
import sys
from pathlib import Path

ORDER = {"QM": 0, "A": 1, "B": 2, "C": 3, "D": 4}


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/_build/html/needs.json")
    data = json.loads(path.read_text())
    needs = data["versions"][data.get("current_version") or next(iter(data["versions"]))]["needs"]
    reqs = {k: v for k, v in needs.items() if v["type"] == "req"}
    sgs = {k: v for k, v in needs.items() if v["type"] == "sg"}
    tests = {k: v for k, v in needs.items() if v["type"] == "test"}
    sots = {k: v for k, v in needs.items() if v["type"] == "sot"}
    verified_by, satisfied_by = {}, {}
    errors = []
    for tid, t in tests.items():
        if not t.get("verifies"):
            errors.append(f"{tid}: verifies nothing")
        for r in t.get("verifies", []):
            if r not in reqs:
                errors.append(f"{tid}: verifies {r}, which is not a requirement")
            verified_by.setdefault(r, []).append(tid)
    for rid, r in sorted(reqs.items()):
        asil = r.get("asil")
        if not asil:
            errors.append(f"{rid}: no ASIL")
            continue
        goals = r.get("satisfies", [])
        for g in goals:
            if g not in sgs:
                errors.append(f"{rid}: satisfies {g}, which is not a safety goal")
                continue
            satisfied_by.setdefault(g, []).append(rid)
        if asil != "QM" and not goals:
            errors.append(f"{rid}: ASIL {asil} but satisfies no safety goal")
        if goals and all(g in sgs for g in goals) and ORDER[asil] > max(ORDER[sgs[g]["asil"]] for g in goals):
            errors.append(f"{rid}: ASIL {asil} above every goal it satisfies")
        if not verified_by.get(rid):
            errors.append(f"{rid}: no test verifies it")
    for sid, x in sorted(sots.items()):
        dec, goals, reqs_x = x.get("decision"), x.get("affects", []), x.get("addressed_by", [])
        if dec not in ("mitigated", "accepted", "open"):
            errors.append(f"{sid}: no SOTIF decision")
        if not goals:
            errors.append(f"{sid}: affects no safety goal")
        errors += [f"{sid}: affects {g}, which is not a safety goal" for g in goals if g not in sgs]
        errors += [f"{sid}: addressed by {r}, which is not a requirement" for r in reqs_x if r not in reqs]
        if dec == "mitigated" and not reqs_x:
            errors.append(f"{sid}: mitigated but names no requirement")
    for gid in sgs:
        if not satisfied_by.get(gid):
            errors.append(f"{gid}: no requirement satisfies it")
    print(f"traceability: {len(sgs)} safety goals, {len(reqs)} requirements, {len(tests)} tests")
    print(f"{'requirement':<12} {'ASIL':<5} {'goals':<14} tests (status)")
    open_items = []
    for rid in sorted(reqs):
        r = reqs[rid]
        ts = verified_by.get(rid, [])
        st = [f"{t} ({tests[t].get('status', '')})" for t in ts]
        print(f"{rid:<12} {r.get('asil') or '-':<5} {','.join(r.get('satisfies', [])) or '-':<14} {'; '.join(st) or '-'}")
        open_items += [f"{rid} <- {t}: {tests[t].get('status', '')}" for t in ts
                       if not str(tests[t].get("status", "")).startswith("passed")]
    print(f"open verifications (not passed): {len(open_items)}")
    for o in open_items:
        print(f"  {o}")
    count = {d: sum(x.get("decision") == d for x in sots.values()) for d in ("mitigated", "accepted", "open")}
    print(f"SOTIF scenarios: {len(sots)} ({count['mitigated']} mitigated, {count['accepted']} accepted, "
          f"{count['open']} open)")
    for sid in sorted(s for s, x in sots.items() if x.get("decision") == "open"):
        print(f"  open: {sid} {sots[sid].get('title', '')}")
    if errors:
        print(f"TRACEABILITY FAILED: {len(errors)} violation(s)")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)
    print("TRACEABILITY OK")


if __name__ == "__main__":
    main()
