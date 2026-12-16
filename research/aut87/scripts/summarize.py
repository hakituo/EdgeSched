#!/usr/bin/env python3
"""把 runs.jsonl 收成每个场景的中位数、超时次数，以及诊断 JSON 的等待时间。"""
import json, statistics, sys
from pathlib import Path

def kind_of(d):
    np_ = int(d.get("n_prompt") or 0)
    ng = int(d.get("n_gen") or 0)
    if np_ and not ng:
        return "pp"
    if ng and not np_:
        return "tg"
    return "other"

def main():
    path = Path(sys.argv[1])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups = {}
    for r in rows:
        if r.get("skipped"):
            print(f"SKIP {r.get('phase')} {r.get('build')} {r.get('name')} {r.get('reason')}")
            continue
        key = (r.get("phase"), r.get("build"), r.get("name"), r.get("threads"))
        groups.setdefault(key, []).append(r)
    print(f"{'ph':2} {'build':10} {'name':22} {'t':3} {'ok/n':7} {'wall':8} {'pp':16} {'tg':16} {'wait_s':8} {'spin':10} {'last%':6} {'steal':6}")
    for key, items in groups.items():
        done = [r for r in items if not r.get("timed_out") and r.get("results")]
        def samples(kind):
            out = []
            for r in done:
                for d in r["results"]:
                    if kind_of(d) == kind and d.get("avg_ts") is not None:
                        out.append(d["avg_ts"])
            return out
        def fmt(xs):
            if not xs:
                return "-"
            return f"{statistics.median(xs):.2f}[{min(xs):.2f},{max(xs):.2f}]"
        walls = [r["wall_s"] for r in items]
        wait_s = spins = share = steal = None
        diags = []
        for r in items:
            for d in r.get("diag") or []:
                if isinstance(d, dict) and "total_wait_cycles" in d:
                    diags.append(d)
            st = (r.get("sched") or {}).get("steal_fraction")
            if st is not None:
                steal = st if steal is None else max(steal, st)
        if diags:
            hz = diags[-1].get("tsc_hz") or 1
            wait_s = sum(d["total_wait_cycles"] for d in diags) / len(diags) / hz
            spins = sum(d["total_spins"] for d in diags) / len(diags)
            share = diags[-1].get("dominant_last_share")
        print(f"{key[0]:2} {key[1]:10} {key[2]:22} {key[3]:3} {len(done)}/{len(items):<4} {statistics.median(walls):8.1f} {fmt(samples('pp')):16} {fmt(samples('tg')):16} "
              f"{(f'{wait_s:.3f}' if wait_s is not None else '-'):8} {(f'{spins:.3g}' if spins is not None else '-'):10} "
              f"{(f'{share:.2f}' if share is not None else '-'):6} {(f'{steal:.3f}' if steal is not None else '-'):6}")

if __name__ == "__main__":
    main()
