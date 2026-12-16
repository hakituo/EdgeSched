#!/usr/bin/env python3
"""SMT sibling 对照。

只使用 collect_env.py 写下来的拓扑。没有 SMT、或解析失败时退出码 2，不跑、也不写性能数字。
不把逻辑 CPU 0,1 当成 sibling，除非拓扑里它们在同一物理核。
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_case as bc

def parse_cpu_list(text):
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out

def sibling_groups(topo):
    if topo.get("os") == "linux":
        groups = []
        seen = set()
        for cpu in topo.get("cpus") or []:
            key = cpu.get("thread_siblings_list") or str(cpu["cpu"])
            if key in seen:
                continue
            seen.add(key)
            groups.append(parse_cpu_list(key))
        return groups
    if topo.get("os") == "windows":
        groups = []
        for core in topo.get("cores") or []:
            ids = []
            for g in core.get("groups") or []:
                if int(g.get("group", 0)) != 0:
                    raise SystemExit("processor group 不是 0，本脚本不会猜测跨 group 的编号")
                ids.extend(int(b) for b in g.get("logical_ids_in_group") or [])
            if ids:
                groups.append(ids)
        return groups
    raise SystemExit(f"未知拓扑 os={topo.get('os')}")

def plan(groups, k):
    primaries = [g[0] for g in groups]
    siblings = [g[1] for g in groups if len(g) > 1]
    width = {len(g) for g in groups}
    if k > len(primaries):
        k = len(primaries)
    packed = []
    for g in groups:
        if len(packed) >= k:
            break
        packed.extend(g[:2] if len(g) > 1 else g[:1])
    packed = packed[:k]
    cells = [
        {"name": "one_thread", "affinity": primaries[:1], "spins": []},
        {"name": f"exclusive_k{k}", "affinity": primaries[:k], "spins": []},
        {"name": f"packed_siblings_k{k}", "affinity": packed, "spins": []},
        {"name": "exclusive_all_phys", "affinity": primaries, "spins": []},
        {"name": "all_logical", "affinity": [c for g in groups for c in g], "spins": []},
        {"name": f"exclusive_k{k}_plus_sibling_spin", "affinity": primaries[:k],
         "spins": [str(c) for c in siblings[:k]]},
    ]
    for cell in cells:
        cell["threads"] = len(cell["affinity"])
    return {"n_cores": len(groups), "sibling_width": sorted(width), "k": k, "cells": cells}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", type=Path, required=True)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    topo = json.loads(args.topology.read_text(encoding="utf-8"))
    groups = sibling_groups(topo)
    has = any(len(g) > 1 for g in groups)
    info = plan(groups, args.k) if has else None
    if not has:
        msg = {"ran": False, "reason": "no_smt", "note": topo.get("smt_note"), "groups": groups}
        text = json.dumps(msg, ensure_ascii=False, indent=2)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "not_run.json").write_text(text + "\n", encoding="utf-8")
        print(text)
        raise SystemExit(2)
    if args.plan_only or not args.root or not args.model or not args.out:
        print(json.dumps({"ran": False, "reason": "plan_only", **info}, ensure_ascii=False, indent=2))
        return
    bins = {
        "noomp": args.root / "build-noomp/bin/llama-bench",
        "omp": args.root / "build-omp/bin/llama-bench",
        "noomp-diag": args.root / "build-noomp-diag/bin/llama-bench",
    }
    spin = args.root / "spin"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plan.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    builds = [(n, p) for n, p in bins.items() if p.exists()]
    waits = {"noomp": [None], "omp": [None], "noomp-diag": ["spin", "yield", "futex"]}
    with (args.out / "runs.jsonl").open("w", encoding="utf-8") as sink:
        for rnd in range(args.rounds):
            cells = info["cells"] if rnd % 2 == 0 else list(reversed(info["cells"]))
            for name, binary in builds:
                for cell in cells:
                    for wait in waits[name]:
                        env = {} if not wait else {"GGML_BARRIER_WAIT": wait}
                        diag = args.out / f"diag_r{rnd+1}_{name}_{cell['name']}_{wait or 'na'}.jsonl" if name.endswith("diag") else None
                        rec = bc.run_bench(binary, args.model, cell["threads"], 1, 512, 128, args.timeout,
                                           cell["affinity"], spin, cell["spins"], env, diag)
                        row = {"round": rnd + 1, "build": name, "wait": wait, **cell, **rec}
                        sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                        sink.flush()
                        print(f"r{rnd+1} {name} {wait or '-'} {cell['name']} timeout={rec['timed_out']} wall={rec['wall_s']}", flush=True)
    print("OUT", args.out)

if __name__ == "__main__":
    main()
