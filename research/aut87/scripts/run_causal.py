#!/usr/bin/env python3
"""AUT-87 因果对照矩阵。按阶段跑，缺二进制的阶段跳过并写明原因。

阶段：
  A 线程数阈值（stock OpenMP / 非 OpenMP）
  B 只改 OpenMP 等待策略（GOMP_SPINCOUNT / OMP_WAIT_POLICY）
  C 外部压力与亲和性，线程数不超过或故意超过可用 CPU
  D 诊断构建纯自旋，对照 stock，估计插桩开销
  E 诊断构建 yield / futex，只改等待方式
  F OpenMP 诊断构建，记录 libgomp barrier 等待
不在没有 SMT 的机器上声称做了 sibling 实验。
"""
import argparse, json, os, sys, time, datetime as dt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_case as bc

def case(phase, build, name, threads, affinity=None, spins=None, env=None, reps=1, timeout=40, prompt=512, gen=128, wait=None):
    return {"phase": phase, "build": build, "name": name, "threads": threads, "affinity": affinity,
            "spins": spins or [], "env": env or {}, "reps": reps, "timeout": timeout,
            "prompt": prompt, "gen": gen, "wait": wait}

def cloud_cases(ncpu):
    half = max(1, ncpu // 2)
    low = list(range(half))
    allc = list(range(ncpu))
    cases = []
    for build in ("noomp", "omp"):
        for t, reps in ((1, 1), (2, 1), (4, 2), (ncpu + 1, 1), (ncpu * 2, 1)):
            cases.append(case("A", build, f"alone_t{t}", t, reps=reps))
    for t, reps in ((ncpu, 2), (ncpu * 2, 1)):
        for label, env in (
            ("gomp0", {"GOMP_SPINCOUNT": "0", "OMP_WAIT_POLICY": "passive"}),
            ("gomp_passive", {"OMP_WAIT_POLICY": "passive"}),
            ("gomp_longspin", {"GOMP_SPINCOUNT": "2000000000", "OMP_WAIT_POLICY": "active"}),
        ):
            cases.append(case("B", "omp", f"{label}_t{t}", t, env=env, reps=reps))
    same = ",".join(map(str, allc))
    for build in ("noomp", "omp"):
        # 第一半逻辑 CPU 只是“少给核”，不是 SMT sibling。sibling 对照要先跑 collect_env.py。
        cases.append(case("C", build, "full_spin2_unpinned", ncpu, spins=[None, None], reps=1))
        cases.append(case("C", build, "full_spin2_same", ncpu, affinity=allc, spins=[same, same], reps=1))
        cases.append(case("C", build, "half_on_half", half, affinity=low, reps=2))
        cases.append(case("C", build, "full_on_half", ncpu, affinity=low, reps=1))
        cases.append(case("C", build, "full_strict_all", ncpu, affinity=allc, reps=2))
        cases.append(case("C", build, "double_strict_all", ncpu * 2, affinity=allc, reps=1))
    for t, reps in ((ncpu, 2), (ncpu * 2, 1)):
        cases.append(case("D", "noomp-diag", f"spin_t{t}", t, reps=reps, wait="spin"))
        cases.append(case("E", "noomp-diag", f"yield_t{t}", t, reps=reps, wait="yield"))
        cases.append(case("E", "noomp-diag", f"futex_t{t}", t, reps=reps, wait="futex"))
        cases.append(case("F", "omp-diag", f"ompdiag_t{t}", t, reps=reps))
    # 把 prefill / decode 拆开，只在关键格子上做，避免和 A 的混合计时重复下结论。
    for build, wait, name in (
        ("noomp-diag", "spin", "split_spin"),
        ("noomp-diag", "futex", "split_futex"),
        ("omp-diag", None, "split_omp"),
    ):
        cases.append(case("G", build, f"{name}_pp", ncpu * 2, reps=1, prompt=512, gen=0, wait=wait, timeout=40))
        cases.append(case("G", build, f"{name}_tg", ncpu * 2, reps=1, prompt=0, gen=64, wait=wait, timeout=40))
    return cases

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phases", default="A,B,C,D,E,F,G")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--ncpu", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    root = args.root
    bins = {
        "noomp": root / "build-noomp/bin/llama-bench",
        "omp": root / "build-omp/bin/llama-bench",
        "noomp-diag": root / "build-noomp-diag/bin/llama-bench",
        "omp-diag": root / "build-omp-diag/bin/llama-bench",
    }
    spin = root / "spin"
    want = set(args.phases.split(","))
    cases = [c for c in cloud_cases(args.ncpu) if c["phase"] in want]
    if args.limit:
        cases = cases[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    missing = sorted({c["build"] for c in cases if not bins[c["build"]].exists()})
    manifest = {
        "started": dt.datetime.now().astimezone().isoformat(),
        "ncpu": args.ncpu, "rounds": args.rounds, "phases": sorted(want),
        "has_smt": None,
        "smt_experiment": "not_this_script",
        "affinity_note": "phase C 的 half 是逻辑 CPU 0..ncpu/2-1，不代表 SMT sibling",
        "builds": {k: str(v) for k, v in bins.items()},
        "missing_builds": missing, "model": str(args.model), "cases": cases,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    runnable = [c for c in cases if bins[c["build"]].exists()]
    skipped = [c for c in cases if not bins[c["build"]].exists()]
    with (args.out / "runs.jsonl").open("w", encoding="utf-8") as sink:
        for rnd in range(args.rounds):
            order = runnable if rnd % 2 == 0 else list(reversed(runnable))
            for c in order:
                env = dict(c["env"])
                if c["wait"]:
                    env["GGML_BARRIER_WAIT"] = c["wait"]
                diag_path = None
                if c["build"].endswith("diag"):
                    diag_path = args.out / f"diag_r{rnd+1}_{c['build']}_{c['name']}.jsonl"
                rec = bc.run_bench(bins[c["build"]], args.model, c["threads"], c["reps"], c["prompt"], c["gen"],
                                   c["timeout"], c["affinity"], spin, c["spins"], env, diag_path)
                row = {"round": rnd + 1, **{k: c[k] for k in ("phase", "build", "name", "threads", "affinity", "reps", "prompt", "gen", "wait")},
                       "spin_specs": c["spins"], "env": env, **rec}
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
                summ = {}
                for d in rec["results"] or []:
                    np_ = int(d.get("n_prompt") or 0)
                    ng = int(d.get("n_gen") or 0)
                    kind = "pp" if np_ and not ng else "tg" if ng and not np_ else "other"
                    summ[kind] = round(float(d.get("avg_ts") or 0), 2)
                print(f"r{rnd+1} {c['phase']} {c['build']:10s} {c['name']:22s} timeout={rec['timed_out']} wall={rec['wall_s']} {summ}", flush=True)
                time.sleep(0.5)
        for c in skipped:
            sink.write(json.dumps({"skipped": True, "reason": "binary missing", **c}, ensure_ascii=False) + "\n")
    print("OUT", args.out, "skipped", len(skipped))

if __name__ == "__main__":
    main()
