#!/usr/bin/env python3
"""编译四个 llama-bench：stock/diag × OpenMP 开/关。

诊断开关默认关闭。GGML_BARRIER_DIAG 只存在于 *-diag 构建。
本脚本不修改等待策略的默认值；yield/futex 由运行时环境变量选择。
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path

def cmake_gen():
    return "Ninja" if shutil.which("ninja") else None

def build_one(src, build, openmp, diag, jobs):
    cmd = ["cmake", "-S", str(src), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
           "-DGGML_NATIVE=OFF", f"-DGGML_OPENMP={'ON' if openmp else 'OFF'}",
           f"-DGGML_BARRIER_DIAG={'ON' if diag else 'OFF'}",
           "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_CURL=OFF",
           "-DLLAMA_BUILD_EXAMPLES=ON"]
    gen = cmake_gen()
    if gen:
        cmd[1:1] = ["-G", gen]
    env = os.environ.copy()
    print("CONFIG", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, env=env)
    subprocess.check_call(["cmake", "--build", str(build), "--target", "llama-bench", "-j", str(jobs)], env=env)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--only", default="noomp,omp,noomp-diag,omp-diag")
    args = ap.parse_args()
    want = set(args.only.split(","))
    plan = [
        ("noomp", False, False),
        ("omp", True, False),
        ("noomp-diag", False, True),
        ("omp-diag", True, True),
    ]
    for name, openmp, diag in plan:
        if name not in want:
            continue
        build_one(args.src, args.root / f"build-{name}", openmp, diag, args.jobs)
        exe = args.root / f"build-{name}" / "bin" / ("llama-bench.exe" if sys.platform == "win32" else "llama-bench")
        print("BUILT", exe, "exists" if exe.exists() else "MISSING", flush=True)

if __name__ == "__main__":
    main()
