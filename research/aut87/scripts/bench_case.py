#!/usr/bin/env python3
"""跑一次 llama-bench，带超时、压力进程和外部调度采样。

采样在 llama 进程外读 /proc，不往 ggml 里加锁。Windows 上没有 /proc 时跳过采样并记 available=false。
"""
import json, os, signal, subprocess, time
from pathlib import Path

def cpu_mask(cpus):
    m = 0
    for c in cpus:
        m |= 1 << int(c)
    return hex(m)

def _read_steal():
    parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    vals = [int(x) for x in parts]
    steal = vals[7] if len(vals) > 7 else 0
    return steal, sum(vals)

def _sample_proc(pid):
    vol = nonvol = allowed = None
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            vol = int(line.split()[1])
        elif line.startswith("nonvoluntary_ctxt_switches:"):
            nonvol = int(line.split()[1])
        elif line.startswith("Cpus_allowed_list:"):
            allowed = line.split()[1]
    run = wait = slices = threads = 0
    task = Path(f"/proc/{pid}/task")
    if task.exists():
        for tid in task.iterdir():
            try:
                a, b, c = (tid / "schedstat").read_text().split()[:3]
            except OSError:
                continue
            run += int(a); wait += int(b); slices += int(c); threads += 1
    return {"threads": threads, "run_ns": run, "wait_ns": wait, "slices": slices,
            "voluntary_ctxt": vol, "nonvoluntary_ctxt": nonvol, "cpus_allowed_list": allowed}

def sample_delta(first, last, steal0, steal1):
    if not first or not last:
        return {"available": False}
    ds, dt = steal1[0] - steal0[0], steal1[1] - steal0[1]
    return {
        "available": True,
        "threads_first": first["threads"], "threads_last": last["threads"],
        "run_ns": last["run_ns"] - first["run_ns"],
        "wait_ns": last["wait_ns"] - first["wait_ns"],
        "slices": last["slices"] - first["slices"],
        "voluntary_ctxt": None if first["voluntary_ctxt"] is None else last["voluntary_ctxt"] - first["voluntary_ctxt"],
        "nonvoluntary_ctxt": None if first["nonvoluntary_ctxt"] is None else last["nonvoluntary_ctxt"] - first["nonvoluntary_ctxt"],
        "cpus_allowed_list": last["cpus_allowed_list"],
        "steal_ticks": ds, "cpu_ticks": dt,
        "steal_fraction": (ds / dt) if dt else None,
    }

def start_spins(spin_bin, specs):
    procs = []
    for spec in specs:
        cmd = [str(spin_bin)] if spec is None else [str(spin_bin), spec]
        procs.append(subprocess.Popen(cmd))
    if procs:
        time.sleep(0.3)
    return procs

def stop_spins(procs):
    for p in procs:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
    for p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()

def run_bench(binary, model, threads, reps, prompt, gen, timeout_s, affinity, spin_bin, spin_specs, env_extra, diag_file):
    cmd = [str(binary), "-m", str(model), "-p", str(prompt), "-n", str(gen), "-t", str(threads),
           "-r", str(reps), "-o", "json"]
    if affinity:
        cmd += ["-C", cpu_mask(affinity), "--cpu-strict", "1"]
    env = os.environ.copy()
    env.update(env_extra or {})
    if diag_file:
        env["GGML_BARRIER_DIAG_FILE"] = str(diag_file)
    spins = start_spins(spin_bin, spin_specs or [])
    t0 = time.time()
    timed_out = False
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True, env=env)
    linux = Path("/proc/stat").exists()
    steal0 = _read_steal() if linux else (0, 0)
    first = _sample_proc(proc.pid) if linux else None
    last = first
    deadline = t0 + timeout_s
    try:
        while proc.poll() is None:
            if linux:
                cur = _sample_proc(proc.pid)
                if cur:
                    last = cur
            if time.time() > deadline:
                timed_out = True
                os.killpg(proc.pid, signal.SIGTERM)
                break
            time.sleep(0.2)
        try:
            so, se = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            so, se = proc.communicate()
        rc = proc.returncode
    finally:
        stop_spins(spins)
    steal1 = _read_steal() if linux else (0, 0)
    try:
        data = json.loads(so or "")
    except Exception:
        data = []
    diag = None
    if diag_file and Path(diag_file).exists():
        lines = Path(diag_file).read_text(encoding="utf-8", errors="replace").splitlines()
        parsed = []
        for line in lines:
            try:
                parsed.append(json.loads(line))
            except Exception:
                parsed.append({"raw": line[:500]})
        diag = parsed
    return {
        "cmd": cmd, "returncode": rc, "timed_out": timed_out, "wall_s": round(time.time() - t0, 3),
        "results": data, "stderr_tail": (se or "")[-4000:], "sched": sample_delta(first, last, steal0, steal1),
        "diag": diag,
    }
