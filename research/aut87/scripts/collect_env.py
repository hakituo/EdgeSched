#!/usr/bin/env python3
"""采集 CPU 拓扑。Linux 读 sysfs；Windows 用 GetLogicalProcessorInformationEx。

不假设相邻编号是 SMT sibling，也不假设每核固定两个线程。
没有 SMT 时明确写出 has_smt=false，调用方不得把结果当成 SMT 实验。
"""
import json, os, platform, sys
from pathlib import Path

def linux_topology():
    cpus = []
    base = Path("/sys/devices/system/cpu")
    for cpu in sorted(base.glob("cpu[0-9]*"), key=lambda p: int(p.name[3:])):
        top = cpu / "topology"
        def rd(name):
            f = top / name
            return f.read_text().strip() if f.exists() else None
        cpus.append({
            "cpu": int(cpu.name[3:]),
            "core_id": rd("core_id"),
            "physical_package_id": rd("physical_package_id"),
            "thread_siblings_list": rd("thread_siblings_list"),
            "core_cpus_list": rd("core_cpus_list"),
            "die_id": rd("die_id"),
            "cluster_cpus_list": rd("cluster_cpus_list"),
        })
    sibling_sets = []
    for c in cpus:
        sib = c.get("thread_siblings_list") or str(c["cpu"])
        if sib not in sibling_sets:
            sibling_sets.append(sib)
    has_smt = any("," in s or "-" in s for s in sibling_sets)
    freq = None
    cpufreq = base / "cpu0/cpufreq"
    steal = None
    try:
        parts = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
        vals = list(map(int, parts))
        total = sum(vals)
        steal = {"steal": vals[7] if len(vals) > 7 else 0, "total": total,
                 "fraction": (vals[7] / total) if total and len(vals) > 7 else None}
    except OSError:
        pass
    return {
        "os": "linux",
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "ncpu_affinity": os.cpu_count(),
        "cpus": cpus,
        "sibling_lists": sibling_sets,
        "has_smt": has_smt,
        "smt_note": "本机存在 thread_siblings 含多个逻辑 CPU" if has_smt else "每个逻辑 CPU 的 thread_siblings 只有自己，不能做 SMT sibling 实验",
        "cpufreq_present": cpufreq.exists(),
        "powercap_present": Path("/sys/class/powercap").exists(),
        "proc_stat": steal,
        "lscpu": _try("lscpu"),
    }

def _try(cmd):
    import subprocess
    try:
        return subprocess.check_output([cmd], text=True, stderr=subprocess.DEVNULL, timeout=10)
    except Exception as exc:
        return f"(unavailable: {exc})"

def windows_topology():
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    RelationProcessorCore = 0
    RelationCache = 2
    RelationProcessorPackage = 3
    GetLogicalProcessorInformationEx = kernel.GetLogicalProcessorInformationEx
    GetLogicalProcessorInformationEx.argtypes = [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    GetLogicalProcessorInformationEx.restype = wintypes.BOOL
    length = wintypes.DWORD(0)
    GetLogicalProcessorInformationEx(0xFFFF, None, ctypes.byref(length))
    buf = ctypes.create_string_buffer(length.value)
    if not GetLogicalProcessorInformationEx(0xFFFF, buf, ctypes.byref(length)):
        raise OSError(ctypes.get_last_error())
    cores, packages, caches = [], [], []
    off = 0
    raw = buf.raw
    while off + 8 <= length.value:
        rel = int.from_bytes(raw[off:off + 4], "little")
        size = int.from_bytes(raw[off + 4:off + 8], "little")
        if size < 8 or off + size > length.value:
            break
        blob = raw[off + 8:off + size]
        if rel == RelationProcessorCore and len(blob) >= 24:
            flags = blob[0]
            eff = blob[1]
            group_count = int.from_bytes(blob[22:24], "little")
            masks = []
            pos = 24
            for _ in range(group_count):
                if pos + 16 > len(blob):
                    break
                mask = int.from_bytes(blob[pos:pos + 8], "little")
                group = int.from_bytes(blob[pos + 8:pos + 10], "little")
                bits = [i for i in range(64) if mask & (1 << i)]
                masks.append({"group": group, "logical_ids_in_group": bits})
                pos += 16
            cores.append({"flags": flags, "efficiency_class": eff, "groups": masks,
                          "logical_processors": sum(len(m["logical_ids_in_group"]) for m in masks)})
        elif rel == RelationProcessorPackage and len(blob) >= 24:
            group_count = int.from_bytes(blob[22:24], "little")
            packages.append({"group_count": group_count})
        elif rel == RelationCache and len(blob) >= 16:
            caches.append({"level": blob[0], "associativity": blob[1], "line_size": int.from_bytes(blob[2:4], "little"),
                           "size": int.from_bytes(blob[4:8], "little"), "type": blob[8]})
        off += size
    n_logical = sum(c["logical_processors"] for c in cores)
    has_smt = any(c["logical_processors"] > 1 for c in cores)
    return {"os": "windows", "platform": platform.platform(), "python": platform.python_version(),
            "ncpu_affinity": os.cpu_count(), "packages": len(packages), "cores": cores, "n_cores": len(cores),
            "n_logical": n_logical, "has_smt": has_smt, "caches": caches,
            "smt_note": "至少一个物理核有多个逻辑处理器" if has_smt else "未看到 SMT sibling，不能做同核双线程实验"}

def main():
    if sys.platform.startswith("linux"):
        info = linux_topology()
    elif sys.platform == "win32":
        info = windows_topology()
    else:
        info = {"os": sys.platform, "has_smt": None, "smt_note": "未实现的系统，拓扑未知"}
    text = json.dumps(info, ensure_ascii=False, indent=2)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")

if __name__ == "__main__":
    main()
