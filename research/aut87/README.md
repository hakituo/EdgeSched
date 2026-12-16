# AUT-87 云端研究材料

这是 llama.cpp CPU barrier 的诊断材料，不是 EdgeSched 调度改动，也不是准备合入上游的修复。

不要把本目录的结果说成 SMT 实验。云端这台机器没有 SMT。`scripts/run_smt.py` 在没有 sibling 时直接退出，不产生性能数字。

## 目录

| 路径 | 内容 |
|---|---|
| `patches/barrier-diag.patch` | 打在 llama.cpp `08c00f2becc85024ef5cb4d705e402bf9a65b0a0` 上的诊断探针 |
| `scripts/build_probes.py` | 编 stock / diag × OpenMP 开/关 |
| `scripts/collect_env.py` | Linux sysfs 或 Windows `GetLogicalProcessorInformationEx` |
| `scripts/bench_case.py` | 单次 llama-bench、超时、压力进程、`/proc` 采样 |
| `scripts/run_causal.py` | 超额订阅、OpenMP 等待策略、亲和性、yield/futex 对照 |
| `scripts/run_smt.py` | 有 SMT 才跑的 sibling 矩阵 |
| `scripts/summarize.py` | 汇总 `runs.jsonl` |
| `scripts/spin.c` | 单线程忙循环，可选绑核 |
| `data/prior_20261216/` | 2026-12-16 在 8 vCPU 上的原始矩阵，本轮不重跑 |
| `data/cloud_topology.json` | 本轮 4 vCPU 拓扑 |
| `ANALYSIS.md` | 源码分析和本轮证据 |
| `UPSTREAM_PR_AUDIT.md` | 对 PR #29258、#13079 及相关 issue 的一手核对 |
| `LOCAL_NEXT.md` | 物理机上要执行的命令 |

诊断构建默认仍是纯自旋。`GGML_BARRIER_WAIT=yield` 或 `futex` 只在诊断构建里生效，用来区分“等待方式”和其它因素。阈值默认 2048 次 `pause`，可用 `GGML_BARRIER_SPIN_THRESHOLD` 覆盖。这是探针参数，不是调优结果。

计数在线程自己的缓存行槽里累加，barrier 热路径不加锁。进程收到 `SIGTERM` 时把计数写到 `GGML_BARRIER_DIAG_FILE`，所以超时杀死的运行也有记录。
