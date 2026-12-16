# 物理机接下来要跑的命令

云端没有 SMT，也不是 Ryzen 9 8940HX。下面这些命令是给 Windows 物理机上的本地代理准备的。EdgeSched 自身审计不在这份清单里。

云端 4 vCPU 上已经看到、不要在物理机上当成 SMT 结论的结果：非 OpenMP 在线程数刚超过在线 CPU（5 线程 / 4 CPU，以及 8 线程）时 40 秒走不完；同一构建改成短自旋后 `sched_yield` 或 futex 就能走完。decode 比 prefill 先垮。OpenMP 在线程还能浮动到全部 CPU 时能走完，但 4 线程绑死在 2 个 CPU 上、或再加两个不绑核的压力进程时，OpenMP 也会超时。细节在 `ANALYSIS.md`。物理机要补的是 sibling 对照，以及这些等待方式在 Windows 上是否同样改变结果。

先固定 llama.cpp `08c00f2becc85024ef5cb4d705e402bf9a65b0a0`，再打 `research/aut87/patches/barrier-diag.patch`。模型沿用 Qwen2.5-0.5B-Instruct Q4_K_M 时，sha256 必须是 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`。换 9B 或真实 TTS 时另开目录，不要和这组 0.5B 数字混在一张表里。

## 1. 拓扑

```powershell
python research/aut87/scripts/collect_env.py topology.json
```

看 `has_smt`、每个 core 的 `logical_ids_in_group` 和 `efficiency_class`。不要假设编号相邻就是 sibling，也不要假设 16 核一定是 32 线程。`group != 0` 时 `run_smt.py` 会停，需要先处理 processor group，不能手改编号继续跑。

## 2. 四个构建

在已打补丁的 llama.cpp 源码树：

```powershell
python research/aut87/scripts/build_probes.py --src <llama.cpp> --root <工作目录>
gcc -O2 -o <工作目录>/spin research/aut87/scripts/spin.c
```

Windows 上用本机的 clang 或 MSVC 编 `spin.c`。四个目录是 `build-noomp`、`build-omp`、`build-noomp-diag`、`build-omp-diag`。确认非 OpenMP 构建不链接 libgomp / libomp，诊断构建才包含 `ggml_barrier_diag`。

## 3. 先复现超额订阅，再跑 SMT

超额订阅（线程数大于逻辑 CPU）用：

```powershell
python research/aut87/scripts/run_causal.py --root <工作目录> --model <gguf> --out causal_win --ncpu <逻辑CPU数> --rounds 3
```

这里的 `half` 只是逻辑 CPU 编号的前一半，不是 sibling 实验。SMT 用另一条命令，它读拓扑文件：

```powershell
python research/aut87/scripts/run_smt.py --topology topology.json --root <工作目录> --model <gguf> --out smt_win --rounds 3 --timeout 120
```

没有 SMT 时这条命令退出码是 2，目录里只有 `not_run.json`。不要补一组“模拟 sibling”的数字。

`run_smt.py` 在线程数相同的前提下对比：

- `exclusive_k8`：8 个线程，每个占不同物理核的一个逻辑 CPU，sibling 空闲
- `packed_siblings_k8`：同样 8 个线程，挤在 4 个核的两个 sibling 上
- `exclusive_k8_plus_sibling_spin`：llama 独占每个核的一个逻辑 CPU，压力进程绑在 sibling 上
- `exclusive_all_phys`：每个物理核一个线程
- `all_logical`：每个逻辑 CPU 一个线程
- `one_thread`：单线程参照

OpenMP 与非 OpenMP 都跑。诊断构建再跑 `spin`、`yield`、`futex` 三种等待。`yield` / `futex` 完成而 `spin` 超时，才支持“等待方式是这笔退化的原因”。只看到 tok/s 下降不够。

## 4. 正确性

每个等待方式用同一条 prompt、`--temp 0 --seed 1` 比输出，线程数取“刚好占满物理核”和“占满逻辑 CPU”两档。文本不一致就不要把该等待方式当成可用探针。云端 4 线程和 8 线程的 24 token 输出一致，不能代替这台 CPU 上的结果。

## 5. 不要做的事

- 不要把云端 4 vCPU 或上一轮 8 vCPU 的 tok/s 写进这台机器的结论。
- 不要为了让 spin 跑完而把超时放得很长之后只报告最后一次成功。超时就是数据。
- 不要在这一步改 EdgeSched 的调度策略，也不要向 llama.cpp 提 PR。
- 频率、功耗、温度这台云端机器读不到。物理机上要另记。云端也没有 `perf` 硬件计数器。
