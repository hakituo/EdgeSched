# AUT-87 源码分析与云端因果实验

本文件只记录已经跑过的东西。没有 SMT 的机器上不做 sibling 结论。没有修调度，也没有向上游提 PR。

## 版本

- llama.cpp：`08c00f2becc85024ef5cb4d705e402bf9a65b0a0`（2026-12-15）。诊断补丁只在研究构建里，stock 构建不定义 `GGML_BARRIER_DIAG`。
- 模型：Qwen2.5-0.5B-Instruct Q4_K_M，sha256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`。不是历史 9B。
- 云端：Debian/Ubuntu 用户态，内核 6.12.115+，KVM，Intel Xeon family 6 model 207，4 vCPU，每核 1 线程。`thread_siblings_list` 各自只有自己。没有 cpufreq，没有 powercap。`perf_event_paranoid=2`，不用硬件计数器。
- 上一轮 8 vCPU 矩阵保留在 `data/prior_20261216/`，本轮不重跑。那一轮的 16 线程非 OpenMP 未完成、OpenMP decode 降到约 41%，仍然只是现象。

## 非 OpenMP 在做什么

`ggml_barrier()` 在 `ggml/src/ggml-cpu/ggml-cpu.c`。线程数来自 `n_graph` 的低 16 位。线程数为 1 时直接返回。

没有 `GGML_USE_OPENMP` 时，进入的线程对 `n_barrier` 做 `memory_order_seq_cst` 的 `fetch_add`。最后一个线程把计数清零，再用同样的次序给 `n_barrier_passed` 加一。其它线程用 relaxed load 看 `n_barrier_passed` 变了没有，没变就调用 `ggml_thread_cpu_relax()`。在 x86-64 上这个函数就是 `_mm_pause()`。循环里没有 `sched_yield()`，没有 futex，也没有超时。

离开时非 TSAN 路径是一条 `atomic_thread_fence(memory_order_seq_cst)`。`n_barrier` 和 `n_barrier_passed` 各自带 `GGML_CACHE_ALIGN`。这是已经合入的 PR #9598，解决的是这两个计数器挤在同一条缓存行上。它不改变“一直 pause”这件事。

每次图节点之间都会进这个 barrier：`ggml_graph_compute_thread()` 在节点循环末尾调用它，图结束再调用一次。0.5B 的一次 pp512 加 tg128，诊断构建数到大约每个线程 6100 次 barrier（2 线程冒烟）。decode 的图更碎，barrier 次数多，单次计算短，等待更容易盖过计算。

线程池只在非 OpenMP 路径上自建。`ggml_threadpool_new_impl()` 从 1 号线程起 `pthread_create`，0 号是调用者。默认 `poll = 50`（`ggml_threadpool_params_init`）。空闲时次级线程先 pause `1024 * 128 * poll` 次，然后才 `pthread_cond_wait`。这是图和之间的等待，和每次算子内部的 barrier 不是同一个循环。诊断计数把两者分开：`spins` 是 barrier，`poll_spins` 是空闲轮询。

销毁时置 `stop`、广播条件变量、`pthread_join`。barrier 本身不参与这把锁。

## OpenMP 在做什么

同一份 `ggml_barrier()` 在 `GGML_USE_OPENMP` 下是 `#pragma omp barrier`。`ggml_graph_compute()` 用 `#pragma omp parallel num_threads(n_threads)` 包住整张图，每个 OpenMP 线程再跑同一套 `ith/nth` 切分。算子热路径不是另写一套 OpenMP for。`ggml-quants.c` 里的 OpenMP 用在量化表初始化一类的代码，不是这条 decode 循环。

因此两个构建的主要差别是：谁创建线程，以及 barrier 是 pause 自旋还是 libgomp 的 barrier。libgomp 的等待可以用 `GOMP_SPINCOUNT` 和 `OMP_WAIT_POLICY` 改。本轮用这两个环境变量做对照，不把“OpenMP 更快”直接写成“barrier 是根因”。

## 已有上游工作

| 编号 | 状态 | 和本题的关系 |
|---|---|---|
| #7993 | 已合入（2024-06-19） | 用 barrier 替换原来的自旋锁。OpenMP 可用时走 OpenMP barrier。 |
| #9598 | 已合入（2024-09-23） | 把两个 barrier 计数器拆到不同缓存行。当前源码里已经是这样。 |
| #29258 | 作者于 2026-09-22 关闭，未合入，无维护者评审 | 2048 次 `pause` 后每次循环 `sched_yield()`。无竞争回退和“线程数>核数”这个条件为什么不够，见 [UPSTREAM_PR_AUDIT.md](UPSTREAM_PR_AUDIT.md)。 |
| #13079 | 仍打开，2026-09-25 被作者改成 draft，未合入 | 自旋后 futex。混合核心上自旋次数被写成 1，M3 Max 的 decode 回退出在这里。树莓派数字测的是 libgomp，不是这份补丁。全文核对见 [UPSTREAM_PR_AUDIT.md](UPSTREAM_PR_AUDIT.md)。 |

没有找到第二份已经把“超额订阅 + 纯 pause”做成默认修复并合入的补丁。本轮不提交新的上游 PR。

## 探针

`patches/barrier-diag.patch` 默认不改变 stock 构建。诊断构建：

- 每个线程一块独立缓存行，记录 barrier 次数、pause 次数、空闲轮询次数、等待周期、单次最大等待、直方图，以及自己有多少次是最后一个到达的线程。
- 非 OpenMP 下，最后一个到达的线程在放行前读各线程的到达时刻，得到这一次 barrier 的时间差。
- OpenMP 下不能在 barrier 之后再读共享到达时刻，只记录每个线程自己的等待。
- `GGML_BARRIER_WAIT=yield`：2048 次 pause 之后每次循环 `sched_yield()`。`futex`：同样的次数之后 `FUTEX_WAIT` / Windows `WaitOnAddress`，最后一个线程负责唤醒。
- `SIGTERM` 时把计数写到 `GGML_BARRIER_DIAG_FILE`，超时被杀掉的进程也有记录。

4 线程、`--temp 0 --seed 1`、同一句 prompt 的 24 个 token：stock、诊断自旋、yield、futex，以及 8 线程的 yield 和 futex，输出相同。原文在 `data/correctness/`。这只说明这条短生成没有被探针改坏，不是全模型数值证明。

## 本轮实验

机器是 4 个 vCPU，没有 SMT。超时 40 秒。线程数 4 的 llama-bench 内部重复 2 次，其余 1 次；场景再跑 2 轮，下表是这两轮的中位数，方括号是最小和最大。tok/s 来自 llama-bench 的 `avg_ts`。原始记录在 `data/causal_20261216/runs.jsonl`。`/proc/stat` 的 steal 占比最大 0.003，中位数是 0，排除不了虚拟机调度的全部影响，但这次停顿不是 steal 时间堆出来的。矩阵开始时没有上一轮那种占 CPU 的编译进程。

`/proc/<pid>/status` 的上下文切换只属于线程组组长。下面引用的运行队列等待是 `/proc/<pid>/task/*/schedstat` 里所有线程的等待时间之和。

### 线程数刚好超过 CPU 就会停

| 构建 | 线程 | 完成 | pp512 | tg128 |
|---|---:|---|---|---|
| 非 OpenMP | 1 | 2/2 | 68.56 [67.62, 69.50] | 14.09 [13.80, 14.39] |
| 非 OpenMP | 2 | 2/2 | 135.81 [133.55, 138.08] | 28.16 [27.37, 28.95] |
| 非 OpenMP | 4 | 2/2 | 265.54 [257.75, 273.33] | 58.09 [57.73, 58.45] |
| 非 OpenMP | 5 | 0/2 | 40 秒超时 | 40 秒超时 |
| 非 OpenMP | 8 | 0/2 | 40 秒超时 | 40 秒超时 |
| OpenMP | 4 | 2/2 | 265.19 [263.94, 266.45] | 57.84 [57.60, 58.07] |
| OpenMP | 5 | 2/2 | 209.55 [207.20, 211.90] | 38.86 [36.98, 40.73] |
| OpenMP | 8 | 2/2 | 254.42 [251.76, 257.08] | 38.52 [38.49, 38.55] |

4 线程时两个构建的 decode 都在 58 tok/s 附近。非 OpenMP 从 5 线程起两轮都没在 40 秒内完成。OpenMP 的 5 线程和 8 线程都完成，decode 掉到大约 39 tok/s，是 4 线程的约 67%，不是停住。8 线程非 OpenMP 的运行队列等待中位数是 128 秒（8 个线程加在一起，墙钟只有 40 秒）；4 线程是 0.032 秒。

这和上一轮 8 vCPU 上“16 线程非 OpenMP 很久不结束、OpenMP 能结束但 decode 变慢”是同一类现象，比例都是线程数超过在线 CPU。上一轮的绝对 tok/s 不能拿来和这张表比。

### 停住的是 decode 里的 barrier，不是空闲轮询

诊断构建把 pp 和 tg 分到两次调用。8 线程、纯自旋：

- 只有 prefill：两轮都完成，pp 中位 110.06 [105.01, 115.11]。同样的诊断构建改成 futex 后 pp 是 233.53 [229.81, 237.26]。
- 只有 decode（64 token）：纯自旋两轮都超时。完成一次这样的 decode 在 futex 下要 44070 次 barrier；超时时纯自旋只走到大约 9000 次。它还在往前走，不是死锁。按这个速度，64 token 要数分钟，128 token 更久。这和上一轮 19 分钟仍未结束是同一种“极慢”，不是永久卡死。
- 超时那次 decode 的等待直方图集中在 1–10 毫秒。单次到达时间差最大 15 毫秒，不是某一个 barrier 等了几十秒。8 个线程里最常最后到达的那个只占大约 17%，接近均匀的 12.5%。没有一个固定的慢 worker。
- 同一次超时里，barrier 的 pause 次数是 10^10 量级，空闲轮询的 pause 是 10^6 量级。空闲时的 `poll=50` 不是这笔时间的来源。

4 线程、没有超额订阅时，纯自旋的等待几乎都在 10 微秒以下，单次时间差最大 0.45 毫秒。主线程（ith 0）有大约 43% 的次数是最后到达的。这是一个轻度、固定的不平衡，4 线程下不会超时。超额订阅之后这个比例被抹平，延迟变成每人都轮到的调度抖动。

### 只改等待方式，超时就消失

诊断构建和 stock 非 OpenMP 用同一套图。8 线程单独运行：

| 等待 | 完成 | pp512 | tg128 |
|---|---|---|---|
| 纯自旋 | 0/2 | 超时 | 超时 |
| 2048 次 pause 后 `sched_yield` | 2/2 | 233.81 [226.09, 241.53] | 22.02 [21.16, 22.89] |
| 2048 次 pause 后 futex | 2/2 | 236.69 [224.91, 248.48] | 20.06 [19.33, 20.78] |
| OpenMP 默认（stock，不是诊断构建） | 2/2 | 254.42 [251.76, 257.08] | 38.52 [38.49, 38.55] |

yield 和 futex 的 barrier 次数与 OpenMP 完成一次 pp+tg 的次数相同（大约 1356 + 87462）。纯自旋在 40 秒里走不完。yield 把 decode 的等待从“大量 1–10 毫秒”改成“大多数小于 100 微秒”。

同一套对照也覆盖了另外两个会超时的格子（`data/followup_wait_20261216/runs.jsonl`）：

| 场景 | 纯自旋 | yield | futex |
|---|---|---|---|
| 4 线程 + 2 个不绑核的压力进程 | 超时（stock 两轮，诊断一轮） | 2/2 完成，tg 6.98 [6.28, 7.68] | 2/2 完成，tg 15.37 [15.37, 15.37] |
| 4 线程严格绑在 CPU 0–1 上 | 超时（两个构建的 stock 都是 2/2；诊断自旋 1/1） | 2/2 完成，tg 16.84 [16.69, 16.99] | 2/2 完成，tg 16.20 [15.99, 16.41] |

外部压力和“线程数多于允许的 CPU”都会让纯自旋停住。把等待从 pause 改成 yield 或 futex 之后，这两格都在 40 秒内完成。完成之后的 decode 仍然远低于 4 线程单独运行的 58 tok/s，因为 CPU 本来就不够分。探针解开的是停住，不是把竞争变成没有竞争。

4 线程、`--temp 0 --seed 1` 的 24 个 token，stock、诊断自旋、yield、futex 以及 8 线程的 yield/futex 输出相同，见 `data/correctness/`。

### 插桩开销，以及不该当成修复的回退

4 线程 decode：stock 非 OpenMP 58.09 [57.73, 58.45]，诊断纯自旋 55.65 [54.51, 56.80]。两轮的区间不重叠，插桩大约慢 4%。prefill 没有同样的下降。8 线程的纯自旋诊断构建一样超时，所以插桩没有把故障藏起来，也没有制造故障。

在已经插桩的 4 线程构建上，yield 的 decode 是 54.22 [53.82, 54.62]，和纯自旋的区间有重叠。futex 是 52.09 [51.94, 52.23]，整个区间都低于纯自旋，大约慢 6%。AUT-87 要求正常场景不能有明显回退。按这两轮，futex 已经踩到这条线。yield 在这台 4 核机器的 4 线程上还看不清，但 PR #29258 的作者在无竞争的小模型上测到过大约 10% 的 decode 损失，所以不能把 2048 这个常数当成可以合入的默认值。

OpenMP 诊断构建的 4 线程 decode 是 51.20，低于 stock OpenMP 的 57.84。OpenMP 的速度比较用 stock 数字，不用诊断构建的数字。

### 否定掉的解释

- **KVM steal**：超时运行的 steal 占比仍在 0.001 以下。
- **后台进程**：这台机器矩阵期间没有高 CPU 的无关编译进程，5 线程和 8 线程仍超时。
- **SMT**：`run_smt.py` 读了本机拓扑后退出码 2，写了 `data/smt_not_run.json`，没有性能数字。
- **亲和性本身**：2 线程绑在 CPU 0–1 上，decode 28.65，和 2 线程不绑核的 28.16 一致。4 线程严格绑在 0–3 上，decode 54.33 [53.09, 55.56]，比不绑核的 58 低一点，但不超时。8 线程严格绑在 0–3 上，非 OpenMP 两轮超时，OpenMP 两轮完成、decode 38.03。严格绑核没有制造 4 线程的问题，也没有解除 8 线程纯自旋的问题。
- **把 OpenMP 的自旋次数调大就会同样停住**：`GOMP_SPINCOUNT=2000000000` 的 8 线程两轮都完成，decode 29.21 [28.97, 29.45]，比默认 OpenMP 的 38.52 慢，但没有超时。`GOMP_SPINCOUNT=0` 的 decode 是 38.61，和默认差不多。OpenMP 能完成，不是因为“自旋次数碰巧很小”。纯 pause、一次内核不进，才是非 OpenMP 这边的差别。
- **OpenMP 在所有竞争下都能完成**：4 线程加 2 个不绑核压力进程，OpenMP 也是 2/2 超时。4 线程绑在 2 个 CPU 上，OpenMP 也是 2/2 超时。上一轮“OpenMP 总能跑完”只覆盖了线程可以在全部 CPU 上浮动的那种超额订阅。
- **单个慢 worker**：见上面的到达比例。
- **内存带宽单独造成超时**：futex 和纯自旋使用同一模型、同样 8 个线程。只改等待之后 prefill 从大约 110 回到大约 234，decode 从超时变成大约 20 tok/s。带宽或缓存仍可能解释剩下的那一截差距，解释不了“40 秒走不完”。
- **#9598 的缓存行分离还没做**：当前 commit 里 `n_barrier` 和 `n_barrier_passed` 已经分行对齐。问题还在。

压力进程如果和 llama 绑在同一组 CPU 上，两个构建都能完成，但 decode 掉到非 OpenMP 16.68、OpenMP 13.17。不绑核就超时。这和上一轮 `spin4_overlap` 超时、`spin4_pinned_same` 能完成是同一现象。follow-up 说明不绑核的超时可以被 yield/futex 解开，所以它仍然经过 barrier 的等待方式，不是另一个完全无关的故障。为什么绑在全体 CPU 上就能完成、不绑核就不能，调度器的放置差异还没有拆开，不能写成已经证明的机制。

## 还不能排除的

- SMT sibling 竞争，以及它和“线程数多于逻辑 CPU”是不是同一种停顿。物理机上的 `run_smt.py` 还没跑。
- Windows 的调度和 `WaitOnAddress`。探针里有这条路径，本轮没有编译、没有运行。
- 9B、真实 TTS、历史 0.83/6.85/7.81 tok/s。原始日志仍不在仓库里。
- 频率、功耗、温度。本机没有对应接口。
- 大小核。这台 Xeon 虚拟机看不出 efficiency class。
- 绑核与不绑核在“都没超过 CPU 数太多”时为什么一个完成、一个超时。上面只证明两边都对等待方式敏感。
- 两轮、40 秒超时，不是置信区间实验。4 线程上 yield 相对纯自旋的那一点差距，两轮分不清。

## 可以考虑、但本轮不实现的方向

正常的 4 线程 barrier 停在 10 微秒以内；会超时的那些停在 1–10 毫秒，和一次调度时间片同一量级。一个只在等待已经长到这个程度时才让出 CPU 的 barrier，比“每次都 futex”更贴近这次的数据。futex 常开在 4 线程上大约慢 6%，不满足工单里的正常场景要求。2048 这个 pause 次数是从已关闭的 PR #29258 借来的探针常数，不是在这台 CPU 上扫出来的。

在物理机的 SMT 矩阵出来之前，不把这个方向写成补丁。SMT 上逻辑 CPU 数等于线程数，操作系统并不超额订阅，但两个 sibling 仍共享执行资源。那一格可能根本不会进“1–10 毫秒的 barrier”，也可能会。两种结果都还没有。

