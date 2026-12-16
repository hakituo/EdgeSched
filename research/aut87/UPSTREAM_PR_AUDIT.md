# 上游 barrier PR 一手核对（2026-12-16）

核对对象是 `ggml-org/llama.cpp` 的 PR [#29258](https://github.com/ggml-org/llama.cpp/pull/29258) 和 [#13079](https://github.com/ggml-org/llama.cpp/pull/13079)，以及 `ggml-org/ggml`、`ggml-org/llama.cpp` 里标题或正文能搜到 barrier / futex / `WaitOnAddress` / yield 的 issue 和 PR。材料是 GitHub 上的 diff、PR 正文、全部 issue 评论和时间线。没有维护者 review comment，两个 PR 的 review 列表都是空的。

本轮没有向这两个仓库提 PR，也没有改探针实现。云端实验数字仍以 [ANALYSIS.md](ANALYSIS.md) 为准。

## 摘要里哪些对得上

- #29258 已关闭、未合并。作者 joweeba 在 2026-09-22 14:26 UTC 自己关掉。关闭前 7 小时把它改成了 draft。只有 1 个 commit、1 个文件、+16/−2 行。没有任何维护者发言。
- #13079 仍是 open、未合并。作者 SongXiaoXi。CMake 选项 `GGML_YIELD_BARRIER` 默认 `OFF`。
- #29258 正文里的 Linux 2 vCPU 数字就是 147 s 和 4.4 s。147/4.4 ≈ 33.4，这个倍数是摘要自己算的，作者没写 “33.4x”。
- 关闭评论里的 M4 Pro 表和摘要一致：LFM2.5-1.5B Q8_0，10 线程 pp128 −2.2%，8 线程 pp128 −3.1%，8 线程 tg64 −5.9%；stories15M Q4_0，10 线程 tg256 −9.7%。链接 [issuecomment-5778298755](https://github.com/ggml-org/llama.cpp/pull/29258#issuecomment-5778298755) 就是这条关闭评论。
- slaren 的评论 [issuecomment-2839591923](https://github.com/ggml-org/llama.cpp/pull/13079#issuecomment-2839591923) 里，8 线程 tg64 确实是 244.28 → 64.59，表上的 speedup 是 0.26。摘要写的 −73.6% 是用 1−64.59/244.28 算出来的，slaren 没写这个百分数。
- slaren 原话是希望它默认打开，并且在自旋一段时间之后自动触发，而不是藏在默认关闭的编译开关后面。他也写了：“I understand that the code already does this, so I wonder if it is a matter of tuning.”
- 树莓派 5 的评论作者是 manunicholasjacob，2026-08-02 和 2026-08-24 两条。8 线程 / 4 核时 ggml 纯自旋 0.12 tok/s、libgomp 默认 10.13 tok/s，原文自己说大约 84 倍。

## 摘要里哪些和原文不一样

1. “作者希望有人研究有条件触发的 yield”比原文重。关闭评论的最后一句是：Closing; leaving the numbers here in case someone revisits a *conditional* yield (only when `n_threads` exceeds the available cores). 这是把数字留下，供以后重提时参考，不是发出研究请求。而且他点名的条件就是 `n_threads` 大于可用核数。再往前一条评论里，他自己否定了这个条件：多个 2 线程池叠在 2 个核上时，每个池单独看都“没有超过核数”，按池判断抓不到那个失败。所以他留下的条件和他刚才说不够用的条件是同一个。

2. “测试了 Windows、Linux 和 macOS”需要拆开。三份平台都出现在 #29258 正文的 `test-thread-safety` 表里，但促使他关闭的无竞争回退只测了 macOS M4 Pro 的 `llama-bench`。Windows 测的是 2 vCPU 上的超时（纯自旋 900 s、0/8 个 context；补丁 7 s），没有 Windows 上的无竞争 llama-bench 回退表。正文里 macOS 的 `-np 4 -t 2` 还是 0.1 s 对 0.1 s，那一格没有回退。

3. 147 s → 4.4 s 不是一次 llama-bench 的 tok/s。命令是 `test-thread-safety -ngl 99 -n 128 -c 256 -ub 32 -np 4 -t 2`，`GGML_OPENMP=OFF`，模型 stories15M-q4_0。2 个模型 × 4 个 context × 2 线程 = 16 个计算线程压在 2 个 vCPU 上。`-t 1` 是 1.9 s 对 1.8 s。另外他写了 M4 Pro 上 `-np 8 -t 14`（224 线程 / 14 核）的纯自旋跑了 40 分钟被他停掉，补丁在这个负载上的耗时没有给出。

4. M4 表被摘掉了两格：1.5B、10 线程 tg64 是 +1.2%（151.2 → 153.0）；stories15M、8 线程 tg256 是 −5.5%（4627.4 → 4370.7）。回退不是每一格都变慢，但小模型 decode 变慢的那几格就是他关掉 PR 的理由。

5. #13079 不是“改成阻塞等待”这么简单。当前这份 diff（唯一 commit `73d33b0`，2025-04-21）在放行前先自旋 `n_barrier_spin_count` 次，然后再 `futex_wait`。次数在建池时算一次，之后不变：

   - 默认 30000
   - `n_threads` 大于亲和核数时改成 100
   - `cpu_is_hybrid()` 为真时改成 1，并且盖过前一条

   混合核心上等于几乎每次 barrier 都进内核。slaren 的 M3 Max 是 12P+4E 这一类机器。4 线程并没有超过 16 个逻辑核，tg64 仍然从 189.37 掉到 95.92（speedup 0.51）。8 线程是 244.28 → 64.59。表里 4、8、10、12、13、14、15、16 线程的 tg 全部变慢，最差的 speedup 是 0.18，不是只有 8 线程那一格。pp256 大约是 0.98 到 0.85，损失比 decode 小。

6. 这张表的模型身份原文自己对不齐。命令是 `models/qwen2.5-coder-0.5b-instruct-q4_0.gguf`，表头印的是 `qwen2 1B Q4_0`。244.28 和 64.59 这两个数在表里，但“1B”只是表头文字。

7. 树莓派实验没有跑 `#13079` 的 `GGML_YIELD_BARRIER`。2026-08-24 的评论第一段就写了：I did not tune the futex barrier in this PR. 扫的是 OpenMP 构建的 `GOMP_SPINCOUNT`，以及一台 x86 笔记本上的 `KMP_BLOCKTIME`。作者认为形状相似，常数不能照搬，而且这两个旋钮都控制不了 ggml 自己的 barrier。把那组阈值当成“这份 futex 补丁已经扫过自旋次数”是错的。

8. #13079 没有 Windows `WaitOnAddress`。等待只写了 Linux/Android 的 `SYS_futex` 和 Apple 的私有 `__ulock_wait` / `__ulock_wake`。`ggml-org/ggml` 里搜 `futex` 和 `WaitOnAddress` 是 0 条。llama.cpp 里 `WaitOnAddress` 搜到的是无关的 Windows 死锁 issue #33580，以及已关闭的线程池 PR #7342。

9. “没有合并的原因恰好是正常场景回退”只对 #29258 的关闭动作成立，而且是作者自己关的，不是维护者拒掉的。#13079 没有被关。slaren 说以当时的生成性能损失，这个状态还没用；作者在 2026-09-25 把它改成 draft，代码仍停在 4 月那一个 commit。2026-08-24 有人问“自适应预算值不值得做，还是先落一个有上界的常数”，线程里没有维护者回复。

10. 关闭评论里的 M4 表还有实验细节摘要没写：performance core only，master 和分支各两个干净 worktree，两轮，`-r 3` 或 `-r 5`。不是单次跑分，但作者也没有给出每一轮的原始值和方差。

## #29258 的机制和它死在哪里

等待循环在自旋满 2048 次 `_mm_pause()` / `yield` 之后，每一次后续轮询都调用 `sched_yield()`，不是只让出一次。注释写 2048 次大约是 x86 上 50–100 µs，打算让“几微秒内到齐”的无竞争 barrier 走不到 yield。

作者在转 draft 时写了两件后来被摘要收短的事。一是按池比较“线程数 > 核数”抓不到多池叠加。二是他们自己的 CI 不靠这个补丁，而靠和上游 #26678 一样，给 Windows x64 打开 `GGML_OPENMP_FETCH`，让 OpenMP 的 barrier 会让出 CPU。次级线程在 `ggml_graph_compute_poll_for_work` 里的那一段有界自旋，补丁明确不改。

无竞争回退死在小模型、barrier 占时间比例高的 decode。1.5B 的 10 线程 tg 甚至略快。他的结论是：无条件的“自旋然后 yield”在常见情况下要掉几个百分点，而故障只在线程池超额订阅时出现，那是配置问题。

没有人 review 代码。自动检查只留下一条 AI 文案提醒。2026-11-05 有两次来自别的仓库的 commit reference，llama.cpp 里没有后续补丁把它接上。

## #13079 的机制和它死在哪里

PR 正文用 M1、M3 Pro、M4、骁龙 888、骁龙 6 Gen 1 的表说明 pp 常常变好、tg 常常变差。例如 M1、8 线程、qwen2 1B Q4_0：pp512 488.30 → 824.37，tg128 108.54 → 62.45。M3 Pro、10 线程、llama 8B Q4_0：pp512 72.28 → 91.85，tg128 11.89 → 13.84，这一格 tg 没有变差。这些是作者自己的数，slaren 说他在 M3 Max 上复现不出“变快”。

slaren 的原话把方向和门槛分开：方向值得做，而且最好默认开启、自旋一段时间再自动睡；以当时的生成损失，这个状态还没用；默认关闭的编译开关会变成没人开的死代码。他的 M3 Max 命令关掉了 Metal、BLAS 和 OpenMP，打开 `GGML_YIELD_BARRIER`，模型文件名是上面说的 0.5B coder Q4_0，`-p 256 -n 64 -r 2`，线程从 4 扫到 16。

作者接着承认混合核心上的长尾，并说 flag 只是临时的。他又给了 M3 Pro（5P+6E）的表，tg 的 speedup 大约 0.22 到 0.48，pp 在 6 线程以上有大约 1.3–1.5 倍。slaren 指出 mul_mat 已经有按块调度，不等价于一份新的 work-stealing 队列，而且重打包的 Q4_0 走的是另一套函数。作者最后把回退归因于自旋次数没调好，说会再测。代码没有再改。

diff 里还有一处和等待无关的行为变化：Linux 设亲和性时把 `GGML_PRINT_DEBUG` 换成了无条件 `printf`。补丁相对的线程池字段还是旧的 `n_threads_cur`。现在的 `08c00f2` 用 `n_graph` 的低 16 位。这份 PR 不能直接打在当前 master 上。

2026-09-25 作者自己把 PR 转成 draft。2026-12-07 一个 fork（`tobias-nawa/tona` #321，混合核心专家线程池）跨仓库引用了它，那不是 llama.cpp 里的新补丁。

## 树莓派和后面的 x86 实验实际死在哪

2026-08-02，Pi 5，4×A76，commit `d73c1d6`，qwen 0.5B Q4_K_M，performance governor，2.4 GHz，`throttled=0x0`。比较的是 ggml 纯自旋和 libgomp，不是 `GGML_YIELD_BARRIER`。

- 4 线程占满 4 个空闲核：纯自旋 26.50 tok/s，libgomp 默认 26.36，`OMP_WAIT_POLICY=passive` 24.46，`GOMP_SPINCOUNT=0` 24.44。立刻睡觉大约慢 8%，而且每 token 能量更高，因为少掉的功率补不回多出来的时间。这直接削弱了 PR 正文里“yield 更省电”的普遍说法。
- 8 线程 / 4 核：libgomp 默认 10.13 tok/s，纯自旋 0.12。原定 256 token 的纯自旋超过 20 分钟没结束，所以这格改成了更短的负载。
- 4 线程再加 2 个竞争进程：`GOMP_SPINCOUNT=0` 是 7.04，libgomp 默认 3.55，纯自旋 0.28。

2026-08-24 的阈值扫描仍然不是这份 futex 代码。空闲的 Pi 上，pp128 在七个数量级的 `GOMP_SPINCOUNT` 里只动了 0.3%；tg64 从 25.06 升到大约 27.1，在 10 万次附近饱和。加上两个竞争进程之后，tg32 从自旋 0 次的 20.60 掉到 100 万次的 1.54。自旋太少，空闲时最多亏大约 7.6%；自旋太多，竞争时亏大约 92.5%。他测得 libgomp 默认相当于 30 万次，空闲时最好，竞争时丢掉大约 79%。常数 10000 在这两种 Pi 场景里离各自最优都不超过 6.9%。这是 libgomp 的数。

同一条评论里的 i7-12700H（6 个 Golden Cove + 8 个 Gracemont）把方向打反了：`KMP_BLOCKTIME=0`（立刻睡）在每种核心组合上都最差，4 个 P 核 decode 慢 3.4 倍，6 个 P 核 6.8 倍，8 线程混合 14 倍。大于 0 之后只差几个百分点。他特别写了：Pi 上把 `GOMP_SPINCOUNT` 设为 0，是在一次 futex 等待之前跳过自旋；把 libomp 的 block time 设为 0，是每次并行区域结束都让整组线程去睡。llama.cpp 会非常频繁地开关并行区域，所以这两个“0”不是同一个实验。混合核心那一组里，慢核拖累 prefill 的幅度随模型变（0.5B 变差、1.5B 变好），换默认等待和从不睡觉没有改变那些数。也就是说，大小核的损失主要来自按线程均分工作后 barrier 等最慢的那个，不是来自这次扫的等待策略。

评论末尾提出的自适应规则是：看有多少 waiter 把自旋预算用完并睡着，经常用完就把预算缩小，很少用完就把预算放大。并且说如果自适应太大，就先把自旋加上一个偏低的上界。没有人在线程里接这个提议，也没有后续 PR 把它做成 ggml 自己的 barrier。

## 旁边还有三条，都不是同一份补丁

- [#31516](https://github.com/ggml-org/llama.cpp/issues/31516)（2026-11-01 开，2026-12-12 仍有测量，open）。GCC ≥ 14 的 libgomp 在混合 x86 上把默认 `GOMP_SPINCOUNT` 设为 1。i9-14900HX 上 CPU decode 大约慢 30%–45%。这是 #13079 把混合核心自旋次数写成 1 的同一类失败，发生在默认 OpenMP 路径上。有人核对过 `setenv` 来不及，因为 libgomp 在构造函数里读环境变量。WSL2 上看不到 hybrid 位，所以不会自动走到 1；手工设成 1 时，Qwen2.5-0.5B tg128 从 31.13 掉到 6.71 tok/s。
- [#26200](https://github.com/ggml-org/llama.cpp/issues/26200) 已关闭，但是机器人因为 14 天无活动标 stale 后关的，不是合入了修复。mingw-w64 的 libgomp 没有自旋阶段，每次 barrier 都进 Windows 信号量。i5-7600K 上小算子很多的 MoE decode 大约亏 40%，`GGML_OPENMP=OFF` 能补回来。
- [#25048](https://github.com/ggml-org/llama.cpp/pull/25048) 仍 open，把循环分块改成原子 work-stealing。它引用了 #13079，因为混合核心上的慢线程会拉长 barrier。它不改等待方式。2026-08-20 的评论说小线程数有性能回退。slaren 早就指出 mul_mat 已有分块调度，所以这不是一份被漏掉的 barrier 修复。

`ggml-org/ggml` 里没有 futex、yield barrier 或 `WaitOnAddress` 的等待策略 PR。CPU barrier 的讨论在 llama.cpp 仓库。

## 已经踩过的坑

| 做法 | 哪里试过 | 死法 |
|---|---|---|
| 一直 `_mm_pause()` | 当前 master；#29258 的对照；Pi 上的 ggml spin；本轮 4 vCPU | 线程数多于能跑的 CPU，或外面还有忙循环时，decode 的大量短 barrier 把时间片吃掉。Pi 上 8/4 约 0.12 tok/s；本轮 5 线程和 8 线程 40 秒走不完 |
| 固定 2048 次后每次 `sched_yield()` | #29258；本轮诊断构建用了同一个常数 | 无竞争小模型 decode 掉几个百分点。#29258 最大 −9.7%。本轮 4 线程 tg 从 stock 58.09 到 yield 54.22，两轮区间不重叠。作者因此自己关闭 |
| 按“线程数 > 核数”才让出 | #29258 讨论过，没有做成最终补丁；#13079 用它把次数从 30000 改到 100 | 多池、外部进程、cgroup 配额都看不出。本轮 4 线程加 2 个不绑核压力进程，池自己并没有超过 4 个 CPU，纯自旋照样超时 |
| 混合核心上自旋 1 次再 futex | #13079 的 `cpu_is_hybrid()` 分支 | 4 线程的 M3 Max decode 已经大约腰斩。#31516 说明 libgomp 的默认值 1 在 Intel 混合核心上同样伤害正常 decode |
| 编译开关默认关闭 | #13079 | slaren 认为会变成没人开的死代码。和“默认启用、近零回退”的目标相反 |
| 空闲时最优的长自旋（libgomp 默认约 30 万） | Pi 上的 `GOMP_SPINCOUNT` 扫描 | 竞争时丢掉大约 79%。一个常数只能选错在哪一边，错在竞争上的损失大约是错在空闲上的 12 倍 |
| 把 OpenMP 当成万能替代 | #29258 作者用它修自己的 CI；#26200、#31516 | mingw 不能自旋，大约亏 40%。GCC 14+ 在混合核心上默认自旋 1 次，大约亏 30%–45%。本轮把 4 线程绑死在 2 个 CPU 上，或再加不绑核压力进程，OpenMP 也会在 40 秒内超时 |
| 用 work-stealing 代替 barrier 策略 | #25048，以及 #13079 讨论里被 slaren 指回已有的 mul_mat 分块 | 不改变等待；小线程数已有人报告变慢。大小核的均分长尾仍然在 |

## AUT-87 还剩什么

“自旋然后 yield”和“自旋然后 futex”这两份固定策略都已经有实现和失败实验。再提交一份 2048 或 `hybrid → 1` 的补丁，是在重复 #29258 和 #13079。本轮云端实验的新东西是 ggml 自己的 barrier 计数：decode 才是停住的那一段，等待落在 1–10 毫秒，没有固定的慢线程，空闲 `poll=50` 不是大头，而且 OpenMP 也不是在所有竞争下都能完成。这些可以解释失败，但还不是一份新策略。

上游若要做到默认开启、无竞争近零回退、超额订阅不垮，难在信号不是“这个池的线程数是否大于核数”。外部负载和多池都绕过它。无竞争 barrier 大多只有几微秒到几十微秒，但本轮 4 线程仍有单次 0.45 毫秒的尾巴；固定 50–100 µs 的阈值挡不住这条尾巴，所以无竞争也会偶尔让出 CPU。把阈值加长会减少这种误伤，同时让真正超额订阅的每一次 barrier 多烧一段纯自旋。混合核心再叠加一个“检测到 hybrid 就几乎不自旋”的规则，正常 decode 会直接掉进 #31516 那种损失。manunicholasjacob 提出的“按耗尽预算的频率伸缩”还没有在 ggml 的 barrier 上实现，也没有人回答。它要先证明：安静一段时间把预算加大之后，TTS 或第二个进程突然开始抢 CPU 时，不会先经历一段旧预算下的垮塌；以及混合核心上的空闲 decode 不会被缩成自旋 1 次。

EdgeSched 这边不依赖那份还没做成的自适应 barrier。若物理机证实：纯自旋只在“可运行线程多于逻辑 CPU”或“两个软件线程被放进同一 SMT sibling”时垮，而每个物理核只放一个 llama 线程时不垮，那么 28 线程对 14 线程的历史差距就可以由放置解释，不必改上游。这和 #29258 作者把 CI 故障判成配置问题是同一类结论，但 LLM 和 TTS 的核、sibling、CCD 要由调度器自己守住，上游不会做这件事。论文上这是协同调度的证据；工程上这是不把 llama 放进已知会垮的区域。它修不了用户绕过 EdgeSched、手工把 `-t` 设到超过逻辑 CPU 的情况。

因此物理机上值得跑的仍是 `LOCAL_NEXT.md` 里的 sibling 矩阵，而不是再写一个固定阈值补丁。只有在“线程数等于逻辑 CPU、sibling 仍然把纯自旋拖垮，而 yield/futex 能恢复且空闲物理核上的 decode 回退落在预先写好的噪声带里”成立时，上游才出现一个 #29258/#13079 没有覆盖的切入点。在那之前，最值当的是把放置实验做完，并把“不要提交固定 yield/futex”写进结论。
