# DPLB DFX 实验结论

本文以 DFX 功能验收为主，记录 Host 采集、runtime 归因、设备 timing、自动归档和报告生成的实验结果。DPLB 开关对照放在最后作为性能补充，避免把采集链路正确性误认为性能收益。

## 结论摘要

1. DFX 已经形成完整链路：请求放置决策、DP 组实际工作、worker/runtime 结果、设备 timing 和 slowest-group 报告可以关联起来。
2. Host 采集已经覆盖正常结束、在途 step、请求结束、profile start/stop 失败、shutdown 和 drain timeout 等边界状态，并能正确标记不完整采集。
3. 16 卡 DSpark 真机验证证明设备产物能够在线自动归档，SWA/HCA/CSA 记录完整，Host profile join 和 slowest-group 比较可以直接生成，不依赖离线恢复。
4. DFX 验收已经完成；DPLB 性能收益仍需单独通过严格的 off/on 对照确认，当前数据不支持“所有场景都能提升整体吞吐”的结论。

## DFX 实验清单

| 实验 | 环境和输入 | 体现的 DFX 功能 | 结论 |
| --- | --- | --- | --- |
| Host placement 归因 | CPU metadata-only fixtures | 记录 candidates、ranked、scores、reason、prefix hit、restore 和 selected group | 可以解释“请求为什么分到这个 DP 组” |
| PD Prefill/HBM fast path | CPU scheduler fixtures | 记录 Prefix 状态、冷启动放置、容量排除和空组 | 能区分前缀命中、冷启动和容量约束 |
| Scheduled-load capture | CPU synthetic step plan/outcome | 记录请求成员、逻辑 token、cache partition、speculative budget 和 dispatch identity | 能解释“这个 step 计划做什么、worker 实际完成了什么” |
| Runtime prepared-work | CPU worker fixtures | 记录 Prefill chunk、valid/physical/padded rows、empty group 和 invocation ID | 多 chunk Prefill 能合并统计，缺失 chunk 会标记 partial |
| Profile 生命周期 | CPU recorder fixtures | 模拟 duration、业务线程先结束、worker start/stop 失败、在途 step 和 shutdown | 不会漏掉 `counters_end`，也不会把不完整采集标成 complete |
| 报告完整性 | CPU synthetic device/manifest data | 模拟丢失 rank、dropped records、drain timeout 和不完整 coverage | 丢失数据不被当成零耗时，也不参与 slowest-group 比较 |
| Host + device 在线采集 | 16 卡 DSpark K7 真机 | Host 事件、worker/runtime 归因、设备文件归档和报告生成 | 采集链路在线闭环，无需离线恢复 |
| SWA/HCA/CSA timing 报告 | 同一轮 16 卡真机采集 | rank/DP 组 attention time、wait、idle、coverage 和 slowest-group | 设备 timing 报告能够直接生成并完成组间比较 |

前六项由 CPU 确定性测试验证数据语义和边界状态，后两项由 NPU 真机验证端到端链路。两类实验互相补充：CPU 测试保证异常场景可解释，真机实验保证实际文件和 span 能被自动关联。

## 时间采集链路与实验结果

DFX 不是只记录一个总耗时，而是把“调度决策、runtime 准备、设备执行和报告聚合”分层记录。

### Host placement

请求进入调度器时，Host 记录候选 DP 组、各组评分和排序、Prefix 命中/restore、容量排除原因、最终选中组和 ownership change。CPU placement 回归已经验证普通放置、PD Prefill、HBM fast path、空组和容量不足场景。

这部分回答“请求为什么分到这个组”，但它本身不是设备执行时间。

### Scheduled-load

调度器提交 step 后记录 `step_plan`，包括请求成员、Prefill/Decode 类型、逻辑 token、cache partition、speculative budget、dispatch ordinal 和 invocation ID。worker 返回后生成 `step_outcome`，报告工具用 step ID、dispatch ordinal 和 invocation ID 配对两者。

CPU 回归验证了请求取消、抢占、request ID 复用、late result 和 capture boundary 等情况不会把不同 step 或不同请求串在一起。

### Runtime prepared-work

worker/runner 在实际准备工作后返回 `prepared_work`。Prefill 会记录每个 chunk 的 valid rows、physical rows、padded rows、请求 ID 和 DP 组，多 chunk 结果在 step 结束时合并；缺失 chunk 或 runtime 没有返回数据时标记为 partial/unavailable。

这部分回答“runtime 实际准备了多少工作”，与 scheduled-load 的计划值相互校验。串行多 chunk Prefill、空组和 invocation identity 都有 CPU 回归覆盖。

### 生命周期采集

`DplbDfxRecorder` 使用 Host monotonic clock 记录窗口开始、事件时间、窗口结束和 counters 快照。采集结束后不会立即封存，而是等待在途 step、请求 terminal 事件、worker ack 和写盘队列排空。

CPU 回归覆盖了定时器到期、业务线程先结束、profile start/stop 失败、shutdown、drain timeout 和晚到事件。验证结果是：`counters_end` 不会丢失，未完成 step 会进入 `missing_step_ids`，不完整窗口不会输出可信的完整吞吐指标。

### DSpark/V4.1 设备 timing 归档

DSpark 异步 dispatch 完成并 reclaim 后，才保留对应 rank 的 execution-scoped 设备记录、sidecar 和 scope 文件，避免复制到仍在写入的文件。V4.1 通过 `v41.worker.submit` 和同步路径的 `v41.worker.run` span 关联 Host step。

16 卡真机实验直接生成了 61 个 step 目录、976 条 rank 记录和 976 个 scope 文件，没有使用离线 replay 或人工恢复。

### SWA/HCA/CSA 与 slowest-group 报告

设备记录提供 AICore task 的开始/结束计数值和设备时钟频率，解析器将其转换为微秒，并依据 runtime/compiler 传递的 attention 语义区分 SWA、HCA 和 CSA。每个 rank 先计算 attention busy time、dispatch wait 和 device idle，再按 DP 组聚合。

同一 rank 上并行 task 使用时间区间并集，避免重复累加；DP 组使用最慢 rank 的耗时代表该组。只有 Host/设备关联成功且 coverage 完整的 step 才会参与 slowest-group 比较，丢失记录不会被当成零耗时。

真机报告中 44/44 个 Decode 或 mixed step 可比较，704/704 条 rank observation 同时包含 SWA、HCA、CSA，证明设备 timing 和 slowest-group 报告链路已经打通。

## DFX 功能覆盖

| 功能 | 记录或校验内容 | 已验证结果 |
| --- | --- | --- |
| Host 放置决策 | candidates、ranked、scores、reason、prefix hit、restore、selected group、ownership change | CPU 回归覆盖普通放置、PD Prefill、HBM fast path、空组和容量排除 |
| 请求生命周期 | request UID、admission epoch、cache partition、请求终止和释放 | 预占、重试、取消、复用 request ID 不会串线 |
| Scheduled load | `step_plan`、`step_outcome`、请求成员、逻辑 token、speculative 预算 | plan/outcome 通过 step ID、dispatch ordinal 和 invocation identity 配对 |
| Runtime 归因 | prepared-work、Prefill chunk、valid/physical/padded rows、empty group | 多 chunk Prefill 会逐 chunk 采集并合并；缺失 chunk 会标记 partial |
| 采集生命周期 | duration、profile start/stop、worker ack、在途 step、shutdown、drain | counters_end 不丢失，晚到事件进入 drain；未完成采集不会标记 complete |
| 设备数据归档 | DSpark execution-scoped records、sidecar、scope 文件、rank 目录 | 在线 dispatch 完成后再归档，避免复制到未完成文件 |
| Host/设备关联 | Serving invocation ID 与 DSpark/V4.1 worker span | DSpark submit、V4.1 submit 和同步 run 均可完成 join |
| 设备 timing 报告 | 每个 rank/DP 组的 SWA、HCA、CSA、wait、idle、coverage | 不完整 rank 不参与 slowest-group 比较，仍保留 observed 字段供诊断 |

## 16 卡 DSpark Host + 设备 timing 真机验收

这轮实验的目标是验证 DFX 采集和报告链路，不是测量 DPLB 性能。运行时关闭 DPLB，打开 Host load capture 和设备 timing。

任务为 `task_20261222_140649_75113210843`。该轮同时验证 Host scheduled-load 和设备 timing，因此同一份采集可以把“请求放置和运行时工作”与“设备实际耗时”关联起来。

| 项目 | 结果 |
| --- | --- |
| 平台 | 16 卡 Ascend，DSpark K7 |
| 并行配置 | DP4、TP4、EP16 |
| 业务结果 | 10 个请求，320 个输出 token，2 个完整窗口 |
| Host 归档 | 61 个 step 目录 |
| 设备归档 | 976 条 rank 记录、976 个 scope 文件 |
| Host/设备关联 | 44/44 个 Decode 或 mixed step 可比较 |
| 注意力计时 | 704/704 条 rank observation 同时包含 SWA、HCA、CSA |
| 设备错误 | 0 |
| 服务收尾 | 返回码 0，端口和进程组释放，16 个设备锁全部释放 |
| 数据恢复 | 未使用 offline replay 或人工恢复 |

报告同时产出了两个 Host 窗口的指标：

| 窗口 | 输出吞吐 | TTFT | ITL |
| --- | ---: | ---: | ---: |
| 0 | 15.1586 token/s | 2256.751 ms | 101.728 ms |
| 1 | 23.4693 token/s | 836.720 ms | 71.880 ms |

这些数值只证明报告能够从完整采集窗口中计算吞吐、TTFT 和 ITL，不代表 DPLB 的性能提升，因为该轮 DPLB 是关闭的，且设备 timing 会带来额外观测开销。

**真机验收结论：** DFX 可以在线完成“Host 事件采集 → worker/runtime 归因 → 设备文件归档 → SWA/HCA/CSA timing 解析 → slowest-group 报告”全流程，采集结束后无需离线修复数据。

## CPU 和确定性回归

- Rebase 后 CPU 全量回归：**1,852 passed，5 skipped**。
- Worker、DFX、设备 timing 和报告的定向回归：**119 passed**。
- 覆盖的重点边界包括：业务线程先于定时器结束窗口、profile start 失败、`/stop_profile` 等待在途 step、shutdown 保留未完成请求、设备记录丢失、execution-scoped 记录不完整、V4.1 同步 worker span 关联和串行多 chunk Prefill。
- Ruff、版权头检查和 English-only 检查通过。

这些回归用例验证的是 DFX 数据可信度：不完整采集会被标记为 partial/unavailable，缺失数据不会被当成零耗时，也不会继续用于 slowest-group 的性能比较。

## DPLB 开关对照：性能补充

以下结果用于说明 DFX 报告之外的性能现象，变化百分比均为“DPLB 开启相对关闭”。

### 16 卡、512K 上限、并发 16、每组 30 分钟

| 指标 | DPLB 关闭 | DPLB 开启 | 变化 |
| --- | ---: | ---: | ---: |
| 完成请求数 | 295 | 301 | +2.03% |
| TTFT | 3330.22 ms | 3120.65 ms | -6.29% |
| Time to Second Token | 313.04 ms | 311.93 ms | -0.35% |
| ITL | 29.28 ms | 28.89 ms | -1.34% |
| 单用户生成吞吐 | 37.81 | 37.88 | +0.20% |
| 端到端输出吞吐 | 29.99 | 30.41 | +1.39% |
| 理论 Prefix Cache 命中率 | 95.66% | 95.76% | +0.10 个百分点 |

这一轮表现为 TTFT 小幅改善，生成吞吐基本持平，端到端吞吐只有小幅提升，不能视为明显性能收益。

### 32 卡、1M 上限、并发 64、每组 3600 秒

| 指标 | DPLB 关闭 | DPLB 开启 | 变化 |
| --- | ---: | ---: | ---: |
| TTFT | 248562.83 ms | 365219.41 ms | +46.93% |
| Time to Second Token | 522.85 ms | 460.49 ms | -11.93% |
| ITL | 34.30 ms | 33.14 ms | -3.37% |
| 单用户生成吞吐 | 32.71 | 34.99 | +6.97% |
| 端到端输出吞吐 | 4.96 | 3.43 | -30.97% |
| 理论 Prefix Cache 命中率 | 97.03% | 97.10% | +0.07 个百分点 |

这一轮 DPLB 提高了 Decode 阶段的单用户生成吞吐，但首 token 等待显著增加，端到端吞吐下降。只看 Decode 吞吐会高估整体收益，必须同时查看 TTFT 和 E2E throughput。

### 早期 16 卡 AIPerf 对照

早期两次 AIPerf profiling 的平均结果中，DPLB 开启后 TTFT 下降约 5.52%，但 ITL 上升约 8.28%，单用户生成吞吐下降约 7.35%，端到端吞吐下降约 5.21%。

这说明 workload、预热状态、Prefill/Decode 比例和排队状态会显著影响结果，单次实验不能代表稳定收益。

## 对策略的解释

DPLB 会根据请求的前缀命中、逻辑 token 负载、请求数和分组容量选择 DP 组，并在请求生命周期内记录归属和负载变化。

- **Decode：** 请求进入持续生成阶段后，组间负载差异会反复影响每一步执行，因此更容易观察到 Decode ITL 或单用户生成吞吐的变化。
- **Prefill：** 放置决策会影响 Prefix Cache 复用和需要计算的 token 数，但 Prefill 的 Host 放置、前缀探测和准备开销可能抵消设备侧收益。
- **端到端：** 即使 Decode 变快，只要 Prefill 排队或 Host 准备变慢，TTFT 和 E2E throughput 仍可能变差。

DFX 的价值在于把这三个阶段串起来：可以从 placement 记录看到请求为什么进入某个组，从 runtime 记录看到该组实际准备和执行了多少工作，再从设备 timing 看到哪个 DP 组或 rank 最慢。

## 后续实验要求

要形成正式的 DPLB 性能结论，还需要在同一模型、同一代码版本、同一设备拓扑和同一 workload 下完成：

1. DPLB off/on 各至少重复三次，并记录均值和波动范围。
2. 分开统计 Prefill、Decode 和端到端窗口，至少包含 TTFT、TTST、ITL、单用户生成吞吐和 E2E throughput。
3. 同时查看 DFX 报告中的 DP 组工作量、SWA/HCA/CSA 耗时和 slowest-group，确认性能变化是否来自最慢组改善。
4. 性能对照时保持 DFX 开关一致；DFX 采集验收和性能测量不能混为同一轮实验。
