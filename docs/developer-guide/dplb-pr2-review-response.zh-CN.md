# DPLB PR2 工作与 Review 修复说明

本文用于解释当前 DPLB DFX PR 做了什么、Review 评论指出了哪些问题，以及这些问题是如何处理的。文档面向不熟悉代码细节的读者，重点回答三个问题：

1. 这份 PR 到底增加了什么能力？
2. Review 为什么认为这些地方有风险？
3. 修复之后，数据链路和合入边界是什么？

## 1. 先说清楚 PR 的边界

DPLB 工作实际上分成两层：

| 层次 | 负责内容 | 对应工作 |
| --- | --- | --- |
| 核心策略 | 请求应该放到哪个 DP 组，如何利用 Prefix Cache 和负载信息做选择 | PR1 / PR #347，属于 DPLB 策略本身 |
| DFX 诊断 | 为什么选这个组、实际准备了多少工作、哪个组或 rank 最慢 | 当前 PR2，属于观测和归因能力 |

当前 PR2 的目标不是重新设计负载均衡策略，而是把策略决策、Serving 调度、worker 实际准备工作和 NPU 设备耗时串成一条可解释链路。

Review 中还发现了一处 PD Prefill 的调度行为变化：即使 DPLB 和 DFX 都关闭，也可能提前提交冷启动 placement。这个行为变化不能隐藏在 DFX PR 中，因此已经按 Review 建议作为独立的 PD Scheduler 修复处理；当前分支中的保护逻辑只用于恢复原有无 DPLB 行为。

## 2. 这份 PR 做了什么

### 2.1 Host placement 采集：记录“为什么分到这个组”

调度器在选择 DP 组时，会把当时的判断依据写入 placement 事件，包括：

- 请求 ID、请求诊断 UID 和 admission epoch；
- Prefix Cache 命中 token 数；
- 各 DP 组的候选分数、候选列表和排序结果；
- 选中的 DP 组、cache partition 和 ownership；
- HBM fast path、冷启动、restore、容量不足和等待前缀等路径；
- 选择原因，例如 Prefix Affinity 或 estimated rounds。

因此，报告可以回答：

> 这个请求当时看到了哪些 DP 组？为什么选中当前组？是前缀命中、负载较低，还是其他组容量不足？

这部分通过可选的 `DplbObserver` 边界接入。DFX 关闭时不创建 observer，也不写入诊断事件，核心调度行为不依赖诊断对象。

### 2.2 Scheduled-load：记录“计划让哪个组做多少工作”

Engine 在把一个 `StepCommand` 提交给 worker 之前生成 `step_plan`。它记录的是调度计划，不是最终执行结果，主要包含：

- step ID、dispatch ordinal 和 invocation identity；
- 当前 step 中的 Prefill、Decode 请求成员；
- 每个请求的 DP 组、逻辑 token 范围和前后长度；
- Prefix hit、需要计算的 token、需要加载的 token；
- speculative decode 的预算、proposal 和 accepted token 分开记录；
- 参与本次 step 的 DP 组和 TP rank 拓扑。

这样可以把“调度器认为要做什么”固定下来，后续再和 worker 返回的 `step_outcome` 对比，而不是只看最终吞吐数字猜测原因。

### 2.3 Runtime prepared-work：记录“worker 实际准备了什么”

worker 执行前会调用 runner 的 `describe_prepared_work()`，把真正准备给 kernel 的数据返回给 Engine。它和 `step_plan` 的区别是：

- `step_plan` 是调度计划；
- `prepared_work` 是 worker 根据实际 batch、TP 对齐和 kernel 约束准备出的工作量。

目前记录的内容包括：

- 每个请求的 `valid_rows`、所属组和 owner rank；
- 每个 DP 组的 valid rows、physical rows、padded rows；
- 物理 batch extent 和空组；
- Decode 的普通请求和 speculative 请求的有效行数；
- Prefill 的有效 token、物理 token 和 padding token。

串行多 chunk Prefill 不再只保留最后一个 chunk。worker 会逐 chunk 描述并合并，缺失 chunk 会导致 runtime coverage 标记为 partial，而不会伪装成完整结果。

### 2.4 生命周期采集：保证窗口结束时数据没有被截断

`DplbDfxRecorder` 负责 Host 采集窗口的生命周期：

1. 开始窗口，记录 baseline 和 profile start 状态；
2. 采集 placement、step plan、step outcome、请求释放和 terminal 事件；
3. 窗口到期或调用 `/stop_profile` 时记录 `counters_end` 和 `capture_end`；
4. 等待已经提交但尚未返回的 step；
5. 等待请求 terminal、worker acknowledgement 和写盘队列排空；
6. 根据 runtime coverage 和 missing step IDs 决定 `complete` 或 `partial`；
7. 最后才写入 manifest。

写盘采用有界队列，生产线程只提交结构化事件，JSON 序列化和文件写入由后台 writer 完成。采集失败不会影响 Serving 主流程，但会在 manifest 的 `diagnostic_failures` 中留下原因。

### 2.5 DSpark/V4.1 设备 timing：记录“设备实际上花了多少时间”

DSpark 设备诊断保存每个 decode step 的：

- AICore task timing；
- scheduler timing；
- runtime scope records；
- dispatch identity 和 program marker；
- 编译后的 orchestration 源文件；
- `semantic_scopes.json` 语义 sidecar。

DSpark 的异步 dispatch 必须先 `wait()` 并完成 reclaim，之后才能归档设备文件，避免复制到仍在写入的 runtime 目录。

报告会按以下层次计算：

1. 每个 rank 的设备 busy、dispatch wait、idle 和 SWA/HCA/CSA 时间；
2. 每个 DP 组取最慢 rank 的耗时；
3. 只让 Host join 成功且设备 coverage 完整的 step 参与 slowest-group 比较；
4. 缺失记录显示为 unavailable，不能按零耗时参与比较。

V4.1 同时支持 `v41.worker.submit` 和同步路径的 `v41.worker.run` span，通过 invocation ID 与 Serving step 关联。

## 3. Review 评论提出了什么问题

### 3.1 问题一：修改范围太大，核心 Serving 路径被 DFX 侵入

Review 指出，当前 PR 修改了 `async_engine.py`、`kv_cache.py`、`serving_worker.py`、PD scheduler、L3 dispatch 等多个核心模块，并增加了大量 `getattr/hasattr` 兼容判断。这样做的风险是：

- 核心接口变得难以理解；
- DFX 代码和正常 Serving 逻辑互相耦合；
- DFX 关闭时仍可能产生额外对象和分支；
- 后续其他模型需要重复适配。

**处理方式：**

- 把 observer 定义成轻量的 `DplbObserver` 协议，核心对象只持有可选 observer；
- `DplbObserver` 关闭时不创建、不写事件；
- 将 invocation identity 作为通用的 `DispatchInvocation` 传递，而不是在各模型中复制一套字段；
- DSpark 设备 timing 移到 `model/deepseek_dspark/dplb_timing.py`，不再由共享 observability 包承载 DSpark 专属实现。

这部分已经明显收敛，但核心路径仍然携带少量可选诊断字段，后续还可以继续做更彻底的 observer 接口收敛。也就是说，功能问题已处理，架构上的最小化仍是可持续优化项。

### 3.2 问题二：DSpark 使用 PyPTO 私有接口和 monkeypatch

Review 特别指出旧方案会：

- 直接导入 `pypto.runtime.distributed_runner` 的私有函数；
- 覆盖 `_run_l3_swimlane_two_pass` 和 `_collect_program_swimlane`；
- 多次初始化时可能嵌套 wrapper；
- 没有 restore/unpatch 机制；
- 依赖 `_artifact_runtime.runtime_output_directory` 等内部路径。

这就是“PyPTO 私有接口依赖”：Serving 依赖了 PyPTO 没有承诺稳定的内部函数或内部文件结构。PyPTO 一次重构函数名、调用顺序或输出目录，Serving 就可能失效。

**处理方式：**

- 改用公开的 `RunConfig(chip_swimlane_mode="single_pass")`；
- 不再 monkeypatch PyPTO runtime 模块；
- 不再从 Serving 代码导入私有 artifact runtime 目录；
- 如果安装的 PyPTO 没有该公开字段，只关闭设备 timing，Host DFX 和 Serving 继续工作，并记录 warning。

这使设备 timing 从“修改 PyPTO 内部行为”变成“通过公开配置请求一次诊断采集”。

### 3.3 问题三：通过 C++ 注释猜 SWA/HCA/CSA

Review 认为，从生成的 C++ 注释中用正则推断 attention 类型非常脆弱，编译器只要改注释格式、代码布局或 scope 数量，就可能误分类。

**处理方式：**

- 报告逻辑只接受 `semantic_scopes.json`，不会在离线报告阶段解析 C++；
- sidecar 中明确保存 `source.cpp:line -> swa/hca/csa` 映射；
- sidecar 缺失、格式错误或缺少任意一种 attention 类型时，报告返回 unavailable，不输出看似精确但实际错误的分项耗时；
- 对历史 PyPTO 产物，在设备归档阶段提供兼容性 fallback，生成 sidecar 后再交给报告读取。

这里需要明确一个边界：历史产物 fallback 仍然需要读取旧的 DSpark 生成源来生成 sidecar，这是兼容旧 PyPTO 的过渡方案；长期最稳妥的方式仍是让 PyPTO 编译器直接输出 sidecar。

### 3.4 问题四：无 DPLB/无 DFX 时调度行为被悄悄改变

Review 发现，`PrefillScheduler._choose_placement()` 的 `can_defer` 条件改变后，即使 DPLB 关闭、DFX 也关闭，请求仍可能进入 `_deferred_plan`，随后在 `prepare_after_dispatch()` 中提前进入 `_prepared`。这会导致：

- 请求提前占用 KV Cache；
- running slot 被提前占用；
- 无 DPLB 模式的基线调度行为发生变化；
- DFX PR 的描述与真实行为不一致。

**处理方式：**

- 当 Prefix Cache 开启且 `token_budget <= 0` 时，无 DPLB 模式不再延期提交冷启动计划；
- `_try_assign()` 恢复 deferred plan 时再次做零预算保护；
- 增加普通模式和 DFX 开启模式的回归测试；
- 该调度行为修复按独立 PD Scheduler PR 管理，不把策略变化隐藏在 DFX PR 中。

### 3.5 问题五：invocation identity 存在跨线程串线风险

Review 指出，prepare 线程和 device 线程可能同时修改共享的 `_invocation_context`。这样 step N+1 的 invocation ID 可能被 step N 的 L3 span 使用，最终 Host 事件和 worker/device trace 错配。

**处理方式：**

- 使用 `ContextVar` 保存当前线程/任务的 invocation context；
- DSpark decode dispatch 传递显式 invocation；
- `PendingL3Dispatch` 保存提交时的 invocation，不依赖后续共享变量；
- V4.1 submit/run span 都带上同一 invocation identity。

### 3.6 问题六：普通 Decode 的 valid rows 可能记录为 0

Review 发现，非 speculative Decode 的 `owner_ranks/owner_rows` 可能保持 `-1`，如果直接使用这些字段计算 group valid rows，结果会显示为 0。

**处理方式：**

- 普通 Decode 请求按实际执行语义记为 1 个 valid row；
- speculative 请求按 decode sequence 记有效行数；
- group rows 和 rank rows 都由 `valid_rows_by_rank` 汇总；
- physical rows 和 padding rows 单独保留，不能和 valid rows 混淆。

### 3.7 问题七：采集边界和 drain 过程可能丢数据

Review 指出多个生命周期风险：

- capture 开始时，已经提交但仍在途的 step 不在追踪集合中；
- 延迟 drain timer 可能误结束后一个 capture；
- 只比较数量而不比较具体 step ID；
- `complete=true` 可能掩盖 partial runtime coverage；
- 业务线程先于定时器结束窗口时可能漏掉 `counters_end`。

**处理方式：**

- capture boundary 保存具体的 in-flight step IDs；
- drain timer 带 token，旧 timer 不能结束新 capture；
- runtime coverage 使用 step ID 集合核对，而不是只比数量；
- `complete=true` 要同时满足没有 missing step、没有 drain timeout、没有未关闭请求和 runtime coverage 非 partial；
- 到期和显式 stop 共用快照、drain 和 seal 逻辑；
- 业务线程先结束窗口时也会补齐 `counters_end`。

### 3.8 问题八：worker 错误和 prepared-work 可能丢失

Review 发现两个具体风险：

- worker 返回 fatal error 时，附加 prepared-work 重建 `StepResult` 可能漏传 `executor_fatal`；
- worker 失败时 `returned_tokens` 可能是 `None`，报告脚本直接比较 `> 0` 会抛 `TypeError`。

**处理方式：**

- `_attach_prepared_work()` 重建结果时保留原始 `executor_fatal` 和错误字段；
- 报告对 `returned_tokens is None` 做显式处理；
- 失败 step 保留为 unavailable，不当成零 token 成功 step；
- 报告 Markdown 会说明该 step 被排除的具体错误。

### 3.9 问题九：PD Prefill 诊断记录不完整

Review 发现：

- HBM fast path 选中组时，`placement_commit` 可能没有 candidates、ranked、reason；
- 实际命中 Prefix Cache 的普通 PD 路径仍显示 `not_evaluated`；
- 关闭 DPLB 的 Decode 重试释放 reservation 时，可能提前记录 terminal，导致同一个请求产生两个 UID。

**处理方式：**

- placement observation 在最终 commit 时补齐 candidates、ranked、reason、selected group 和 prefix 状态；
- 只要完成实际 prefix lookup，就记录 `observed`，不会把已知命中写成 `not_evaluated`；
- capacity exhausted 重试使用非终止释放原因，保留请求 UID 和 admission epoch，最终终止只记录一次。

### 3.10 问题十：设备归档和 Host join 不完整

Review 还指出：

- DSpark 在异步 dispatch 完成前就复制 timing 文件，可能拿到半写文件；
- V4.1 只识别 `v41.worker.submit`，没有识别同步路径的 `v41.worker.run`；
- 设备报告的 Host profile join 会因此变成 false；
- 不完整 rank 可能被当成零耗时参与 slowest-group 选择。

**处理方式：**

- DSpark 在 `_reclaim_fused_decode()` 等待 dispatch 完成后再调用 retain；
- 归档使用 execution-scoped 文件，拒绝模糊或跨执行拼接；
- 报告同时识别 DSpark submit、V4.1 submit 和 V4.1 run；
- 丢失记录返回 unavailable，不能转换为 0 微秒；
- 只有 coverage 完整且 Host join 成功的 step 才参与 slowest-group 对比。

## 4. Review 建议的实验要求

Review 要求不能只证明“报告能生成”，还要量化观测本身是否扰动性能：

1. main 与 PR 在 DFX 关闭时做基线对照，确认核心 Serving 没有明显回归；
2. PR 的 DFX off、Host DFX on、设备 timing on 做三组对照，量化 observer overhead；
3. DPLB off/on 在同一 workload、同一拓扑和同一代码版本下重复测试；
4. 同时报告 TTFT、TTST、ITL、单用户生成吞吐和 E2E throughput；
5. 把性能结果和 DP 组工作量、SWA/HCA/CSA、slowest-group 报告对应起来。

当前已有的 DFX 验收证明了采集和归因链路可以在线闭环；性能对照仍需把 DFX 观测开销和 DPLB 策略收益分开解释，不能把设备 timing 的结果直接当成 DPLB 性能提升。

## 5. 当前验证结果

### CPU 和确定性单测

当前工作区已经验证：

```text
tests/unit/pd tests/unit/test_dplb*.py: 277 passed
PD 零预算 + DSpark sidecar 重点回归: 66 passed
compileall: passed
git diff --check: passed
```

重点覆盖：

- 无 DPLB/有 DFX 的零预算 Prefill；
- 多 chunk Prefill 合并；
- worker fatal error 和失败 step；
- profile start/stop、duration、drain timeout；
- execution-scoped 设备记录；
- sidecar 生成和报告读取；
- V4.1 worker submit/run join；
- SWA/HCA/CSA 缺失数据的 unavailable 处理。

### NPU 真机验收

已有 16 卡 DSpark 采集验证：

- 61 个 Host step 目录；
- 976 条 rank 设备记录和 976 个 scope 文件；
- 44/44 个 Decode 或 mixed step 完成 Host/设备关联；
- 704/704 条 rank observation 同时包含 SWA、HCA、CSA；
- 设备错误为 0；
- 未使用 offline replay 或人工恢复。

这轮实验说明 DFX 能完成“placement → scheduled-load → runtime prepared-work → 设备 timing → slowest-group”闭环。它本身不是 DPLB 性能收益结论。

## 6. 现在合入时需要注意什么

### 已经解决的功能问题

- Host placement、scheduled-load、runtime prepared-work 和生命周期采集已形成完整链路；
- DSpark/V4.1 Host join 和设备归档边界已补齐；
- SWA/HCA/CSA 和 slowest-group 报告不会使用缺失数据冒充零耗时；
- 无 DPLB 的 PD Prefill 调度行为不会被 DFX 悄悄改变；
- fatal error、失败 step、请求重试和多 chunk Prefill 的诊断数据可以保持一致。

### 仍然需要在 PR 说明中主动披露的边界

- 当前 PR 对核心 Serving 路径仍有一定数量的可选字段和兼容分支，后续可以进一步收敛成更薄的 observer hook；
- 老版本 PyPTO 产物的 sidecar 仍使用归档阶段兼容生成，长期应由 PyPTO 稳定输出 `semantic_scopes.json`；
- DSpark 设备 timing 是诊断能力，不等于 DPLB 一定提升端到端性能；
- 性能结论必须同时看 Prefill、Decode 和 E2E，不能只看 Decode token throughput；
- PD Scheduler 行为修复应作为独立 PR 管理，避免和 DFX 观测功能混在同一个合入边界中。

## 7. 最终可以怎样向别人解释

这份 PR 不是单纯“加几个日志”，而是建立了一条可追溯的 DPLB 诊断链：先记录请求为什么被放到某个 DP 组，再记录调度计划和 worker 实际准备的工作量，最后把 invocation ID 关联到每个 rank 的设备 timing，并计算 SWA/HCA/CSA 和 slowest-group。Review 主要担心的是这条诊断链会侵入核心 Serving、依赖 PyPTO 私有接口、改变无 DPLB 行为以及在异步和失败场景下产生错误数据；我们通过 observer 边界、显式 invocation、公开 RunConfig、完整 drain/coverage 校验、执行完成后归档和 unavailable 语义逐项修复。剩下的主要是架构收敛和上游 sidecar API 的长期优化，而不是当前 DFX 链路的功能缺失。
