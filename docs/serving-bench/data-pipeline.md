# 数据链路与记录契约

本文是 [README.md](README.md) 的配套详解：打点记录格式、各角色的阶段清单、fetcher 的文档组装、接口一端点、ClickHouse 库表与指标口径。全部依据本分支源码（`pypto_serving/observability/pd_diag.py`、`pd_diag_transport.py`、`pd/coordinator.py`、`pd/service.py`，`tools/pd_diag_fetcher.py`、`tools/pd_ingest.py`、`tools/pd_schema.sql`）整理。

## 1. 打点记录格式

诊断开关：环境变量 `PYPTO_SERVING_PD_DIAG=1`（其他值一律视为关闭）。打开后：

- 打点写入**进程内存环形缓冲**（默认 24 MiB，单条 ≤64 KiB），Worker 子进程的记录经 IPC 队列汇入 API 进程的同一缓冲；
- 进程在自身 HTTP 服务上暴露 `GET /pd_diag/v1/lines?run=<run>&after=<seq>&max_bytes=<n>`（单次 ≤4 MiB），行格式：

```
<seq>\tpypto\t<单行 JSON>
```

响应头：`X-PD-Run`（本次进程的 run 域）、`X-PD-First-Seq` / `X-PD-Head-Seq` / `X-PD-Last-Seq`（缓冲首尾/本次末尾序号）、`X-PD-Overwritten`（被环形覆盖的最老序号数）。

单行 JSON 字段：

| 字段 | 说明 |
|---|---|
| `version` | 恒为 `2` |
| `event` | `"span"`（计时区间）或事件名（`request_summary`、`pd_proxy_request` 等） |
| `host` / `pid` / `run_id` | 时钟域标识；**跨域单调钟不相减**，跨进程一律用显式 ID 关联 |
| `role` | `prefill` / `decode` / `router` |
| `span` | 阶段名（见第 2 节） |
| `request_id` / `request_ids[]` | 单请求 / 批次共享成员 |
| `step_id` / `engine_index` | 调度步与引擎实例 |
| `request_steps` | schedule 行上的每请求序号映射（`{request_id: 请求内第几轮}`） |
| `decode_step` | D 侧请求内 decode 步序号（1 起） |
| `tp_rank` / `device_id` | 设备行的执行 rank 与卡号 |
| `chunk` | KV 交接分块号 |
| `start_ns` / `end_ns` / `duration_ns` | 进程单调钟区间；只有原生 duration 时仅记 `duration_ns` |
| `wall_ns` | transport 补记的墙钟（fetcher 用它定位行时间） |
| `status` | `ok` / `cancelled` / `error` / `missing`；**缺失的观测保持缺失，不折算为 0** |
| `scope` / `entry_mono_ns` / `entry_unix_ns` / `entry_host` | 区间语义标注；Router 入口原始时刻 |

## 2. 角色 × 阶段清单

### Router（pypto-serving-router / PDCoordinator）

| 记录 | 说明 |
|---|---|
| `router`（`scope=router_dispatch`） | Router 入口→派发的耗时。由 **P/D 被选节点**记录：Router 把区间经 HTTP 头（`x-pypto-pd-router-duration-ns` 及 entry origin 头）携带过来，节点按自己 `role` 落行 |
| `request_summary` | Router 折入的 tokens / finish_reason / status（pypto span 行不带 api_summary，这是唯一来源） |
| `pd_proxy_request` | Router 时钟的**官方 TTFT/E2E** + `http_status`；fetcher 适配器把它送入上游 proxy 分支 |

### P 端入口（API 进程）

`req_resolve`（HTTP 解析到编码开始）、`tokenizer`、`pd_prepare_wait`、`hash`（入口侧 admission）、`add_request`（入队到 Scheduler）、`http_complete`。

### P 端调度（Scheduler / KvCacheManager）

`schedule`（携带 `step_id`、`engine_index`、`request_ids`、`request_steps`）与子段 `schedule.queue_time`（**按请求**，入队→本轮调度开始）、`schedule.hash` / `schedule.lookup` / `schedule.alloc` / `schedule.dispatch`（**批次共享**，调度内实际调用才记录）。

### Worker 与设备

`worker.forward`（计算 Worker 外框，`request_ids`+`step_id`，区间经 `StepResult.worker_interval_ns` 传递）、`forward`（executor 墙钟，`scope=executor_wall`）、`sampling`（Host sampler 实际调用）。注：`device.forward` / `device.sampling` 的发射器已就绪（带 `tp_rank`/`device_id`），但 npu_runner 侧尚未接线，当前分支**不会产生 device.* 行**。

### KV 交接（P → D）

`kv_handoff_wait`（final 块：采样就绪→D 确认 complete ack，`scope=sample_ready_to_complete_ack`；非 final 块：Worker 就绪→该请求重新入队）、`kv.ddr_restore`。`wait_for_save` 系列已随 revert 移除，仅 `pd_metrics_report.py` 以 legacy 列兼容旧日志。

### D 端

`prepare` / `wait_for_kv` / `add_request`（D 端预约与入队）、`forward` / `sampling`（**decode_step 1–3** 逐请求记录）、`detokenizer`（**step 0–3 共 4 次**，含首 token）、`decode_ttft`（首 token）、`output_interval`（有效输出间隔）。

### 请求终点与闭合

`prefill_ttft` / `decode_ttft`（两侧各自 TTFT）、`end_to_end_ttft`、`http_complete`。fetcher 侧闭合规则 `closed=complete`：**只表示闭合条件满足，不代表所有段都已采集**——缺的段进文档 `missing` 列表。

## 3. fetcher 的请求文档组装

适配器（`tools/pd_diag_fetcher.py`）在 ServingBench v4.2 上游 Fetcher 的状态机、闭合、迟到更新、恢复与文档写出之上，做了 PyPTO 行解析：

- **行解析**：`pypto` 行要求 `version=2`；`pd_proxy_request` 包成上游 log-line 形态进 proxy 分支（Router 时钟官方 TTFT/E2E，闭合规则 `complete`）；其余按 `request_id`（缺省回落 `request_ids`）挂到请求；
- **`pypto_spans` 与 `request_step`**：span 原文按 `instance`+`step_id` 关联 schedule 行的 `request_steps` 解出每请求轮次；decode 行直接用 `decode_step`。共享 Worker/设备事件的归属与进程轮询顺序无关；
- **阶段累加**：`schedule.*` 子段并入父 schedule 的 `sub` 映射；`p_total`/`d_total` 取 `prefill_ttft`/`decode_ttft`；`tpot` 为 `output_interval` 均值，并按步数给出各段 `per_step_ms`；
- **Router 折入**：`request_summary` → `tokens` / `result`；proxy 行 → `latency_ms.ttft`（`starts_at=proxy`）/ `latency_ms.e2e` / `result.http_status`，并从 `missing` 中剔除已回填的 `latency_ms.ttft`/`e2e`（段契约没有 proxy 节点，不剔除会被下游误判缺失）。

产物为 `vllm_pd.request` v2 文档，进 spool 写出队列，经接口一供 ingest 读取。

## 4. 接口一（pd_diag/v1）

| 端点 | 提供方 | 消费方 | 用途 |
|---|---|---|---|
| `GET /pd_diag/v1/lines` | P / D / Router 进程 | fetcher | 原始诊断行（游标续读） |
| `GET /pd_diag/v1/status` | fetcher | ingest、巡检 | 实例状态、游标、开放请求数、ring 覆盖计数 |
| `GET /pd_diag/v1/contract` | fetcher | ingest | 段定义（`pd_diag.contract.v1`），驱动 `segment_def` 与加列 |
| `GET /pd_diag/v1/docs` | fetcher | ingest | 请求文档流（`?after=<seq>&max_bytes=`，JSONLines） |

## 5. ClickHouse 库表（pypto_pd）

| 表/视图 | 内容 |
|---|---|
| `request_doc` | 请求文档原文（`doc`，ZSTD）+ MATERIALIZED 列：`seq`、`closed`、`request_id`、`ts`、`route_p/d`、`retries`、`status`、`finish_reason`、`http_status`、`prompt/cached/output_tokens`、`e2e_ms`、`starts_at`、`ttft_ms`、`tpot_ms`、`p/d_total_ms`、`retry_ms`、official p/d e2e/ttft、`steps`、`diag_level`、`attempts`、`sides.*`、`checks.*`、`missing[]`。`ReplacingMergeTree(doc_version)`，`PARTITION BY toYYYYMMDD(ts)`，`ORDER BY (cluster, request_id)`，TTL `SUMMARY_TTL_DAYS`；查询加 `FINAL` 去重 |
| `status_doc` | fetcher 周期状态：fetch 错误/退避、ring 覆盖、丢行、开放请求数、`config_version` 等 |
| `segment_def` | 每个段契约版本的段定义（`column_name` ↔ `doc_path` 映射、分组、层级、比较标志）；ingest 按它为 `request_doc` 自动 `ADD COLUMN`（MATERIALIZED `JSONExtract`） |
| `db_interface` | 接口版本登记（`pd_diag` / 1），init 时写入 |
| `request_json` 视图 | 按 `request_id` 取文档原文 |

建表语句见 `scripts/pd_schema.sql`（占位符 `{DATABASE}`、`{SUMMARY_TTL_DAYS}` 由 `pd_ingest.py init` 替换）。

## 6. 指标口径与已知边界

- **TTFT/E2E 以 Router 时钟为准**：P、D 各自的 TTFT 区间互相重叠，只有 Router 看到真正的端到端；无 proxy 行时回落 `end_to_end_ttft`；
- **时钟纪律**：区间用进程单调钟（`start_ns`/`end_ns`）；跨 host/pid/run_id 不直接相减；批次与并行 rank 的耗时**不摊销**成请求独占值；异步段保留各自区间，用并集检查闭环；
- **D 侧粒度**：`forward`/`sampling` 记录 decode_step 1–3，`detokenizer` 记录 step 0–3（含首 token）；设备级 `device.*` 行当前未接线（见第 2 节注）；
- **缺失即缺失**：未执行的段不产生行，文档 `missing` 列表如实登记；看板空白是样本不足或该段未执行，不是 0；
- **去重**：文档按 `seq` 流式入库，`request_doc` 按 `(cluster, request_id)` 以最大 `doc_version` 收敛（`FINAL`）。
