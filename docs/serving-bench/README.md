# serving-bench：请求指标数据链路归档

本目录归档 PyPTO Serving（PD 分离部署）请求指标数据链路的信息与脚本：

```
serving 侧打点（[PD_DIAG] span 行）
    → fetcher 采集合成请求文档
    → ingest 写入 ClickHouse
    → Grafana 看板 / 离线 HTML 报告
```

链路改造自 ServingBench 面板二：fetcher 复用其 **v4.2** 上游采集进程（PyPTO 行格式适配器），ingest 由其 **v4.3**（commit `ae5121f`）适配，ClickHouse 建表对应改为 `pypto_pd` 库。

`scripts/` 下的四个脚本是 `tools/` 同名脚本的**归档快照**，维护源仍在 `tools/`。部署操作单（采集端 + 注入端）见 [deployment.md](deployment.md)，记录格式、阶段语义与指标口径详见 [data-pipeline.md](data-pipeline.md)。

## 1. 数据链路总览

```
pypto-serving (P, :17101)  ──┐
pypto-serving (D, :17102)  ──┼── GET /pd_diag/v1/lines?run=&after=&max_bytes=
pypto-serving-router (:17110)┘      （每进程内存环形缓冲 24 MiB，每秒轮询，游标续读）
                                   │
                                   ▼
        pd_diag_fetcher.py（PyPTO 适配器 + ServingBench v4.2 Fetcher）
          · 按 request_id 合成请求文档（阶段累加、Router 记录折入 TTFT/E2E/tokens）
          · 写出队列 spool/docs.<seq>.jsonl、游标 cursor.json（每 5s 落盘）
          · 对外提供接口一 pd_diag/v1（/status /contract /docs），监听 listen_port
                                   │
                                   ▼ GET /pd_diag/v1/docs?after=&max_bytes=（poll 5s）
        pd_ingest.py（游标 = 库内 max(seq)，无文件状态）
                                   │
                                   ▼
        ClickHouse pypto_pd 库（request_doc / status_doc / segment_def / db_interface）
                    ├─→ Grafana 看板（ServingBench 面板二 v4.3 生成脚本按 segment_def 出板）
                    └─→ pd_metrics_report.py（[PD_DIAG] 日志文件 → 单文件 HTML 报告）
```

## 2. 组件与端口

| 组件 | 进程 | 示例端口 | 说明 |
|---|---|---|---|
| P / D / Router | pypto-serving、pypto-serving-router | 17101 / 17102 / 17110 | `PYPTO_SERVING_PD_DIAG=1` 时各自暴露 `/pd_diag/v1/lines` |
| fetcher | tools/pd_diag_fetcher.py | 19300（`listen_port`） | 接口一提供方；上游默认 9300 |
| ingest | tools/pd_ingest.py | 19400（`INGEST_STATUS_PORT`） | `/status`（JSON）、`/metrics`（Prometheus） |
| ClickHouse | clickhouse-server | 8123（HTTP 接口） | 库名默认 `pypto_pd` |

## 3. 使用方法

### 3.1 serving 侧开启诊断打点

P、D、Router 三个进程启动前都设置（诊断与 `/metrics`、profile 相互独立）：

```bash
PYPTO_SERVING_PD_DIAG=1 pypto-serving --pd-role prefill ...   # P
PYPTO_SERVING_PD_DIAG=1 pypto-serving --pd-role decode ...   # D
PYPTO_SERVING_PD_DIAG=1 pypto-serving-router ...             # Router
```

验证任一进程已暴露诊断行（`X-PD-Run` 为本次进程的读取游标域）：

```bash
curl 'http://127.0.0.1:17101/pd_diag/v1/lines?after=0' -i | head
```

### 3.2 准备 fetcher 工作目录

fetcher 的一切状态都放在 **fetcher.json 同目录**（固定布局）：

```bash
mkdir -p /path/to/fetcher-dir
cp docs/serving-bench/scripts/examples/fetcher.example.json /path/to/fetcher-dir/fetcher.json
```

工作目录内容：

| 文件/目录 | 说明 |
|---|---|
| `fetcher.json` | 集群名、实例列表、监听端口与调优参数 |
| `segments.json` | 段定义（指标契约），含 `config_id`；`config_version = config_id@sha1前8位`。已验证部署的示例收在 `scripts/examples/segments.json`（`pypto-pd-v1`）；现场仍以部署机 fetcher 工作目录的值为准 |
| `spool/` | 写出队列 `docs.<seq>.jsonl`（每文件 ≤64 MiB，总量 ≤ `spool_max_gib`，超限丢最老并计入 `log_dropped`） |
| `summary/` | 请求摘要日志 |
| `cursor.json` | 每实例游标与安全点（每 5s 落盘）；重启从安全点续读，跳过写出队列末尾 20 分钟内已写出的请求 |
| `fetcher.lock` | 单实例锁；已有 fetcher 在跑时第二个立即退出 |

fetcher.json 必填项：`cluster`（集群名）、`instances[]`（每项 `name`、`role: prefill|decode`、`url: http://<地址>:<端口>`，实例名不重复）。Router 进程也作为一个实例列入：它的记录（`request_summary` / `pd_proxy_request`）按**事件名**归入 summary/proxy 分支，实例的 `role` 只作缺省 side 标注。其余键均有默认值（`listen_port` 9300、`fetch_interval_seconds` 1、`fetch_max_bytes` 262144、`spool_max_gib` 2、`complete_quiet_seconds` 10、`incomplete_idle_seconds` 120、`max_open_requests` 20000 等），端口约定按需覆盖。

### 3.3 启动 fetcher

```bash
python3 tools/pd_diag_fetcher.py \
    --servingbench /path/to/ServingBench \
    --config /path/to/fetcher-dir/fetcher.json
```

`--servingbench` 指向 ServingBench checkout（github.com/ly989264/ServingBench），脚本会加载其中 `panel2-v4/v4.2/pd-diag-fetcher` 的上游 Fetcher，再把 PyPTO 行格式适配进去。仅标准库，Python ≥3.9。

### 3.4 初始化 ClickHouse

ingest 的配置目录（`ingest.json` + `clickhouse.env` 同目录）：

```bash
mkdir -p /path/to/ingest-dir
cp docs/serving-bench/scripts/examples/ingest.example.json /path/to/ingest-dir/ingest.json
cp docs/serving-bench/scripts/examples/clickhouse.example.env /path/to/ingest-dir/clickhouse.env
# 编辑 clickhouse.env：填 CH_ADMIN_PASSWORD / CH_WRITER_PASSWORD，按需改地址与端口
```

建表与只读核对（`pd_schema.sql` 与脚本同目录；`{DATABASE}`、`{SUMMARY_TTL_DAYS}` 在 init 时替换，每条语句可重复执行）：

```bash
python3 tools/pd_ingest.py init  --dir /path/to/ingest-dir   # 建库、表、视图、版本表，设 TTL
python3 tools/pd_ingest.py check --dir /path/to/ingest-dir   # 只读核对表结构与接口版本
```

### 3.5 启动 ingest

```bash
python3 tools/pd_ingest.py run --dir /path/to/ingest-dir
```

运行语义：

- 游标即 `request_doc`/`status_doc` 中最大 `seq`，**无文件状态**，重启自动续读；
- 每 60s 校验 fetcher 状态（接口版本、集群名一致才继续读）；
- 首次见到新 `config_version` 时拉取 `/pd_diag/v1/contract`：写 `segment_def`，并为 `request_doc` 自动 `ADD COLUMN`（MATERIALIZED，从 doc 的 JSON 路径取值）；
- 未知 schema / 集群名变化时置 `blocked` 并停在坏文档之前，不丢已确认数据。

### 3.6 验证与消费

```bash
curl 'http://127.0.0.1:19300/pd_diag/v1/status'   # fetcher：实例、游标、开放请求数
curl 'http://127.0.0.1:19400/status'              # ingest：docs 计数、cursor、blocked
curl 'http://127.0.0.1:19400/metrics'             # ingest：Prometheus 指标
curl 'http://127.0.0.1:8123/' --data-binary \
  'SELECT count(), max(ts) FROM pypto_pd.request_doc'   # 落库确认
```

离线报告（输入为含 `[PD_DIAG] ` 行的诊断日志文件——模拟/镜像环境直出，或按 run 从 `/pd_diag/v1/lines` 导出整理）：

```bash
python3 tools/pd_metrics_report.py prefill.log [more.log ...] -o report.html
```

输出单文件 HTML：每个请求 × step × TP rank 的阶段耗时表、TTFT 墙钟对账与分解、schedule 细分、KV 交接明细。

看板：监控机侧用 ServingBench 面板二 v4.3 的生成脚本，按库中 `segment_def` 写出 Grafana 板文件（该部分在 ServingBench 仓库，不在本归档内）。

## 4. 后台运行

真实部署的启动方式（工作目录布局一致，换成实际路径）：

```bash
nohup python3 -u tools/pd_diag_fetcher.py \
    --servingbench ./vendor/ServingBench \
    --config ./state/pipeline/fetcher/fetcher.json \
    > logs/fetcher.log 2>&1 &
nohup python3 -u tools/pd_ingest.py run --dir ./state/pipeline/ingest \
    > logs/ingest.log 2>&1 &
```

注意：`nohup` 不自动重启崩溃进程；长期运行建议交给 systemd 等进程管理器。重启 fetcher 前确认 `fetcher.lock` 已释放；不要删除 `cursor.json` 与 `spool/`，否则写出队列会从头开始（ingest 按 `seq` 去重，但会产生重复扫描）。

## 5. 排障速查

| 现象 | 定位与处理 |
|---|---|
| fetcher 秒退 | `fetcher.lock` 被占用（单实例）；或缺 `segments.json` / `instances` 为空 |
| ingest `blocked` | `/status` 里的原因：接口版本不匹配、集群名变化、未知文档 schema——按原因对齐版本后自动恢复 |
| 面板部分阶段为空 | `closed=complete` 只表示闭合条件满足，不保证全部段采到；缺失段在文档 `missing` 列表（见 [data-pipeline.md](data-pipeline.md)） |
| 原始行丢失 | serving 环形缓冲 24 MiB 被覆盖（fetcher `/status` 的 `ring_overwritten_lines`、`X-PD-Overwritten` 头）；调小 `fetch_interval_seconds` 或降低流量 |
| 写出队列丢弃 | spool 总量超 `spool_max_gib`，最老文件被丢并计入 `log_dropped`；调大上限 |
| 历史数据消失 | `SUMMARY_TTL_DAYS`（默认示例 30 天）到期清理；`init` 可改 TTL |
| 文档重复 | `request_doc` 按 `(cluster, request_id)` `ReplacingMergeTree(doc_version)` 去重，查询加 `FINAL` 立即生效 |

## 6. 归档边界

本归档**不包含**（获取方式）：

- `segments.json` 现场值：部署机 fetcher 工作目录（`state/pipeline/fetcher/segments.json`）；归档内 `scripts/examples/segments.json` 是 2026-12 验证部署的副本，仅作起点；
- Grafana 看板：三块板（请求总览 / P 服务 / D 服务）与数据源 provisioning 示例已收进 [`grafana/`](grafana/)（2026-12 实测环境导出）；Grafana / Prometheus / ClickHouse 自身的部署不在本归档；
- 任何口令：`clickhouse.env` 实值只存在于部署机，示例文件为占位符；
- 与 pypto-serving 部署无关的冒烟/模拟工具（CPU 冒烟 kit、请求模拟器）。
