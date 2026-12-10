# 部署手册：采集端 + 注入端

本文是请求指标数据链路的**部署操作单**，按"采集端（集群侧）→ 注入端（监控侧）"两段独立交付，每步附调测命令。记录格式与阶段语义见 [data-pipeline.md](data-pipeline.md)，组件概览与排障见 [README.md](README.md)。

> 验证声明：本手册的全部调测命令于 2026-12-10 在 cannlab（aarch64 容器 + a2a3sim 仿真平台 + fake-model）全栈跑通：P/D/Router 三进程起栈、真实 completion 请求、诊断 ON 42 行 span 全量在位、诊断 OFF 请求完全同构。真机 NPU 部署参数（模型、设备、TP/DP）由部署方按集群自定。

## 0. 端口与物料约定

示例统一使用以下端口（按需替换，全网唯一即可）：

| 组件 | 示例端口 | 说明 |
|---|---|---|
| P 进程 HTTP | 17101 | `/health`、`/metrics`、`/internal/pd/descriptor`、`/pd_diag/v1/lines` |
| D 进程 HTTP | 17102 | 同上 |
| Router HTTP | 17110 | `/health`；无 `/metrics`；有 `/pd_diag/v1/lines` |
| P / D 传输服务 | 17241 / 17242 | `pd.json` 的 `replicas[].port`，KV 交接通道，**不是** HTTP 端口 |
| fetcher | 19300（`listen_port`） | 接口一：`/pd_diag/v1/{status,contract,docs}` |
| ingest 状态 | 19400（`INGEST_STATUS_PORT`） | `/status`（JSON）、`/metrics`（Prometheus） |
| ClickHouse HTTP | 8123 | 库名 `pypto_pd` |
| Prometheus / Grafana | 9090 / 3000 | 注入端可选（服务直方图看板） |

物料：

- **pypto-serving**：本分支 checkout（采集端运行 P/D/Router，工具脚本在 `tools/`）；
- **ServingBench checkout**（github.com/ly989264/ServingBench）：fetcher 的上游依赖，需包含 `panel2-v4/v4.2/pd-diag-fetcher/`；
- **本目录** `scripts/`（fetcher / ingest / 建表 SQL / 报告工具的归档快照，维护源在 `tools/`）与 `scripts/examples/`（全部配置样例）；
- Python ≥ 3.9，**纯标准库**，无需 pip 安装。

---

## A. 采集端（集群侧）

### A1. 配置并启动 P / D / Router 三个进程

**1）准备 `pd.json`**（P/D 与 Router 共用同一份；样例 `scripts/examples/pd.example.json`）：

```json
{"replicas": [
  {"host": "127.0.0.1", "port": 17241, "role": "prefill"},
  {"host": "127.0.0.1", "port": 17242, "role": "decode"}
]}
```

注意 `port` 是该节点的 **PD 传输服务端口**，与 HTTP 服务端口无关。

**2）启动 P、D**（三个进程都必须带诊断开关；模型/设备/并行参数按真机部署自定，参考 docs/user-guide/pd-disaggregation.md）：

```bash
export PYPTO_SERVING_PD_DIAG=1            # 诊断与 /metrics、profile 相互独立

# P（prefill 角色）
nohup pypto-serving \
  --model /path/to/model --served-model-name <name> \
  --backend npu --platform a2a3 --devices 0,1,2,3 \
  --tp 4 --block-size 32 --max-model-len 655360 \
  --pd-config /path/to/pd.json --pd-role prefill \
  --host 0.0.0.0 --port 17101 \
  > p.log 2>&1 &

# D（decode 角色）：同一份 pd.json
nohup pypto-serving \
  --model /path/to/model --served-model-name <name> \
  --backend npu --platform a2a3 --devices 4,5,6,7 \
  --tp 4 --block-size 32 --max-model-len 655360 \
  --pd-config /path/to/pd.json --pd-role decode \
  --host 0.0.0.0 --port 17102 \
  > d.log 2>&1 &
```

**3）启动 Router**：

```bash
nohup python3 -m pypto_serving.router.app \
  --replicas /path/to/pd.json --host 0.0.0.0 --port 17110 \
  > router.log 2>&1 &
```

**4）调测 A1——逐项过，全绿才算起栈成功**：

```bash
# 判活：三进程 /health 均应 200（Router 无 /metrics，用 /health）
curl -s http://127.0.0.1:17101/health; curl -s http://127.0.0.1:17102/health; curl -s http://127.0.0.1:17110/health

# 节点描述符就绪（P、D 各查一次）
curl -s http://127.0.0.1:17101/internal/pd/descriptor | head -c 200; echo
curl -s http://127.0.0.1:17102/internal/pd/descriptor | head -c 200; echo

# 发一条真实请求（经 Router 走 P→KV 交接→D，SSE 流式返回，以 [DONE] 闭合）
curl -s -N -X POST http://127.0.0.1:17110/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "<served-model-name>", "prompt": "word0 word1 ... word32", "max_tokens": 32, "temperature": 0, "stream": true}' | tail -4

# 三进程的诊断行端点都应 200，且出现 `<seq>\tpypto\t{单行JSON}` 行
curl -s "http://127.0.0.1:17101/pd_diag/v1/lines?after=0" | head -3
curl -s "http://127.0.0.1:17102/pd_diag/v1/lines?after=0" | head -3
curl -s "http://127.0.0.1:17110/pd_diag/v1/lines?after=0" | head -3
```

请求成功后应能看到的 span（全部在 P/D/Router 的 lines 里，字段语义见 data-pipeline.md §2）：P 侧 `req_resolve / tokenizer / pd_prepare_wait / hash / add_request / schedule(.queue_time/.hash/.lookup/.alloc/.dispatch) / worker.forward / forward / sampling / kv_handoff_wait / prefill_ttft / http_complete / router`；D 侧 `prepare / wait_for_kv / add_request / forward / sampling / detokenizer / decode_ttft / output_interval / http_complete`；Router 侧 `end_to_end_ttft / pd_proxy_request / request_summary`。

> 无 NPU 环境的仿真冒烟（可选）：用 `--platform a2a3sim` + fake-model + host fakes 可在纯 CPU 容器复现以上全部步骤；完整可复跑脚本与产物见 cannlab CPU 容器 `/mnt/workspace/pd-bench-verify-20261210/`（verify_pd_stack.sh）与 `/mnt/workspace/pypto-pd-smoke/`（env.sh + start 脚本）。

### A2. 启动 fetcher

**1）建工作目录**（fetcher 的一切状态都在 `fetcher.json` 同目录）：

```bash
mkdir -p /path/to/fetcher-dir
cp scripts/examples/fetcher.example.json /path/to/fetcher-dir/fetcher.json
cp scripts/examples/segments.json      /path/to/fetcher-dir/segments.json   # 段定义（已验证版本 pypto-pd-v1）
```

`fetcher.json` 关键项（完整键表见 README §3.2）：

```json
{"cluster": "pypto-bench", "listen_port": 19300,
 "instances": [
   {"name": "p-0",     "role": "prefill", "url": "http://<p-host>:17101"},
   {"name": "d-0",     "role": "decode",  "url": "http://<d-host>:17102"},
   {"name": "router-0", "role": "prefill", "url": "http://<router-host>:17110"}
]}
```

Router 也必须列为实例：它的 `request_summary` / `pd_proxy_request` 按**事件名**归入 summary/proxy 分支，实例的 `role` 只作缺省 side 标注。首次启动会自动生成 `spool/`、`summary/`、`cursor.json`、`fetcher.lock`（**单实例锁**，第二个 fetcher 立即退出；`segments.json` 改动 2 秒内热加载，`fetcher.json` 改动需重启）。

**2）启动**：

```bash
nohup python3 -u tools/pd_diag_fetcher.py \
  --servingbench /path/to/ServingBench \
  --config /path/to/fetcher-dir/fetcher.json \
  > fetcher.log 2>&1 &
```

`--servingbench` 指向 ServingBench checkout（需含 `panel2-v4/v4.2/pd-diag-fetcher/`）。

**3）调测 A2**：

```bash
# fetcher 自身状态：sources 三个实例 run/read 游标对齐、fetch errors 不涨
curl -s http://127.0.0.1:19300/pd_diag/v1/status | python3 -m json.tool | head -40

# 发一条新请求后：docs_written 增长、open_requests 回落到 0
# 文档流：每行一个请求文档（closed=complete 表示闭合，不代表所有段采到）
curl -s "http://127.0.0.1:19300/pd_diag/v1/docs?after=0" | head -2

# ring 覆盖检查：X-PD-Overwritten / ring_overwritten_lines 持续增长说明
# 采集跟不上产出，需调小 fetch_interval_seconds 或扩容（见 README §5）
curl -s http://127.0.0.1:19300/pd_diag/v1/status | grep -o "ring_overwritten[^,]*"
```

调测通过标准：status 无持续 fetch errors，请求后能查到对应 request 文档，且文档里 `pypto_spans` 带上 A1 列出的各阶段（`request_step` 序号已由 fetcher 回填）。

---

## B. 注入端（监控侧）

### B1. 部署 ClickHouse 并初始化库表

**1）部署 ClickHouse**（Grafana 侧验证过的版本 `clickhouse/clickhouse-server:26.8.36.3`，二进制部署同理）：

```bash
mkdir -p /path/to/ch-data
docker run -d --name pypto-clickhouse \
  -p 8123:8123 \
  -v /path/to/ch-data:/var/lib/clickhouse \
  -e CLICKHOUSE_PASSWORD=<CH_ADMIN_PASSWORD> \
  --ulimit nofile=262144:262144 \
  clickhouse/clickhouse-server:26.8.36.3

# 探活（default 用户 + 管理员口令）
curl -s "http://127.0.0.1:8123/?query=SELECT%201" --data-binary "" -u default:<CH_ADMIN_PASSWORD>
```

**2）准备 ingest 配置目录**（`ingest.json` 与 `clickhouse.env` 同目录）：

```bash
mkdir -p /path/to/ingest-dir
cp scripts/examples/ingest.example.json      /path/to/ingest-dir/ingest.json
cp scripts/examples/clickhouse.example.env   /path/to/ingest-dir/clickhouse.env
# 编辑 clickhouse.env：CH_ADMIN_PASSWORD、CH_WRITER_PASSWORD、地址端口按现场改
```

必填键见样例注释：`CLICKHOUSE_ADDR`、`CLICKHOUSE_HTTP_PORT`、`CH_WRITER_PASSWORD`、`INGEST_STATUS_PORT`、`SUMMARY_TTL_DAYS`；可选 `CLICKHOUSE_DATABASE`（默认 `pypto_pd`）、`CH_WRITER_USER`（默认 `pypto_writer`）。

**3）建库表 + 只读核对**（`pd_schema.sql` 与脚本同目录，占位符 init 时替换，每条语句可重复执行）：

```bash
python3 tools/pd_ingest.py init  --dir /path/to/ingest-dir   # 建库 pypto_pd、4 表 + 1 视图 + 版本表，设 TTL
python3 tools/pd_ingest.py check --dir /path/to/ingest-dir   # 只读核对，输出 RESULT: OK 才算过
```

**4）建写入/只读账号**（`scripts/examples/users.sql`，占位符替换；必须在 init 之后执行，因为授权对象是 `pypto_pd.*`）：

```bash
sed -e "s/{CH_WRITER_PASSWORD}/<写账号口令>/; s/{CH_READER_PASSWORD}/<读账号口令>/" \
  scripts/examples/users.sql | \
  curl -s "http://127.0.0.1:8123/" -u default:<CH_ADMIN_PASSWORD> --data-binary @-
```

**调测 B1**：`check` 输出 `RESULT: OK`；用写账号探表：

```bash
curl -s "http://127.0.0.1:8123/?query=SHOW%20TABLES%20FROM%20pypto_pd" -u pypto_writer:<写账号口令>
# 期望：db_interface  request_doc  request_json  segment_def  status_doc
```

### B2. 配置并启动 ingest

**1）确认 `ingest.json`**：`fetcher_url` 指向采集端 fetcher（跨机部署写实际 IP，保持 `interface: pd_diag/v1`）：

```json
{"fetcher_url": "http://<fetcher-host>:19300", "interface": "pd_diag/v1", "poll_seconds": 5, "max_bytes": 4194304}
```

**2）启动**：

```bash
nohup python3 -u tools/pd_ingest.py run --dir /path/to/ingest-dir > ingest.log 2>&1 &
```

运行语义（无需人工干预的部分）：游标即库内 `max(seq)`，**重启自动续读**；每 60s 校验 fetcher 状态（接口版本、集群名一致才继续）；首次见到新 `config_version` 时自动拉契约写 `segment_def` 并给 `request_doc` 加列；未知 schema / 集群名变化时置 `blocked` 停在坏文档之前。

**3）调测 B2**：

```bash
curl -s http://127.0.0.1:19400/status | python3 -m json.tool | head -30
# 通过标准：blocked 为空字符串；发请求后 docs_request 计数增长、cursor 单调不减；
#          last_doc_age_seconds 稳定在小值（默认 poll 5s + 空闲间隔）
curl -s http://127.0.0.1:19400/metrics | grep -E "pd_ingest_(up|docs_total|cursor)"

# 落库确认（FINAL 去重；ReplacingMergeTree 按 (cluster, request_id) 收敛）
curl -s "http://127.0.0.1:8123/" -u pypto_reader:<读账号口令> \
  --data-binary "SELECT count(), max(ts) FROM pypto_pd.request_doc FINAL"
```

---

## C. Grafana 看板接入

看板文件在 [`grafana/`](grafana/)（2026-12 实测环境导出，三块）：

| 看板 | 数据源 | 内容 |
|---|---|---|
| `pypto-pd-request-overview.json` | ClickHouse（uid `pypto-clickhouse`） | 时段概况、慢请求 Top、单请求 P/D 时间线拆解、执行明细（来自 `request_doc`） |
| `pypto-service-prefill.json` | Prometheus（变量 `prometheus`） | P 进程 `/metrics` 的 vLLM 兼容直方图（TTFT/queue/prefill 等） |
| `pypto-service-decode.json` | Prometheus（变量 `prometheus`） | D 进程同上（decode/ttot/itl 等） |

接入步骤（Grafana 自身部署不在本手册范围）：

1. 装好两个数据源，示例见 [`grafana/provisioning-example/`](grafana/provisioning-example/)：`pypto-clickhouse`（ClickHouse 插件，指向 8123、账号 `pypto_writer`、默认库 `pypto_pd`）与 `pypto-prometheus`（指向 Prometheus 9090）；
2. Prometheus 抓取配置要点（服务直方图看板的数据来源）：job `pypto-serving`、`scrape_interval 5s`，targets 为 P/D 的 `:17101`、`:17102`（`/metrics`；Router 无 `/metrics`）；
3. 导入三块 JSON（UI Import 或放进 provisioning 目录随 Grafana 启动加载）；
4. 验收：请求总览板能查到调测请求的 `request_id`，单请求拆解各段非空；P/D 服务板直方图有数据。

> 已知边界：设备级 `device.forward / device.sampling` 行当前未接线，看板对应列留空是预期（见 data-pipeline.md §2 注）。

## D. 排障

按端点定位：fetcher `:19300/pd_diag/v1/status` → ingest `:19400/status`（`blocked` 原因即故障原因）→ 通用排障表见 [README.md](README.md) §5。
