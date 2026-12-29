# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PyPTO ingest: reads the PyPTO fetcher's documents and writes them into pypto_pd.

Adapted from ServingBench v4.3 pd_ingest.py (commit ae5121f) for the PyPTO
request metrics pipeline. The database name, writer user and password are all
read from clickhouse.env; the schema is in pd_schema.sql (same directory).

  python3 pd_ingest.py run  --dir <dir>     the process
  python3 pd_ingest.py init --dir <dir>     the tables, view and version table
  python3 pd_ingest.py check --dir <dir>    read-only check

<dir> holds ingest.json (fetcher_url) and clickhouse.env. The cursor is the
largest seq in request_doc and status_doc; no state in files.

Changes from upstream:
  - CLICKHOUSE_DATABASE from clickhouse.env (default pypto_pd), all SQL uses it
  - CH_WRITER_USER from clickhouse.env (default pypto_writer)
  - schema.sql uses {DATABASE} placeholder, resolved at init time
  - SCHEMA_SQL lives in tools/ (same directory as this script)

Standard library only; Python 3.9 and later.
"""
import argparse
import base64
import ipaddress
import json
import os
import re
import shlex
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA_SQL = os.path.join(HERE, "pd_schema.sql")
INTERFACE = "pd_diag/v1"
SUPPORTED = {"pd_diag": {1}}
DOC_SCHEMAS = {"vllm_pd.request": ({2}, "request_doc"), "pd_diag.status": ({1}, "status_doc")}
DB_INTERFACE = ("pd_diag_db", 1)
CONTRACT_SCHEMA = "pd_diag.contract.v1"
STATUS_CHECK_S = 60.0
SEQ_RE = re.compile(rb'"seq":(\d+)')
COLUMN_RE = re.compile(r"^[a-z][a-z0-9_]*$")
DB_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def log(msg):
    sys.stderr.write("%s pd_ingest: %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg))
    sys.stderr.flush()


def read_env(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            if not re.match(r"^[A-Z_][A-Z0-9_]*$", k):
                continue
            try:
                parts = shlex.split(v, comments=True)
            except ValueError:
                parts = [v]
            out[k] = parts[0] if parts else ""
    return out


def load_config(d):
    ing_path = os.path.join(d, "ingest.json")
    env_path = os.path.join(d, "clickhouse.env")
    try:
        with open(ing_path, encoding="utf-8") as f:
            ing = json.load(f)
    except (OSError, ValueError) as e:
        raise SystemExit("cannot read %s: %s" % (ing_path, e))
    if not os.path.exists(env_path):
        raise SystemExit("missing %s" % env_path)
    env = read_env(env_path)
    ing.setdefault("interface", INTERFACE)
    ing.setdefault("poll_seconds", 5)
    ing.setdefault("max_bytes", 4194304)
    if not str(ing.get("fetcher_url", "")).startswith("http://"):
        raise SystemExit("ingest.json fetcher_url must start with http://")
    for k in ("CLICKHOUSE_ADDR", "CLICKHOUSE_HTTP_PORT", "CH_WRITER_PASSWORD",
              "INGEST_STATUS_PORT", "SUMMARY_TTL_DAYS"):
        if not env.get(k):
            raise SystemExit("clickhouse.env missing %s" % k)
    db = env.get("CLICKHOUSE_DATABASE", "pypto_pd")
    if not DB_IDENT_RE.match(db):
        raise SystemExit("CLICKHOUSE_DATABASE %r is not a valid database name" % db)
    env["CLICKHOUSE_DATABASE"] = db
    env.setdefault("CH_WRITER_USER", "pypto_writer")
    return ing, env


def interface_major(name):
    m = re.match(r"^([a-z_]+)/v(\d+)$", str(name or ""))
    return (m.group(1), int(m.group(2))) if m else (None, None)


def schema_major(name):
    m = re.match(r"^(.*)\.v(\d+)$", str(name or ""))
    return (m.group(1), int(m.group(2))) if m else (None, None)

CONTAINER_HTTP_PORT = 8123


class ClickHouse:
    def __init__(self, env, user, password):
        addr = env["CLICKHOUSE_ADDR"]
        try:
            ipaddress.IPv4Address(addr)
            port = env["CLICKHOUSE_HTTP_PORT"]
        except ValueError:
            port = CONTAINER_HTTP_PORT
        self.url = "http://%s:%s/" % (addr, port)
        self.auth = "Basic " + base64.b64encode(("%s:%s" % (user, password)).encode()).decode()
        self.db = env["CLICKHOUSE_DATABASE"]

    def query(self, sql, data=None, timeout=60):
        if data is None:
            body, params = sql.encode("utf-8"), {}
        else:
            body, params = data, {"query": sql}
        params["date_time_input_format"] = "best_effort"
        req = urllib.request.Request(self.url + "?" + urllib.parse.urlencode(params), data=body, method="POST",
                                     headers={"Authorization": self.auth})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            raise RuntimeError("ClickHouse: %s" % e.read().decode("utf-8", "replace")[:600]) from None

    def rows(self, sql):
        out = self.query(sql + " FORMAT JSONEachRow")
        return [json.loads(x) for x in out.splitlines() if x.strip()]

    def scalar(self, sql):
        return self.query(sql + " FORMAT TSV").strip()


# ---- the fixed tables ---------------------------------------------------------------------------------------------------

def schema_statements(ttl, db):
    text = open(SCHEMA_SQL, encoding="utf-8").read()
    text = text.replace("{SUMMARY_TTL_DAYS}", str(int(ttl)))
    text = text.replace("{DATABASE}", db)
    text = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("--"))
    return [s.strip() for s in text.split(";\n") if s.strip().rstrip(";")]


def fixed_columns(db):
    text = open(SCHEMA_SQL, encoding="utf-8").read().replace("{DATABASE}", db)
    out = {}
    for m in re.finditer(r"CREATE TABLE IF NOT EXISTS %s\.(\w+)\s*\((.*?)\n\)\nENGINE" % re.escape(db), text, re.S):
        cols = []
        for line in m.group(2).splitlines():
            line = line.strip().rstrip(",")
            mm = re.match(r"^(\w+) (.+?)(?: MATERIALIZED .*| DEFAULT .*| CODEC\(.*\))?$", line)
            if mm:
                cols.append((mm.group(1), mm.group(2)))
        out[m.group(1)] = cols
    return out


def init(ch, env):
    ttl = int(env["SUMMARY_TTL_DAYS"])
    db = ch.db
    stmts = schema_statements(ttl, db)
    for s in stmts:
        if s.startswith("ALTER TABLE") and "MODIFY TTL" in s:
            continue
        ch.query(s)
    for t in ("request_doc", "status_doc"):
        q = ch.scalar("SELECT create_table_query FROM system.tables WHERE database = '%s' AND name = '%s'" % (db, t))
        if "INTERVAL %d DAY" % ttl not in q:
            ch.query("ALTER TABLE %s.%s MODIFY TTL toDate(ts) + toIntervalDay(%d)" % (db, t, ttl))
            print("changed TTL of %s.%s to %d days" % (db, t, ttl))
    if ch.scalar("SELECT count() FROM %s.db_interface FINAL WHERE name = '%s'" % (db, DB_INTERFACE[0])) == "0":
        ch.query("INSERT INTO %s.db_interface (name, major) VALUES ('%s', %d)" % (db, DB_INTERFACE[0], DB_INTERFACE[1]))
    return check_tables(ch)


def check_tables(ch):
    db = ch.db
    have = {}
    for r in ch.rows("SELECT table, name, type FROM system.columns WHERE database = '%s'" % db):
        have.setdefault(r["table"], {})[r["name"]] = r["type"]
    bad = []
    for t, cols in fixed_columns(db).items():
        if t not in have:
            bad.append("missing table %s.%s" % (db, t))
            continue
        for c, typ in cols:
            if c not in have[t]:
                bad.append("%s.%s missing column %s" % (db, t, c))
            elif have[t][c].replace(" ", "") != typ.replace(" ", ""):
                bad.append("%s.%s.%s type is %s, schema says %s" % (db, t, c, have[t][c], typ))
    if "segment_def" in have and "request_doc" in have:
        for r in ch.rows("SELECT DISTINCT column_name FROM %s.segment_def" % db):
            if r["column_name"] not in have["request_doc"]:
                bad.append("segment_def column %s not in request_doc" % r["column_name"])
    if ch.scalar("SELECT count() FROM system.tables WHERE database = '%s' AND name = 'request_json'" % db) == "0":
        bad.append("missing view %s.request_json" % db)
    v = ch.rows("SELECT name, major FROM %s.db_interface FINAL" % db)
    if [(x["name"], int(x["major"])) for x in v] != [DB_INTERFACE]:
        bad.append("version table %s.db_interface is %s, expected %s/v%d" % (db, v, DB_INTERFACE[0], DB_INTERFACE[1]))
    return bad


def doc_path_expr(path):
    keys = path.split(".")
    if not keys or not all(re.match(r"^[a-z0-9_]+$", k) for k in keys):
        raise ValueError("invalid segment doc_path: %s" % path)
    return "JSONExtract(doc, %s, 'Nullable(Float64)')" % ", ".join("'%s'" % k for k in keys)


# ---- the process --------------------------------------------------------------------------------------------------------

class Ingest:
    def __init__(self, d):
        self.dir = d
        self.cfg, self.env = load_config(d)
        self.ch = ClickHouse(self.env, self.env["CH_WRITER_USER"], self.env["CH_WRITER_PASSWORD"])
        self.db = self.ch.db
        self.base = self.cfg["fetcher_url"].rstrip("/")
        self.poll = float(self.cfg["poll_seconds"])
        self.max_bytes = int(self.cfg["max_bytes"])
        self.lock = threading.Lock()
        self.m = {"docs_request": 0, "docs_status": 0, "ingest_gap": 0, "fetch_errors": 0, "fetch_failures": 0,
                  "ch_errors": 0, "contracts": 0, "columns_added": 0, "cursor": 0, "last_doc_ts": None,
                  "fetcher_log_dropped": None, "blocked": "", "started": time.time()}
        self.cluster = None
        self.known_cv = set()
        self.last_status = 0.0
        self.fail_logged = {}

    def get(self, path, timeout=30):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()

    def _failed(self, what, err):
        if not self.fail_logged.get(what):
            log("%s failed, retry every %gs: %s" % (what, self.poll, err))
            self.fail_logged[what] = True

    def _ok(self, what):
        if self.fail_logged.pop(what, None):
            log("%s recovered" % what)

    def check_status(self):
        try:
            _, _, body = self.get("/pd_diag/v1/status", timeout=10)
            st = json.loads(body)
        except (OSError, ValueError) as e:
            self.m["fetch_errors"] += 1
            self.m["fetch_failures"] += 1
            self._failed("fetcher connection", e)
            return "fetcher"
        self._ok("fetcher connection")
        self.m["fetch_failures"] = 0
        self.last_status = time.monotonic()
        name, major = interface_major(st.get("interface"))
        mine, my_major = interface_major(self.cfg["interface"])
        if name != mine or major not in SUPPORTED.get(name, ()) or major != my_major:
            return "interface mismatch: fetcher has %s, ingest needs %s" % (st.get("interface"), self.cfg["interface"])
        cluster = st.get("cluster")
        if self.cluster is None:
            have = self.ch.scalar("SELECT any(cluster) FROM (SELECT cluster FROM %s.request_doc LIMIT 1 UNION ALL "
                                  "SELECT cluster FROM %s.status_doc LIMIT 1)" % (self.db, self.db))
            if have and have != cluster:
                return "cluster mismatch: fetcher is %s, tables have %s" % (cluster, have)
            self.cluster = cluster
        elif cluster != self.cluster:
            return "cluster changed from %s to %s; refusing to write" % (self.cluster, cluster)
        cv = st.get("config_version")
        if cv and cv not in self.known_cv:
            self.sync_contract()
        return ""

    def sync_contract(self):
        _, _, body = self.get("/pd_diag/v1/contract", timeout=30)
        c = json.loads(body)
        if c.get("schema") != CONTRACT_SCHEMA:
            raise RuntimeError("contract schema is %s, not %s" % (c.get("schema"), CONTRACT_SCHEMA))
        cv = c["config_version"]
        if self.ch.scalar("SELECT count() FROM %s.segment_def WHERE config_version = '%s'" % (self.db, cv.replace("'", ""))) == "0":
            sides = c.get("sides") or {}
            rows = []
            for s in c["segments"]:
                if not COLUMN_RE.match(s["column"]):
                    raise RuntimeError("invalid column name in contract: %s" % s["column"])
                role = "prefill" if s["side"] == "p" else "decode"
                rows.append(json.dumps({
                    "config_version": cv, "written_at": int(time.time()), "ord": s["order"], "code": s["code"],
                    "grp": s["group"], "side": s["side"], "phase": s["phase"], "parent": s.get("parent") or "",
                    "depth": s["depth"], "from_level": s["from_level"], "unit": s["unit"], "column_name": s["column"],
                    "doc_path": s["doc_path"], "label": s["label"], "short": s.get("short") or "", "proc": s.get("proc") or "",
                    "optional": int(bool(s.get("optional"))), "compare": int(bool(s.get("compare"))),
                    "outside_total": int(bool(s.get("outside_total"))), "parallel": int(bool(s.get("parallel"))),
                    "before_proxy": int(bool(s.get("before_proxy"))), "has_src": int(bool(s.get("has_src"))),
                    "side_name": (sides.get(role) or {}).get("name", ""), "side_total_label": (sides.get(role) or {}).get("total_label", ""),
                }, ensure_ascii=False))
            have = {r["name"] for r in self.ch.rows("SELECT name FROM system.columns WHERE database = '%s' AND table = 'request_doc'" % self.db)}
            added = []
            for s in c["segments"]:
                if s["column"] not in have:
                    self.ch.query("ALTER TABLE %s.request_doc ADD COLUMN IF NOT EXISTS %s Nullable(Float64) MATERIALIZED %s"
                                  % (self.db, s["column"], doc_path_expr(s["doc_path"])))
                    added.append(s["column"])
                    have.add(s["column"])
            self.ch.query("INSERT INTO %s.segment_def FORMAT JSONEachRow" % self.db, data="\n".join(rows).encode("utf-8"))
            self.m["columns_added"] += len(added)
            log("contract %s: %d segments, %d new columns%s" % (
                cv, len(rows), len(added), " (%s...)" % ", ".join(added[:6]) if added else ""))
            bad = check_tables(self.ch)
            if bad:
                raise RuntimeError("table check failed: " + "; ".join(bad[:5]))
        self.m["contracts"] += 1
        self.known_cv.add(cv)

    def cursor(self):
        v = self.ch.scalar("SELECT greatest((SELECT max(seq) FROM %s.request_doc), (SELECT max(seq) FROM %s.status_doc))"
                           % (self.db, self.db))
        return int(v or 0)

    def round(self):
        cur = self.cursor()
        self.m["cursor"] = cur
        try:
            _, h, body = self.get("/pd_diag/v1/docs?after=%d&max_bytes=%d" % (cur, self.max_bytes))
        except (OSError, ValueError) as e:
            self.m["fetch_errors"] += 1
            self.m["fetch_failures"] += 1
            self._failed("fetcher connection", e)
            return False
        self._ok("fetcher connection")
        self.m["fetch_failures"] = 0
        lines = [x for x in body.split(b"\n") if x.strip()]
        batch = {"request_doc": [], "status_doc": []}
        expect, stop, new_cv, last_ts, dropped = cur + 1, "", set(), None, None
        for raw in lines:
            m = SEQ_RE.search(raw)
            try:
                doc = json.loads(raw)
                seq = int(doc["seq"])
            except (ValueError, KeyError, TypeError):
                stop = "unreadable document (after seq %d): %s" % (expect - 1, raw[:200])
                break
            if seq <= cur:
                continue
            if seq > expect and cur > 0:
                self.m["ingest_gap"] += seq - expect
                log("seq gap: after %d comes %d, skipping %d" % (expect - 1, seq, seq - expect))
            expect = seq + 1
            base, major = schema_major(doc.get("schema"))
            known = DOC_SCHEMAS.get(base)
            if known is None or major not in known[0]:
                stop = "unknown schema %s (seq %d); cursor stops here" % (doc.get("schema"), seq)
                break
            if self.cluster is not None and doc.get("cluster") != self.cluster:
                stop = "document cluster %s != fetcher cluster %s (seq %d); refusing" % (doc.get("cluster"), self.cluster, seq)
                break
            batch[known[1]].append(raw)
            if known[1] == "status_doc":
                cv = doc.get("config_version")
                if cv and cv not in self.known_cv and doc.get("scope") == "fetcher":
                    new_cv.add(cv)
                if doc.get("scope") == "fetcher" and isinstance(doc.get("log_dropped"), int):
                    dropped = doc["log_dropped"]
            if isinstance(doc.get("ts"), str) and (last_ts is None or doc["ts"] > last_ts):
                last_ts = doc["ts"]
        if new_cv:
            self.sync_contract()
        for table in ("request_doc", "status_doc"):
            if batch[table]:
                self.ch.query("INSERT INTO %s.%s (doc) FORMAT JSONAsString" % (self.db, table),
                              data=b"\n".join(batch[table]) + b"\n")
                self.m["docs_request" if table == "request_doc" else "docs_status"] += len(batch[table])
        with self.lock:
            if last_ts and (self.m["last_doc_ts"] is None or last_ts > self.m["last_doc_ts"]):
                self.m["last_doc_ts"] = last_ts
            if dropped is not None:
                self.m["fetcher_log_dropped"] = dropped
        if stop:
            self.m["blocked"] = stop
            log(stop)
            return False
        try:
            last, head = int(h.get("x-pd-last-seq", "0")), int(h.get("x-pd-head-seq", "0"))
        except ValueError:
            last, head = 0, 0
        return bool(lines) and last < head

    def run(self):
        start_status_server(self, int(self.env["INGEST_STATUS_PORT"]))
        log("starting: fetcher %s, interface %s, db %s, status port %s" % (
            self.base, self.cfg["interface"], self.db, self.env["INGEST_STATUS_PORT"]))
        ready = False
        while True:
            try:
                if not ready or time.monotonic() - self.last_status >= STATUS_CHECK_S:
                    why = self.check_status()
                    if why:
                        if why != "fetcher" and self.m["blocked"] != why:
                            log("not reading: " + why)
                        self.m["blocked"] = "" if why == "fetcher" else why
                        ready = False
                        time.sleep(self.poll)
                        continue
                    if not ready:
                        log("check passed: cluster %s, interface %s" % (self.cluster, self.cfg["interface"]))
                    ready = True
                    self.m["blocked"] = ""
                more = self.round()
                self._ok("write ClickHouse")
                if self.m["blocked"]:
                    ready = False
                    time.sleep(self.poll)
                elif not more:
                    time.sleep(self.poll)
            except (RuntimeError, OSError, ValueError) as e:
                self.m["ch_errors"] += 1
                self._failed("write ClickHouse", e)
                time.sleep(self.poll)

    def last_doc_age(self):
        with self.lock:
            ts = self.m["last_doc_ts"]
        if ts:
            try:
                import datetime
                t = datetime.datetime.strptime(ts.replace("Z", "+0000"), "%Y-%m-%dT%H:%M:%S.%f%z").timestamp()
                return max(0.0, time.time() - t)
            except ValueError:
                pass
        return time.time() - self.m["started"]

    def metrics(self):
        m = self.m
        out = [
            "# HELP pd_ingest_up ingest process running", "# TYPE pd_ingest_up gauge", "pd_ingest_up 1",
            "# HELP pd_ingest_blocked stopped reading (version/cluster/schema mismatch)", "# TYPE pd_ingest_blocked gauge",
            "pd_ingest_blocked %d" % (1 if m["blocked"] else 0),
            "# HELP pd_ingest_last_doc_age_seconds seconds since the last document written", "# TYPE pd_ingest_last_doc_age_seconds gauge",
            "pd_ingest_last_doc_age_seconds %.1f" % self.last_doc_age(),
            "# HELP pd_ingest_fetch_failures consecutive fetcher connection failures", "# TYPE pd_ingest_fetch_failures gauge",
            "pd_ingest_fetch_failures %d" % m["fetch_failures"],
            "# TYPE pd_ingest_fetch_errors_total counter", "pd_ingest_fetch_errors_total %d" % m["fetch_errors"],
            "# TYPE pd_ingest_clickhouse_errors_total counter", "pd_ingest_clickhouse_errors_total %d" % m["ch_errors"],
            "# TYPE pd_ingest_docs_total counter",
            'pd_ingest_docs_total{table="request_doc"} %d' % m["docs_request"],
            'pd_ingest_docs_total{table="status_doc"} %d' % m["docs_status"],
            "# HELP pd_ingest_gap_total documents skipped by seq gaps", "# TYPE pd_ingest_gap_total counter", "pd_ingest_gap_total %d" % m["ingest_gap"],
            "# TYPE pd_ingest_cursor gauge", "pd_ingest_cursor %d" % m["cursor"],
        ]
        return "\n".join(out) + "\n"

    def status(self):
        s = {k: v for k, v in self.m.items()}
        s.update({"cluster": self.cluster, "fetcher_url": self.base, "interface": self.cfg["interface"],
                  "database": self.db, "last_doc_age_seconds": round(self.last_doc_age(), 1),
                  "config_versions": sorted(self.known_cv)})
        return s


class _Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_status_server(ing, port):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/metrics"):
                body, ctype = ing.metrics().encode(), "text/plain; version=0.0.4; charset=utf-8"
            elif self.path.startswith("/status"):
                body, ctype = (json.dumps(ing.status(), ensure_ascii=False) + "\n").encode(), "application/json; charset=utf-8"
            else:
                body, ctype = b"/metrics /status\n", "text/plain"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    srv = _Server(("0.0.0.0", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    ap = argparse.ArgumentParser(description="PyPTO ingest process")
    ap.add_argument("action", choices=("run", "init", "check"))
    ap.add_argument("--dir", required=True, help="directory with ingest.json and clickhouse.env")
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    if a.action == "run":
        Ingest(d).run()
        return
    env = read_env(os.path.join(d, "clickhouse.env"))
    env.setdefault("CLICKHOUSE_DATABASE", "pypto_pd")
    env.setdefault("CH_WRITER_USER", "pypto_writer")
    ch = ClickHouse(env, "default", env.get("CH_ADMIN_PASSWORD", ""))
    try:
        bad = init(ch, env) if a.action == "init" else check_tables(ch)
    except (RuntimeError, OSError) as e:
        raise SystemExit("error: %s" % e)
    for b in bad:
        print("FAIL " + b)
    print("RESULT: %s" % ("OK" if not bad else "FAIL"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
