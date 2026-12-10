-- ClickHouse accounts for the PyPTO request-metrics pipeline
-- (adapted from ServingBench v4.3 panel2-v4 clickhouse/users.sql).
--
-- Replace {CH_WRITER_PASSWORD} and {CH_READER_PASSWORD} before running.
-- Run AFTER `pd_ingest.py init` has created the pypto_pd database.
--   pypto_writer: the ingest process (writes documents and segment_def,
--                 adds one column per new segment).
--   pypto_reader: Grafana and ad-hoc queries, read only.
CREATE SETTINGS PROFILE IF NOT EXISTS pypto_reader_profile SETTINGS max_execution_time = 120, max_memory_usage = 6000000000;
ALTER SETTINGS PROFILE pypto_reader_profile SETTINGS max_execution_time = 120, max_memory_usage = 6000000000, max_bytes_before_external_group_by = 2000000000, join_algorithm = 'auto', max_bytes_in_join = 1000000000;
CREATE USER IF NOT EXISTS pypto_writer;
ALTER USER pypto_writer IDENTIFIED WITH sha256_password BY '{CH_WRITER_PASSWORD}';
GRANT SELECT, INSERT ON pypto_pd.* TO pypto_writer;
GRANT ALTER ADD COLUMN ON pypto_pd.request_doc TO pypto_writer;
GRANT SELECT ON system.columns TO pypto_writer;
GRANT SELECT ON system.tables TO pypto_writer;
CREATE USER IF NOT EXISTS pypto_reader SETTINGS PROFILE 'pypto_reader_profile';
ALTER USER pypto_reader IDENTIFIED WITH sha256_password BY '{CH_READER_PASSWORD}';
GRANT SELECT ON pypto_pd.* TO pypto_reader;
