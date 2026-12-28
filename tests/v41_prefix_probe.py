# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Test-only device snapshots for the V4.1 HTTP prefix replay guard."""

import json
import math
import os
from pathlib import Path
import threading

import torch


def install(report_dir):
    """Instrument the server process, without changing its model or scheduling."""
    from pypto_serving.model.deepseek_v41.npu_runner import V41ModelRunner

    destination = Path(report_dir)
    destination.mkdir(parents=True, exist_ok=True)
    counter = 0

    def snapshot(runner, requests, *, padding=False):
        cache = runner.resources.cache
        result = {}
        for request in requests:
            hit = request.shared_prefix_tokens
            if not hit or not request.pages:
                continue
            for group in (cache.plan.family_groups.c2a, cache.plan.family_groups.c1a):
                pages = list(request.pages[group][:hit // 128])
                if padding:
                    pages.append(cache.plan.group_blocks[group])
                families = cache.plan.group_sources[group]
                for field, family in (("compressed_cache_pool", "compressed"),
                                      ("index_cache_pool", "index"),
                                      ("index_cache_scale_pool", "index")):
                    for source in families[family]:
                        device = cache.view(field, source)
                        page_bytes = math.prod(device.shape[2:]) * torch.empty((), dtype=device.dtype).element_size()
                        rank = request.partition
                        shard = device.shards[rank]
                        for page in pages:
                            key = field, source, rank, page
                            if key in result:
                                continue
                            host = torch.empty(page_bytes, dtype=torch.uint8)
                            runner.resources.worker.copy_from(
                                host.data_ptr(), shard.data_ptr - shard.byte_offset, page_bytes,
                                src_offset=shard.byte_offset + page * page_bytes,
                                worker_id=device.worker_ids[rank],
                            )
                            result[key] = host
        return result

    def report(kind, requests, before, after):
        assert before.keys() == after.keys(), "prefix snapshot addresses changed"
        changed = [key for key in before if not torch.equal(before[key], after[key])]
        assert not changed, f"{kind} modified shared or padding pages: {changed}"
        record = {"kind": kind, "page_snapshots": len(before), "unchanged": True,
                  "fields": sorted({key[0] for key in before}),
                  "requests": [{"id": r.request_id if hasattr(r, "request_id") else "",
                                "partition": r.partition, "start": getattr(r, "start", None),
                                "end": getattr(r, "end", None), "hit": r.shared_prefix_tokens}
                               for r in requests]}
        with (destination / f"pages.{os.getpid()}.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")

    def record_prefill_replay(runner, requests, *, prefill_slot=0):
        slot_fn = getattr(runner.resources, "prefill_host_slot", None)
        prefill_host = (
            slot_fn(prefill_slot)
            if callable(slot_fn)
            else getattr(runner.resources, "prefill_host", None)
        )
        if prefill_host is None or "full_counts" not in prefill_host.fields:
            return
        fields = prefill_host.fields
        counts = fields["full_counts"].tolist()
        encoder_counts = [int(pair[0]) for pair in counts]
        decoder_counts = [int(pair[1]) for pair in counts]
        replay_rows = fields["full_replay_rows"]
        logit_rows = fields["full_logit_rows"]
        draft_counts = (
            [int(value[0]) for value in fields["draft_num_tokens"].tolist()]
            if "draft_num_tokens" in fields else None
        )
        draft_slots = fields.get("draft_context_slots")
        non_identity_ranks = []
        for rank, (enc, dec) in enumerate(zip(encoder_counts, decoder_counts, strict=True)):
            assert 0 <= dec <= enc, f"rank {rank} decoder count {dec} exceeds encoder count {enc}"
            active_replay = replay_rows[rank, :dec].tolist()
            assert all(0 <= row < enc for row in active_replay), (
                f"rank {rank} replay_rows outside encoder range [0, {enc}): {active_replay[:8]}"
            )
            assert all(row == -1 for row in replay_rows[rank, dec:].tolist()), (
                f"rank {rank} trailing replay_rows not padded with -1"
            )
            if dec > 0 and active_replay != list(range(dec)):
                non_identity_ranks.append(rank)
            active_logits = [int(value) for value in logit_rows[rank].tolist() if int(value) >= 0]
            if dec == 0:
                assert not active_logits, (
                    f"rank {rank} staged logit_rows {active_logits} with decoder_count=0"
                )
            else:
                assert all(0 <= value < dec for value in active_logits), (
                    f"rank {rank} logit_rows {active_logits} outside decoder range [0, {dec})"
                )
            if draft_counts is not None and draft_slots is not None:
                dcount = draft_counts[rank]
                assert 0 <= dcount <= dec, (
                    f"rank {rank} draft_num_tokens {dcount} exceeds decoder_count {dec}"
                )
                valid_draft_rows = (
                    (draft_slots[rank, 0] >= 0).nonzero(as_tuple=False).flatten().tolist()
                )
                assert len(valid_draft_rows) == dcount, (
                    f"rank {rank} draft_context_slots count {len(valid_draft_rows)} != {dcount}"
                )
                assert all(0 <= row < dec for row in valid_draft_rows), (
                    f"rank {rank} draft_context_slots outside decoder range [0, {dec})"
                )
        record = {
            "bounded_decoder_replay": bool(getattr(prefill_host, "bounded_decoder_replay", False)),
            "encoder_counts": encoder_counts,
            "decoder_counts": decoder_counts,
            "draft_counts": draft_counts,
            "non_identity_ranks": non_identity_ranks,
            "requests": [
                {"id": r.request_id, "partition": r.partition, "start": r.start,
                 "end": r.end, "prompt_length": r.prompt_length, "hit": r.shared_prefix_tokens}
                for r in requests
            ],
        }
        with (destination / f"replay.{os.getpid()}.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")

    def _requests_from_prepared(runner, prepared):
        from types import SimpleNamespace

        owners = getattr(getattr(runner, "ledger", None), "owners", {}) or {}
        items = []
        for item in prepared.requests:
            key, partition, start, tokens, prompt_length, pages = item[:6]
            owner = owners.get(key)
            hit = prepared.prefix_hits.get(key, 0 if owner is None else owner.shared_prefix_tokens)
            items.append(SimpleNamespace(
                request_id=key, partition=partition, start=start,
                end=start + len(tokens), prompt_length=prompt_length,
                pages=pages, shared_prefix_tokens=hit,
            ))
        return items

    probe_cond = threading.Condition()
    pending_warm_prefills = 0

    def _wait_probe_idle():
        with probe_cond:
            while pending_warm_prefills > 0:
                probe_cond.wait()

    def _drain_runner(runner):
        for attr in ("_wait_for_in_flight_decodes", "_wait_for_in_flight_prefills"):
            wait_fn = getattr(runner, attr, None)
            if callable(wait_fn):
                wait_fn()

    pending_prefill_snapshots = {}
    original_transaction = V41ModelRunner._run_transaction
    original_run_prefill = V41ModelRunner.run_prefill

    def transaction(runner, step, embeddings, **kwargs):
        nonlocal counter
        warm = [r for r in step.requests if r.shared_prefix_tokens]
        before = snapshot(runner, warm, padding=step.phase == "prefill")
        result = original_transaction(runner, step, embeddings, **kwargs)
        if step.phase == "prefill":
            record_prefill_replay(runner, step.requests)
        if warm:
            after = snapshot(runner, warm, padding=step.phase == "prefill")
            report(step.phase, warm, before, after)
        if step.phase == "prefill" and any(step.terminal_prefill):
            counter += 1
            torch.save({"requests": [{"id": r.request_id, "start": r.start, "end": r.end,
                                      "hit": r.shared_prefix_tokens} for r in step.requests],
                        "logits": None if result.logits is None else result.logits.detach().clone(),
                        "sampled_token_ids": (
                            None if result.sampled_token_ids is None
                            else result.sampled_token_ids.detach().clone()
                        )},
                       destination / f"logits.{os.getpid()}.{counter}.pt")
        return result

    def run_prefill(runner, model, batch):
        _wait_probe_idle()
        return original_run_prefill(runner, model, batch)

    original_dispatch_prefill = V41ModelRunner.dispatch_prepared_prefill
    original_reclaim_prefill = V41ModelRunner.reclaim_prepared_prefill
    original_run_prefill_in_slot = V41ModelRunner.run_prefill_in_slot
    original_dispatch_decode = V41ModelRunner.dispatch_prepared_decode
    original_run_decode = V41ModelRunner.run_decode
    original_run_prepared_decode = V41ModelRunner.run_prepared_decode
    original_run_dspark_decode_batch = V41ModelRunner.run_dspark_decode_batch
    original_release_finished = V41ModelRunner.release_finished_requests

    def dispatch_prefill(runner, model, batch, prepared):
        nonlocal pending_warm_prefills
        reqs = _requests_from_prepared(runner, prepared)
        warm = [r for r in reqs if r.shared_prefix_tokens]
        if warm:
            with probe_cond:
                while pending_warm_prefills > 0:
                    probe_cond.wait()
                pending_warm_prefills += 1
            try:
                _drain_runner(runner)
                before = snapshot(runner, warm, padding=True)
                pending = original_dispatch_prefill(runner, model, batch, prepared)
            except BaseException:
                with probe_cond:
                    pending_warm_prefills -= 1
                    probe_cond.notify_all()
                raise
            pending_prefill_snapshots[id(pending)] = (warm, before)
            return pending
        _wait_probe_idle()
        pending = original_dispatch_prefill(runner, model, batch, prepared)
        pending_prefill_snapshots[id(pending)] = ([], {})
        return pending

    def reclaim_prefill(runner, pending):
        nonlocal counter, pending_warm_prefills
        warm, before = pending_prefill_snapshots.pop(id(pending), ([], {}))
        try:
            result = original_reclaim_prefill(runner, pending)
            record_prefill_replay(runner, pending.step.requests, prefill_slot=pending.prepared.buffer_slot)
            if warm:
                after = snapshot(runner, warm, padding=True)
                report("prefill", warm, before, after)
            if any(getattr(pending.step, "terminal_prefill", ())):
                counter += 1
                torch.save({"requests": [{"id": r.request_id, "start": r.start, "end": r.end,
                                          "hit": r.shared_prefix_tokens} for r in pending.step.requests],
                            "logits": None if result.logits is None else result.logits.detach().clone(),
                            "sampled_token_ids": (
                                None if result.sampled_token_ids is None
                                else result.sampled_token_ids.detach().clone()
                            )},
                           destination / f"logits.{os.getpid()}.{counter}.pt")
            return result
        finally:
            if warm:
                with probe_cond:
                    pending_warm_prefills -= 1
                    probe_cond.notify_all()

    def run_prefill_in_slot(runner, model, batch, *, buffer_slot=0, prepared=None):
        nonlocal counter
        _wait_probe_idle()
        if prepared is None:
            return original_run_prefill_in_slot(runner, model, batch, buffer_slot=buffer_slot, prepared=None)
        reqs = _requests_from_prepared(runner, prepared)
        warm = [r for r in reqs if r.shared_prefix_tokens]
        if warm:
            _drain_runner(runner)
        before = snapshot(runner, warm, padding=True) if warm else {}
        result = original_run_prefill_in_slot(
            runner, model, batch, buffer_slot=buffer_slot, prepared=prepared,
        )
        record_prefill_replay(runner, reqs, prefill_slot=prepared.buffer_slot)
        if warm:
            after = snapshot(runner, warm, padding=True)
            report("prefill", warm, before, after)
        if any(r.end == r.prompt_length for r in reqs):
            counter += 1
            torch.save({"requests": [{"id": r.request_id, "start": r.start, "end": r.end,
                                      "hit": r.shared_prefix_tokens} for r in reqs],
                        "logits": None if result.logits is None else result.logits.detach().clone(),
                        "sampled_token_ids": (
                            None if result.sampled_token_ids is None
                            else result.sampled_token_ids.detach().clone()
                        )},
                       destination / f"logits.{os.getpid()}.{counter}.pt")
        return result

    def dispatch_decode(runner, model, batch, prepared):
        _wait_probe_idle()
        return original_dispatch_decode(runner, model, batch, prepared)

    def run_decode(runner, model, batch):
        _wait_probe_idle()
        return original_run_decode(runner, model, batch)

    def run_prepared_decode(runner, model, batch, prepared):
        _wait_probe_idle()
        return original_run_prepared_decode(runner, model, batch, prepared)

    def run_dspark_decode_batch(runner, model, batch):
        _wait_probe_idle()
        return original_run_dspark_decode_batch(runner, model, batch)

    def release_finished(runner, request_ids):
        _wait_probe_idle()
        return original_release_finished(runner, request_ids)

    original_reset = V41ModelRunner._reset_request

    def reset(runner, key, owner):
        before = snapshot(runner, [owner])
        result = original_reset(runner, key, owner)
        if before:
            report("reset", [owner], before, snapshot(runner, [owner]))
        return result

    V41ModelRunner._run_transaction = transaction
    V41ModelRunner.run_prefill = run_prefill
    V41ModelRunner.dispatch_prepared_prefill = dispatch_prefill
    V41ModelRunner.reclaim_prepared_prefill = reclaim_prefill
    V41ModelRunner.run_prefill_in_slot = run_prefill_in_slot
    V41ModelRunner.dispatch_prepared_decode = dispatch_decode
    V41ModelRunner.run_decode = run_decode
    V41ModelRunner.run_prepared_decode = run_prepared_decode
    V41ModelRunner.run_dspark_decode_batch = run_dspark_decode_batch
    V41ModelRunner.release_finished_requests = release_finished
    V41ModelRunner._reset_request = reset
