"""Local single-request service and independent deadline observer for G2."""

from array import array
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as WaitTimeout
import gc
import hashlib
import threading
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    QuantizedCache,
)

from common import complete_line, materialize, parse_answer, render, retrieve, sha

now = time.monotonic_ns


class Service:
    def __init__(self, path, cfg, g1):
        self.cfg, self.spec = cfg, g1["paths"]["hqq4"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tc = AutoConfig.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            config=tc,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        ).eval()
        self.eos = set(
            self.model.generation_config.eos_token_id
            if isinstance(self.model.generation_config.eos_token_id, list)
            else [self.model.generation_config.eos_token_id]
        )
        assert self.model.hf_device_map == {"": "cuda:0"} and all(
            t.device.type == "cuda" for t in self.model.parameters()
        )
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.active = set()
        self.sequence = 0

    def handle(self, pub, mode, cap, row, reply, stop, hold):
        uid = row["cache_serial"]
        self.active.add(uid)
        marks = row["marks"]

        def publish(status, text="", parsed=None):
            marks["reply_ready"] = now()
            reply.set_result((status, text, parsed))

        def expired():
            return stop.is_set() or now() >= row["start"] + self.cfg["deadline_ns"]

        try:
            marks["service_enter"] = now()
            read, precision = mode.split("_")
            self.model.config.max_position_embeddings = cap
            if precision == "bf16":
                cache = DynamicCache(config=self.model.config, offloading=False)
            else:
                keys = (
                    "backend",
                    "nbits",
                    "axis_key",
                    "axis_value",
                    "q_group_size",
                    "residual_length",
                )
                cache = QuantizedCache(config=self.model.config, **{k: self.spec[k] for k in keys})
            row["cache_object_id"] = id(cache)
            row["cache_class"] = type(cache).__name__
            row["initial_lengths"] = [cache.get_seq_length(i) for i in range(len(cache.layers))]
            if cache.offloading or len(row["initial_lengths"]) != 28 or any(row["initial_lengths"]):
                raise RuntimeError("cache isolation check failed")
            marks["cache_created"] = now()
            doc, query = pub["document"], pub["query"]
            if read == "bm25":
                ranked, size = retrieve(doc, query, self.cfg)
            else:
                ranked, size = [(0, len(doc))], 0
            row["new_index_chunks"] = size
            marks["index_retrieval_end"] = now()
            while True:
                context, spans = materialize(doc, ranked)
                prompt = render(context, query)
                ids = self.tokenizer.encode(prompt)
                if (
                    read == "full"
                    or len(ids) <= self.cfg["retrieval_input_cap"]
                    or len(ranked) == 1
                ):
                    break
                ranked = ranked[:-1]
            row.update(
                spans=spans,
                input_tokens=len(ids),
                prompt_sha256=sha(prompt),
                ids_sha256=hashlib.sha256(array("I", ids).tobytes()).hexdigest(),
            )
            marks["tokenized"] = now()
            if len(ids) + self.cfg["max_new_tokens"] > cap or (
                read == "bm25" and len(ids) > self.cfg["retrieval_input_cap"]
            ):
                publish("context_overflow")
                return
            if expired():
                publish("timeout")
                return
            with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                x = torch.tensor([ids], device="cuda:0")
                row["tokens_sent"] = len(ids)
                torch.cuda.synchronize()
                marks["input_on_gpu"] = now()
                for i in range(self.cfg["max_new_tokens"]):
                    if expired():
                        publish("timeout")
                        return
                    result = self.model(
                        input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1
                    )
                    if result.past_key_values is not cache:
                        raise RuntimeError("backend replaced request cache")
                    x = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    token = x.item()
                    del result
                    if i == 0:
                        marks["prefill_end"] = now()
                    row["output_ids"].append(token)
                    text = self.tokenizer.decode(row["output_ids"], skip_special_tokens=True)
                    row["partial_text"] = text
                    if i == 0:
                        marks["first_token"] = now()
                    if hold and i == 0:
                        row["held_active_bytes"] = torch.cuda.memory_allocated()
                        stop.wait(max(0, (row["start"] + self.cfg["deadline_ns"] - now()) / 1e9))
                    if expired():
                        publish("timeout")
                        return
                    if (
                        token in self.eos
                        or complete_line(text)
                        or i + 1 == self.cfg["max_new_tokens"]
                    ):
                        parsed = parse_answer(text)
                        publish("complete", text, parsed)
                        return
        except torch.OutOfMemoryError as exc:
            row["error"] = str(exc)
            publish("oom")
        except Exception as exc:
            row["error"] = repr(exc)
            publish("runtime_error")
        finally:
            if "cache" in locals():
                first = cache.layers[0]
                row["exit_cache_tokens"] = cache.get_seq_length(0)
                row["actual_layer_class"] = type(first).__name__
                if hasattr(first, "_quantized_keys"):
                    payload, meta = first._quantized_keys
                    row["packed_prefix_tokens"] = int(meta["shape"][-2])
                    row["packing"] = meta["packing"]
                row["active_before_release"] = torch.cuda.memory_allocated()
            self.active.discard(uid)

    def request(self, pub, mode, cap, control_hold=False):
        self.sequence += 1
        row = {
            "qid": pub["id"],
            "mode": mode,
            "cap": cap,
            "cache_serial": self.sequence,
            "tokens_sent": 0,
            "output_ids": [],
            "partial_text": "",
            "marks": {},
            "baseline_allocated": torch.cuda.memory_allocated(),
            "baseline_reserved": torch.cuda.memory_reserved(),
            "active_before": len(self.active),
            "deadline_ns": self.cfg["deadline_ns"],
        }
        if self.active:
            raise RuntimeError("attempted overlap on a single-request service")
        torch.cuda.reset_peak_memory_stats()
        reply, stop = Future(), threading.Event()
        row["start"] = now()
        worker = self.pool.submit(self.handle, pub, mode, cap, row, reply, stop, control_hold)
        deadline = row["start"] + row["deadline_ns"]
        try:
            status, text, parsed = reply.result(timeout=max(0, (deadline - now()) / 1e9))
            observed = now()
        except WaitTimeout:
            status, text, parsed = "timeout", "", None
            observed = now()
        if status == "timeout":
            stop.set()
        elif observed > deadline:
            status = "late" if status == "complete" else "timeout"
            stop.set()
        row.update(
            status=status,
            client_observed=observed,
            output_text=text,
            parsed=parsed,
            right_censored=status == "timeout",
            usable_delivery=observed if status in ("complete", "late") else None,
        )
        worker.result()
        torch.cuda.synchronize()
        row["marks"]["drained"] = now()
        row["peak_allocated"] = torch.cuda.max_memory_allocated()
        row["peak_reserved"] = torch.cuda.max_memory_reserved()
        gc.collect()
        torch.cuda.synchronize()
        row.update(
            active_after=len(self.active),
            post_allocated=torch.cuda.memory_allocated(),
            post_reserved=torch.cuda.memory_reserved(),
        )
        row["marks"]["cleaned"] = now()
        row["cleanup_ok"] = (
            row["active_after"] == 0 and row["baseline_allocated"] == row["post_allocated"]
        )
        return row
