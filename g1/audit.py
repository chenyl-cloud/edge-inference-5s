"""Record cache/attention dispatch and CUDA allocation facts during a real forward."""

import ctypes
import functools
import gzip
import json

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


class DeviceMemory:
    """CUDA Driver API attributes for a live allocation, independent of Tensor.device."""

    def __init__(self):
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.query = self.driver.cuPointerGetAttribute
        self.query.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
        self.query.restype = ctypes.c_int

    def describe(self, tensor):
        storage = tensor.untyped_storage()
        address = storage.data_ptr()
        result = {
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "numel": tensor.numel(),
            "element_bytes": tensor.element_size(),
            "storage_bytes": storage.nbytes(),
            "storage_ptr": hex(address),
            "contiguous": tensor.is_contiguous(),
        }
        if address and tensor.is_cuda:
            for name, attr in [("cuda_memory_type", 2), ("is_managed", 8), ("device_ordinal", 9)]:
                value = ctypes.c_int()
                rc = self.query(ctypes.byref(value), attr, address)
                result[name] = value.value if rc == 0 else {"cuda_error": rc}
        return result


def describe_cache(cache, driver):
    layers = []
    for i, layer in enumerate(cache.layers):
        tensors = {"keys": driver.describe(layer.keys), "values": driver.describe(layer.values)}
        formats = {}
        for role in ("keys", "values"):
            packed = getattr(layer, "_quantized_" + role, None)
            if packed is None:
                continue
            payload, metadata = packed
            tensors[role + ".packed"] = driver.describe(payload)
            formats[role] = {}
            for key, value in metadata.items():
                if isinstance(value, torch.Tensor):
                    tensors[role + "." + key] = driver.describe(value)
                else:
                    formats[role][key] = str(value) if isinstance(value, torch.dtype) else value
        layers.append(
            {
                "layer": i,
                "class": type(layer).__name__,
                "tokens": cache.get_seq_length(i),
                "tensors": tensors,
                "format": formats,
            }
        )
    return layers


def tensor_specs(tree):
    return [
        [str(x.device), str(x.dtype), list(x.shape)]
        for x in tree_leaves(tree)
        if isinstance(x, torch.Tensor)
    ]


class DispatchTrace(TorchDispatchMode):
    """Observe the native implementation; all calls return the original operator result."""

    def __init__(self, output_dir):
        super().__init__()
        self.file = gzip.open(output_dir / "dispatch.jsonl.gz", "xt", compresslevel=1)
        self.phase, self.layer, self.region = "init", None, "model"
        self.intervals = []

    def wrap(self, fn, region, index):
        @functools.wraps(fn)
        def observed(*args, **kwargs):
            previous = self.region, self.layer
            self.region, self.layer = region, index
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                return fn(*args, **kwargs)
            finally:
                end.record()
                self.intervals.append((self.phase, index, region, start, end))
                self.region, self.layer = previous

        return observed

    def instrument(self, model, cache):
        for i, (block, layer) in enumerate(zip(model.model.layers, cache.layers, strict=True)):
            block.self_attn.forward = self.wrap(block.self_attn.forward, "attention", i)
            layer.update = self.wrap(layer.update, "cache", i)
            if hasattr(layer, "_quantize"):
                layer._quantize = self.wrap(layer._quantize, "quantize", i)
                layer._dequantize = self.wrap(layer._dequantize, "dequantize", i)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        inputs = tensor_specs((args, kwargs))
        result = func(*args, **kwargs)
        row = {
            "phase": self.phase,
            "layer": self.layer,
            "region": self.region,
            "op": str(func),
            "in": inputs,
            "out": tensor_specs(result),
        }
        self.file.write(json.dumps(row, separators=(",", ":")) + "\n")
        return result

    def close(self, out):
        self.file.close()
        torch.cuda.synchronize()
        rows = [
            {
                "phase": phase,
                "layer": index,
                "region": region,
                "cuda_event_ms": start.elapsed_time(end),
            }
            for phase, index, region, start, end in self.intervals
        ]
        (out / "cuda-events.json").write_text(json.dumps(rows, indent=1) + "\n")
