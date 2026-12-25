"""Read the original local Qwen safetensors on demand without a file-sized Windows commit."""

from dataclasses import dataclass
from pathlib import Path
import json
import math
import sys


@dataclass(frozen=True)
class WeightSlice:
    path: Path
    offset: int
    size: int
    kind: str
    shape: tuple[int, ...]

    def __getitem__(self, selection):
        import torch

        if selection is not Ellipsis:
            raise ValueError("Only whole tensors can be loaded")
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[self.kind]
        result = torch.empty(self.shape, dtype=dtype, device="cpu")
        view = memoryview(result.reshape(-1).view(torch.uint8).numpy())
        if len(view) != self.size:
            raise ValueError("inconsistent tensor byte count")
        with self.path.open("rb") as f:
            f.seek(self.offset)
            if f.readinto(view) != self.size:
                raise EOFError(self.path)
        return result


def qwen_weight_slices(root):
    if sys.byteorder != "little":
        raise ValueError("Expected little-endian host")
    weight_map = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf8"))["weight_map"]
    state = {}
    for name in sorted(set(weight_map.values())):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("invalid shard name")
        path = root / name
        with path.open("rb") as f:
            header_size = int.from_bytes(f.read(8), "little")
            if not 0 < header_size <= 100_000_000:
                raise ValueError("invalid header size")
            header = json.loads(f.read(header_size))
            base = f.tell()
        header.pop("__metadata__", None)
        previous = 0
        for key, item in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            start, end = item["data_offsets"]
            shape = tuple(item["shape"])
            kind = item["dtype"]
            nbytes = math.prod(shape) * {"BF16": 2, "F32": 4}[kind]
            if (
                key in state
                or weight_map.get(key) != name
                or previous != start
                or end - start != nbytes
                or any(type(n) is not int or n < 0 for n in shape)
            ):
                raise ValueError(f"invalid tensor entry {key}")
            state[key] = WeightSlice(path, base + start, nbytes, kind, shape)
            previous = end
        if base + previous != path.stat().st_size:
            raise ValueError(f"unexpected size of {name}")
    if state.keys() != weight_map.keys():
        raise ValueError("mismatched checkpoint index")
    return state
