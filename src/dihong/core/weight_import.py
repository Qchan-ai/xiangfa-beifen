"""Offline, bounded Safetensors parameter import without model construction.

Only the header and explicitly selected bytes are read. Source model inference,
network access, pickle execution and third-party tensor libraries are excluded.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

from dihong.core.composition import CompositionError, DEFAULT_EXPERIENCE_CAP, ParameterSlice


MAX_HEADER_BYTES = 128 * 1024 * 1024
_STRUCT_DTYPES = {
    "F64": (8, "d"),
    "F32": (4, "f"),
    "F16": (2, "e"),
    "I64": (8, "q"),
    "I32": (4, "i"),
    "I16": (2, "h"),
    "I8": (1, "b"),
    "U8": (1, "B"),
    "BOOL": (1, "?"),
}
_CUSTOM_DTYPES = {"BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1}
_DTYPES = {**{key: value[0] for key, value in _STRUCT_DTYPES.items()}, **_CUSTOM_DTYPES}


def _quote(value: str, *, safe: str = "") -> str:
    output = []
    for byte in value.encode("utf-8"):
        character = chr(byte)
        if character.isascii() and (character.isalnum() or character in "._-~" or character in safe):
            output.append(character)
        else:
            output.append(f"%{byte:02X}")
    return "".join(output)


class WeightImportError(CompositionError):
    """A malformed, unsupported or unsafe offline weight import."""


def _element_count(shape: Sequence[int]) -> int:
    if any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape):
        raise WeightImportError("tensor dimensions must be non-negative integers")
    if any(dim == 0 for dim in shape):
        raise WeightImportError("empty tensors cannot become non-empty parameter slices")
    return math.prod(shape) if shape else 1


def _decode_bf16(raw: bytes) -> Iterator[float]:
    for offset in range(0, len(raw), 2):
        bits = int.from_bytes(raw[offset:offset + 2], "little") << 16
        yield struct.unpack("<f", struct.pack("<I", bits))[0]


def _decode_fp8(raw: bytes, *, exponent_bits: int, mantissa_bits: int, bias: int, finite_max_exponent: bool) -> Iterator[float]:
    exponent_mask = (1 << exponent_bits) - 1
    mantissa_mask = (1 << mantissa_bits) - 1
    for byte in raw:
        sign = -1.0 if byte & 0x80 else 1.0
        exponent = (byte >> mantissa_bits) & exponent_mask
        mantissa = byte & mantissa_mask
        if exponent == exponent_mask:
            if finite_max_exponent and mantissa != mantissa_mask:
                value = 2.0 ** (exponent - bias) * (1.0 + mantissa / (1 << mantissa_bits))
            elif finite_max_exponent:
                value = math.nan
            elif mantissa == 0:
                value = math.inf
            else:
                value = math.nan
        elif exponent == 0:
            value = 2.0 ** (1 - bias) * (mantissa / (1 << mantissa_bits))
        else:
            value = 2.0 ** (exponent - bias) * (1.0 + mantissa / (1 << mantissa_bits))
        yield sign * value


def decode_values(raw: bytes, dtype: str) -> tuple[float, ...]:
    if dtype in _STRUCT_DTYPES:
        width, code = _STRUCT_DTYPES[dtype]
        if len(raw) % width:
            raise WeightImportError("selected byte range does not align with the dtype")
        values = (float(item[0]) for item in struct.iter_unpack("<" + code, raw))
    elif dtype == "BF16":
        values = _decode_bf16(raw)
    elif dtype == "F8_E4M3":
        values = _decode_fp8(raw, exponent_bits=4, mantissa_bits=3, bias=7, finite_max_exponent=True)
    elif dtype == "F8_E5M2":
        values = _decode_fp8(raw, exponent_bits=5, mantissa_bits=2, bias=15, finite_max_exponent=False)
    else:
        raise WeightImportError(f"unsupported Safetensors dtype: {dtype}")
    result = tuple(values)
    if any(not math.isfinite(value) for value in result):
        raise WeightImportError("imported parameters must be finite")
    return result


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str
    data_offsets: tuple[int, int]
    absolute_start: int
    absolute_stop: int

    @property
    def parameter_count(self) -> int:
        return _element_count(self.shape)

    @property
    def byte_size(self) -> int:
        return self.data_offsets[1] - self.data_offsets[0]

    @property
    def row_width(self) -> int:
        if len(self.shape) < 2:
            raise WeightImportError("row partitioning requires a tensor with at least two dimensions")
        return math.prod(self.shape[1:])

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "data_offsets": list(self.data_offsets),
            "parameter_count": self.parameter_count,
            "byte_size": self.byte_size,
        }


@dataclass(frozen=True)
class RowPartition:
    tensor_name: str
    start: int
    stop: int
    shape: tuple[int, ...]
    parameter_count: int


class SafeTensorFile:
    """Random-access reader for one local Safetensors file."""

    def __init__(self, path: str | Path, *, max_header_bytes: int = MAX_HEADER_BYTES) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise WeightImportError(f"not a Safetensors file: {self.path}")
        self.file_size = self.path.stat().st_size
        with self.path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise WeightImportError("Safetensors header is truncated")
            self.header_bytes = struct.unpack("<Q", prefix)[0]
            if self.header_bytes <= 1 or self.header_bytes > max_header_bytes:
                raise WeightImportError("Safetensors header size is invalid or exceeds the configured bound")
            self.data_start = 8 + self.header_bytes
            if self.data_start > self.file_size:
                raise WeightImportError("Safetensors header exceeds the file size")
            try:
                self.header = json.loads(handle.read(self.header_bytes))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise WeightImportError("Safetensors header is not valid UTF-8 JSON") from error
        if not isinstance(self.header, dict):
            raise WeightImportError("Safetensors header must be an object")
        canonical = json.dumps(self.header, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.header_sha256 = hashlib.sha256(canonical).hexdigest()
        self.metadata = self.header.get("__metadata__", {})
        self._tensors = self._parse_tensors()

    def _parse_tensors(self) -> dict[str, TensorInfo]:
        tensors: dict[str, TensorInfo] = {}
        intervals = []
        data_size = self.file_size - self.data_start
        for name, document in self.header.items():
            if name == "__metadata__":
                continue
            if not name or not isinstance(document, dict):
                raise WeightImportError("tensor entries need a non-empty name and object metadata")
            try:
                shape = tuple(document["shape"])
                dtype = document["dtype"]
                offsets = tuple(document["data_offsets"])
            except KeyError as error:
                raise WeightImportError(f"tensor {name} lacks required metadata") from error
            if dtype not in _DTYPES:
                raise WeightImportError(f"tensor {name} uses unsupported dtype {dtype}")
            count = _element_count(shape)
            if len(offsets) != 2 or any(isinstance(value, bool) or not isinstance(value, int) for value in offsets):
                raise WeightImportError(f"tensor {name} has invalid offsets")
            start, stop = offsets
            expected = count * _DTYPES[dtype]
            if start < 0 or stop < start or stop > data_size or stop - start != expected:
                raise WeightImportError(f"tensor {name} byte range is inconsistent with shape and dtype")
            absolute_start = self.data_start + start
            absolute_stop = self.data_start + stop
            tensors[name] = TensorInfo(name, shape, dtype, (start, stop), absolute_start, absolute_stop)
            intervals.append((absolute_start, absolute_stop, name))
        intervals.sort()
        for previous, current in zip(intervals, intervals[1:]):
            if current[0] < previous[1]:
                raise WeightImportError(f"overlapping tensors are rejected: {previous[2]} and {current[2]}")
        return tensors

    def tensors(self) -> tuple[TensorInfo, ...]:
        return tuple(self._tensors[name] for name in sorted(self._tensors))

    def tensor(self, name: str) -> TensorInfo:
        try:
            return self._tensors[name]
        except KeyError as error:
            raise WeightImportError(f"unknown tensor: {name}") from error

    def plan_rows(self, name: str, *, max_parameters: int = DEFAULT_EXPERIENCE_CAP, cap_exception: str = "") -> tuple[RowPartition, ...]:
        info = self.tensor(name)
        if max_parameters <= 0:
            raise WeightImportError("max parameters must be positive")
        width = info.row_width
        if width > max_parameters and not cap_exception:
            raise WeightImportError("one complete natural row exceeds the soft cap; record an exception or choose a finer natural structure")
        rows_per_slice = max(1, max_parameters // width)
        output = []
        for start in range(0, info.shape[0], rows_per_slice):
            stop = min(info.shape[0], start + rows_per_slice)
            output.append(RowPartition(name, start, stop, (stop - start, *info.shape[1:]), (stop - start) * width))
        return tuple(output)

    def _read(self, info: TensorInfo, start: int, stop: int) -> tuple[bytes, tuple[int, ...]]:
        width = info.row_width
        rows = info.shape[0]
        if isinstance(start, bool) or isinstance(stop, bool) or not isinstance(start, int) or not isinstance(stop, int):
            raise WeightImportError("row bounds must be integers")
        if start < 0 or stop <= start or stop > rows:
            raise WeightImportError("row bounds are empty or out of range")
        element_start = start * width
        element_stop = stop * width
        byte_start = info.absolute_start + element_start * _DTYPES[info.dtype]
        byte_stop = info.absolute_start + element_stop * _DTYPES[info.dtype]
        with self.path.open("rb") as handle:
            handle.seek(byte_start)
            raw = handle.read(byte_stop - byte_start)
        if len(raw) != byte_stop - byte_start:
            raise WeightImportError("selected tensor data is truncated")
        return raw, (stop - start, *info.shape[1:])

    def _read_full(self, info: TensorInfo) -> bytes:
        with self.path.open("rb") as handle:
            handle.seek(info.absolute_start)
            raw = handle.read(info.byte_size)
        if len(raw) != info.byte_size:
            raise WeightImportError("selected tensor data is truncated")
        return raw

    def import_tensor(
        self,
        name: str,
        *,
        slice_id: str | None = None,
        cap_target: int = DEFAULT_EXPERIENCE_CAP,
        cap_exception: str = "",
        max_values: int = DEFAULT_EXPERIENCE_CAP,
    ) -> ParameterSlice:
        info = self.tensor(name)
        if info.parameter_count > max_values:
            raise WeightImportError("full tensor exceeds the bounded import budget; select complete rows instead")
        raw = self._read_full(info)
        return self._make_slice(info, raw, info.shape or (1,), "complete-tensor", slice_id, cap_target, cap_exception)

    def import_rows(
        self,
        name: str,
        start: int,
        stop: int,
        *,
        slice_id: str | None = None,
        cap_target: int = DEFAULT_EXPERIENCE_CAP,
        cap_exception: str = "",
        max_values: int = DEFAULT_EXPERIENCE_CAP,
    ) -> ParameterSlice:
        info = self.tensor(name)
        raw, shape = self._read(info, start, stop)
        if math.prod(shape) > max_values:
            raise WeightImportError("selected rows exceed the bounded import budget")
        return self._make_slice(info, raw, shape, f"complete-rows[{start}:{stop}]", slice_id, cap_target, cap_exception)

    def _make_slice(
        self,
        info: TensorInfo,
        raw: bytes,
        shape: tuple[int, ...],
        boundary: str,
        slice_id: str | None,
        cap_target: int,
        cap_exception: str,
    ) -> ParameterSlice:
        values = decode_values(raw, info.dtype)
        if len(values) != math.prod(shape):
            raise WeightImportError("decoded values differ from the selected shape")
        payload_hash = hashlib.sha256(raw).hexdigest()
        identity = slice_id or "st." + hashlib.sha256(f"{info.name}:{boundary}:{payload_hash}".encode("utf-8")).hexdigest()[:24]
        source = (
            f"safetensors://{_quote(str(self.path), safe='/:')}"
            f"?tensor={_quote(info.name)}&header_sha256={self.header_sha256}&payload_sha256={payload_hash}"
        )
        return ParameterSlice(
            identity,
            source,
            f"{info.name}/{boundary}",
            shape,
            info.dtype,
            values,
            version="st-" + self.header_sha256[:16],
            cap_target=cap_target,
            cap_exception=cap_exception,
            parents=(f"tensor:{info.name}",),
        )


def import_safetensors_tensor(
    path: str | Path,
    tensor_name: str,
    *,
    rows: tuple[int, int] | None = None,
    cap_target: int = DEFAULT_EXPERIENCE_CAP,
    cap_exception: str = "",
    max_values: int = DEFAULT_EXPERIENCE_CAP,
) -> ParameterSlice:
    """Public parameter-only import entry; no source model is constructed."""

    source = SafeTensorFile(path)
    if rows is None:
        return source.import_tensor(tensor_name, cap_target=cap_target, cap_exception=cap_exception, max_values=max_values)
    return source.import_rows(tensor_name, *rows, cap_target=cap_target, cap_exception=cap_exception, max_values=max_values)
