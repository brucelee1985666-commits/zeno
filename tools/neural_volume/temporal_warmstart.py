#!/usr/bin/env python3
"""Strict reader for temporal warm-start data stored in ZNVM v1 checkpoints.

This module intentionally reads only model parameters and compatibility metadata.
It does not deserialize or execute arbitrary backend code.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

MAGIC = b"ZNVM0001"
MAX_PARAMS = 10_000_000
MAX_DOMAINS = 1_000_000
MAX_LEAVES = 10_000_000
MAX_TILES = 10_000_000


class WarmStartError(ValueError):
    pass


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def take(self, size: int, label: str) -> bytes:
        if size < 0 or self.offset + size > len(self.data):
            raise WarmStartError(f"truncated {label}")
        out = self.data[self.offset:self.offset + size]
        self.offset += size
        return out

    def unpack(self, fmt: str, label: str):
        size = struct.calcsize(fmt)
        try:
            return struct.unpack(fmt, self.take(size, label))
        except struct.error as exc:
            raise WarmStartError(f"invalid {label}") from exc

    def u16(self, label): return self.unpack("<H", label)[0]
    def u32(self, label): return self.unpack("<I", label)[0]
    def u64(self, label): return self.unpack("<Q", label)[0]
    def i32(self, label): return self.unpack("<i", label)[0]
    def f32(self, label): return self.unpack("<f", label)[0]
    def f64(self, label): return self.unpack("<d", label)[0]

    def string(self, label):
        size = self.u32(f"{label} length")
        try:
            return self.take(size, label).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WarmStartError(f"invalid UTF-8 in {label}") from exc

    def params(self, label):
        count = self.u64(f"{label} parameter count")
        if count > MAX_PARAMS:
            raise WarmStartError(f"{label} parameter count exceeds safety limit")
        raw = self.take(count * 4, f"{label} parameters")
        values = struct.unpack(f"<{count}f", raw) if count else ()
        if any(not math.isfinite(v) for v in values):
            raise WarmStartError(f"{label} contains non-finite parameters")
        return values


def _architecture(config):
    return {
        key: config.get(key)
        for key in ("backend", "upstream_commit", "param_precision", "encoding", "network")
    }


def load_warm_start(path: str | Path) -> dict:
    reader = _Reader(Path(path).read_bytes())
    if reader.take(8, "magic") != MAGIC:
        raise WarmStartError("invalid ZNVM magic")
    version, flags = reader.unpack("<II", "version and flags")
    if version != 1 or flags not in (3, 7):
        raise WarmStartError(f"unsupported ZNVM version/flags: {version}/{flags}")

    source_hash = reader.take(32, "source SHA-256").hex()
    grid_name = reader.string("grid name")
    grid_class = reader.u32("grid class")
    background = reader.f32("background")
    voxel_size = [reader.f32(f"voxel size[{i}]") for i in range(3)]
    affine = [reader.f64(f"affine[{i}]") for i in range(16)]
    domain_size = reader.u32("domain size")
    reader.u32("training steps")
    reader.u32("batch size")
    reader.f32("learning rate")
    reader.f32("value tolerance")
    try:
        model_config = json.loads(reader.string("model config"))
    except json.JSONDecodeError as exc:
        raise WarmStartError("invalid model config JSON") from exc
    if not isinstance(model_config, dict):
        raise WarmStartError("model config must be a JSON object")

    tile_count, domain_count, source_leaf_count, source_active_count = reader.unpack(
        "<QQQQ", "global counts"
    )
    if (domain_count > MAX_DOMAINS or source_leaf_count > MAX_LEAVES
            or tile_count > MAX_TILES or source_active_count > MAX_LEAVES * 512):
        raise WarmStartError("checkpoint count exceeds safety limit")
    if domain_size <= 0 or domain_size % 8:
        raise WarmStartError("invalid checkpoint domain size")
    for index in range(tile_count):
        for axis in range(3):
            reader.i32(f"tile[{index}] coordinate[{axis}]")
        level = reader.u32(f"tile[{index}] level")
        value = reader.f32(f"tile[{index}] value")
        if level == 0 or not math.isfinite(value):
            raise WarmStartError("invalid active tile record")

    domains = {}
    encoded_leaves = 0
    for index in range(domain_count):
        key = tuple(reader.i32(f"domain[{index}] key[{axis}]") for axis in range(3))
        origin = tuple(reader.i32(f"domain[{index}] origin[{axis}]") for axis in range(3))
        classifier = reader.params(f"domain[{index}] classifier")
        has_regressor = reader.u32(f"domain[{index}] regressor flag")
        if has_regressor not in (0, 1):
            raise WarmStartError("invalid regressor flag")
        regressor = None
        if has_regressor:
            center = reader.f32("regressor center")
            scale = reader.f32("regressor scale")
            if not math.isfinite(center) or not math.isfinite(scale) or scale <= 0:
                raise WarmStartError("invalid regressor normalization")
            regressor = {
                "center": center,
                "scale": scale,
                "params": reader.params(f"domain[{index}] regressor"),
            }
        metrics = [reader.f32(f"domain[{index}] metric[{i}]") for i in range(5)]
        if any(not math.isfinite(v) for v in metrics):
            raise WarmStartError("non-finite checkpoint metric")
        occ_total = reader.u32("domain occupancy correction count")
        value_total = reader.u32("domain value correction count")
        leaf_count = reader.u32("domain leaf count")
        encoded_leaves += leaf_count
        if encoded_leaves > source_leaf_count or encoded_leaves > MAX_LEAVES:
            raise WarmStartError("encoded leaf count exceeds source")
        seen_occ = 0
        seen_values = 0
        for leaf in range(leaf_count):
            for axis in range(3):
                reader.i32(f"leaf[{leaf}] origin[{axis}]")
            occ_count = reader.u32("occupancy correction count")
            if occ_count > 512:
                raise WarmStartError("occupancy correction count exceeds leaf size")
            seen_occ += occ_count
            offsets = [reader.u16("occupancy correction offset") for _ in range(occ_count)]
            if any(v >= 512 for v in offsets) or len(set(offsets)) != len(offsets):
                raise WarmStartError("invalid occupancy correction offsets")
            value_count = reader.u32("value correction count")
            if value_count > 512:
                raise WarmStartError("value correction count exceeds leaf size")
            seen_values += value_count
            offsets = []
            for _ in range(value_count):
                offsets.append(reader.u16("value correction offset"))
                value = reader.f32("exact value correction")
                if not math.isfinite(value):
                    raise WarmStartError("non-finite exact value correction")
            if any(v >= 512 for v in offsets) or len(set(offsets)) != len(offsets):
                raise WarmStartError("invalid exact value correction offsets")
        if seen_occ != occ_total or seen_values != value_total:
            raise WarmStartError("correction counts do not match leaf records")
        if key in domains:
            raise WarmStartError("duplicate domain key in checkpoint")
        domains[key] = {
            "origin": origin,
            "classifier_params": classifier,
            "regressor": regressor,
        }

    if encoded_leaves > source_leaf_count or (not (flags & 4) and encoded_leaves != source_leaf_count):
        raise WarmStartError("checkpoint leaf count is inconsistent")
    if reader.offset != len(reader.data):
        raise WarmStartError("checkpoint contains trailing bytes")
    if any(not math.isfinite(v) for v in [background, *voxel_size, *affine]):
        raise WarmStartError("checkpoint metadata contains non-finite values")
    return {
        "source_hash": source_hash,
        "grid_name": grid_name,
        "grid_class": grid_class,
        "background": background,
        "voxel_size": voxel_size,
        "affine": affine,
        "domain_size": domain_size,
        "model_config": model_config,
        "architecture": _architecture(model_config),
        "domains": domains,
    }


def validate_compatibility(previous: dict, metadata: dict, domain_size: int, model_config: dict) -> None:
    if previous["domain_size"] != domain_size:
        raise WarmStartError("warm-start rejected: domain size changed")
    if previous["grid_class"] != metadata["grid_class"]:
        raise WarmStartError("warm-start rejected: grid class changed")
    if previous["voxel_size"] != metadata["voxel_size"]:
        raise WarmStartError("warm-start rejected: voxel size changed")
    # Neural inputs are normalized VDB index coordinates. A changing affine
    # index-to-world transform is expected for animated objects and does not
    # invalidate the learned index-space field; the current frame's transform
    # remains authoritative in its newly written checkpoint.
    if previous["architecture"] != _architecture(model_config):
        raise WarmStartError("warm-start rejected: neural architecture/backend changed")
