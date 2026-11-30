# AetherVDB — engineering design and implementation gates

Status: design baseline for the existing Zeno neural-volume prototype. This document does not claim production readiness or parity with NVIDIA NeuralVDB.

## 1. Objective

AetherVDB is the working name for a local, editable-source-compatible neural sparse-volume codec integrated with Zeno VFX. It reuses proven libraries and keeps the OpenVDB source authoritative. Neural data is a derived compressed representation, never the only editable copy.

The target is a hybrid VDB/neural structure with:
- exact, explicit upper-level spatial topology;
- separately encoded topology and values at selected lower levels;
- local neural experts for spatially bounded domains;
- explicit correction data for exact occupancy and bounded value error;
- selective decoding and GPU-resident sampling;
- optional temporal warm-start for animated sequences.

## 2. What is already present in this branch

The current branch `zeno-master-clean-copy` already contains a substantial Zeno Neural Volume prototype:

- OpenVDB FloatGrid -> ZNVDS v1 dataset export;
- a Python tiny-cuda-nn HashGrid + CutlassMLP trainer;
- per-domain occupancy classifier and scalar regressor;
- explicit active internal tiles and leaf topology;
- sparse occupancy flips and exact scalar corrections;
- a versioned little-endian ZNVM checkpoint;
- a C++ ZNVM parser and optional CUDA tiny-cuda-nn decoder;
- per-leaf device decode and a NanoVDB device-grid builder;
- CPU NanoVDB conversion and OpenVDB -> ZNVDS -> NanoVDB round-trip tests;
- headless Zeno graph-node test sources and Colab notebooks.

The existing checkpoint is `.znvm`, not `.avdb`. The current design should not rename or replace it until a new format has a tested reader, writer, migration strategy, and compatibility fixtures.

## 3. Fidelity to the NeuralVDB paper

The reference is Kim, Lee and Museth, *NeuralVDB: High-resolution Sparse Volume Representation using Hierarchical Neural Networks*, ACM TOG 43(2), 2024, DOI 10.1145/3641817.

The paper's important architectural ideas are more specific than simply using a HashGrid:
1. Preserve the upper VDB hierarchy explicitly.
2. At the next lower tree level, use a classifier to distinguish child nodes, active tiles and inactive tiles; use a regressor for active tile values.
3. At leaf level, use a binary active-mask classifier and a voxel-value regressor.
4. Partition the volume into spatial domains with overlapping halos and dedicated experts; the paper describes domain spans in the 512–2048 index-space range and an 8-voxel halo in its examples.
5. Store explicit corrections for classifier false positives and use warm-start from previous frames to accelerate animated-volume compression and improve temporal coherence.

The current Zeno prototype is a valid hybrid starting point, but it is not the complete hierarchy above:
- it uses 128-voxel domains by default;
- its leaf occupancy classifier and scalar regressor are per-domain;
- active internal tiles remain explicit;
- it does not yet learn the level-1 ternary child/tile/inactive classifier or level-1 tile-value regressor;
- it stores exact boundary samples rather than implementing the paper's overlapping expert blending;
- sequential temporal warm-start is not implemented;
- the trainer currently uses BCE for occupancy and MSE for scalar regression; gradient loss and importance sampling are not implemented.

These gaps are explicit work items, not claims that the current prototype already matches the paper.

## 4. Library policy

| Component | Role | Integration policy |
|---|---|---|
| OpenVDB | Editable simulation/source grid | Keep as source of truth; use the fork's pinned revision |
| NanoVDB | Read-only sparse query/render representation | Reuse the matching pinned headers; keep incompatible header trees isolated |
| tiny-cuda-nn | HashGrid/MLP backend | Optional offline trainer and optional CUDA runtime; pin exact commit and preserve license |
| ƒVDB | GPU sparse data structures and PyTorch workflows | Evaluate only as an offline/prototyping adapter; do not add it to Zeno runtime until ABI, CUDA, driver and platform constraints are proven |
| NVIDIA Warp | Auxiliary GPU kernels | Optional; do not add unless a measured kernel gap justifies it |
| Zstandard | Lossless compression of topology/corrections/weights | Benchmark on actual ZNVM payload sections before adding a dependency |
| FlatBuffers | Possible future metadata schema | Not required for the current binary format; adopt only if schema evolution justifies it |
| pybind11 | Python/C++ interop | Not required for the offline file boundary; avoid a live Python dependency in viewport/render |

ƒVDB is a PyTorch/CUDA-oriented library. Its upstream installation matrix and GPU requirements must be checked against the exact pinned release before use; it is not a drop-in replacement for the C++ NanoVDB runtime.

## 5. Target AetherVDB data model

Do not conflate training interchange, model checkpoints and render caches.

- ZNVDS: source-grid training/interchange dataset.
- ZNVM: current neural checkpoint, retained for compatibility.
- Future AVDB: versioned production container, introduced only after the complete reader/writer and migration tests exist.
- NanoVDB: optional decoded/read-only output or cache, not the neural source file.

A future AVDB container should have:
- magic, format version, endianness and feature flags;
- grid type, class, background, voxel size and affine transform;
- explicit upper-level VDB topology and tile values;
- per-level model descriptors and per-domain bounds/halo;
- model backend identifier, exact backend revision, architecture and parameter precision;
- topology corrections, scalar/vector corrections and error tolerances;
- temporal predecessor identifier and warm-start metadata;
- section lengths, bounds checks and checksums;
- optional independently compressed sections (e.g. Zstandard), so random access does not require decompressing the whole file.

The reader must reject unsupported versions, non-finite parameters, duplicate/out-of-range corrections, invalid bounds, truncated sections and trailing garbage.

## 6. Implementation gates

### Gate A — recoverable baseline

Before new model work:
- retain `master` unchanged;
- keep all AetherVDB work on `zeno-master-clean-copy`;
- record the exact commit and submodule revisions;
- inspect and repair the current failing `zeno-node-runtime` CI job before extending the integration surface.

### Gate B — repeatable real-grid baseline

Run the existing independent VDB fixture and actual Zeno graph-node path. Validate:
- active voxel and tile topology;
- scalar values;
- grid name/class/background;
- affine transform;
- OpenVDB -> ZNVDS -> NanoVDB disk round-trip.

Keep CPU execution, CUDA compilation and real GPU execution as separate evidence categories.

### Gate C — neural fidelity and model metrics

On a real exported FloatGrid, compare:
- OpenVDB compressed baseline;
- NanoVDB baseline;
- current ZNVM;
- proposed hierarchical AetherVDB model.

Measure total bytes including topology, model parameters, corrections, metadata and runtime working memory. Report MAE/RMSE, maximum absolute error, occupancy precision/recall/IoU, correction counts, encoding/decoding time, random-query latency and VRAM.

Only add gradient-aware loss or importance sampling behind explicit configuration flags. Compare them against the current BCE/MSE baseline; do not assume they improve volume fidelity.

### Gate D — closer NeuralVDB hierarchy

Implement and test the missing level-1 ternary classifier and tile-value regressor while preserving explicit root/upper tree levels. Add level-0 leaf models, domain halos and a continuous expert blending rule. Keep exact correction records until tests prove the requested topology/error bounds.

### Gate E — animated sequences

Add a sequence manifest with stable domain identities. Warm-start only when grid transform, domain bounds, topology compatibility and model architecture match. New/changed domains must be initialized independently. Test temporal flicker and per-frame encode time against independent per-frame training.

### Gate F — production runtime and AVDB

Only after the above:
- stream selected domains to the CUDA decoder;
- bound model/cache residency and prefetch by measured VRAM;
- add Zeno graph nodes for encode/load/inspect;
- introduce AVDB with a strict reader/writer and backward-compatibility fixtures;
- benchmark actual viewport/render integration.

## 7. Acceptance rules

A gate is complete only when its tests and artifacts are available. A successful CPU test does not prove CUDA inference. CUDA compilation does not prove GPU execution. A synthetic fixture does not prove production-scene fidelity. Compression ratios are measurements, never hard-coded promises.

## References

- NeuralVDB paper: https://doi.org/10.1145/3641817
- NVIDIA research page: https://research.nvidia.com/labs/prl/publication/neuralvdb/
- tiny-cuda-nn: https://github.com/NVlabs/tiny-cuda-nn
- ƒVDB: https://github.com/openvdb/fvdb-core
- OpenVDB/NanoVDB: https://github.com/AcademySoftwareFoundation/openvdb
- Zstandard: https://github.com/facebook/zstd
- FlatBuffers: https://github.com/google/flatbuffers
