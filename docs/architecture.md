# Architecture overview

Cubulate reads GGUF model metadata and tensor data, validates the model
structure, and lowers supported models into execution plans. The runtime
manages request state and KV-cache ownership while the selected backend
executes the plan.

- `gguf` reads model metadata and tensor data.
- `model` validates model structure and lowers it into execution contracts.
- `compute` exposes backend-neutral capabilities and host execution.
- `runtime` owns planning, scheduling, KV-cache ownership, execution results,
  and continuation state.
- `cuda` implements optional device kernels and CUDA session execution.
- `server` exposes the local HTTP serving surface.

The public headers under `include/cubulate/` define the contracts shared by these
layers. Tests exercise the contracts without requiring a particular workstation
or model download.
