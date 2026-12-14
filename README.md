<img src="docs/cubulate.svg" alt="Cubulate cube made of square tiles" width="88" height="88">

# Cubulate

**A GGUF-first low-bit inference engine for CPU and CUDA.**

Cubulate inspects GGUF models, plans execution, and repacks supported quantized
weights into layouts used by its low-bit kernels. The name refers to arranging
data into regular blocks for computation.

The C++20 engine includes a CPU reference backend, an experimental low-bit
generation path on CPU and CUDA, and a local HTTP server with experimental
OpenAI-compatible generation. Model coverage and performance depend on the
execution path and hardware. [Architecture overview](docs/architecture.md)

## Quick start

Use CMake 3.20 or newer, a C++20 compiler, and Python 3 for the smoke tests.

```sh
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/cubulate --version
```

Inspect or validate a local GGUF model.

```sh
./build/cubulate inspect models/model.gguf --json
./build/cubulate validate models/model.gguf --json
```

For CUDA builds, installation, and the local HTTP server, see the
[build and usage guide](docs/build.md).

## Repository layout

- `include/cubulate/` contains shared C++ interfaces.
- `src/` contains GGUF loading, model planning, runtime, CPU and CUDA execution,
  and the HTTP server.
- `tests/` contains C++ contract tests and Python smoke tests.
- `scripts/bench/` contains benchmark harnesses.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md)
