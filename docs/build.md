# Build and use Cubulate

Use CMake 3.20 or newer and a C++20 compiler. The smoke tests require Python 3.

## Build and install the CPU version

```sh
cmake -S . -B build -DCUBULATE_BUILD_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build --prefix ./build/install
./build/install/bin/cubulate --version
```

Set `-DCUBULATE_WARNINGS_AS_ERRORS=ON` for a strict build.

For existing checkouts, CMake reads the previous `NEXALLM_` options as
fallbacks during configuration. Use the `CUBULATE_` options for new builds.

## Enable CUDA

Install the CUDA Toolkit and an NVIDIA driver for your GPU. Choose a toolkit
that supports your target architecture. The following example builds for SM86.

```sh
cmake -S . -B build-cuda \
  -DCUBULATE_ENABLE_CUDA=ON \
  -DCUBULATE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --parallel
./build-cuda/cubulate cuda-info
ctest --test-dir build-cuda --output-on-failure
```

For SM61 hardware such as a Tesla P4, use CUDA 12 and set the architecture to
`61`. Quote a list such as `'75;86'` to target multiple architectures. With
multiple toolkits installed, select the compiler by passing its `nvcc` path to
`-DCMAKE_CUDA_COMPILER` on the first configure.

## Inspect a local model

```sh
./build/cubulate inspect models/model.gguf --json
./build/cubulate validate models/model.gguf --json
./build/cubulate plan models/model.gguf --json
```

## Check the local server

Start the server in one terminal.

```sh
./build/cubulate serve --host 127.0.0.1 --port 8080
```

From another terminal, check process health and list backend capabilities.

```sh
curl http://127.0.0.1:8080/healthz
curl http://127.0.0.1:8080/v1/capabilities
```

Run `cubulate --help` to see the available model and generation options.

## Run the llama.cpp benchmark harness

Pass the paths to your llama.cpp server executable and GGUF model.

```sh
python3 scripts/bench/llamacpp_server_harness.py \
  --server ../llama.cpp/build/bin/llama-server \
  --model models/model.gguf
```

Reports go under `artifacts/llamacpp/` by default. Use `--out-dir` to select a
specific directory.
