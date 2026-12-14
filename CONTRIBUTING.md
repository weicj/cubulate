# Contributing

## Development workflow

1. Configure a fresh build directory with CMake.
2. Build the host target and run the host test suite.
3. Run the relevant CUDA tests when changing CUDA code.
4. Keep generated binaries, model files, benchmark output, and local paths out
   of commits.
5. Describe hardware, compiler, CUDA version, model identity, and test commands
   when reporting performance or runtime behavior.

See the [build and usage guide](docs/build.md) for configure and test commands.

## Pull requests

Keep each change focused. Include tests for behavior changes and explain any
known platform limitations. Do not commit credentials, private endpoints,
local filesystem paths, or copied third-party model files.
