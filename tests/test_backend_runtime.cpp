#include "cubulate/compute/backend_runtime.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void test_host_backend_contract() {
  auto backend = cubulate::compute::make_host_backend();
  expect(backend->kind() == cubulate::compute::BackendKind::cpu, "wrong host backend kind");
  auto wrapped_stream = backend->wrap_stream(0x1234U);
  expect(wrapped_stream->native_handle() == 0x1234U,
         "wrapped host stream did not preserve its external handle");
  auto event = backend->create_event();
  auto graph = backend->create_graph("reference_graph");
  expect(graph->executable(), "host graph should be executable");
  expect(graph->key() == "reference_graph", "host graph key changed");
  backend->begin_graph_capture(*graph, *wrapped_stream);
  backend->end_graph_capture(*graph, *wrapped_stream);
  backend->launch_graph(*graph, *wrapped_stream);

  cubulate::compute::BufferDesc desc;
  desc.bytes = 32;
  desc.memory_kind = cubulate::compute::MemoryKind::host_pageable;
  desc.zero_initialized = true;
  desc.debug_name = "runtime-contract";
  auto buffer = backend->allocate(desc);

  const std::array<std::uint8_t, 4> input{1, 2, 3, 4};
  backend->upload(*buffer, input.data(), input.size(), 4, *wrapped_stream);
  backend->fill(*buffer, 0x7f, cubulate::compute::BufferRange{0, 2}, *wrapped_stream);
  std::array<std::uint8_t, 4> output{};
  backend->download(*buffer, output.data(), output.size(), 4, *wrapped_stream);
  expect(output == input, "host upload/download round trip changed bytes");

  backend->record(*event, *wrapped_stream);
  expect(event->complete(), "host event was not completed");
  backend->wait(*event, *wrapped_stream);
  backend->synchronize(*wrapped_stream);

  auto copied = backend->allocate(desc);
  backend->copy(*copied, *buffer, cubulate::compute::BufferRange{4, 4}, 0, *wrapped_stream);
  std::array<std::uint8_t, 4> copied_output{};
  backend->download(*copied, copied_output.data(), copied_output.size(), 0, *wrapped_stream);
  expect(copied_output == input, "host copy changed bytes");
}

void test_bounds_are_rejected() {
  auto backend = cubulate::compute::make_host_backend();
  auto stream = backend->create_stream();
  cubulate::compute::BufferDesc desc;
  desc.bytes = 8;
  desc.memory_kind = cubulate::compute::MemoryKind::host_pageable;
  auto buffer = backend->allocate(desc);
  bool rejected = false;
  try {
    backend->fill(*buffer, 0, cubulate::compute::BufferRange{7, 2}, *stream);
  } catch (const std::exception&) {
    rejected = true;
  }
  expect(rejected, "host backend accepted an out-of-bounds fill");
}

}  // namespace

int main() {
  try {
    test_host_backend_contract();
    test_bounds_are_rejected();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "backend runtime test failed: " << error.what() << '\n';
    return 1;
  }
}
