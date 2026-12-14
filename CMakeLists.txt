cmake_minimum_required(VERSION 3.20)

project(Cubulate
  VERSION 0.0.605
  DESCRIPTION "GGUF-first low-bit inference engine foundation"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Import legacy cache settings once. Explicit Cubulate settings take precedence.
foreach(setting BUILD_TESTS ENABLE_CUDA CUDA_FAST_MATH WARNINGS_AS_ERRORS STRICT)
  if(DEFINED NEXALLM_${setting} AND NOT DEFINED CUBULATE_${setting})
    set(CUBULATE_${setting} "${NEXALLM_${setting}}" CACHE BOOL "Cubulate ${setting} setting")
  endif()
endforeach()
set(cubulate_cuda_architectures_default "86")
if(DEFINED NEXALLM_CUDA_ARCHITECTURES)
  set(cubulate_cuda_architectures_default "${NEXALLM_CUDA_ARCHITECTURES}")
endif()

option(CUBULATE_BUILD_TESTS "Build Cubulate tests" ON)
option(CUBULATE_ENABLE_CUDA "Build Cubulate CUDA backend" OFF)
option(CUBULATE_CUDA_FAST_MATH "Enable CUDA fast math for low-latency inference kernels" ON)
set(CUBULATE_CUDA_ARCHITECTURES "${cubulate_cuda_architectures_default}" CACHE STRING
    "CUDA architectures for Cubulate (override with 61 for P4 or a semicolon list for a fatbin)")
option(CUBULATE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(CUBULATE_STRICT "Compatibility alias for CUBULATE_WARNINGS_AS_ERRORS" OFF)

if(CUBULATE_STRICT)
  set(CUBULATE_WARNINGS_AS_ERRORS ON CACHE BOOL "Treat compiler warnings as errors" FORCE)
endif()

if(CUBULATE_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "${CUBULATE_CUDA_ARCHITECTURES}" CACHE STRING
        "CUDA architectures" FORCE)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

function(cubulate_target_warnings target)
  target_compile_options(${target}
    PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>)

  if(CUBULATE_WARNINGS_AS_ERRORS)
    target_compile_options(${target}
      PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Werror>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:--Werror=all-warnings>)
  endif()
endfunction()

add_library(cubulate_core
  src/compute/backend.cpp
  src/compute/kernel_registry.cpp
  src/compute/host_backend.cpp
  src/model/gguf_source_adapter.cpp
  src/model/model_lowering.cpp
  src/model/model_compatibility_view.cpp
  src/model/model_ir.cpp
  src/model/qwen35_adapter.cpp
  src/gguf/reader.cpp
  src/gguf/quantization.cpp
  src/tokenizer/encoder.cpp
  src/runtime/int8_execution.cpp
  src/runtime/quantization_contract.cpp
  src/runtime/benchmark_provenance.cpp
  src/runtime/prefill_plan.cpp
  src/runtime/attention_backend_registry.cpp
  src/runtime/model_execution_contract.cpp
  src/runtime/int8_repack_cache.cpp
  src/runtime/cuda_w6_precision_policy.cpp
  src/runtime/execution_plan.cpp
  src/runtime/execution_continuation.cpp
  src/runtime/execution_continuation_executor.cpp
  src/runtime/execution_dispatch.cpp
  src/runtime/execution_artifact.cpp
  src/runtime/execution_artifact_launcher.cpp
  src/runtime/execution_result.cpp
  src/runtime/cuda_session_request_state.cpp
  src/runtime/request_context_coordinator.cpp
  src/runtime/execution_coordinator.cpp
  src/runtime/execution_compiler.cpp
  src/runtime/graph_manager.cpp
  src/runtime/kv_cache_plan.cpp
  src/runtime/kv_block_allocator.cpp
  src/runtime/model_plan.cpp
  src/runtime/request_state.cpp
  src/runtime/request_scheduler.cpp
  src/runtime/tensor_catalog.cpp
  src/server/http_server.cpp)

target_include_directories(cubulate_core
  PUBLIC
    ${PROJECT_SOURCE_DIR}/include)

cubulate_target_warnings(cubulate_core)

if(CUBULATE_ENABLE_CUDA)
  add_library(cubulate_cuda
    src/compute/cuda_backend.cu
    src/cuda/activation.cu
    src/cuda/attention.cu
    src/cuda/dequant.cu
    src/cuda/linear.cu
    src/cuda/norm.cu
    src/cuda/qwen35_hybrid.cu
    src/cuda/softmax.cu
    src/cuda/shortconv.cu
    src/cuda/device.cu
    src/runtime/cuda_layer_block_runner.cpp
    src/runtime/cuda_layer_attention.cpp
    src/runtime/cuda_layer_attention_block.cpp
    src/runtime/cuda_layer_ffn.cpp
    src/runtime/cuda_int8_rowwise_weight.cpp
    src/runtime/cuda_int8_attention.cpp
    src/runtime/cuda_int8_ffn.cpp
    src/runtime/cuda_layer_ffn_block.cpp
    src/runtime/cuda_layer_norm.cpp
    src/runtime/cuda_layer_residual.cpp
    src/runtime/cuda_layer_shortconv.cpp
    src/runtime/cuda_layer_standard_block.cpp
    src/runtime/cuda_logits.cpp
    src/runtime/cuda_kv_cache.cpp
    src/runtime/cuda_paged_kv_arena.cpp
    src/runtime/cuda_session.cpp
    src/runtime/cuda_device_buffer_snapshot.cpp
    src/runtime/cuda_session_request_checkpoint.cpp
    src/runtime/cuda_batch_executor.cpp
    src/runtime/cuda_session_native_launcher.cpp
    src/runtime/cuda_session_decode.cpp
    src/runtime/cuda_execution_route.cpp
    src/runtime/cuda_mtp.cpp
    src/runtime/cuda_session_layer_block.cpp
    src/runtime/cuda_sequence_preflight.cpp
    src/runtime/cuda_model_loader.cpp
    src/runtime/weight_binding.cpp
    src/runtime/layer_execution_plan.cpp
    src/runtime/layer_shape_contract.cpp
    src/runtime/layer_workspace.cpp)

  target_include_directories(cubulate_cuda
    PUBLIC
      ${PROJECT_SOURCE_DIR}/include)

  target_compile_definitions(cubulate_cuda
    PUBLIC
      CUBULATE_ENABLE_CUDA
      CUDA_API_PER_THREAD_DEFAULT_STREAM)

  target_compile_options(cubulate_cuda
    PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--default-stream per-thread>)

  if(CUBULATE_CUDA_FAST_MATH)
    target_compile_options(cubulate_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
    # Keep the score/quantization contract reproducible while allowing fast
    # transcendental math in recurrent and projection kernels.
    set_source_files_properties(src/cuda/attention.cu src/cuda/activation.cu src/cuda/linear.cu
      PROPERTIES
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>")
  endif()

  target_link_libraries(cubulate_cuda
    PUBLIC
      cubulate_core
      CUDA::cudart
      CUDA::cublas)

  set_target_properties(cubulate_cuda
    PROPERTIES
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED ON
      CUDA_EXTENSIONS OFF)
endif()

add_executable(cubulate
  src/cli/main.cpp)

target_link_libraries(cubulate
  PRIVATE
    cubulate_core)

if(CUBULATE_ENABLE_CUDA)
  target_link_libraries(cubulate
    PRIVATE
      cubulate_cuda)
endif()

cubulate_target_warnings(cubulate)

add_executable(cubulate_write_fixture
  tests/write_minimal_gguf.cpp)

target_link_libraries(cubulate_write_fixture
  PRIVATE
    cubulate_core)

cubulate_target_warnings(cubulate_write_fixture)

if(CUBULATE_BUILD_TESTS)
  enable_testing()

  add_executable(cubulate_tests
    tests/test_gguf_reader.cpp
    tests/test_tokenizer_encoder.cpp)

  target_link_libraries(cubulate_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_tests)

  add_executable(cubulate_int8_execution_tests
    tests/test_int8_execution.cpp)

  target_link_libraries(cubulate_int8_execution_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_int8_execution_tests)

  add_executable(cubulate_quantization_contract_tests
    tests/test_quantization_contract.cpp)

  target_link_libraries(cubulate_quantization_contract_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_quantization_contract_tests)

  add_executable(cubulate_benchmark_provenance_tests
    tests/test_benchmark_provenance.cpp)

  target_link_libraries(cubulate_benchmark_provenance_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_benchmark_provenance_tests)

  add_executable(cubulate_prefill_plan_tests
    tests/test_prefill_plan.cpp)

  target_link_libraries(cubulate_prefill_plan_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_prefill_plan_tests)

  add_executable(cubulate_execution_plan_tests
    tests/test_execution_plan.cpp)

  target_link_libraries(cubulate_execution_plan_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_execution_plan_tests)

  add_executable(cubulate_execution_compiler_tests
    tests/test_execution_compiler.cpp)

  target_link_libraries(cubulate_execution_compiler_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_execution_compiler_tests)

  add_executable(cubulate_model_execution_contract_tests
    tests/test_model_execution_contract.cpp)

  target_link_libraries(cubulate_model_execution_contract_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_model_execution_contract_tests)

  add_executable(cubulate_execution_dispatch_tests
    tests/test_execution_dispatch.cpp)

  target_link_libraries(cubulate_execution_dispatch_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_execution_dispatch_tests)

  add_executable(cubulate_execution_result_tests
    tests/test_execution_result.cpp)

  target_link_libraries(cubulate_execution_result_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_execution_result_tests)

  add_executable(cubulate_execution_continuation_tests
    tests/test_execution_continuation.cpp)

  target_link_libraries(cubulate_execution_continuation_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_execution_continuation_tests)

  add_executable(cubulate_execution_continuation_executor_tests
    tests/test_execution_continuation_executor.cpp)

  target_link_libraries(cubulate_execution_continuation_executor_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_execution_continuation_executor_tests)

  add_executable(cubulate_cuda_session_request_state_tests
    tests/test_cuda_session_request_state.cpp)

  target_link_libraries(cubulate_cuda_session_request_state_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_cuda_session_request_state_tests)

  add_executable(cubulate_request_context_coordinator_tests
    tests/test_request_context_coordinator.cpp)

  target_link_libraries(cubulate_request_context_coordinator_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_request_context_coordinator_tests)

  add_executable(cubulate_execution_coordinator_tests
    tests/test_execution_coordinator.cpp)

  target_link_libraries(cubulate_execution_coordinator_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_execution_coordinator_tests)

  add_executable(cubulate_kv_block_allocator_tests
    tests/test_kv_block_allocator.cpp)

  target_link_libraries(cubulate_kv_block_allocator_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_kv_block_allocator_tests)

  add_executable(cubulate_model_ir_tests
    tests/test_model_ir.cpp)

  target_link_libraries(cubulate_model_ir_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_model_ir_tests)

  add_executable(cubulate_model_compatibility_view_tests
    tests/test_model_compatibility_view.cpp)

  target_link_libraries(cubulate_model_compatibility_view_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_model_compatibility_view_tests)

  add_executable(cubulate_backend_contract_tests
    tests/test_backend_contract.cpp)

  target_link_libraries(cubulate_backend_contract_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_backend_contract_tests)

  add_executable(cubulate_backend_runtime_tests
    tests/test_backend_runtime.cpp)

  target_link_libraries(cubulate_backend_runtime_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_backend_runtime_tests)

  add_executable(cubulate_cuda_native_batch_launcher_contract_tests
    tests/test_cuda_native_batch_launcher.cpp)

  target_link_libraries(cubulate_cuda_native_batch_launcher_contract_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_cuda_native_batch_launcher_contract_tests)

  add_executable(cubulate_graph_manager_tests
    tests/test_graph_manager.cpp)

  target_link_libraries(cubulate_graph_manager_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_graph_manager_tests)

  add_executable(cubulate_request_state_tests
    tests/test_request_state.cpp)

  target_link_libraries(cubulate_request_state_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_request_state_tests)

  add_executable(cubulate_request_scheduler_tests
    tests/test_request_scheduler.cpp)

  target_link_libraries(cubulate_request_scheduler_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_request_scheduler_tests)

  add_executable(cubulate_kernel_registry_tests
    tests/test_kernel_registry.cpp)

  target_link_libraries(cubulate_kernel_registry_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_kernel_registry_tests)

  add_executable(cubulate_device_contract_tests
    tests/test_device_contract.cpp)

  target_link_libraries(cubulate_device_contract_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_device_contract_tests)

  add_executable(cubulate_attention_backend_registry_tests
    tests/test_attention_backend_registry.cpp)

  target_link_libraries(cubulate_attention_backend_registry_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_attention_backend_registry_tests)

  add_executable(cubulate_qwen35_adapter_tests
    tests/test_qwen35_adapter.cpp)

  target_link_libraries(cubulate_qwen35_adapter_tests
    PRIVATE
      cubulate_core)

  cubulate_target_warnings(cubulate_qwen35_adapter_tests)

  if(CUBULATE_ENABLE_CUDA)
    set(CUBULATE_CUDA_TEST_TARGETS
      cubulate_cuda_backend_runtime_tests:test_cuda_backend_runtime.cpp
      cubulate_cuda_graph_manager_tests:test_cuda_graph_manager.cpp
      cubulate_cuda_execution_route_tests:test_cuda_execution_route.cpp
      cubulate_cuda_tests:test_cuda_smoke.cpp
      cubulate_cuda_buffer_tests:test_cuda_buffer.cpp
      cubulate_cuda_dequant_tests:test_cuda_dequant.cpp
      cubulate_cuda_kv_cache_tests:test_cuda_kv_cache.cpp
      cubulate_cuda_paged_kv_arena_tests:test_cuda_paged_kv_arena.cpp
      cubulate_cuda_linear_tests:test_cuda_linear.cpp
      cubulate_cuda_logits_tests:test_cuda_logits.cpp
      cubulate_cuda_layer_attention_tests:test_cuda_layer_attention.cpp
      cubulate_cuda_layer_attention_block_tests:test_cuda_layer_attention_block.cpp
      cubulate_cuda_layer_ffn_tests:test_cuda_layer_ffn.cpp
      cubulate_cuda_int8_attention_tests:test_cuda_int8_attention.cpp
      cubulate_cuda_int8_ffn_tests:test_cuda_int8_ffn.cpp
      cubulate_cuda_layer_ffn_block_tests:test_cuda_layer_ffn_block.cpp
      cubulate_cuda_layer_standard_block_tests:test_cuda_layer_standard_block.cpp
      cubulate_cuda_layer_block_runner_tests:test_cuda_layer_block_runner.cpp
      cubulate_cuda_session_layer_block_tests:test_cuda_session_layer_block.cpp
      cubulate_cuda_session_continuation_contract_tests:test_cuda_session_continuation_contract.cpp
      cubulate_cuda_batch_executor_contract_tests:test_cuda_batch_executor.cpp
      cubulate_cuda_session_native_launcher_contract_tests:test_cuda_session_native_launcher.cpp
      cubulate_cuda_session_native_launcher_integration_tests:test_cuda_session_native_launcher_integration.cpp
      cubulate_cuda_sequence_preflight_tests:test_cuda_sequence_preflight.cpp
      cubulate_cuda_layer_norm_tests:test_cuda_layer_norm.cpp
      cubulate_cuda_layer_residual_tests:test_cuda_layer_residual.cpp
      cubulate_cuda_layer_shortconv_tests:test_cuda_layer_shortconv.cpp
      cubulate_cuda_norm_tests:test_cuda_norm.cpp
      cubulate_cuda_qwen35_hybrid_tests:test_cuda_qwen35_hybrid.cpp
      cubulate_cuda_activation_tests:test_cuda_activation.cpp
      cubulate_cuda_attention_tests:test_cuda_attention.cpp
      cubulate_cuda_softmax_tests:test_cuda_softmax.cpp
      cubulate_cuda_shortconv_tests:test_cuda_shortconv.cpp)

    foreach(test_spec IN LISTS CUBULATE_CUDA_TEST_TARGETS)
      string(REPLACE ":" ";" test_parts "${test_spec}")
      list(GET test_parts 0 test_target)
      list(GET test_parts 1 test_source)
      add_executable(${test_target}
        tests/${test_source})
      target_link_libraries(${test_target}
        PRIVATE
          cubulate_cuda)
      cubulate_target_warnings(${test_target})
    endforeach()
  endif()

  set(CUBULATE_CLI_FIXTURE "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cli_fixture.gguf")

  add_test(NAME cubulate_tests COMMAND cubulate_tests)
  add_test(NAME cubulate_int8_execution_tests COMMAND cubulate_int8_execution_tests)
  add_test(NAME cubulate_quantization_contract_tests COMMAND cubulate_quantization_contract_tests)
  add_test(NAME cubulate_benchmark_provenance_tests COMMAND cubulate_benchmark_provenance_tests)
  add_test(NAME cubulate_prefill_plan_tests COMMAND cubulate_prefill_plan_tests)
  add_test(NAME cubulate_backend_contract_tests COMMAND cubulate_backend_contract_tests)
  add_test(NAME cubulate_backend_runtime_tests COMMAND cubulate_backend_runtime_tests)
  add_test(NAME cubulate_cuda_native_batch_launcher_contract_tests
           COMMAND cubulate_cuda_native_batch_launcher_contract_tests)
  add_test(NAME cubulate_graph_manager_tests COMMAND cubulate_graph_manager_tests)
  add_test(NAME cubulate_request_state_tests COMMAND cubulate_request_state_tests)
  add_test(NAME cubulate_request_scheduler_tests COMMAND cubulate_request_scheduler_tests)
  add_test(NAME cubulate_kernel_registry_tests COMMAND cubulate_kernel_registry_tests)
  add_test(NAME cubulate_device_contract_tests COMMAND cubulate_device_contract_tests)
  add_test(NAME cubulate_attention_backend_registry_tests
           COMMAND cubulate_attention_backend_registry_tests)
  add_test(NAME cubulate_execution_plan_tests COMMAND cubulate_execution_plan_tests)
  add_test(NAME cubulate_execution_compiler_tests COMMAND cubulate_execution_compiler_tests)
  add_test(NAME cubulate_model_execution_contract_tests
           COMMAND cubulate_model_execution_contract_tests)
  add_test(NAME cubulate_execution_dispatch_tests COMMAND cubulate_execution_dispatch_tests)
  add_test(NAME cubulate_execution_result_tests COMMAND cubulate_execution_result_tests)
  add_test(NAME cubulate_execution_continuation_tests COMMAND cubulate_execution_continuation_tests)
  add_test(NAME cubulate_execution_continuation_executor_tests
           COMMAND cubulate_execution_continuation_executor_tests)
  add_test(NAME cubulate_cuda_session_request_state_tests
           COMMAND cubulate_cuda_session_request_state_tests)
  add_test(NAME cubulate_request_context_coordinator_tests
           COMMAND cubulate_request_context_coordinator_tests)
  add_test(NAME cubulate_execution_coordinator_tests COMMAND cubulate_execution_coordinator_tests)
  add_test(NAME cubulate_kv_block_allocator_tests COMMAND cubulate_kv_block_allocator_tests)
  add_test(NAME cubulate_model_ir_tests COMMAND cubulate_model_ir_tests)
  add_test(NAME cubulate_model_compatibility_view_tests COMMAND cubulate_model_compatibility_view_tests)
  add_test(NAME cubulate_qwen35_adapter_tests COMMAND cubulate_qwen35_adapter_tests)
  add_test(NAME cubulate_cli_version COMMAND cubulate --version)
  add_test(
    NAME cubulate_cli_version_contract
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/version_contract_smoke.py"
            "$<TARGET_FILE:cubulate>" "${PROJECT_SOURCE_DIR}/CMakeLists.txt"
            "${PROJECT_SOURCE_DIR}/include/cubulate/version.hpp")
  add_test(
    NAME cubulate_cli_inspect_json
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && $<TARGET_FILE:cubulate> inspect '${CUBULATE_CLI_FIXTURE}' --json --metadata-limit 4 --tensor-limit 2")
  add_test(
    NAME cubulate_cli_validate_json
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && $<TARGET_FILE:cubulate> validate '${CUBULATE_CLI_FIXTURE}' --json")
  add_test(
    NAME cubulate_cli_plan_json
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && $<TARGET_FILE:cubulate> plan '${CUBULATE_CLI_FIXTURE}' --gpu-budget-bytes 4096 --json --tensor-limit 2")
  add_test(
    NAME cubulate_cli_tensor_catalog_json
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/tensor_catalog_smoke.py" "$<TARGET_FILE:cubulate_write_fixture>" "$<TARGET_FILE:cubulate>" "${CUBULATE_CLI_FIXTURE}")
  add_test(
    NAME cubulate_cli_quant_contract_json
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/quant_contract_smoke.py" "$<TARGET_FILE:cubulate_write_fixture>" "$<TARGET_FILE:cubulate>" "${CUBULATE_CLI_FIXTURE}")
  add_test(
    NAME cubulate_cli_int8_repack_plan_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_repack_plan_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_repack_plan_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_repack_cache_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_repack_cache_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_repack_cache_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_repack_cache_execute_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_repack_cache_execute_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_repack_cache_execute_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_repack_cache_contract_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_repack_cache_contract_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_repack_cache_contract_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_repack_cache_build_cpu_int8_preview_tensors_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_repack_cache_build_cpu_int8_preview_tensors_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_repack_cache_build_cpu_int8_preview_tensors_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_repack_cache_build_cuda_session_tensors_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_repack_cache_build_cuda_session_tensors_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_repack_cache_build_cuda_session_tensors_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_embedding_logits_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_embedding_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_embedding_logits_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_embedding_logits_auto_cache_path_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_embedding_logits_auto_cache_path_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_embedding_logits_auto_cache_path_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_embedding_logits_default_auto_attach_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_embedding_logits_default_auto_attach_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_embedding_logits_default_auto_attach_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_embedding_logits_default_auto_attach_stale_cache_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_embedding_logits_default_auto_attach_stale_cache_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_embedding_logits_default_auto_attach_stale_cache_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_embedding_logits_require_no_execution_gguf_read_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_embedding_logits_require_no_execution_gguf_read_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_embedding_logits_require_no_execution_gguf_read_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_embedding_logits_autocache_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_embedding_logits_autocache_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_embedding_logits_autocache_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_session_token_ffn_logits_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_session_token_ffn_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_session_token_ffn_logits_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_session_token_standard_block_logits_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_session_token_standard_block_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_session_token_standard_block_logits_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_prefill_standard_block_logits_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_prefill_standard_block_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_prefill_standard_block_logits_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_decode_standard_block_logits_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_decode_standard_block_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_decode_standard_block_logits_fixture.gguf")
  add_test(
    NAME cubulate_cli_int8_session_greedy_decode_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/int8_session_greedy_decode_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_session_greedy_decode_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_sampling_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_sampling_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_sampling_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_autocache_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_autocache_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_autocache_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_autocache_targeted_build_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_autocache_targeted_build_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_autocache_targeted_build_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_autocache_expand_targeted_cache_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_autocache_expand_targeted_cache_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_autocache_expand_targeted_cache_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_autocache_rebuild_incompatible_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_autocache_rebuild_incompatible_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_autocache_rebuild_incompatible_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_require_no_execution_gguf_read_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_require_no_execution_gguf_read_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_require_no_execution_gguf_read_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_partial_cache_diagnostics_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_partial_cache_diagnostics_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_partial_cache_diagnostics_fixture.gguf")
  add_test(
    NAME cubulate_cli_cubulate_cpu_int8_preview_bench_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cubulate_cpu_int8_preview_bench_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_bench.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cpu_int8_preview_bench_fixture.gguf")
  add_test(
    NAME cubulate_cli_cubulate_cpu_int8_preview_scoreboard_matrix_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cubulate_cpu_int8_preview_scoreboard_matrix_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_scoreboard_matrix.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cpu_int8_preview_scoreboard_matrix_fixture.gguf" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_bench.py")
  add_test(
    NAME cubulate_cli_cubulate_cpu_int8_preview_campaign_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cubulate_cpu_int8_preview_campaign_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_campaign.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_scoreboard_matrix.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cpu_int8_preview_campaign_fixture.gguf" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_bench.py")
  add_test(
    NAME cubulate_cli_cubulate_cpu_int8_preview_campaign_preset_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cubulate_cpu_int8_preview_campaign_preset_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_campaign_preset.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_campaign.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_scoreboard_matrix.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cpu_int8_preview_campaign_preset_fixture.gguf" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cpu_int8_preview_bench.py")
  add_test(
    NAME cubulate_cli_llamacpp_server_harness_prompt_input_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/llamacpp_server_harness_prompt_input_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/llamacpp_server_harness.py")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_multilayer_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_multilayer_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_multilayer_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_qwen35_full_attention_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_qwen35_full_attention_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_qwen35_full_attention_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_qwen35_hybrid_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_qwen35_hybrid_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_qwen35_hybrid_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_qwen35_mixed_multilayer_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_qwen35_mixed_multilayer_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_no_reference_parity_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_no_reference_parity_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_no_reference_parity_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_auto_cache_path_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_auto_cache_path_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_auto_cache_path_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_implicit_auto_cache_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_implicit_auto_cache_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_implicit_auto_cache_fixture.gguf")
  add_test(
    NAME cubulate_cli_run_cpu_int8_preview_default_auto_attach_smoke
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cpu_int8_preview_default_auto_attach_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cpu_int8_preview_default_auto_attach_fixture.gguf")
  add_test(
    NAME cubulate_cli_kv_plan_json
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/kv_plan_smoke.py" "$<TARGET_FILE:cubulate_write_fixture>" "$<TARGET_FILE:cubulate>" "${CUBULATE_CLI_FIXTURE}")
  add_test(
    NAME cubulate_cli_bench_repeat
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && $<TARGET_FILE:cubulate> bench '${CUBULATE_CLI_FIXTURE}' --repeat 2")
  add_test(
    NAME cubulate_cli_tokenizer_info_json
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && $<TARGET_FILE:cubulate> tokenizer-info '${CUBULATE_CLI_FIXTURE}' --json")
  add_test(
    NAME cubulate_cli_serve_health
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}'")
  add_test(
    NAME cubulate_cli_serve_experimental_openai_generation_policy
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --experimental-openai-generation-policy")
  add_test(
    NAME cubulate_cli_serve_openai_generation_policy_shadow
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --openai-generation-policy shadow")
  add_test(
    NAME cubulate_cli_serve_chat_renderer_qwen_metadata
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --test-chat-template-family qwen_chatml")
  add_test(
    NAME cubulate_cli_serve_chat_renderer_gemma_metadata
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --test-chat-template-family gemma_turns")
  add_test(
    NAME cubulate_cli_serve_tensor_catalog_cpu
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --runtime-tensor-catalog cpu")
  add_test(
    NAME cubulate_cli_serve_quant_contract_cpu
    COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --runtime-quant-contract cpu")
  add_test(
    NAME cubulate_cli_run_encode_contract
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_contract_smoke.py" "$<TARGET_FILE:cubulate_write_fixture>" "$<TARGET_FILE:cubulate>" "${CUBULATE_CLI_FIXTURE}")
  add_test(
    NAME cubulate_cli_public_200_receipt_artifact
    COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/public_200_receipt_artifact_smoke.py" "$<TARGET_FILE:cubulate>")

  if(CUBULATE_ENABLE_CUDA)
    foreach(test_spec IN LISTS CUBULATE_CUDA_TEST_TARGETS)
      string(REPLACE ":" ";" test_parts "${test_spec}")
      list(GET test_parts 0 test_target)
      add_test(NAME ${test_target} COMMAND ${test_target})
    endforeach()

    add_test(NAME cubulate_cli_cuda_info COMMAND cubulate cuda-info --smoke --elements 1048576)
    add_test(NAME cubulate_cli_cuda_bench COMMAND cubulate cuda-bench --bytes 16777216 --repeat 3)
    add_test(NAME cubulate_cli_cuda_bench_pinned COMMAND cubulate cuda-bench --bytes 16777216 --repeat 3 --pinned)
    add_test(
      NAME cubulate_cli_cuda_attention_int8_bench_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_attention_int8_bench_smoke.py" "$<TARGET_FILE:cubulate>")
    add_test(NAME cubulate_cli_cuda_rmsnorm_smoke COMMAND cubulate cuda-rmsnorm-smoke --width 1024 --epsilon 0.00001)
    add_test(NAME cubulate_cli_cuda_silu_gate_smoke COMMAND cubulate cuda-silu-gate-smoke --width 4608)
    add_test(NAME cubulate_cli_cuda_add_smoke COMMAND cubulate cuda-add-smoke --width 1024)
    add_test(
      NAME cubulate_cli_cuda_rmsnorm_resident_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_rmsnorm_resident_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_rmsnorm_resident_fixture.gguf" --gpu-budget-bytes 128 --staging-bytes 32 --tensor-limit 2 --pinned)
    add_test(
      NAME cubulate_cli_cuda_upload_fixture
      COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && $<TARGET_FILE:cubulate> cuda-upload '${CUBULATE_CLI_FIXTURE}' --tensor-limit 2 --bytes-limit 1024 --pinned")
    add_test(
      NAME cubulate_cli_cuda_dequant_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_dequant_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_k_quant_dequant_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_linear_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_linear_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_k_quant_linear_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_int8_rowwise_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_int8_rowwise_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_rowwise_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_int8_embedding_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_int8_embedding_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_embedding_logits_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_int8_attention_qkv_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_int8_attention_qkv_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_attention_qkv_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_int8_ffn_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_int8_ffn_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_ffn_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_int8_session_token_ffn_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_int8_session_token_ffn_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_int8_session_token_ffn_logits_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 12288 --staging-bytes 512 --tensor-limit 6 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_token_standard_block_int8_ffn_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_session_token_standard_block_int8_ffn_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_standard_block_int8_ffn_logits_fixture.gguf" --prompt hello --context-length 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_prefill_standard_block_int8_ffn_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_session_prefill_standard_block_int8_ffn_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_prefill_standard_block_int8_ffn_logits_fixture.gguf" --prompt hello --context-length 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_embedding_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_embedding_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_k_quant_embedding_logits_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_load_fixture
      COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && $<TARGET_FILE:cubulate> cuda-load '${CUBULATE_CLI_FIXTURE}' --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 2 --pinned")
    add_test(
      NAME cubulate_cli_cuda_kv_alloc_fixture
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/kv_cache_alloc_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cuda_kv_alloc_runtime_fixture.gguf" --write-standard-block-fixture --context-length 128 --bytes-per-element 2 --expect-architecture lfm2 --expect-layer-count 1 --expect-context-length 128 --expect-model-context-length 4096 --expect-bytes-per-element 2 --expect-kv-head-count-total 2 --expect-key-bytes-total 2048 --expect-value-bytes-total 2048 --expect-kv-bytes-total 4096 --expect-layer-entry-count 1)
    add_test(
      NAME cubulate_cli_qwen35_cuda_kv_alloc_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/qwen35_cuda_kv_alloc_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_qwen35_cuda_kv_alloc_fixture.gguf")
    add_test(
      NAME cubulate_cli_qwen35_cuda_session_greedy_decode_mixed_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/qwen35_cuda_session_greedy_decode_mixed_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_qwen35_cuda_session_greedy_decode_mixed_fixture.gguf")
    add_test(
      NAME cubulate_cli_qwen35_cuda_session_greedy_decode_fast_timing_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/qwen35_cuda_session_greedy_decode_fast_timing_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_qwen35_cuda_session_greedy_decode_fast_timing_fixture.gguf")
    add_test(
      NAME cubulate_cli_qwen35_cuda_sequence_preflight_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/qwen35_cuda_sequence_preflight_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_qwen35_cuda_sequence_preflight_fixture.gguf" --gpu-budget-bytes 262144 --staging-bytes 4096 --pinned)
    add_test(
      NAME cubulate_cli_cuda_session_prepare_fixture
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_prepare_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_prepare_runtime_fixture.gguf" --write-standard-block-fixture --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 11 --pinned --add-bos --add-eos --expect-resident-tensor-count 11 --expect-uploaded-bytes-total 6772 --expect-kv-layer-count 1 --expect-kv-bytes-total 4096 --expect-catalog-tensor-count 11 --expect-bound-weight-count 11)
    add_test(
      NAME cubulate_cli_cuda_session_prepare_cache_fixture
      COMMAND /bin/sh -c "rm -f '${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_prepare_runtime_cache_fixture.nxi8' && python3 '${PROJECT_SOURCE_DIR}/tests/session_prepare_smoke.py' '$<TARGET_FILE:cubulate>' '${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_prepare_runtime_cache_fixture.gguf' --write-standard-block-fixture --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 11 --pinned --add-bos --add-eos --expect-resident-tensor-count 11 --expect-uploaded-bytes-total 6772 --expect-kv-layer-count 1 --expect-kv-bytes-total 4096 --expect-catalog-tensor-count 11 --expect-bound-weight-count 11 --int8-repack-cache '${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_prepare_runtime_cache_fixture.nxi8' --int8-repack-cache-create-if-missing --cuda-session-tensors --layer-start 0 --layer-count 1")
    add_test(
      NAME cubulate_cli_cuda_session_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_logits_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 4096 --staging-bytes 1024 --tensor-limit 2 --pinned --add-bos --add-eos --prompt-token-index 1 --logits-limit 4)
    add_test(
      NAME cubulate_cli_cuda_session_ffn_block_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_ffn_block_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_ffn_block_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 4 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_token_ffn_block_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_token_ffn_block_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_ffn_block_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 5 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_token_ffn_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_token_ffn_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_ffn_logits_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 12288 --staging-bytes 512 --tensor-limit 6 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_token_standard_block_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_token_standard_block_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_standard_block_logits_fixture.gguf" --prompt hello --context-length 4 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_greedy_decode_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_greedy_decode_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_greedy_decode_fixture.gguf")
    add_test(
      NAME cubulate_cli_run_cuda_session_greedy_decode_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/run_cuda_session_greedy_decode_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_run_cuda_session_greedy_decode_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_session_greedy_decode_int8_ffn_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_session_greedy_decode_int8_ffn_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_greedy_decode_int8_ffn_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_session_int8_kv_attention_graph_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_session_int8_kv_attention_graph_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_int8_kv_attention_graph_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_session_w6_prewarm_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_session_w6_prewarm_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_w6_prewarm_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_session_w6_policy_manifest_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_session_w6_policy_manifest_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_w6_policy_manifest_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_session_w4_w6_profile_bench_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_session_w4_w6_profile_bench_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_bench.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_w4_w6_profile_bench_fixture.gguf")
    add_test(
      NAME cubulate_cli_cuda_session_prewarm_range_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cuda_session_prewarm_range_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_prewarm_range_fixture.gguf")
    add_test(
      NAME cubulate_cli_cubulate_cuda_session_int8_bench_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cubulate_cuda_session_int8_bench_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_bench.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cuda_session_int8_bench_fixture.gguf")
    add_test(
      NAME cubulate_cli_cubulate_cuda_session_90hx_profile_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cubulate_cuda_session_90hx_profile_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_90hx_profile.py" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cuda_session_90hx_profile_fixture")
    add_test(
      NAME cubulate_cli_cubulate_cuda_session_int8_scoreboard_matrix_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cubulate_cuda_session_int8_scoreboard_matrix_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_scoreboard_matrix.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cuda_session_int8_matrix_fixture.gguf" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_bench.py")
    add_test(
      NAME cubulate_cli_cubulate_cuda_session_int8_campaign_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cubulate_cuda_session_int8_campaign_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_campaign.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_scoreboard_matrix.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cuda_session_int8_campaign_fixture.gguf" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_bench.py")
    add_test(
      NAME cubulate_cli_cubulate_cuda_session_int8_campaign_preset_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/cubulate_cuda_session_int8_campaign_preset_smoke.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_campaign_preset.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_campaign.py" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_scoreboard_matrix.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_cuda_session_int8_campaign_preset_fixture.gguf" "${PROJECT_SOURCE_DIR}/scripts/bench/cubulate_cuda_session_int8_bench.py")
    add_test(
      NAME cubulate_cli_cuda_session_token_shortconv_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_token_shortconv_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_shortconv_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 24576 --staging-bytes 512 --tensor-limit 4 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_token_shortconv_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_token_shortconv_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_shortconv_logits_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 32768 --staging-bytes 512 --tensor-limit 5 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_token_shortconv_ffn_logits_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_token_shortconv_ffn_logits_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_shortconv_ffn_logits_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 9 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_token_layer_pipeline_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_token_layer_pipeline_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_layer_pipeline_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 9 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_token_layer_sequence_pipeline_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_token_layer_sequence_pipeline_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_layer_sequence_pipeline_fixture.gguf" --prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 131072 --staging-bytes 512 --tensor-limit 16 --pinned --add-bos --add-eos)
    add_test(
      NAME cubulate_cli_cuda_session_token_layer_sequence_preflight_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/session_token_layer_sequence_preflight_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_layer_sequence_preflight_fixture.gguf" --gpu-budget-bytes 131072 --staging-bytes 512 --tensor-limit 24 --pinned)
    add_test(
      NAME cubulate_cli_runtime_load_smoke
      COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/runtime_load_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 2 --pinned")
    add_test(
      NAME cubulate_cli_weight_bindings_smoke
      COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/weight_bindings_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 2 --pinned")
    add_test(
      NAME cubulate_cli_cuda_layer_plan_smoke
      COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/layer_plan_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 2 --pinned --layer 0")
    add_test(
      NAME cubulate_cli_cuda_layer_shapes_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_shapes_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_shapes_fixture.gguf" --gpu-budget-bytes 65536 --staging-bytes 4096 --tensor-limit 64 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_workspace_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_workspace_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_workspace_fixture.gguf" --gpu-budget-bytes 65536 --staging-bytes 4096 --tensor-limit 64 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_rmsnorm_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_rmsnorm_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_rmsnorm_fixture.gguf" --gpu-budget-bytes 128 --staging-bytes 32 --tensor-limit 3 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_ffn_fuse_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_ffn_fuse_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_ffn_fuse_fixture.gguf" --gpu-budget-bytes 65536 --staging-bytes 4096 --tensor-limit 64 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_ffn_proj_fuse_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_ffn_proj_fuse_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_ffn_proj_fuse_fixture.gguf" --gpu-budget-bytes 4096 --staging-bytes 512 --tensor-limit 3 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_ffn_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_ffn_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_ffn_fixture.gguf" --gpu-budget-bytes 4096 --staging-bytes 512 --tensor-limit 3 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_attention_qkv_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_attention_qkv_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_attention_qkv_fixture.gguf" --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 7 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_attention_scores_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_attention_scores_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_attention_scores_fixture.gguf" --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 7 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_attention_kv_write_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_attention_kv_write_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_attention_kv_write_fixture.gguf" --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 7 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_attention_kcache_scores_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_attention_kcache_scores_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_attention_kcache_scores_fixture.gguf" --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 7 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_attention_values_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_attention_values_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_attention_values_fixture.gguf" --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 7 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_attention_context_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_attention_context_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_attention_context_fixture.gguf" --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 7 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_attention_output_projection_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_attention_output_projection_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_attention_output_projection_fixture.gguf" --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 7 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_attention_block_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_attention_block_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_attention_block_fixture.gguf" --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 7 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_shortconv_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_shortconv_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_shortconv_fixture.gguf" --gpu-budget-bytes 16384 --staging-bytes 512 --tensor-limit 3 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_ffn_block_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_ffn_block_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_ffn_block_fixture.gguf" --gpu-budget-bytes 8192 --staging-bytes 512 --tensor-limit 4 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_standard_block_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_standard_block_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_standard_block_fixture.gguf" --gpu-budget-bytes 16384 --staging-bytes 512 --tensor-limit 9 --pinned)
    add_test(
      NAME cubulate_cli_cuda_layer_residual_add_smoke
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/layer_residual_add_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_layer_residual_fixture.gguf" --gpu-budget-bytes 128 --staging-bytes 32 --tensor-limit 2 --pinned)
    add_test(
      NAME cubulate_cli_serve_runtime_load
      COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --runtime-load cuda --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 2 --pinned")
    add_test(
      NAME cubulate_cli_serve_runtime_load_tensor_catalog_cuda
      COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --runtime-load cuda --runtime-tensor-catalog cuda --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 2 --pinned")
    add_test(
      NAME cubulate_cli_serve_runtime_load_weight_bindings_cuda
      COMMAND /bin/sh -c "$<TARGET_FILE:cubulate_write_fixture> '${CUBULATE_CLI_FIXTURE}' && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CUBULATE_CLI_FIXTURE}' --runtime-load cuda --runtime-weight-bindings cuda --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 2 --pinned")
    add_test(
      NAME cubulate_cli_serve_kv_cache_alloc
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_kv_cache_runtime_fixture.gguf" --write-standard-block-fixture --runtime-kv-cache cuda --context-length 128 --bytes-per-element 2)
    add_test(
      NAME cubulate_cli_serve_session_prepare
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_session_prepare_runtime_fixture.gguf" --write-standard-block-fixture --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 11 --pinned --add-bos --add-eos --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_session_tensor_catalog_cuda
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_session_tensor_catalog_runtime_fixture.gguf" --write-standard-block-fixture --runtime-session cuda --runtime-tensor-catalog cuda --session-prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 11 --pinned --add-bos --add-eos --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_session_weight_bindings_cuda
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_session_weight_bindings_runtime_fixture.gguf" --write-standard-block-fixture --runtime-session cuda --runtime-weight-bindings cuda --session-prompt hello --context-length 128 --bytes-per-element 2 --gpu-budget-bytes 8192 --staging-bytes 1024 --tensor-limit 11 --pinned --add-bos --add-eos --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_internal_cuda_session_greedy_decode
      COMMAND /bin/sh -c "python3 -c \"import pathlib; pathlib.Path('${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.nxi8').unlink(missing_ok=True)\" && python3 '${PROJECT_SOURCE_DIR}/tests/serve_smoke.py' '$<TARGET_FILE:cubulate>' '${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf' --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --expect-internal-cuda-session-greedy-decode --test-chat-template-family qwen_chatml")
    add_test(
      NAME cubulate_cli_serve_internal_cuda_session_greedy_decode_cache
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --int8-repack-cache "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.nxi8" --int8-repack-cache-create-if-missing --expect-internal-cuda-session-greedy-decode --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_unified
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_unified_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-unified --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_streaming
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_streaming_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-streaming --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_streaming_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_streaming_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-streaming-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_unified
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_unified_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-unified --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_streaming
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_streaming_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-streaming --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_streaming_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_streaming_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-streaming-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_multi_choice
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_multi_choice_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-multi-choice --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_multi_choice_streaming
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_multi_choice_streaming_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-multi-choice-streaming --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_multi_choice_streaming_unified
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_multi_choice_streaming_unified_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-multi-choice-streaming-unified --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_multi_choice_stop
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_multi_choice_stop_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-multi-choice-stop --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_multi_choice_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_multi_choice_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-multi-choice-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_multi_choice_unified
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_multi_choice_unified_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-multi-choice-unified --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_stop
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_stop_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-stop --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_sampling_stop_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_sampling_stop_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-sampling-stop-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_timeout
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_timeout_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-timeout --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_stop
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_stop_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-stop --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_stop_multi_sequence
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_stop_multi_sequence_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-stop-multi-sequence --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_stop_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_stop_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-stop-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_stop_multi_sequence_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_stop_multi_sequence_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-stop-multi-sequence-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_multi_choice
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_multi_choice_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-multi-choice --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_multi_choice_unified
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_multi_choice_unified_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-multi-choice-unified --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_multi_choice_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_multi_choice_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-multi-choice-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_multi_choice_stop_multi_sequence
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_multi_choice_stop_multi_sequence_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-multi-choice-stop-multi-sequence --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_public_openai_preview_multi_choice_stop_multi_sequence_timeout_cancellation
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_public_openai_preview_multi_choice_stop_multi_sequence_timeout_cancellation_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_serve_internal_greedy_decode_fixture.gguf" --runtime-session cuda --session-prompt hello --context-length 128 --bytes-per-element 4 --gpu-budget-bytes 65536 --staging-bytes 512 --tensor-limit 11 --pinned --add-bos --add-eos --openai-generation-policy preview-multi-choice-stop-multi-sequence-timeout-cancellation --test-chat-template-family qwen_chatml)
    add_test(
      NAME cubulate_cli_serve_sequence_preflight_cuda
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_layer_sequence_preflight_fixture.gguf" --runtime-sequence-preflight cuda --sequence-layer-count ready --gpu-budget-bytes 131072 --staging-bytes 512 --tensor-limit 24 --pinned)
    add_test(
      NAME cubulate_cli_serve_sequence_preflight_cuda_blocked_auto
      COMMAND python3 "${PROJECT_SOURCE_DIR}/tests/serve_smoke.py" "$<TARGET_FILE:cubulate>" "${CMAKE_CURRENT_BINARY_DIR}/cubulate_session_token_layer_sequence_preflight_fixture_blocked.gguf" --runtime-sequence-preflight cuda --sequence-layer-count auto --gpu-budget-bytes 131072 --staging-bytes 512 --tensor-limit 24 --pinned)
  endif()

  # Most CLI smoke tests intentionally share a small fixture path.  Serialize
  # those tests under one CTest resource lock so -j cannot let different
  # metadata variants overwrite one another during startup.
  get_property(CUBULATE_REGISTERED_TESTS DIRECTORY PROPERTY TESTS)
  foreach(CUBULATE_TEST IN LISTS CUBULATE_REGISTERED_TESTS)
    if(CUBULATE_TEST MATCHES "^cubulate_cli_")
      set_tests_properties(${CUBULATE_TEST} PROPERTIES
        RESOURCE_LOCK cubulate_cli_fixture)
    endif()
  endforeach()
endif()

install(TARGETS cubulate
  RUNTIME DESTINATION bin)

install(TARGETS cubulate_write_fixture
  RUNTIME DESTINATION bin)
