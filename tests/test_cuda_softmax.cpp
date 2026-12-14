#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/cuda/softmax.hpp"

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<float> cpu_softmax(const std::vector<float>& input) {
  const auto max_iter = std::max_element(input.begin(), input.end());
  expect(max_iter != input.end(), "softmax reference input cannot be empty");
  const float max_value = *max_iter;

  float sum = 0.0F;
  std::vector<float> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = std::exp(input[i] - max_value);
    sum += output[i];
  }
  for (auto& value : output) {
    value /= sum;
  }
  return output;
}

std::vector<float> cpu_row_softmax(const std::vector<float>& input, std::size_t row_count,
                                   std::size_t width) {
  expect(row_count > 0 && width > 0, "row softmax reference dimensions cannot be empty");
  expect(input.size() == row_count * width, "row softmax reference input size mismatch");
  std::vector<float> output(input.size());
  for (std::size_t row = 0; row < row_count; ++row) {
    const auto row_begin = input.begin() + static_cast<std::ptrdiff_t>(row * width);
    const auto row_end = row_begin + static_cast<std::ptrdiff_t>(width);
    const auto row_output = cpu_softmax(std::vector<float>(row_begin, row_end));
    std::copy(row_output.begin(), row_output.end(),
              output.begin() + static_cast<std::ptrdiff_t>(row * width));
  }
  return output;
}

void expect_close(const std::vector<float>& actual, const std::vector<float>& expected,
                  const char* label) {
  expect(actual.size() == expected.size(), "unexpected output size");
  float sum = 0.0F;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    sum += actual[i];
    if (std::fabs(actual[i] - expected[i]) > 0.00002F) {
      std::cerr << label << " mismatch at " << i << ": cpu=" << expected[i] << " cuda=" << actual[i]
                << "\n";
      throw std::runtime_error(label);
    }
  }
  if (std::fabs(sum - 1.0F) > 0.0001F) {
    std::cerr << label << " probability sum mismatch: sum=" << sum << "\n";
    throw std::runtime_error(label);
  }
}

void expect_row_softmax_close(const std::vector<float>& actual, const std::vector<float>& expected,
                              std::size_t row_count, std::size_t width, const char* label) {
  expect(actual.size() == expected.size(), "unexpected row Softmax output size");
  expect(actual.size() == row_count * width, "unexpected row Softmax shape");
  for (std::size_t row = 0; row < row_count; ++row) {
    float sum = 0.0F;
    for (std::size_t col = 0; col < width; ++col) {
      const auto index = row * width + col;
      sum += actual[index];
      if (std::fabs(actual[index] - expected[index]) > 0.00002F) {
        std::cerr << label << " mismatch at row " << row << " col " << col
                  << ": cpu=" << expected[index] << " cuda=" << actual[index] << "\n";
        throw std::runtime_error(label);
      }
    }
    if (std::fabs(sum - 1.0F) > 0.0001F) {
      std::cerr << label << " row probability sum mismatch at row " << row << ": sum=" << sum
                << "\n";
      throw std::runtime_error(label);
    }
  }
}

std::vector<float> make_input(std::size_t width) {
  std::vector<float> input(width);
  for (std::size_t i = 0; i < width; ++i) {
    const auto centered = static_cast<int>(i % 37) - 18;
    input[i] = static_cast<float>(centered) * 0.1875F;
  }
  if (width >= 8) {
    input[1] = 32.0F;
    input[3] = -31.0F;
    input[width - 2] = 31.5F;
  }
  return input;
}

void compare_softmax(std::size_t width) {
  auto input = make_input(width);
  const auto expected = cpu_softmax(input);

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));

  const auto result =
      cubulate::cuda::softmax_f32_device(input_buffer, static_cast<std::uint64_t>(width));
  expect(result.device_index == 0, "unexpected Softmax device");
  expect(result.width == width, "unexpected Softmax width");
  expect(result.input_bytes == width * sizeof(float), "unexpected Softmax input bytes");
  expect(result.output_bytes == width * sizeof(float), "unexpected Softmax output bytes");
  expect(result.output != nullptr, "missing Softmax output buffer");

  std::vector<float> actual(width);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect_close(actual, expected, "CUDA Softmax mismatch");

  cubulate::cuda::DeviceBuffer output_buffer(width * sizeof(float), 0);
  const auto into_result = cubulate::cuda::softmax_f32_device_into(input_buffer, output_buffer,
                                                               static_cast<std::uint64_t>(width));
  expect(into_result.device_index == 0, "unexpected Softmax into device");
  expect(into_result.width == width, "unexpected Softmax into width");
  expect(into_result.input_bytes == width * sizeof(float), "unexpected Softmax into input bytes");
  expect(into_result.output_bytes == width * sizeof(float), "unexpected Softmax into output bytes");

  std::vector<float> actual_into(width);
  output_buffer.copy_to_host(actual_into.data(), into_result.output_bytes);
  expect_close(actual_into, expected, "CUDA Softmax into mismatch");

  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  const auto in_place_result = cubulate::cuda::softmax_f32_device_into(
      input_buffer, input_buffer, static_cast<std::uint64_t>(width));
  expect(in_place_result.output_bytes == width * sizeof(float),
         "unexpected Softmax in-place output bytes");
  std::vector<float> actual_in_place(width);
  input_buffer.copy_to_host(actual_in_place.data(), in_place_result.output_bytes);
  expect_close(actual_in_place, expected, "CUDA Softmax in-place mismatch");
}

void compare_row_softmax(std::size_t row_count, std::size_t width) {
  auto input = make_input(row_count * width);
  for (std::size_t row = 0; row < row_count; ++row) {
    for (std::size_t col = 0; col < width; ++col) {
      const auto index = row * width + col;
      input[index] += static_cast<float>(row) * 0.5F - static_cast<float>(col % 3) * 0.125F;
    }
  }
  const auto expected = cpu_row_softmax(input, row_count, width);

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));

  const auto result = cubulate::cuda::softmax_rows_f32_device(
      input_buffer, static_cast<std::uint64_t>(row_count), static_cast<std::uint64_t>(width));
  expect(result.device_index == 0, "unexpected row Softmax device");
  expect(result.row_count == row_count, "unexpected row Softmax row count");
  expect(result.width == width, "unexpected row Softmax width");
  expect(result.input_bytes == input.size() * sizeof(float), "unexpected row Softmax input bytes");
  expect(result.output_bytes == input.size() * sizeof(float),
         "unexpected row Softmax output bytes");
  expect(result.output != nullptr, "missing row Softmax output buffer");

  std::vector<float> actual(input.size());
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect_row_softmax_close(actual, expected, row_count, width, "CUDA row Softmax mismatch");

  cubulate::cuda::DeviceBuffer output_buffer(input.size() * sizeof(float), 0);
  const auto into_result = cubulate::cuda::softmax_rows_f32_device_into(
      input_buffer, output_buffer, static_cast<std::uint64_t>(row_count),
      static_cast<std::uint64_t>(width));
  expect(into_result.device_index == 0, "unexpected row Softmax into device");
  expect(into_result.row_count == row_count, "unexpected row Softmax into row count");
  expect(into_result.width == width, "unexpected row Softmax into width");
  expect(into_result.input_bytes == input.size() * sizeof(float),
         "unexpected row Softmax into input bytes");
  expect(into_result.output_bytes == input.size() * sizeof(float),
         "unexpected row Softmax into output bytes");

  std::vector<float> actual_into(input.size());
  output_buffer.copy_to_host(actual_into.data(), into_result.output_bytes);
  expect_row_softmax_close(actual_into, expected, row_count, width,
                           "CUDA row Softmax into mismatch");

  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  const auto in_place_result = cubulate::cuda::softmax_rows_f32_device_into(
      input_buffer, input_buffer, static_cast<std::uint64_t>(row_count),
      static_cast<std::uint64_t>(width));
  expect(in_place_result.output_bytes == input.size() * sizeof(float),
         "unexpected row Softmax in-place output bytes");
  std::vector<float> actual_in_place(input.size());
  input_buffer.copy_to_host(actual_in_place.data(), in_place_result.output_bytes);
  expect_row_softmax_close(actual_in_place, expected, row_count, width,
                           "CUDA row Softmax in-place mismatch");
}

void compare_argmax(std::size_t width) {
  auto input = make_input(width);
  const auto first_max_index = width / 3;
  const auto second_max_index = width - 1;
  input[first_max_index] = 48.0F;
  input[second_max_index] = 48.0F;

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  const auto workspace_bytes =
      cubulate::cuda::argmax_f32_workspace_bytes(static_cast<std::uint64_t>(width));
  cubulate::cuda::DeviceBuffer workspace(workspace_bytes, 0);
  const auto result = cubulate::cuda::argmax_f32_device_into(
      input_buffer, workspace, static_cast<std::uint64_t>(width));
  expect(result.device_index == 0, "unexpected argmax device");
  expect(result.width == width, "unexpected argmax width");
  expect(result.input_bytes == width * sizeof(float), "unexpected argmax input bytes");
  expect(result.workspace_bytes == workspace_bytes, "unexpected argmax workspace bytes");
  expect(result.partial_count > 0, "unexpected argmax partial count");

  cubulate::cuda::CudaArgmaxF32Value actual;
  workspace.copy_to_host(&actual, sizeof(actual));
  expect(actual.index == first_max_index, "argmax should select the first tied maximum");
  expect(actual.value == 48.0F, "unexpected argmax value");
}

void compare_validation() {
  std::vector<float> values(8, 1.0F);
  cubulate::cuda::DeviceBuffer input_buffer(values.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(values.size() * sizeof(float), 0);
  input_buffer.copy_from_host(values.data(), values.size() * sizeof(float));

  bool rejected_width = false;
  try {
    (void)cubulate::cuda::softmax_f32_device(input_buffer, 0);
  } catch (const std::exception&) {
    rejected_width = true;
  }
  expect(rejected_width, "Softmax should reject zero width");

  cubulate::cuda::DeviceBuffer small_input(sizeof(float), 0);
  bool rejected_input = false;
  try {
    (void)cubulate::cuda::softmax_f32_device_into(small_input, output_buffer, 8);
  } catch (const std::exception&) {
    rejected_input = true;
  }
  expect(rejected_input, "Softmax into should reject too-small input");

  cubulate::cuda::DeviceBuffer small_output(sizeof(float), 0);
  bool rejected_output = false;
  try {
    (void)cubulate::cuda::softmax_f32_device_into(input_buffer, small_output, 8);
  } catch (const std::exception&) {
    rejected_output = true;
  }
  expect(rejected_output, "Softmax into should reject too-small output");

  bool rejected_rows = false;
  try {
    (void)cubulate::cuda::softmax_rows_f32_device(input_buffer, 0, 8);
  } catch (const std::exception&) {
    rejected_rows = true;
  }
  expect(rejected_rows, "row Softmax should reject zero rows");

  bool rejected_row_width = false;
  try {
    (void)cubulate::cuda::softmax_rows_f32_device(input_buffer, 1, 0);
  } catch (const std::exception&) {
    rejected_row_width = true;
  }
  expect(rejected_row_width, "row Softmax should reject zero width");

  bool rejected_row_input = false;
  try {
    (void)cubulate::cuda::softmax_rows_f32_device_into(small_input, output_buffer, 2, 4);
  } catch (const std::exception&) {
    rejected_row_input = true;
  }
  expect(rejected_row_input, "row Softmax into should reject too-small input");

  bool rejected_row_output = false;
  try {
    (void)cubulate::cuda::softmax_rows_f32_device_into(input_buffer, small_output, 2, 4);
  } catch (const std::exception&) {
    rejected_row_output = true;
  }
  expect(rejected_row_output, "row Softmax into should reject too-small output");

  bool rejected_argmax_width = false;
  try {
    (void)cubulate::cuda::argmax_f32_workspace_bytes(0);
  } catch (const std::exception&) {
    rejected_argmax_width = true;
  }
  expect(rejected_argmax_width, "argmax should reject zero width");

  cubulate::cuda::DeviceBuffer small_argmax_workspace(sizeof(float), 0);
  bool rejected_argmax_workspace = false;
  try {
    (void)cubulate::cuda::argmax_f32_device_into(input_buffer, small_argmax_workspace, 8);
  } catch (const std::exception&) {
    rejected_argmax_workspace = true;
  }
  expect(rejected_argmax_workspace, "argmax should reject too-small workspace");
}

}  // namespace

int main() {
  try {
    compare_softmax(1);
    compare_softmax(17);
    compare_softmax(128);
    compare_softmax(1024);
    compare_softmax(4097);
    compare_row_softmax(1, 17);
    compare_row_softmax(4, 3);
    compare_row_softmax(4, 128);
    compare_row_softmax(16, 8);
    compare_argmax(1);
    compare_argmax(17);
    compare_argmax(4097);
    compare_validation();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA Softmax test failed: " << error.what() << "\n";
    return 1;
  }
}
