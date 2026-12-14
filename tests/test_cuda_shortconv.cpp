#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/cuda/shortconv.hpp"

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void expect_throws(const char* label, const auto& callable) {
  try {
    callable();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(std::string("expected failure: ") + label);
}

std::vector<float> lfm2_shortconv_step_reference(const std::vector<float>& projection,
                                                 const std::vector<float>& conv_weight,
                                                 std::vector<float>& state, std::size_t hidden_size,
                                                 std::size_t kernel_size) {
  std::vector<float> output(hidden_size);
  for (std::size_t channel = 0; channel < hidden_size; ++channel) {
    const auto b = projection[channel];
    const auto c = projection[hidden_size + channel];
    const auto x = projection[2 * hidden_size + channel];
    const auto bx = b * x;
    const auto base = channel * kernel_size;
    for (std::size_t i = 0; i + 1 < kernel_size; ++i) {
      state[base + i] = state[base + i + 1];
    }
    state[base + kernel_size - 1] = bx;

    float conv_out = 0.0F;
    for (std::size_t i = 0; i < kernel_size; ++i) {
      conv_out += state[base + i] * conv_weight[base + i];
    }
    output[channel] = c * conv_out;
  }
  return output;
}

void expect_close(const std::vector<float>& actual, const std::vector<float>& expected,
                  const char* label) {
  expect(actual.size() == expected.size(), "unexpected output size");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual[i] - expected[i]) > 0.00001F) {
      std::cerr << label << " mismatch at " << i << ": cpu=" << expected[i] << " cuda=" << actual[i]
                << "\n";
      throw std::runtime_error(label);
    }
  }
}

std::vector<float> make_projection(std::size_t hidden_size, std::size_t step) {
  std::vector<float> projection(3 * hidden_size);
  for (std::size_t i = 0; i < hidden_size; ++i) {
    projection[i] = static_cast<float>((i % 7) + 1 + step) * 0.125F;
    projection[hidden_size + i] = static_cast<float>((i % 5) + 2) * 0.25F;
    projection[2 * hidden_size + i] = static_cast<float>((i % 11) + 1 + step) * 0.0625F;
  }
  return projection;
}

std::vector<float> make_weight(std::size_t hidden_size, std::size_t kernel_size) {
  std::vector<float> weight(hidden_size * kernel_size);
  for (std::size_t channel = 0; channel < hidden_size; ++channel) {
    for (std::size_t k = 0; k < kernel_size; ++k) {
      weight[channel * kernel_size + k] = static_cast<float>((channel + 1) * (k + 1)) * 0.03125F;
    }
  }
  return weight;
}

void test_lfm2_shortconv_step() {
  constexpr std::size_t kHidden = 17;
  constexpr std::size_t kKernel = 3;
  auto weight = make_weight(kHidden, kKernel);
  std::vector<float> expected_state(kHidden * kKernel);

  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer state_buffer(expected_state.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(kHidden * sizeof(float), 0);
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));
  state_buffer.copy_from_host(expected_state.data(), expected_state.size() * sizeof(float));

  for (std::size_t step = 0; step < 4; ++step) {
    auto projection = make_projection(kHidden, step);
    cubulate::cuda::DeviceBuffer projection_buffer(projection.size() * sizeof(float), 0);
    projection_buffer.copy_from_host(projection.data(), projection.size() * sizeof(float));

    const auto expected =
        lfm2_shortconv_step_reference(projection, weight, expected_state, kHidden, kKernel);
    const auto result = cubulate::cuda::lfm2_shortconv_step_f32_device_into(
        projection_buffer, weight_buffer, state_buffer, output_buffer, kHidden, kKernel);
    expect(result.device_index == 0, "unexpected shortconv device");
    expect(result.hidden_size == kHidden, "unexpected shortconv hidden size");
    expect(result.kernel_size == kKernel, "unexpected shortconv kernel size");
    expect(result.projection_size == 3 * kHidden, "unexpected shortconv projection size");
    expect(result.projection_bytes == projection.size() * sizeof(float),
           "unexpected shortconv projection bytes");
    expect(result.conv_weight_bytes == weight.size() * sizeof(float),
           "unexpected shortconv weight bytes");
    expect(result.state_bytes == expected_state.size() * sizeof(float),
           "unexpected shortconv state bytes");
    expect(result.output_bytes == expected.size() * sizeof(float),
           "unexpected shortconv output bytes");

    std::vector<float> actual(kHidden);
    std::vector<float> actual_state(kHidden * kKernel);
    output_buffer.copy_to_host(actual.data(), result.output_bytes);
    state_buffer.copy_to_host(actual_state.data(), result.state_bytes);
    expect_close(actual, expected, "CUDA LFM2 shortconv output mismatch");
    expect_close(actual_state, expected_state, "CUDA LFM2 shortconv state mismatch");
  }
}

void test_lfm2_shortconv_allocating_wrapper() {
  constexpr std::size_t kHidden = 8;
  constexpr std::size_t kKernel = 2;
  auto weight = make_weight(kHidden, kKernel);
  auto projection = make_projection(kHidden, 0);
  std::vector<float> expected_state(kHidden * kKernel);
  const auto expected =
      lfm2_shortconv_step_reference(projection, weight, expected_state, kHidden, kKernel);

  cubulate::cuda::DeviceBuffer projection_buffer(projection.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer state_buffer(expected_state.size() * sizeof(float), 0);
  projection_buffer.copy_from_host(projection.data(), projection.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));
  std::vector<float> zero_state(expected_state.size());
  state_buffer.copy_from_host(zero_state.data(), zero_state.size() * sizeof(float));

  const auto result = cubulate::cuda::lfm2_shortconv_step_f32_device(projection_buffer, weight_buffer,
                                                                 state_buffer, kHidden, kKernel);
  expect(result.output != nullptr, "missing shortconv output allocation");
  std::vector<float> actual(kHidden);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect_close(actual, expected, "CUDA LFM2 shortconv wrapper output mismatch");
}

void test_lfm2_shortconv_validation() {
  std::vector<float> projection(24, 1.0F);
  std::vector<float> weight(8, 1.0F);
  cubulate::cuda::DeviceBuffer projection_buffer(projection.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer state_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(8 * sizeof(float), 0);
  projection_buffer.copy_from_host(projection.data(), projection.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));
  state_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));

  expect_throws("zero hidden", [&]() {
    (void)cubulate::cuda::lfm2_shortconv_step_f32_device_into(projection_buffer, weight_buffer,
                                                          state_buffer, output_buffer, 0, 2);
  });
  expect_throws("zero kernel", [&]() {
    (void)cubulate::cuda::lfm2_shortconv_step_f32_device_into(projection_buffer, weight_buffer,
                                                          state_buffer, output_buffer, 8, 0);
  });

  cubulate::cuda::DeviceBuffer small_output(sizeof(float), 0);
  expect_throws("small output", [&]() {
    (void)cubulate::cuda::lfm2_shortconv_step_f32_device_into(projection_buffer, weight_buffer,
                                                          state_buffer, small_output, 8, 1);
  });
}

}  // namespace

int main() {
  try {
    test_lfm2_shortconv_step();
    test_lfm2_shortconv_allocating_wrapper();
    test_lfm2_shortconv_validation();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA shortconv test failed: " << error.what() << "\n";
    return 1;
  }
}
