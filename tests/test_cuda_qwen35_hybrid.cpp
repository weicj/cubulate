#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/cuda/qwen35_hybrid.hpp"

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<float> cpu_qwen35_conv_step(std::vector<float>& state, const std::vector<float>& current,
                                        const std::vector<float>& weight,
                                        std::uint64_t conv_kernel,
                                        std::uint64_t channel_count) {
  std::vector<float> output(channel_count);
  for (std::uint64_t channel = 0; channel < channel_count; ++channel) {
    float sum = 0.0F;
    const auto state_base = static_cast<std::size_t>(channel * (conv_kernel - 1));
    for (std::uint64_t tap = 0; tap < conv_kernel; ++tap) {
      const auto weight_index = static_cast<std::size_t>(channel * conv_kernel + tap);
      const float value =
          tap + 1 == conv_kernel ? current[static_cast<std::size_t>(channel)]
                                 : state[state_base + static_cast<std::size_t>(tap)];
      sum += value * weight[weight_index];
    }
    output[static_cast<std::size_t>(channel)] = sum / (1.0F + std::exp(-sum));
  }

  for (std::uint64_t channel = 0; channel < channel_count; ++channel) {
    const auto state_base = static_cast<std::size_t>(channel * (conv_kernel - 1));
    for (std::uint64_t tap = 0; tap + 1 < conv_kernel - 1; ++tap) {
      state[state_base + static_cast<std::size_t>(tap)] =
          state[state_base + static_cast<std::size_t>(tap + 1)];
    }
    state[state_base + static_cast<std::size_t>(conv_kernel - 2)] =
        current[static_cast<std::size_t>(channel)];
  }
  return output;
}

std::vector<float> cpu_qwen35_gated_delta_net_step(std::vector<float>& state,
                                                   const std::vector<float>& q_values,
                                                   const std::vector<float>& k_values,
                                                   const std::vector<float>& v_values,
                                                   const std::vector<float>& g_values,
                                                   const std::vector<float>& beta_values,
                                                   std::uint64_t state_size,
                                                   std::uint64_t head_count) {
  std::vector<float> output(static_cast<std::size_t>(state_size * head_count), 0.0F);
  std::vector<float> delta(static_cast<std::size_t>(state_size), 0.0F);
  const auto output_scale = 1.0F / std::sqrt(static_cast<float>(state_size));

  for (std::uint64_t head = 0; head < head_count; ++head) {
    const auto head_offset = static_cast<std::size_t>(head * state_size);
    const auto state_offset = static_cast<std::size_t>(head * state_size * state_size);
    const auto decay = std::exp(g_values[static_cast<std::size_t>(head)]);
    for (std::uint64_t index = 0; index < state_size * state_size; ++index) {
      state[state_offset + static_cast<std::size_t>(index)] *= decay;
    }
    for (std::uint64_t row = 0; row < state_size; ++row) {
      float sum = 0.0F;
      const auto row_offset = state_offset + static_cast<std::size_t>(row * state_size);
      for (std::uint64_t col = 0; col < state_size; ++col) {
        sum += state[row_offset + static_cast<std::size_t>(col)] *
               k_values[head_offset + static_cast<std::size_t>(col)];
      }
      delta[static_cast<std::size_t>(row)] =
          (v_values[head_offset + static_cast<std::size_t>(row)] - sum) *
          beta_values[static_cast<std::size_t>(head)];
    }
    for (std::uint64_t row = 0; row < state_size; ++row) {
      const auto row_offset = state_offset + static_cast<std::size_t>(row * state_size);
      const auto delta_value = delta[static_cast<std::size_t>(row)];
      for (std::uint64_t col = 0; col < state_size; ++col) {
        state[row_offset + static_cast<std::size_t>(col)] +=
            k_values[head_offset + static_cast<std::size_t>(col)] * delta_value;
      }
    }
    for (std::uint64_t row = 0; row < state_size; ++row) {
      float sum = 0.0F;
      const auto row_offset = state_offset + static_cast<std::size_t>(row * state_size);
      for (std::uint64_t col = 0; col < state_size; ++col) {
        sum += state[row_offset + static_cast<std::size_t>(col)] *
               q_values[head_offset + static_cast<std::size_t>(col)];
      }
      output[head_offset + static_cast<std::size_t>(row)] = sum * output_scale;
    }
  }

  return output;
}

std::vector<float> cpu_l2_norm_repeat(const std::vector<float>& input, std::uint64_t state_size,
                                      std::uint64_t source_head_count,
                                      std::uint64_t head_count, float epsilon) {
  std::vector<float> output(static_cast<std::size_t>(state_size * head_count), 0.0F);
  const auto repeat_factor = head_count / source_head_count;
  for (std::uint64_t source_head = 0; source_head < source_head_count; ++source_head) {
    const auto source_offset = static_cast<std::size_t>(source_head * state_size);
    float sum_square = 0.0F;
    for (std::uint64_t index = 0; index < state_size; ++index) {
      const float value = input[source_offset + static_cast<std::size_t>(index)];
      sum_square += value * value;
    }
    const float denom = std::sqrt(sum_square) > epsilon ? std::sqrt(sum_square) : epsilon;
    const float scale = 1.0F / denom;
    for (std::uint64_t repeat = 0; repeat < repeat_factor; ++repeat) {
      const auto target_head = source_head + repeat * source_head_count;
      const auto target_offset = static_cast<std::size_t>(target_head * state_size);
      for (std::uint64_t index = 0; index < state_size; ++index) {
        output[target_offset + static_cast<std::size_t>(index)] =
            input[source_offset + static_cast<std::size_t>(index)] * scale;
      }
    }
  }
  return output;
}

void cpu_qwen35_prepare(const std::vector<float>& conv_output, const std::vector<float>& alpha_pre,
                        const std::vector<float>& beta_pre, const std::vector<float>& dt_bias,
                        const std::vector<float>& ssm_a, std::vector<float>& q_values,
                        std::vector<float>& k_values, std::vector<float>& v_values,
                        std::vector<float>& g_values, std::vector<float>& beta_values,
                        std::uint64_t state_size, std::uint64_t source_head_count,
                        std::uint64_t head_count, float epsilon) {
  const auto qk_rows = static_cast<std::size_t>(state_size * source_head_count);
  const auto total_value_count = static_cast<std::size_t>(state_size * head_count);
  std::vector<float> q_source(conv_output.begin(),
                              conv_output.begin() + static_cast<std::ptrdiff_t>(qk_rows));
  std::vector<float> k_source(conv_output.begin() + static_cast<std::ptrdiff_t>(qk_rows),
                              conv_output.begin() +
                                  static_cast<std::ptrdiff_t>(qk_rows * 2));
  q_values = cpu_l2_norm_repeat(q_source, state_size, source_head_count, head_count, epsilon);
  k_values = cpu_l2_norm_repeat(k_source, state_size, source_head_count, head_count, epsilon);
  v_values.assign(conv_output.begin() + static_cast<std::ptrdiff_t>(qk_rows * 2),
                  conv_output.begin() +
                      static_cast<std::ptrdiff_t>(qk_rows * 2 + total_value_count));
  for (std::size_t i = 0; i < alpha_pre.size(); ++i) {
    const float alpha_input = alpha_pre[i] + dt_bias[i];
    const float alpha =
        std::log1p(std::exp(-std::fabs(alpha_input))) + (alpha_input > 0.0F ? alpha_input : 0.0F);
    g_values[i] = alpha * ssm_a[i];
    beta_values[i] = 1.0F / (1.0F + std::exp(-beta_pre[i]));
  }
}

std::vector<float> cpu_qwen35_headwise_rms_norm(const std::vector<float>& input,
                                                const std::vector<float>& weight,
                                                std::uint64_t state_size,
                                                std::uint64_t head_count, float epsilon) {
  std::vector<float> output(static_cast<std::size_t>(state_size * head_count), 0.0F);
  for (std::uint64_t head = 0; head < head_count; ++head) {
    const auto head_offset = static_cast<std::size_t>(head * state_size);
    float mean_square = 0.0F;
    for (std::uint64_t index = 0; index < state_size; ++index) {
      const float value = input[head_offset + static_cast<std::size_t>(index)];
      mean_square += value * value;
    }
    mean_square /= static_cast<float>(state_size);
    const float inv_rms = 1.0F / std::sqrt(mean_square + epsilon);
    for (std::uint64_t index = 0; index < state_size; ++index) {
      output[head_offset + static_cast<std::size_t>(index)] =
          input[head_offset + static_cast<std::size_t>(index)] * inv_rms *
          weight[static_cast<std::size_t>(index)];
    }
  }
  return output;
}

void expect_close(const std::vector<float>& actual, const std::vector<float>& expected,
                  const char* label) {
  expect(actual.size() == expected.size(), "unexpected output size");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual[i] - expected[i]) > 0.00001F) {
      std::cerr << label << " mismatch at " << i << ": cpu=" << expected[i]
                << " cuda=" << actual[i] << "\n";
      throw std::runtime_error(label);
    }
  }
}

void expect_close_tolerance(const std::vector<float>& actual, const std::vector<float>& expected,
                            float tolerance, const char* label) {
  expect(actual.size() == expected.size(), "vector size mismatch");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual[i] - expected[i]) > tolerance) {
      std::cerr << label << " mismatch at " << i << ": expected=" << expected[i]
                << " actual=" << actual[i] << " tolerance=" << tolerance << "\n";
      throw std::runtime_error(label);
    }
  }
}

void compare_conv_step() {
  constexpr std::uint64_t kConvKernel = 4;
  constexpr std::uint64_t kChannelCount = 64;
  std::vector<float> weight(static_cast<std::size_t>(kConvKernel * kChannelCount));
  std::vector<float> current_a(static_cast<std::size_t>(kChannelCount));
  std::vector<float> current_b(static_cast<std::size_t>(kChannelCount));
  for (std::size_t i = 0; i < weight.size(); ++i) {
    weight[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.03125F;
  }
  for (std::size_t i = 0; i < current_a.size(); ++i) {
    current_a[i] = static_cast<float>((static_cast<int>(i % 17) - 8)) * 0.0625F;
    current_b[i] = static_cast<float>((static_cast<int>((i + 5) % 19) - 9)) * 0.05F;
  }

  std::vector<float> cpu_state(static_cast<std::size_t>((kConvKernel - 1) * kChannelCount), 0.0F);
  const auto expected_a =
      cpu_qwen35_conv_step(cpu_state, current_a, weight, kConvKernel, kChannelCount);
  const auto expected_b =
      cpu_qwen35_conv_step(cpu_state, current_b, weight, kConvKernel, kChannelCount);

  cubulate::cuda::DeviceBuffer current_buffer(current_a.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer state_buffer(
      static_cast<std::size_t>((kConvKernel - 1) * kChannelCount * sizeof(float)), 0);
  cubulate::cuda::DeviceBuffer output_buffer(current_a.size() * sizeof(float), 0);

  current_buffer.copy_from_host(current_a.data(), current_a.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));
  state_buffer.fill_zero();

  const auto first = cubulate::cuda::qwen35_conv_step_f32_device_into(
      current_buffer, weight_buffer, state_buffer, output_buffer, kConvKernel, kChannelCount);
  expect(first.device_index == 0, "unexpected conv device");
  expect(first.conv_kernel == kConvKernel, "unexpected conv kernel");
  expect(first.channel_count == kChannelCount, "unexpected channel count");
  expect(first.current_bytes == current_a.size() * sizeof(float), "unexpected current bytes");
  expect(first.output_bytes == current_a.size() * sizeof(float), "unexpected output bytes");

  std::vector<float> actual_a(current_a.size());
  output_buffer.copy_to_host(actual_a.data(), first.output_bytes);
  expect_close(actual_a, expected_a, "CUDA qwen35 conv first step");

  current_buffer.copy_from_host(current_b.data(), current_b.size() * sizeof(float));
  const auto second = cubulate::cuda::qwen35_conv_step_f32_device_into(
      current_buffer, weight_buffer, state_buffer, output_buffer, kConvKernel, kChannelCount);
  std::vector<float> actual_b(current_b.size());
  output_buffer.copy_to_host(actual_b.data(), second.output_bytes);
  expect_close(actual_b, expected_b, "CUDA qwen35 conv second step");
}

void compare_batched_conv_step() {
  constexpr std::uint64_t batch = 3;
  constexpr std::uint64_t conv_kernel = 4;
  constexpr std::uint64_t channels = 64;
  std::vector<float> current(batch * channels), weight(conv_kernel * channels);
  for (std::size_t i = 0; i < current.size(); ++i) current[i] = (int(i % 17) - 8) * 0.03F;
  for (std::size_t i = 0; i < weight.size(); ++i) weight[i] = (int(i % 13) - 6) * 0.02F;
  std::vector<float> cpu_state((conv_kernel - 1) * channels, 0.0F), expected(current.size());
  for (std::uint64_t t = 0; t < batch; ++t) {
    std::vector<float> token(current.begin() + t * channels, current.begin() + (t + 1) * channels);
    auto out = cpu_qwen35_conv_step(cpu_state, token, weight, conv_kernel, channels);
    std::copy(out.begin(), out.end(), expected.begin() + t * channels);
  }
  cubulate::cuda::DeviceBuffer current_b(current.size() * sizeof(float), 0),
      weight_b(weight.size() * sizeof(float), 0), state_b(cpu_state.size() * sizeof(float), 0),
      output_b(expected.size() * sizeof(float), 0);
  current_b.copy_from_host(current.data(), current_b.size_bytes());
  weight_b.copy_from_host(weight.data(), weight_b.size_bytes());
  state_b.fill_zero();
  const auto result = cubulate::cuda::qwen35_conv_step_f32_batched_device_into(
      current_b, weight_b, state_b, output_b, batch, conv_kernel, channels);
  expect(result.output_bytes == output_b.size_bytes(), "unexpected batched conv output bytes");
  std::vector<float> actual(expected.size());
  output_b.copy_to_host(actual.data(), output_b.size_bytes());
  expect_close(actual, expected, "CUDA qwen35 batched conv");
}

void compare_batched_prepare() {
  constexpr std::uint64_t batch = 2, state_size = 4, source_heads = 2, heads = 4;
  const std::size_t qk = state_size * source_heads;
  const std::size_t channels = qk * 2 + state_size * heads;
  std::vector<float> conv(batch * channels), alpha(batch * heads), beta(batch * heads),
      dt(heads), a(heads), q(batch * state_size * heads), k(q.size()), v(q.size()),
      g(alpha.size()), bout(alpha.size());
  for (std::size_t i = 0; i < conv.size(); ++i) conv[i] = (int(i % 19) - 9) * 0.02F;
  for (std::size_t i = 0; i < alpha.size(); ++i) alpha[i] = (int(i % 7) - 3) * 0.1F, beta[i] = (int(i % 5) - 2) * 0.12F;
  for (std::size_t i = 0; i < heads; ++i) dt[i] = 0.01F * float(i), a[i] = -0.1F - 0.02F * float(i);
  std::vector<float> eq(q.size()), ek(k.size()), ev(v.size()), eg(g.size()), eb(bout.size());
  for (std::uint64_t t = 0; t < batch; ++t) {
    std::vector<float> co(conv.begin() + t * channels, conv.begin() + (t + 1) * channels);
    std::vector<float> aq(alpha.begin() + t * heads, alpha.begin() + (t + 1) * heads),
        bq(beta.begin() + t * heads, beta.begin() + (t + 1) * heads), tq(state_size * heads),
        tk(tq.size()), tv(tq.size()), tg(heads), tb(heads);
    cpu_qwen35_prepare(co, aq, bq, dt, a, tq, tk, tv, tg, tb, state_size, source_heads, heads, 1e-5F);
    std::copy(tq.begin(), tq.end(), eq.begin() + t * tq.size());
    std::copy(tk.begin(), tk.end(), ek.begin() + t * tk.size());
    std::copy(tv.begin(), tv.end(), ev.begin() + t * tv.size());
    std::copy(tg.begin(), tg.end(), eg.begin() + t * tg.size());
    std::copy(tb.begin(), tb.end(), eb.begin() + t * tb.size());
  }
  cubulate::cuda::DeviceBuffer cb(conv.size()*sizeof(float),0), ab(alpha.size()*sizeof(float),0), bb(beta.size()*sizeof(float),0), db(dt.size()*sizeof(float),0), sb(a.size()*sizeof(float),0), qb(eq.size()*sizeof(float),0), kb(ek.size()*sizeof(float),0), vb(ev.size()*sizeof(float),0), gb(eg.size()*sizeof(float),0), bob(eb.size()*sizeof(float),0);
  cb.copy_from_host(conv.data(), cb.size_bytes()); ab.copy_from_host(alpha.data(), ab.size_bytes()); bb.copy_from_host(beta.data(), bb.size_bytes()); db.copy_from_host(dt.data(), db.size_bytes()); sb.copy_from_host(a.data(), sb.size_bytes());
  cubulate::cuda::qwen35_prepare_f32_batched_device_into(cb, ab, bb, db, sb, qb, kb, vb, gb, bob, batch, state_size, source_heads, heads, 1e-5F);
  std::vector<float> aqo(eq.size()), ako(ek.size()), avo(ev.size()), ago(eg.size()), abo(eb.size());
  qb.copy_to_host(aqo.data(), qb.size_bytes()); kb.copy_to_host(ako.data(), kb.size_bytes()); vb.copy_to_host(avo.data(), vb.size_bytes()); gb.copy_to_host(ago.data(), gb.size_bytes()); bob.copy_to_host(abo.data(), bob.size_bytes());
  expect_close(aqo, eq, "CUDA qwen35 batched prepare q"); expect_close(ako, ek, "CUDA qwen35 batched prepare k"); expect_close(avo, ev, "CUDA qwen35 batched prepare v"); expect_close(ago, eg, "CUDA qwen35 batched prepare g"); expect_close(abo, eb, "CUDA qwen35 batched prepare beta");
}

void compare_batched_state128_deltanet() {
  constexpr std::uint64_t batch = 3, heads = 2, state_size = 128;
  const std::size_t values_per_token = heads * state_size;
  const std::size_t state_values = heads * state_size * state_size;
  std::vector<float> q(batch * values_per_token), k(q.size()), v(q.size()), g(batch * heads),
      beta(g.size()), norm(state_size, 1.0F), expected(q.size());
  for (std::size_t i = 0; i < q.size(); ++i) {
    q[i] = (int(i % 23) - 11) * 0.01F; k[i] = (int(i % 29) - 14) * 0.008F;
    v[i] = (int(i % 31) - 15) * 0.007F;
  }
  for (std::size_t i = 0; i < g.size(); ++i) { g[i] = (int(i % 5) - 2) * 0.03F; beta[i] = 0.2F + 0.01F * float(i); }
  std::vector<float> cpu_state(state_values, 0.0F);
  for (std::uint64_t t = 0; t < batch; ++t) {
    std::vector<float> tq(q.begin() + t * values_per_token, q.begin() + (t + 1) * values_per_token),
        tk(k.begin() + t * values_per_token, k.begin() + (t + 1) * values_per_token),
        tv(v.begin() + t * values_per_token, v.begin() + (t + 1) * values_per_token),
        tg(g.begin() + t * heads, g.begin() + (t + 1) * heads),
        tb(beta.begin() + t * heads, beta.begin() + (t + 1) * heads);
    auto raw = cpu_qwen35_gated_delta_net_step(cpu_state, tq, tk, tv, tg, tb, state_size, heads);
    auto out = cpu_qwen35_headwise_rms_norm(raw, norm, state_size, heads, 1e-5F);
    std::copy(out.begin(), out.end(), expected.begin() + t * values_per_token);
  }
  cubulate::cuda::DeviceBuffer qb(q.size()*sizeof(float),0), kb(k.size()*sizeof(float),0), vb(v.size()*sizeof(float),0), gb(g.size()*sizeof(float),0), bob(beta.size()*sizeof(float),0), nb(norm.size()*sizeof(float),0), stateb(state_values*sizeof(float),0), outb(expected.size()*sizeof(float),0);
  qb.copy_from_host(q.data(), qb.size_bytes()); kb.copy_from_host(k.data(), kb.size_bytes()); vb.copy_from_host(v.data(), vb.size_bytes()); gb.copy_from_host(g.data(), gb.size_bytes()); bob.copy_from_host(beta.data(), bob.size_bytes()); nb.copy_from_host(norm.data(), nb.size_bytes()); stateb.fill_zero();
  cubulate::cuda::qwen35_gated_delta_net_state128_headwise_rms_f32_batched_device_into(qb, kb, vb, gb, bob, nb, stateb, outb, batch, heads, 1e-5F);
  std::vector<float> actual(expected.size()); outb.copy_to_host(actual.data(), outb.size_bytes());
  expect_close(actual, expected, "CUDA qwen35 batched state128 deltanet");

  cubulate::cuda::DeviceBuffer rawb(expected.size() * sizeof(float), 0);
  const auto chunks = (batch + 1) / 2;
  cubulate::cuda::DeviceBuffer workspace(heads * chunks * 6 * sizeof(float), 0);
  stateb.fill_zero();
  const auto chunked = cubulate::cuda::qwen35_gated_delta_net_state128_chunk2_f32_batched_device_into(
      qb, kb, vb, gb, bob, stateb, rawb, workspace, batch, heads);
  expect(chunked.batch == batch, "unexpected chunk2 batch");
  const auto normalized = cubulate::cuda::qwen35_headwise_rms_norm_f32_batched_device_into(
      rawb, nb, outb, batch, state_size, heads, 1e-5F);
  expect(normalized.batch == batch, "unexpected chunk2 RMS batch");
  outb.copy_to_host(actual.data(), outb.size_bytes());
  std::vector<float> chunked_state(state_values);
  stateb.copy_to_host(chunked_state.data(), stateb.size_bytes());
  expect_close_tolerance(actual, expected, 0.0005F,
                         "CUDA qwen35 chunk2 state128 deltanet output");
  expect_close_tolerance(chunked_state, cpu_state, 0.0005F,
                         "CUDA qwen35 chunk2 state128 deltanet state");

}

void compare_gated_delta_net() {
  constexpr std::uint64_t kStateSize = 4;
  constexpr std::uint64_t kHeadCount = 8;
  const auto total_values = static_cast<std::size_t>(kStateSize * kHeadCount);
  const auto total_state = static_cast<std::size_t>(kStateSize * kStateSize * kHeadCount);

  std::vector<float> q_a(total_values);
  std::vector<float> k_a(total_values);
  std::vector<float> v_a(total_values);
  std::vector<float> q_b(total_values);
  std::vector<float> k_b(total_values);
  std::vector<float> v_b(total_values);
  std::vector<float> g_a(static_cast<std::size_t>(kHeadCount));
  std::vector<float> beta_a(static_cast<std::size_t>(kHeadCount));
  std::vector<float> g_b(static_cast<std::size_t>(kHeadCount));
  std::vector<float> beta_b(static_cast<std::size_t>(kHeadCount));

  for (std::size_t i = 0; i < total_values; ++i) {
    q_a[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.0625F;
    k_a[i] = static_cast<float>((static_cast<int>((i + 3) % 13) - 6)) * 0.05F;
    v_a[i] = static_cast<float>((static_cast<int>((i + 7) % 17) - 8)) * 0.0375F;
    q_b[i] = static_cast<float>((static_cast<int>((i + 5) % 19) - 9)) * 0.04F;
    k_b[i] = static_cast<float>((static_cast<int>((i + 9) % 23) - 11)) * 0.03F;
    v_b[i] = static_cast<float>((static_cast<int>((i + 11) % 29) - 14)) * 0.025F;
  }
  for (std::size_t i = 0; i < g_a.size(); ++i) {
    g_a[i] = static_cast<float>((static_cast<int>(i % 7) - 3)) * 0.08F;
    beta_a[i] = 0.2F + static_cast<float>(i) * 0.03F;
    g_b[i] = static_cast<float>((static_cast<int>((i + 2) % 9) - 4)) * 0.05F;
    beta_b[i] = 0.15F + static_cast<float>(i) * 0.025F;
  }

  std::vector<float> cpu_state(total_state, 0.0F);
  const auto expected_a =
      cpu_qwen35_gated_delta_net_step(cpu_state, q_a, k_a, v_a, g_a, beta_a, kStateSize, kHeadCount);
  const auto expected_b =
      cpu_qwen35_gated_delta_net_step(cpu_state, q_b, k_b, v_b, g_b, beta_b, kStateSize, kHeadCount);

  cubulate::cuda::DeviceBuffer q_buffer(total_values * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer k_buffer(total_values * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer v_buffer(total_values * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer g_buffer(g_a.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer beta_buffer(beta_a.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer state_buffer(total_state * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(total_values * sizeof(float), 0);
  state_buffer.fill_zero();

  q_buffer.copy_from_host(q_a.data(), total_values * sizeof(float));
  k_buffer.copy_from_host(k_a.data(), total_values * sizeof(float));
  v_buffer.copy_from_host(v_a.data(), total_values * sizeof(float));
  g_buffer.copy_from_host(g_a.data(), g_a.size() * sizeof(float));
  beta_buffer.copy_from_host(beta_a.data(), beta_a.size() * sizeof(float));

  const auto first = cubulate::cuda::qwen35_gated_delta_net_f32_device_into(
      q_buffer, k_buffer, v_buffer, g_buffer, beta_buffer, state_buffer, output_buffer,
      kStateSize, kHeadCount);
  expect(first.device_index == 0, "unexpected deltanet device");
  expect(first.state_size == kStateSize, "unexpected deltanet state_size");
  expect(first.head_count == kHeadCount, "unexpected deltanet head_count");
  expect(first.output_bytes == total_values * sizeof(float), "unexpected deltanet output bytes");

  std::vector<float> actual_a(total_values);
  output_buffer.copy_to_host(actual_a.data(), first.output_bytes);
  expect_close(actual_a, expected_a, "CUDA qwen35 deltanet first step");

  q_buffer.copy_from_host(q_b.data(), total_values * sizeof(float));
  k_buffer.copy_from_host(k_b.data(), total_values * sizeof(float));
  v_buffer.copy_from_host(v_b.data(), total_values * sizeof(float));
  g_buffer.copy_from_host(g_b.data(), g_b.size() * sizeof(float));
  beta_buffer.copy_from_host(beta_b.data(), beta_b.size() * sizeof(float));

  const auto second = cubulate::cuda::qwen35_gated_delta_net_f32_device_into(
      q_buffer, k_buffer, v_buffer, g_buffer, beta_buffer, state_buffer, output_buffer,
      kStateSize, kHeadCount);
  std::vector<float> actual_b(total_values);
  output_buffer.copy_to_host(actual_b.data(), second.output_bytes);
  expect_close(actual_b, expected_b, "CUDA qwen35 deltanet second step");

  std::vector<float> actual_state(total_state);
  state_buffer.copy_to_host(actual_state.data(), total_state * sizeof(float));
  expect_close(actual_state, cpu_state, "CUDA qwen35 deltanet state");
}

void compare_state128_gated_delta_headwise_rms_fusion() {
  constexpr std::uint64_t kStateSize = 128;
  constexpr std::uint64_t kHeadCount = 2;
  constexpr float kEpsilon = 0.00001F;
  const auto total_values = static_cast<std::size_t>(kStateSize * kHeadCount);
  const auto total_state = static_cast<std::size_t>(kStateSize * kStateSize * kHeadCount);
  std::vector<float> q(total_values);
  std::vector<float> k(total_values);
  std::vector<float> v(total_values);
  std::vector<float> g(kHeadCount);
  std::vector<float> beta(kHeadCount);
  std::vector<float> norm(kStateSize);
  for (std::size_t i = 0; i < total_values; ++i) {
    q[i] = static_cast<float>((static_cast<int>((i * 3) % 29) - 14)) * 0.015F;
    k[i] = static_cast<float>((static_cast<int>((i * 5) % 31) - 15)) * 0.0125F;
    v[i] = static_cast<float>((static_cast<int>((i * 7) % 37) - 18)) * 0.01F;
  }
  for (std::size_t i = 0; i < kHeadCount; ++i) {
    g[i] = static_cast<float>(static_cast<int>(i) - 1) * 0.04F;
    beta[i] = 0.2F + static_cast<float>(i) * 0.05F;
  }
  for (std::size_t i = 0; i < norm.size(); ++i) {
    norm[i] = 0.75F + static_cast<float>(i % 13) * 0.02F;
  }

  std::vector<float> expected_state(total_state, 0.0F);
  const auto delta = cpu_qwen35_gated_delta_net_step(
      expected_state, q, k, v, g, beta, kStateSize, kHeadCount);
  const auto expected_output =
      cpu_qwen35_headwise_rms_norm(delta, norm, kStateSize, kHeadCount, kEpsilon);

  cubulate::cuda::DeviceBuffer q_buffer(q.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer k_buffer(k.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer v_buffer(v.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer g_buffer(g.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer beta_buffer(beta.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer norm_buffer(norm.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer state_buffer(total_state * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(total_values * sizeof(float), 0);
  q_buffer.copy_from_host(q.data(), q.size() * sizeof(float));
  k_buffer.copy_from_host(k.data(), k.size() * sizeof(float));
  v_buffer.copy_from_host(v.data(), v.size() * sizeof(float));
  g_buffer.copy_from_host(g.data(), g.size() * sizeof(float));
  beta_buffer.copy_from_host(beta.data(), beta.size() * sizeof(float));
  norm_buffer.copy_from_host(norm.data(), norm.size() * sizeof(float));
  state_buffer.fill_zero();

  const auto result = cubulate::cuda::qwen35_gated_delta_net_state128_headwise_rms_f32_device_into(
      q_buffer, k_buffer, v_buffer, g_buffer, beta_buffer, norm_buffer, state_buffer,
      output_buffer, kHeadCount, kEpsilon);
  expect(result.state_size == kStateSize, "unexpected fused state128 state size");
  expect(result.head_count == kHeadCount, "unexpected fused state128 head count");
  std::vector<float> actual_output(total_values);
  std::vector<float> actual_state(total_state);
  output_buffer.copy_to_host(actual_output.data(), actual_output.size() * sizeof(float));
  state_buffer.copy_to_host(actual_state.data(), actual_state.size() * sizeof(float));
  expect_close(actual_output, expected_output, "CUDA qwen35 fused state128 output");
  expect_close(actual_state, expected_state, "CUDA qwen35 fused state128 state");
}

void compare_prepare() {
  constexpr std::uint64_t kStateSize = 4;
  constexpr std::uint64_t kSourceHeadCount = 2;
  constexpr std::uint64_t kHeadCount = 6;
  constexpr float kEpsilon = 0.0001F;
  const auto qk_rows = static_cast<std::size_t>(kStateSize * kSourceHeadCount);
  const auto total_value_count = static_cast<std::size_t>(kStateSize * kHeadCount);
  const auto conv_channel_count = qk_rows * 2 + total_value_count;

  std::vector<float> conv_output(conv_channel_count);
  std::vector<float> alpha_pre(static_cast<std::size_t>(kHeadCount));
  std::vector<float> beta_pre(static_cast<std::size_t>(kHeadCount));
  std::vector<float> dt_bias(static_cast<std::size_t>(kHeadCount));
  std::vector<float> ssm_a(static_cast<std::size_t>(kHeadCount));
  for (std::size_t i = 0; i < conv_output.size(); ++i) {
    conv_output[i] = static_cast<float>((static_cast<int>((i * 3) % 29) - 14)) * 0.03125F;
  }
  for (std::size_t i = 0; i < alpha_pre.size(); ++i) {
    alpha_pre[i] = static_cast<float>((static_cast<int>((i * 5) % 17) - 8)) * 0.05F;
    beta_pre[i] = static_cast<float>((static_cast<int>((i * 7) % 19) - 9)) * 0.04F;
    dt_bias[i] = static_cast<float>((static_cast<int>((i * 11) % 13) - 6)) * 0.03F;
    ssm_a[i] = static_cast<float>((static_cast<int>((i * 13) % 23) - 11)) * 0.02F;
  }

  std::vector<float> expected_q(total_value_count);
  std::vector<float> expected_k(total_value_count);
  std::vector<float> expected_v(total_value_count);
  std::vector<float> expected_g(static_cast<std::size_t>(kHeadCount));
  std::vector<float> expected_beta(static_cast<std::size_t>(kHeadCount));
  cpu_qwen35_prepare(conv_output, alpha_pre, beta_pre, dt_bias, ssm_a, expected_q, expected_k,
                     expected_v, expected_g, expected_beta, kStateSize, kSourceHeadCount,
                     kHeadCount, kEpsilon);

  cubulate::cuda::DeviceBuffer conv_output_buffer(conv_output.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer alpha_buffer(alpha_pre.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer beta_buffer(beta_pre.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer dt_bias_buffer(dt_bias.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer ssm_a_buffer(ssm_a.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer q_buffer(total_value_count * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer k_buffer(total_value_count * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer v_buffer(total_value_count * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer g_buffer(expected_g.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer beta_out_buffer(expected_beta.size() * sizeof(float), 0);
  conv_output_buffer.copy_from_host(conv_output.data(), conv_output.size() * sizeof(float));
  alpha_buffer.copy_from_host(alpha_pre.data(), alpha_pre.size() * sizeof(float));
  beta_buffer.copy_from_host(beta_pre.data(), beta_pre.size() * sizeof(float));
  dt_bias_buffer.copy_from_host(dt_bias.data(), dt_bias.size() * sizeof(float));
  ssm_a_buffer.copy_from_host(ssm_a.data(), ssm_a.size() * sizeof(float));

  const auto result = cubulate::cuda::qwen35_prepare_f32_device_into(
      conv_output_buffer, alpha_buffer, beta_buffer, dt_bias_buffer, ssm_a_buffer, q_buffer,
      k_buffer, v_buffer, g_buffer, beta_out_buffer, kStateSize, kSourceHeadCount, kHeadCount,
      kEpsilon);
  expect(result.device_index == 0, "unexpected prepare device");
  expect(result.state_size == kStateSize, "unexpected prepare state_size");
  expect(result.source_head_count == kSourceHeadCount, "unexpected prepare source_head_count");
  expect(result.head_count == kHeadCount, "unexpected prepare head_count");

  std::vector<float> actual_q(total_value_count);
  std::vector<float> actual_k(total_value_count);
  std::vector<float> actual_v(total_value_count);
  std::vector<float> actual_g(expected_g.size());
  std::vector<float> actual_beta(expected_beta.size());
  q_buffer.copy_to_host(actual_q.data(), total_value_count * sizeof(float));
  k_buffer.copy_to_host(actual_k.data(), total_value_count * sizeof(float));
  v_buffer.copy_to_host(actual_v.data(), total_value_count * sizeof(float));
  g_buffer.copy_to_host(actual_g.data(), actual_g.size() * sizeof(float));
  beta_out_buffer.copy_to_host(actual_beta.data(), actual_beta.size() * sizeof(float));
  expect_close(actual_q, expected_q, "CUDA qwen35 prepare q");
  expect_close(actual_k, expected_k, "CUDA qwen35 prepare k");
  expect_close(actual_v, expected_v, "CUDA qwen35 prepare v");
  expect_close(actual_g, expected_g, "CUDA qwen35 prepare g");
  expect_close(actual_beta, expected_beta, "CUDA qwen35 prepare beta");
}

void compare_fused_conv_prepare_state128() {
  constexpr std::uint64_t kConvKernel = 4;
  constexpr std::uint64_t kStateSize = 128;
  constexpr std::uint64_t kSourceHeadCount = 2;
  constexpr std::uint64_t kHeadCount = 4;
  constexpr float kEpsilon = 0.0001F;
  const auto qk_rows = static_cast<std::size_t>(kStateSize * kSourceHeadCount);
  const auto conv_channel_count = qk_rows * 2 + static_cast<std::size_t>(kStateSize * kHeadCount);

  std::vector<float> current(conv_channel_count);
  std::vector<float> weight(static_cast<std::size_t>(kConvKernel) * conv_channel_count);
  std::vector<float> expected_state(static_cast<std::size_t>(kConvKernel - 1) * conv_channel_count,
                                    0.0F);
  std::vector<float> alpha_pre(kHeadCount);
  std::vector<float> beta_pre(kHeadCount);
  std::vector<float> dt_bias(kHeadCount);
  std::vector<float> ssm_a(kHeadCount);
  for (std::size_t i = 0; i < current.size(); ++i) {
    current[i] = static_cast<float>((static_cast<int>(i % 23) - 11)) * 0.015625F;
  }
  for (std::size_t i = 0; i < weight.size(); ++i) {
    weight[i] = static_cast<float>((static_cast<int>((i * 3) % 19) - 9)) * 0.0078125F;
  }
  for (std::size_t i = 0; i < alpha_pre.size(); ++i) {
    alpha_pre[i] = static_cast<float>(static_cast<int>(i) - 2) * 0.05F;
    beta_pre[i] = static_cast<float>(static_cast<int>(i) - 1) * 0.04F;
    dt_bias[i] = static_cast<float>(static_cast<int>(i) - 2) * 0.03F;
    ssm_a[i] = 0.02F + static_cast<float>(i) * 0.01F;
  }

  const auto expected_conv = cpu_qwen35_conv_step(
      expected_state, current, weight, kConvKernel, conv_channel_count);
  std::vector<float> expected_q(static_cast<std::size_t>(kStateSize * kHeadCount));
  std::vector<float> expected_k(expected_q.size());
  std::vector<float> expected_v(expected_q.size());
  std::vector<float> expected_g(kHeadCount);
  std::vector<float> expected_beta(kHeadCount);
  cpu_qwen35_prepare(expected_conv, alpha_pre, beta_pre, dt_bias, ssm_a, expected_q, expected_k,
                     expected_v, expected_g, expected_beta, kStateSize, kSourceHeadCount,
                     kHeadCount, kEpsilon);

  cubulate::cuda::DeviceBuffer current_buffer(current.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer state_buffer(expected_state.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer alpha_buffer(alpha_pre.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer beta_buffer(beta_pre.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer dt_bias_buffer(dt_bias.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer ssm_a_buffer(ssm_a.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer q_buffer(expected_q.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer k_buffer(expected_k.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer v_buffer(expected_v.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer g_buffer(expected_g.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer beta_out_buffer(expected_beta.size() * sizeof(float), 0);
  current_buffer.copy_from_host(current.data(), current.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));
  alpha_buffer.copy_from_host(alpha_pre.data(), alpha_pre.size() * sizeof(float));
  beta_buffer.copy_from_host(beta_pre.data(), beta_pre.size() * sizeof(float));
  dt_bias_buffer.copy_from_host(dt_bias.data(), dt_bias.size() * sizeof(float));
  ssm_a_buffer.copy_from_host(ssm_a.data(), ssm_a.size() * sizeof(float));
  state_buffer.fill_zero();

  const auto result = cubulate::cuda::qwen35_conv_prepare_f32_device_into(
      current_buffer, weight_buffer, state_buffer, kConvKernel, alpha_buffer, beta_buffer,
      dt_bias_buffer, ssm_a_buffer, q_buffer, k_buffer, v_buffer, g_buffer, beta_out_buffer,
      kStateSize, kSourceHeadCount, kHeadCount, kEpsilon);
  expect(result.state_size == kStateSize, "unexpected fused conv/prepare state size");
  expect(result.source_head_count == kSourceHeadCount,
         "unexpected fused conv/prepare source head count");
  expect(result.head_count == kHeadCount, "unexpected fused conv/prepare head count");

  std::vector<float> actual_q(expected_q.size());
  std::vector<float> actual_k(expected_k.size());
  std::vector<float> actual_v(expected_v.size());
  std::vector<float> actual_g(expected_g.size());
  std::vector<float> actual_beta(expected_beta.size());
  std::vector<float> actual_state(expected_state.size());
  q_buffer.copy_to_host(actual_q.data(), actual_q.size() * sizeof(float));
  k_buffer.copy_to_host(actual_k.data(), actual_k.size() * sizeof(float));
  v_buffer.copy_to_host(actual_v.data(), actual_v.size() * sizeof(float));
  g_buffer.copy_to_host(actual_g.data(), actual_g.size() * sizeof(float));
  beta_out_buffer.copy_to_host(actual_beta.data(), actual_beta.size() * sizeof(float));
  state_buffer.copy_to_host(actual_state.data(), actual_state.size() * sizeof(float));
  expect_close(actual_q, expected_q, "CUDA qwen35 fused conv/prepare q");
  expect_close(actual_k, expected_k, "CUDA qwen35 fused conv/prepare k");
  expect_close(actual_v, expected_v, "CUDA qwen35 fused conv/prepare v");
  expect_close(actual_g, expected_g, "CUDA qwen35 fused conv/prepare g");
  expect_close(actual_beta, expected_beta, "CUDA qwen35 fused conv/prepare beta");
  expect_close(actual_state, expected_state, "CUDA qwen35 fused conv/prepare state");
}

void compare_headwise_rms_norm() {
  constexpr std::uint64_t kStateSize = 4;
  constexpr std::uint64_t kHeadCount = 5;
  constexpr float kEpsilon = 0.0001F;
  const auto total_value_count = static_cast<std::size_t>(kStateSize * kHeadCount);
  std::vector<float> input(total_value_count);
  std::vector<float> weight(static_cast<std::size_t>(kStateSize));
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((static_cast<int>((i * 5) % 23) - 11)) * 0.0375F;
  }
  for (std::size_t i = 0; i < weight.size(); ++i) {
    weight[i] = 0.5F + static_cast<float>(i) * 0.125F;
  }

  const auto expected = cpu_qwen35_headwise_rms_norm(input, weight, kStateSize, kHeadCount,
                                                     kEpsilon);

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(total_value_count * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));

  const auto result = cubulate::cuda::qwen35_headwise_rms_norm_f32_device_into(
      input_buffer, weight_buffer, output_buffer, kStateSize, kHeadCount, kEpsilon);
  expect(result.device_index == 0, "unexpected headwise RMS device");
  expect(result.state_size == kStateSize, "unexpected headwise RMS state_size");
  expect(result.head_count == kHeadCount, "unexpected headwise RMS head_count");

  std::vector<float> actual(total_value_count);
  output_buffer.copy_to_host(actual.data(), total_value_count * sizeof(float));
  expect_close(actual, expected, "CUDA qwen35 headwise RMS");
}

void compare_validation() {
  std::vector<float> current(8, 1.0F);
  std::vector<float> weight(32, 0.25F);

  cubulate::cuda::DeviceBuffer current_buffer(current.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer state_buffer(24 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(current.size() * sizeof(float), 0);
  current_buffer.copy_from_host(current.data(), current.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));
  state_buffer.fill_zero();

  bool rejected_zero_kernel = false;
  try {
    (void)cubulate::cuda::qwen35_conv_step_f32_device_into(current_buffer, weight_buffer, state_buffer,
                                                       output_buffer, 0, 8);
  } catch (const std::exception&) {
    rejected_zero_kernel = true;
  }
  expect(rejected_zero_kernel, "qwen35 conv should reject zero kernel size");

  cubulate::cuda::DeviceBuffer small_state(sizeof(float), 0);
  bool rejected_small_state = false;
  try {
    (void)cubulate::cuda::qwen35_conv_step_f32_device_into(current_buffer, weight_buffer, small_state,
                                                       output_buffer, 4, 8);
  } catch (const std::exception&) {
    rejected_small_state = true;
  }
  expect(rejected_small_state, "qwen35 conv should reject too-small state");

  cubulate::cuda::DeviceBuffer small_output(sizeof(float), 0);
  bool rejected_small_output = false;
  try {
    (void)cubulate::cuda::qwen35_conv_step_f32_device_into(current_buffer, weight_buffer, state_buffer,
                                                       small_output, 4, 8);
  } catch (const std::exception&) {
    rejected_small_output = true;
  }
  expect(rejected_small_output, "qwen35 conv should reject too-small output");

  cubulate::cuda::DeviceBuffer q_buffer(8 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer k_buffer(8 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer v_buffer(8 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer g_buffer(2 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer beta_buffer(2 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer deltanet_state_buffer(8 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer deltanet_output_buffer(8 * sizeof(float), 0);
  q_buffer.copy_from_host(current.data(), 8 * sizeof(float));
  k_buffer.copy_from_host(current.data(), 8 * sizeof(float));
  v_buffer.copy_from_host(current.data(), 8 * sizeof(float));
  g_buffer.copy_from_host(current.data(), 2 * sizeof(float));
  beta_buffer.copy_from_host(current.data(), 2 * sizeof(float));
  deltanet_state_buffer.fill_zero();

  bool rejected_zero_state_size = false;
  try {
    (void)cubulate::cuda::qwen35_gated_delta_net_f32_device_into(
        q_buffer, k_buffer, v_buffer, g_buffer, beta_buffer, deltanet_state_buffer,
        deltanet_output_buffer, 0, 2);
  } catch (const std::exception&) {
    rejected_zero_state_size = true;
  }
  expect(rejected_zero_state_size, "qwen35 deltanet should reject zero state_size");

  cubulate::cuda::DeviceBuffer small_deltanet_state(sizeof(float), 0);
  bool rejected_small_deltanet_state = false;
  try {
    (void)cubulate::cuda::qwen35_gated_delta_net_f32_device_into(
        q_buffer, k_buffer, v_buffer, g_buffer, beta_buffer, small_deltanet_state,
        deltanet_output_buffer, 4, 2);
  } catch (const std::exception&) {
    rejected_small_deltanet_state = true;
  }
  expect(rejected_small_deltanet_state, "qwen35 deltanet should reject too-small state");

  cubulate::cuda::DeviceBuffer prepare_conv_buffer(40 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prepare_alpha_buffer(4 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prepare_beta_buffer(4 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prepare_dt_bias_buffer(4 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prepare_ssm_a_buffer(4 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prepare_q_buffer(16 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prepare_k_buffer(16 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prepare_v_buffer(16 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prepare_g_buffer(4 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prepare_beta_out_buffer(4 * sizeof(float), 0);

  bool rejected_bad_prepare_heads = false;
  try {
    (void)cubulate::cuda::qwen35_prepare_f32_device_into(
        prepare_conv_buffer, prepare_alpha_buffer, prepare_beta_buffer, prepare_dt_bias_buffer,
        prepare_ssm_a_buffer, prepare_q_buffer, prepare_k_buffer, prepare_v_buffer,
        prepare_g_buffer, prepare_beta_out_buffer, 4, 3, 4, 0.001F);
  } catch (const std::exception&) {
    rejected_bad_prepare_heads = true;
  }
  expect(rejected_bad_prepare_heads, "qwen35 prepare should reject non-repeatable head geometry");

  cubulate::cuda::DeviceBuffer small_norm_weight(sizeof(float), 0);
  bool rejected_small_headwise_rms_weight = false;
  try {
    (void)cubulate::cuda::qwen35_headwise_rms_norm_f32_device_into(
        prepare_q_buffer, small_norm_weight, prepare_k_buffer, 4, 2, 0.001F);
  } catch (const std::exception&) {
    rejected_small_headwise_rms_weight = true;
  }
  expect(rejected_small_headwise_rms_weight,
         "qwen35 headwise RMS should reject too-small weight");
}

}  // namespace

int main() {
  try {
    compare_conv_step();
    compare_batched_conv_step();
    compare_batched_prepare();
    compare_batched_state128_deltanet();
    compare_gated_delta_net();
    compare_state128_gated_delta_headwise_rms_fusion();
    compare_prepare();
    compare_fused_conv_prepare_state128();
    compare_headwise_rms_norm();
    compare_validation();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA qwen35 hybrid test failed: " << error.what() << "\n";
    return 1;
  }
}
