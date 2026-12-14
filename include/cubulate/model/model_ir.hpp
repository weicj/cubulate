#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cubulate::model {

// These enums describe model semantics.  They intentionally do not name a
// backend, storage format, or kernel implementation.
enum class DataType {
  Unknown,
  F32,
  F16,
  BF16,
  I8,
  I4,
};

enum class TensorRole {
  Unknown,
  TokenEmbedding,
  OutputProjection,
  OutputNorm,
  AttentionNorm,
  AttentionQ,
  AttentionK,
  AttentionV,
  AttentionQkv,
  AttentionQNorm,
  AttentionKNorm,
  AttentionOutput,
  FfnNorm,
  FfnGate,
  FfnUp,
  FfnDown,
  MoEGate,
  MoEExpertGate,
  MoEExpertUp,
  MoEExpertDown,
  ShortconvInput,
  ShortconvKernel,
  ShortconvOutput,
  SsmAlpha,
  SsmBeta,
  SsmOutput,
  MtpEmbedding,
  MtpOutput,
  Auxiliary,
};

enum class NodeKind {
  Embedding,
  Norm,
  Linear,
  QkvProjection,
  RotaryEmbedding,
  Attention,
  Ffn,
  MoE,
  Conv1d,
  Ssm,
  ResidualAdd,
  OutputNorm,
  Logits,
  MtpHead,
};

enum class BlockKind {
  Standard,
  Attention,
  Recurrent,
  Hybrid,
  MoE,
  Custom,
};

enum class StateSlotKind {
  KeyValue,
  SlidingWindowKeyValue,
  Recurrent,
  Convolution,
  Mtp,
};

enum class QuantizationGranularity {
  Unknown,
  PerTensor,
  PerChannel,
  PerGroup,
  Block,
};

struct ShapeDim {
  bool symbolic = false;
  std::uint64_t value = 0;
  std::string symbol;

  static ShapeDim constant(std::uint64_t value);
  static ShapeDim named(std::string symbol);

  bool valid() const noexcept;
};

struct Shape {
  std::vector<ShapeDim> dimensions;

  bool valid() const noexcept;
  bool empty() const noexcept { return dimensions.empty(); }
};

struct TensorBinding {
  TensorRole role = TensorRole::Unknown;
  std::string source_name;
  Shape shape;
  DataType dtype = DataType::Unknown;
  std::optional<std::uint64_t> block_index;
  bool optional = false;
};

struct NodeSpec {
  NodeKind kind = NodeKind::Linear;
  std::string name;
  std::vector<TensorRole> weight_roles;
  std::vector<std::string> state_reads;
  std::vector<std::string> state_writes;
  bool optional = false;
};

struct BlockSpec {
  std::uint64_t index = 0;
  BlockKind kind = BlockKind::Standard;
  // Block-level attention state semantics.  Adapters populate these fields;
  // runtime planners consume them without selecting a backend or kernel.
  std::uint64_t attention_head_count = 0;
  std::uint64_t key_value_head_count = 0;
  std::uint64_t key_head_dim = 0;
  std::uint64_t value_head_dim = 0;
  bool has_key_value_state = false;
  std::vector<NodeSpec> nodes;
  std::vector<TensorBinding> tensors;
};

struct StateSlotSpec {
  std::string name;
  StateSlotKind kind = StateSlotKind::KeyValue;
  Shape shape;
  DataType dtype = DataType::Unknown;
  bool quantized = false;
  std::uint64_t quantization_group_size = 0;
  bool supports_prefix_cache = false;
  bool supports_rollback = false;
};

struct StateSpec {
  std::vector<StateSlotSpec> slots;
};

// Position-encoding semantics shared by attention implementations.  The
// section values use rotary-pair units (two scalar dimensions per unit),
// matching GGUF Qwen3.5 mRoPE metadata while remaining backend-neutral.
struct RopeSpec {
  std::uint64_t dimension_count = 0;
  double frequency_base = 10000000.0;
  std::vector<std::uint64_t> dimension_sections;
};

// Logical quantization semantics.  These fields intentionally describe the
// model contract only; backend packing, tile layout, and kernel selection live
// outside ModelSpec.
struct QuantSpec {
  std::string scheme;
  std::uint8_t weight_bits = 0;
  std::uint8_t activation_bits = 0;
  std::uint8_t kv_cache_bits = 0;
  QuantizationGranularity weight_granularity = QuantizationGranularity::Unknown;
  std::uint64_t group_size = 0;
  bool symmetric = false;
  // Empty for uniform precision. When populated, weight_bits is zero and the
  // sorted values describe a deliberately mixed-precision source contract.
  std::vector<std::uint8_t> weight_bit_options;
};

// Provenance for a source or derived model artifact.  The source contract is
// deliberately an opaque fingerprint so its producer can evolve without
// coupling Model IR to a particular file format or backend.
struct ArtifactIdentity {
  std::string format;
  std::uint32_t schema_version = 1;
  std::string producer;
  std::string source_contract_fingerprint_algorithm;
  std::string source_contract_fingerprint;
};

struct MtpSpec {
  bool enabled = false;
  std::uint32_t draft_head_count = 0;
  std::uint32_t proposal_length = 0;
  std::uint64_t vocabulary_size = 0;
  bool shares_embedding = false;
  bool supports_rollback = false;
  std::vector<std::string> hidden_state_sources;
};

struct ValidationIssue {
  std::string code;
  std::string message;
};

struct ValidationResult {
  std::vector<ValidationIssue> issues;

  bool ok() const noexcept { return issues.empty(); }
};

struct ModelSpec {
  std::string architecture;
  std::string family;
  std::string revision;
  std::uint64_t vocabulary_size = 0;
  std::uint64_t hidden_size = 0;
  std::uint64_t layer_count = 0;
  std::uint64_t attention_head_count = 0;
  std::uint64_t key_value_head_count = 0;
  std::uint64_t head_dim = 0;
  std::uint64_t context_length = 0;
  DataType activation_dtype = DataType::F32;
  DataType weight_dtype = DataType::F16;
  bool tie_word_embeddings = false;
  // Architecture-neutral RMSNorm epsilon.  A missing value means that the
  // executor should use its backend/generic default rather than reopening
  // source-format metadata.
  std::optional<float> rms_norm_epsilon;
  std::vector<TensorBinding> tensors;
  std::vector<BlockSpec> blocks;
  StateSpec state;
  std::optional<RopeSpec> rope;
  std::optional<QuantSpec> quantization;
  std::optional<ArtifactIdentity> artifact;
  std::optional<MtpSpec> mtp;

  ValidationResult validate() const;
  std::string debug_json() const;
  std::uint64_t stable_hash() const;
};

std::string_view data_type_name(DataType type) noexcept;
std::string_view tensor_role_name(TensorRole role) noexcept;
std::string_view node_kind_name(NodeKind kind) noexcept;
std::string_view block_kind_name(BlockKind kind) noexcept;
std::string_view state_slot_kind_name(StateSlotKind kind) noexcept;
std::string_view quantization_granularity_name(QuantizationGranularity granularity) noexcept;

}  // namespace cubulate::model
