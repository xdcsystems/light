// SPDX-License-Identifier: MIT
// include/audio/vocos_contract.hpp
// SDK-free tensor IO contract, Mel-100 packing, and 513-bin log-mag/phase unpacking for Vocos RKNN.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "audio/vocos_istft.hpp"
#include "audio/voice_latent_bank.hpp"
#include "core/status.hpp"
#include "npu/rknn_tensor_attr.hpp"

namespace light_ai::audio
{

inline constexpr std::size_t kVocosContextPadFrames = 27u;
inline constexpr std::size_t kVocosContextTotalPad = 2u * kVocosContextPadFrames;
inline constexpr std::size_t kVocosWindowMinOutputFrames = 1u;
inline constexpr std::size_t kVocosWindowMaxOutputFrames = 32u;
inline constexpr std::size_t kVocosWindowMaxInputFrames = kVocosContextTotalPad + kVocosWindowMaxOutputFrames;

enum class VocosOutputLayout : uint8_t
{
    SplitTwoTensors = 0u,
    PackedSingleTensor = 1u
};

enum class VocosModelMode : uint8_t
{
    SingleFrame = 0u,
    ContextWindow = 1u
};

struct VocosIoContract
{
    std::size_t input_frames = 1u;
    std::size_t output_frames = 1u;
    std::size_t expected_in_bytes = 0u;
    std::size_t expected_out0_bytes = 0u;
    std::size_t expected_out1_bytes = 0u;
    uint32_t in_n_dims = 0u;
    std::array<uint32_t, rknn_tensor::kMaxTensorDims> in_dims {};
    uint32_t out0_n_dims = 0u;
    std::array<uint32_t, rknn_tensor::kMaxTensorDims> out0_dims {};
    uint32_t out1_n_dims = 0u;
    std::array<uint32_t, rknn_tensor::kMaxTensorDims> out1_dims {};
    rknn_tensor::TensorDType in_dtype = rknn_tensor::TensorDType::Unknown;
    rknn_tensor::TensorDType out0_dtype = rknn_tensor::TensorDType::Unknown;
    rknn_tensor::TensorDType out1_dtype = rknn_tensor::TensorDType::Unknown;
    VocosOutputLayout out_layout = VocosOutputLayout::SplitTwoTensors;
    VocosModelMode mode = VocosModelMode::SingleFrame;
    bool valid = false;
};

// Validates single-frame or context-window Vocos RKNN input/output tensor descriptors fail-closed.
// Single-frame mode accepts [1, 100], [1, 100, 1], or [1, 1, 100] FP16/FP32 input and either:
//   - 2 outputs of shape [1, 513], [1, 513, 1], or [1, 1, 513] (log-mag, phase), or
//   - 1 planar packed output of shape [1, 1026], [1, 1026, 1], [1, 1, 1026], or [1, 2, 513].
// Context-window mode accepts 1 FP16/FP32 input [1, 100, 54 + N] and 1 FP16/FP32 output [1, 1026, N]
// with N in [1, 32] (band-major layout; output frame n corresponds to input frame 27 + n).
// Never mutates out_contract on error.
Status validate_vocos_io_contract( const rknn_tensor::TensorAttrDesc& in_desc,
                                   const rknn_tensor::TensorAttrDesc* out_descs,
                                   std::size_t out_count,
                                   VocosIoContract& out_contract ) noexcept;

// Packs 100 FP16 Mel bins into the validated single-frame Vocos input buffer (FP16 or FP32).
// Rejects any non-finite Mel bin before writing dst (zero error-path mutation).
Status pack_vocos_mel_frame( const VocosIoContract& contract,
                             const uint16_t* mel_100_fp16,
                             uint8_t* dst,
                             std::size_t dst_cap ) noexcept;

// Packs frame_count (54 + N) frame-major FP16 Mel frames (mel_frames_fp16[t * 100 + b])
// into the validated context-window band-major input buffer: dst_elem[b * (54 + N) + t].
// Rejects any non-finite Mel bin before writing dst (zero error-path mutation).
Status pack_vocos_mel_window( const VocosIoContract& contract,
                              const uint16_t* mel_frames_fp16,
                              std::size_t frame_count,
                              uint8_t* dst,
                              std::size_t dst_cap ) noexcept;

// Unpacks 513 log-mag and 513 phase bins from single-frame Vocos output buffer(s) into FP16,
// applying linear gain_scale in log-mag domain and clamping log-mag to [-11, 11].
// Rejects non-finite outputs, FP16 phase overflow, or invalid gain_scale before mutating caller buffers.
Status unpack_vocos_mag_phase( const VocosIoContract& contract,
                               float gain_scale,
                               const uint8_t* out0,
                               std::size_t out0_bytes,
                               const uint8_t* out1,
                               std::size_t out1_bytes,
                               uint16_t* out_mag_513_fp16,
                               uint16_t* out_phase_513_fp16 ) noexcept;

// Unpacks N context-window frames from band-major [1, 1026, N] output:
//   log-mag: out0[k * N + n], phase: out0[(513 + k) * N + n]
// into frame-major caller buffers out_mag_fp16[n * 513 + k] and out_phase_fp16[n * 513 + k].
// Validates all N * 1026 elements before mutating caller buffers (zero heap alloc, zero error-path mutation).
Status unpack_vocos_mag_phase_window( const VocosIoContract& contract,
                                      float gain_scale,
                                      const uint8_t* out0,
                                      std::size_t out0_bytes,
                                      uint16_t* out_mag_fp16,
                                      std::size_t out_mag_elems,
                                      uint16_t* out_phase_fp16,
                                      std::size_t out_phase_elems ) noexcept;

}  // namespace light_ai::audio
