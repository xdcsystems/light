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

enum class VocosOutputLayout : uint8_t
{
    SplitTwoTensors = 0u,
    PackedSingleTensor = 1u
};

struct VocosIoContract
{
    std::size_t input_frames = 1u;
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
    bool valid = false;
};

// Validates 1-frame Vocos RKNN input/output tensor descriptors fail-closed.
// Accepts [1, 100], [1, 100, 1], or [1, 1, 100] FP16/FP32 input and either:
//   - 2 outputs of shape [1, 513], [1, 513, 1], or [1, 1, 513] (log-mag, phase), or
//   - 1 planar packed output of shape [1, 1026], [1, 1026, 1], [1, 1, 1026], or [1, 2, 513]
//     (513 log-mag followed by 513 phase; interleaved [1, 513, 2] is explicitly rejected).
// Never mutates out_contract on error.
Status validate_vocos_io_contract( const rknn_tensor::TensorAttrDesc& in_desc,
                                   const rknn_tensor::TensorAttrDesc* out_descs,
                                   std::size_t out_count,
                                   VocosIoContract& out_contract ) noexcept;

// Packs 100 FP16 Mel bins into the validated Vocos input buffer (FP16 or FP32).
// Rejects any non-finite Mel bin before writing dst (zero error-path mutation).
Status pack_vocos_mel_frame( const VocosIoContract& contract,
                             const uint16_t* mel_100_fp16,
                             uint8_t* dst,
                             std::size_t dst_cap ) noexcept;

// Unpacks 513 log-mag and 513 phase bins from Vocos output buffer(s) into FP16,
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

}  // namespace light_ai::audio
