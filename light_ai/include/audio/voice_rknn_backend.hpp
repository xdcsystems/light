// SPDX-License-Identifier: MIT
// include/audio/voice_rknn_backend.hpp
// RKNN NPU CORE_2 backend adapter for VoiceNpuStage (GenericTensor IO, system-dma32, zero heap).
// Included only by light-ai-voice (depends on npu/rknn_engine.hpp and <rknn_api.h>).

#pragma once

#include <array>
#include <cstddef>
#include <optional>

#include "audio/voice_npu_stage.hpp"
#include "core/non_copyable.hpp"
#include "npu/rknn_engine.hpp"
#include "npu/rknn_tensor_attr.hpp"

class Log;

namespace light_ai::audio
{

constexpr std::size_t kVoiceModelSlotCount = 3u;

struct VoiceSlotIoMeta
{
    rknn_tensor::TensorAttrDesc in_desc {};
    rknn_tensor::TensorBytePlan in_plan {};
    rknn_tensor::TensorAttrDesc out_desc {};
    std::size_t expected_out_bytes = 0u;
    bool valid = false;
};

// Owns up to 3 RknnEngine instances (KWS, ASR, TTS) strictly bound to RKNN_NPU_CORE_2.
// All calls are serialized by VoiceNpuStage's intra-process PiMutex.
class VoiceRknnBackend : private NonMovable<VoiceRknnBackend>
{
public:
    explicit VoiceRknnBackend( const Log& log ) noexcept : log_( log ) {}
    ~VoiceRknnBackend() { unload_all(); }

    VoiceNpuOps make_ops() noexcept;
    void unload_all() noexcept;

    Status load_slot( VoiceModelSlot slot, const char* path, unsigned core_mask,
                      int input_slots, bool require_dma32 ) noexcept;
    void unload_slot( VoiceModelSlot slot ) noexcept;
    Status query_slot_io( VoiceModelSlot slot,
                          rknn_tensor::TensorAttrDesc& out_in,
                          rknn_tensor::TensorAttrDesc& out_out ) const noexcept;
    Status infer_slot( VoiceModelSlot slot, int in_slot,
                       const void* in_data, std::size_t in_bytes,
                       void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept;

private:
    const Log& log_;
    std::array<std::optional<RknnEngine>, kVoiceModelSlotCount> slots_ {};
    std::array<int, kVoiceModelSlotCount> slot_input_slots_ {};
    std::array<VoiceSlotIoMeta, kVoiceModelSlotCount> slot_io_ {};
};

}  // namespace light_ai::audio
