// SPDX-License-Identifier: MIT
// include/audio/vocos_rknn_backend.hpp
// Thin RKNN NPU CORE_2 backend for Vocos FP16 Producer A synthesis (serialized via VoiceNpuStage).

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "audio/vocos_contract.hpp"
#include "audio/voice_latent_bank.hpp"
#include "audio/voice_npu_stage.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "npu/rknn_engine.hpp"

class Log;

namespace light_ai::audio
{

class VocosRknnBackend;

struct VocosRknnLoadCall
{
    VocosRknnBackend* backend = nullptr;
    const char* model_path = nullptr;
    VoiceNpuStage* npu = nullptr;
    bool require_dma32 = false;
};

struct VocosRknnUnloadCall
{
    VocosRknnBackend* backend = nullptr;
};

struct VocosRknnSynthCall
{
    VocosRknnBackend* backend = nullptr;
    const uint16_t* mel_100_fp16 = nullptr;
    float gain_scale = 1.0f;
    uint16_t* out_mag_513_fp16 = nullptr;
    uint16_t* out_phase_513_fp16 = nullptr;
};

struct VocosRknnWindowSynthCall
{
    VocosRknnBackend* backend = nullptr;
    const uint16_t* mel_frames_fp16 = nullptr;
    std::size_t frame_count = 0u;
    float gain_scale = 1.0f;
    uint16_t* out_mag_fp16 = nullptr;
    std::size_t out_mag_elems = 0u;
    uint16_t* out_phase_fp16 = nullptr;
    std::size_t out_phase_elems = 0u;
};

Status vocos_serialized_load_cb( const void* raw_ctx ) noexcept;
Status vocos_serialized_unload_cb( const void* raw_ctx ) noexcept;
Status vocos_serialized_run_cb( const void* raw_ctx ) noexcept;
Status vocos_serialized_run_window_cb( const void* raw_ctx ) noexcept;

// Loads a single Vocos RKNN model pinned strictly to RKNN_NPU_CORE_2 (mask 4) before mlockall().
// Entire CORE_2 RKNN lifecycle (load, synth_frame, synth_window, unload) is serialized through
// VoiceNpuStage::run_serialized_core2() (trap #329). VoiceNpuStage must outlive VocosRknnBackend.
class VocosRknnBackend : private NonMovable<VocosRknnBackend>
{
public:
    explicit VocosRknnBackend( const Log& log ) noexcept : log_( log ) {}
    ~VocosRknnBackend() noexcept { unload(); }

    Status load( std::string_view model_path, VoiceNpuStage& npu, bool require_dma32 = false ) noexcept;
    void unload() noexcept;

    bool loaded() const noexcept { return engine_.has_value() && contract_.valid && npu_ != nullptr; }
    const VocosIoContract& contract() const noexcept { return contract_; }

    // Single-frame entry point serialized under VoiceNpuStage's single CORE_2 PiMutex.
    Status synth_frame( const uint16_t* mel_100_fp16,
                        float gain_scale,
                        uint16_t* out_mag_513_fp16,
                        uint16_t* out_phase_513_fp16 ) noexcept;

    // Context-window entry point serialized under VoiceNpuStage's single CORE_2 PiMutex.
    Status synth_window( const uint16_t* mel_frames_fp16,
                         std::size_t frame_count,
                         float gain_scale,
                         uint16_t* out_mag_fp16,
                         std::size_t out_mag_elems,
                         uint16_t* out_phase_fp16,
                         std::size_t out_phase_elems ) noexcept;

    // Returns C-style VocosFrameSynthFn callback compatible with VoiceLatentContext::synth_fn.
    VocosFrameSynthFn synth_fn() const noexcept;

    // Returns C-style VocosWindowSynthFn callback compatible with VoiceLatentContext::window_synth_fn.
    VocosWindowSynthFn window_synth_fn() const noexcept;

private:
    friend Status vocos_serialized_load_cb( const void* raw_ctx ) noexcept;
    friend Status vocos_serialized_unload_cb( const void* raw_ctx ) noexcept;
    friend Status vocos_serialized_run_cb( const void* raw_ctx ) noexcept;
    friend Status vocos_serialized_run_window_cb( const void* raw_ctx ) noexcept;

    // Caller must hold VoiceNpuStage's CORE_2 PiMutex (or, for unload_locked, have stopped npu_).
    Status load_locked( const char* model_path, VoiceNpuStage& npu, bool require_dma32 ) noexcept;
    void unload_locked() noexcept;
    Status synth_frame_locked( const uint16_t* mel_100_fp16,
                               float gain_scale,
                               uint16_t* out_mag_513_fp16,
                               uint16_t* out_phase_513_fp16 ) noexcept;
    Status synth_window_locked( const uint16_t* mel_frames_fp16,
                                std::size_t frame_count,
                                float gain_scale,
                                uint16_t* out_mag_fp16,
                                std::size_t out_mag_elems,
                                uint16_t* out_phase_fp16,
                                std::size_t out_phase_elems ) noexcept;

    const Log& log_;
    std::optional<RknnEngine> engine_;
    VocosIoContract contract_ {};
    VoiceNpuStage* npu_ = nullptr;
};

}  // namespace light_ai::audio
