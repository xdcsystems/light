// SPDX-License-Identifier: MIT
// include/audio/voice_npu_stage.hpp
// Exclusive NPU CORE_2 voice pipeline stage (KWS always-on, ASR INT8 / TTS lazy-loaded with
// MemAvailable >= 1000 MiB gate, intra-process PiMutex serialization, EventFd barge-in abort < 200 ms).
// SDK-free header: zero <rknn_api.h> dependency so host unit tests exercise 100% of state logic.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "audio/kws_mel_window.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "npu/rknn_tensor_attr.hpp"
#include "platform/event_fd.hpp"
#include "platform/pi_mutex.hpp"

class Log;

namespace light_ai::audio
{

// RKNN_NPU_CORE_2 (4u) is exclusively owned by light-ai-voice. CORE_0 and CORE_1 stay reserved for light_ai.
constexpr unsigned kVoiceNpuCoreMask = rknn_tensor::kCoreMask2;
constexpr uint64_t kVoiceLazyLoadMinMemAvailableKiB = 1000u * 1024u;  // 1000 MiB hard gate
constexpr uint32_t kVoiceMaxRssBudgetMiB = 260u;
constexpr uint32_t kVoiceBargeInHardGateMs = 200u;
constexpr uint32_t kVoiceBargeInTargetMs = 150u;
constexpr int kVoiceMinInputSlots = 1;
constexpr std::size_t kVoiceModelSlotCount = 4u;
constexpr int kVoiceMaxInputSlots = 2;
constexpr int kVoiceMaxTotalDma32Slots = 6;  // per-slot caps {1, 2, 2, 1} <= 6 system-dma32 buffers
constexpr std::array<int, kVoiceModelSlotCount> kVoiceSlotMaxInputSlots = { 1, 2, 2, 1 };
static_assert( kVoiceSlotMaxInputSlots[0] + kVoiceSlotMaxInputSlots[1] +
               kVoiceSlotMaxInputSlots[2] + kVoiceSlotMaxInputSlots[3] <= kVoiceMaxTotalDma32Slots );
constexpr std::size_t kVoiceMaxDma32Bytes = 2u * 1024u * 1024u;
constexpr std::size_t kProcMeminfoMaxReadBytes = 16384u;

enum class VoiceModelSlot : uint8_t
{
    Kws = 0,
    Asr = 1,
    Tts = 2,
    Predictor = 3,
};

enum class VoiceState : uint8_t
{
    Stopped = 0,
    IdleListening = 1,
    AsrActive = 2,
    TtsSynthesizing = 3,
    Faulted = 4,
};

struct VoiceNpuConfig
{
    std::string kws_model_path;
    std::string asr_model_path;
    std::string tts_model_path;
    std::string predictor_model_path;
    std::string proc_meminfo_path = "/proc/meminfo";
    unsigned npu_core_mask = kVoiceNpuCoreMask;
    uint64_t min_mem_available_kib = kVoiceLazyLoadMinMemAvailableKiB;
    int input_slots = kVoiceMaxInputSlots;
    bool require_dma32 = true;
    uint32_t barge_in_hard_gate_ms = kVoiceBargeInHardGateMs;
    bool vocos_priority_enabled = false;
};

struct VoiceNpuStats
{
    uint64_t kws_runs = 0;
    uint64_t asr_runs = 0;
    uint64_t tts_chunks = 0;
    uint64_t predictor_runs = 0;
    uint64_t predictor_vetoed = 0;
    uint64_t barge_in_aborts = 0;
    uint64_t lazy_load_denials = 0;
    uint64_t deferred_by_vocos_priority = 0;
    uint64_t barge_in_last_us = 0;
    uint64_t barge_in_max_us = 0;
    uint64_t last_mem_available_kib = 0;
    bool kws_loaded = false;
    bool asr_loaded = false;
    bool tts_loaded = false;
    bool predictor_loaded = false;
    VoiceState state = VoiceState::Stopped;
    Errc last_error = Errc::Ok;
};

// C-style function pointer table for NPU slot lifecycle and inference (zero virtuals).
// Production binary wires VoiceRknnBackend::make_ops(); unit tests wire deterministic mocks.
struct VoiceNpuOps
{
    void* ctx = nullptr;
    Status ( *load )( void* ctx, VoiceModelSlot slot, const char* path,
                      unsigned core_mask, int input_slots, bool require_dma32 ) noexcept = nullptr;
    void ( *unload )( void* ctx, VoiceModelSlot slot ) noexcept = nullptr;
    Status ( *infer )( void* ctx, VoiceModelSlot slot, int in_slot,
                       const void* in_data, std::size_t in_bytes,
                       void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept = nullptr;
    Status ( *read_mem_available_kib )( const void* ctx, uint64_t& out_kib ) noexcept = nullptr;
    // Optional only for SDK-free mock tests (contract validation is skipped and kws_io_contract()
    // returns Errc::Absent). Mandatory for production backends (VoiceRknnBackend always wires it).
    Status ( *query_slot_io )( const void* ctx, VoiceModelSlot slot,
                               rknn_tensor::TensorAttrDesc& out_in,
                               rknn_tensor::TensorAttrDesc& out_out ) noexcept = nullptr;
};

// Pure validation and /proc/meminfo parsing helpers (fail-closed, zero error-path mutation).
Status validate_voice_npu_config( const VoiceNpuConfig& cfg ) noexcept;
Status parse_mem_available_kib( std::string_view meminfo_text, uint64_t& out_kib ) noexcept;
Status read_mem_available_kib( uint64_t& out_kib, const char* path = "/proc/meminfo" ) noexcept;
Status check_lazy_load_budget( uint64_t mem_available_kib, uint64_t min_required_kib ) noexcept;
int voice_slot_input_cap( VoiceModelSlot slot ) noexcept;
int effective_voice_input_slots( VoiceModelSlot slot, int requested_slots ) noexcept;

// Serializes all KWS / ASR / TTS execution on RKNN_NPU_CORE_2 under a single intra-process PiMutex.
// Single-owner lifecycle for start()/stop(); request_barge_in(), stats(), state() are thread-safe.
class VoiceNpuStage : private NonMovable<VoiceNpuStage>
{
public:
    VoiceNpuStage() noexcept = default;
    ~VoiceNpuStage() { stop(); }

    // Loads always-on KWS model strictly on RKNN_NPU_CORE_2.
    // external_barge_in_efd (optional, caller-owned) must outlive stop().
    // Callers reusing an external_barge_in_efd across stop() -> start() restarts must drain it before start().
    Status start( const VoiceNpuConfig& cfg, const VoiceNpuOps& ops, const Log* log = nullptr,
                  light_ai::platform::EventFd* external_barge_in_efd = nullptr ) noexcept;

    // Idempotent shutdown: signals abort, acquires PiMutex, unloads TTS -> ASR -> KWS.
    void stop() noexcept;

    // Runs always-on KWS inference on CORE_2. Fails closed without mutating out_bytes on error.
    // Precondition: out_cap >= kws_io_contract().expected_out_bytes. On infer failure, out_data is unspecified.
    Status run_kws( const void* mel_data, std::size_t mel_bytes,
                    void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept;

    // True when KWS is disabled at startup (omitted --kws-model or incompatible tensor contract) while ASR/TTS stay active.
    bool kws_disabled() const noexcept;

    // Returns the validated KWS I/O contract when ops.query_slot_io was provided.
    // Fails closed with Errc::Absent without mutating out_contract when unavailable.
    Status kws_io_contract( KwsIoContract& out_contract ) const noexcept;

    // Lazy-loads ASR INT8 after verifying MemAvailable >= min_mem_available_kib.
    Status ensure_asr_loaded() noexcept;
    Status run_asr( const void* mel_data, std::size_t mel_bytes,
                    void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept;

    // Lazy-loads TTS after verifying MemAvailable >= min_mem_available_kib.
    Status ensure_tts_loaded() noexcept;

    // Runs one bounded TTS synthesis chunk. Checks barge-in abort before lazy-load,
    // before infer(), and after infer(). On abort: sets out_aborted = true, out_bytes = 0,
    // transitions cleanly to IdleListening, records latency, and returns Ok with zero corruption.
    Status run_tts_step( const void* token_data, std::size_t token_bytes,
                         void* out_pcm, std::size_t out_cap, std::size_t& out_bytes,
                         bool& out_aborted ) noexcept;

    // Lock-free barge-in trigger (safe from VAD/ALSA capture thread or SignalWaiter).
    void request_barge_in() noexcept;
    void clear_barge_in() noexcept;
    bool barge_in_requested() const noexcept { return abort_req_.load( std::memory_order_acquire ); }

    // Lock-free CORE_2 Vocos/TTS priority hint: defers ASR while Vocos synthesis is active.
    void set_vocos_priority_active( bool active ) noexcept;
    bool vocos_priority_active() const noexcept;

    // Executes a bounded NPU CORE_2 callback under the stage's single PiMutex (prevents RKNN trap #329).
    // Fails closed with Errc::Invalid if `fn` is null or Errc::Absent if stage is not started.
    Status run_serialized_core2( Status ( *fn )( const void* ) noexcept, const void* ctx ) noexcept;

    // Explicitly releases lazy slots to reclaim RAM on memory pressure or utterance end.
    void unload_tts() noexcept;
    // Lazy-loads and executes the 4th CORE_2 slot (Fast Predictor) with double veto check
    // on abort_req_ and vocos_priority_active_ both before and after acquiring npu_mx_.
    Status ensure_predictor_loaded() noexcept;
    Status run_predictor( const void* feat_data, std::size_t feat_bytes,
                          void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept;
    void unload_predictor() noexcept;
    void unload_asr() noexcept;

    VoiceNpuStats stats() const noexcept;
    VoiceState state() const noexcept;
    int barge_in_fd() const noexcept;

private:
    Status read_available_mem_locked( uint64_t& out_kib ) const noexcept;
    Status ensure_lazy_slot_locked( VoiceModelSlot slot, const std::string& path, bool& loaded_flag ) noexcept;
    Status check_predictor_veto( const char* reason ) noexcept;
    void set_state_locked( VoiceState next ) noexcept;
    void complete_barge_in_locked() noexcept;

private:
    mutable light_ai::platform::PiMutex npu_mx_;
    VoiceNpuConfig cfg_ {};
    VoiceNpuOps ops_ {};
    const Log* log_ = nullptr;

    light_ai::platform::EventFd own_barge_in_efd_;
    std::atomic<light_ai::platform::EventFd*> active_barge_in_efd_ { nullptr };
    std::atomic<bool> abort_req_ { false };
    std::atomic<int64_t> abort_req_us_ { 0 };
    std::atomic<VoiceState> state_ { VoiceState::Stopped };
    std::atomic<bool> vocos_priority_enabled_ { false };
    std::atomic<bool> vocos_priority_active_ { false };
    std::atomic<uint64_t> deferred_by_vocos_priority_ { 0u };
    std::atomic<uint64_t> predictor_vetoed_ { 0u };

    bool kws_disabled_ = false;
    KwsIoContract kws_contract_ {};
    VoiceNpuStats stats_ {};
    bool started_ = false;
};

}  // namespace light_ai::audio
