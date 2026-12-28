// SPDX-License-Identifier: MIT
// src/audio/voice_npu_stage.cpp
// Exclusive NPU CORE_2 voice pipeline stage implementation (SDK-free state, MemAvailable gate, barge-in).

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <mutex>
#include <string_view>
#include <unistd.h>

#include "audio/voice_npu_stage.hpp"
#include "core/log.hpp"
#include "core/perf_clock.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::audio
{

namespace
{

constexpr std::string_view kMemAvailableKey = "MemAvailable:";
constexpr std::string_view kMemUnitKb = "kB";

std::string_view trim_left_ws( std::string_view text ) noexcept
{
    while ( !text.empty() && ( text.front() == ' ' || text.front() == '\t' ) )
        text.remove_prefix( 1u );
    return text;
}

std::string_view trim_right_ws( std::string_view text ) noexcept
{
    while ( !text.empty() && ( text.back() == ' ' || text.back() == '\t' || text.back() == '\r' ) )
        text.remove_suffix( 1u );
    return text;
}

Status parse_mem_available_line( std::string_view line, uint64_t& out_kib ) noexcept
{
    const std::string_view rest = trim_left_ws( line.substr( kMemAvailableKey.size() ) );
    if ( rest.empty() )
        return make_status( Errc::Invalid, "MemAvailable value missing" );

    uint64_t parsed = 0;
    const char* const begin = rest.data();
    const char* const end = rest.data() + rest.size();
    const auto res = std::from_chars( begin, end, parsed );
    if ( res.ec != std::errc {} || res.ptr == begin || parsed == 0u )
        return make_status( Errc::Invalid, "MemAvailable value is not a positive integer" );

    const std::string_view tail = trim_right_ws( trim_left_ws( std::string_view( res.ptr, static_cast<std::size_t>( end - res.ptr ) ) ) );
    if ( tail != kMemUnitKb )
        return make_status( Errc::Invalid, "MemAvailable unit must be kB" );

    out_kib = parsed;
    return {};
}

bool ops_valid( const VoiceNpuOps& ops ) noexcept
{
    return ops.load != nullptr && ops.unload != nullptr && ops.infer != nullptr;
}

Status check_kws_contract( const VoiceNpuOps& ops, KwsIoContract& out_contract, bool& out_mismatch ) noexcept
{
    out_mismatch = false;
    if ( ops.query_slot_io == nullptr )
        return {};
    rknn_tensor::TensorAttrDesc in_desc {};
    rknn_tensor::TensorAttrDesc out_desc {};
    const Status qst = ops.query_slot_io( ops.ctx, VoiceModelSlot::Kws, in_desc, out_desc );
    if ( !qst.ok() )
        return qst;
    const Status cst = validate_kws_io_contract( in_desc, out_desc, out_contract );
    if ( !cst.ok() )
    {
        out_mismatch = true;
        return cst;
    }
    return {};
}

}  // namespace

Status validate_voice_npu_config( const VoiceNpuConfig& cfg ) noexcept
{
    if ( cfg.npu_core_mask != kVoiceNpuCoreMask )
        return make_status( Errc::Invalid, "VoiceNpuStage must run strictly on RKNN_NPU_CORE_2 (4)" );
    if ( cfg.input_slots < kVoiceMinInputSlots || cfg.input_slots > kVoiceMaxInputSlots )
        return make_status( Errc::Invalid, "VoiceNpuConfig input_slots must be in [1, 2]" );
    if ( cfg.min_mem_available_kib == 0u )
        return make_status( Errc::Invalid, "VoiceNpuConfig min_mem_available_kib must be > 0" );
    if ( cfg.barge_in_hard_gate_ms == 0u || cfg.barge_in_hard_gate_ms > kVoiceBargeInHardGateMs )
        return make_status( Errc::Invalid, "VoiceNpuConfig barge_in_hard_gate_ms must be in [1, 200]" );
    return {};
}

Status parse_mem_available_kib( std::string_view meminfo_text, uint64_t& out_kib ) noexcept
{
    std::size_t pos = 0;
    while ( pos < meminfo_text.size() )
    {
        const std::size_t nl = meminfo_text.find( '\n', pos );
        const std::size_t end = ( nl == std::string_view::npos ) ? meminfo_text.size() : nl;
        const std::string_view line = meminfo_text.substr( pos, end - pos );
        if ( line.size() >= kMemAvailableKey.size() && line.substr( 0u, kMemAvailableKey.size() ) == kMemAvailableKey )
            return parse_mem_available_line( line, out_kib );
        pos = ( nl == std::string_view::npos ) ? meminfo_text.size() : ( nl + 1u );
    }
    return make_status( Errc::Absent, "MemAvailable entry not found in meminfo" );
}

Status read_mem_available_kib( uint64_t& out_kib, const char* path ) noexcept
{
    if ( path == nullptr || path[0] == '\0' )
        return make_status( Errc::Invalid, "meminfo path is empty" );

    const light_ai::platform::UniqueFd fd( ::open( path, O_RDONLY | O_CLOEXEC ) );
    if ( !fd.valid() )
        return make_status( Errc::Failed, "cannot open meminfo file" );

    std::array<char, kProcMeminfoMaxReadBytes> buf {};
    std::size_t total = 0;
    while ( total < buf.size() )
    {
        const ssize_t n = ::read( fd.get(), buf.data() + total, buf.size() - total );
        if ( n < 0 )
        {
            if ( errno == EINTR )
                continue;
            return make_status( Errc::Failed, "failed reading meminfo file" );
        }
        if ( n == 0 )
            break;
        total += static_cast<std::size_t>( n );
    }
    return parse_mem_available_kib( std::string_view( buf.data(), total ), out_kib );
}

Status check_lazy_load_budget( uint64_t mem_available_kib, uint64_t min_required_kib ) noexcept
{
    if ( min_required_kib == 0u )
        return make_status( Errc::Invalid, "lazy-load memory threshold must be > 0" );
    if ( mem_available_kib < min_required_kib )
        return make_status( Errc::NoMemory, "MemAvailable below voice lazy-load budget" );
    return {};
}

int voice_slot_input_cap( const VoiceModelSlot slot ) noexcept
{
    const auto idx = static_cast<std::size_t>( slot );
    if ( idx >= kVoiceModelSlotCount )
        return 0;
    return kVoiceSlotMaxInputSlots[idx];
}

int effective_voice_input_slots( const VoiceModelSlot slot, const int requested_slots ) noexcept
{
    const int cap = voice_slot_input_cap( slot );
    if ( cap <= 0 || requested_slots < kVoiceMinInputSlots )
        return 0;
    return std::min( requested_slots, cap );
}

namespace
{

Status load_optional_kws_slot( const VoiceNpuConfig& cfg,
                               const VoiceNpuOps& ops,
                               KwsIoContract& out_contract,
                               bool& out_mismatch,
                               Status& out_contract_st ) noexcept
{
    if ( cfg.kws_model_path.empty() )
        return {};
    const int kws_slots = effective_voice_input_slots( VoiceModelSlot::Kws, cfg.input_slots );
    const Status load_st = ops.load( ops.ctx, VoiceModelSlot::Kws, cfg.kws_model_path.c_str(),
                                     kVoiceNpuCoreMask, kws_slots, cfg.require_dma32 );
    if ( !load_st.ok() )
        return load_st;

    out_contract_st = check_kws_contract( ops, out_contract, out_mismatch );
    if ( !out_contract_st.ok() && !out_mismatch )
    {
        ops.unload( ops.ctx, VoiceModelSlot::Kws );
        return out_contract_st;
    }
    if ( out_mismatch )
        ops.unload( ops.ctx, VoiceModelSlot::Kws );
    return {};
}

void log_kws_start_status( const Log* const log,
                           const bool kws_omitted,
                           const bool kws_mismatch,
                           const Status& contract_st ) noexcept
{
    if ( log == nullptr )
        return;
    if ( kws_omitted )
    {
        log->warn() << "voice_npu: --kws-model not provided; KWS disabled, ASR/S2S/VAD remain active\n";
        return;
    }
    if ( kws_mismatch )
    {
        log->warn() << "voice_npu: KWS disabled due to incompatible tensor contract: " << contract_st << '\n';
        return;
    }
    log->info() << "voice_npu: KWS loaded strictly on RKNN_NPU_CORE_2\n";
}

}  // namespace

Status VoiceNpuStage::start( const VoiceNpuConfig& cfg, const VoiceNpuOps& ops, const Log* const log,
                             light_ai::platform::EventFd* const external_barge_in_efd ) noexcept
{
    const Status valid = validate_voice_npu_config( cfg );
    if ( !valid.ok() )
        return valid;
    if ( !ops_valid( ops ) )
        return make_status( Errc::Invalid, "VoiceNpuOps requires non-null load, unload, and infer callbacks" );

    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( started_ )
        return make_status( Errc::Busy, "VoiceNpuStage is already started" );

    if ( external_barge_in_efd == nullptr )
    {
        if ( !own_barge_in_efd_.valid() && !own_barge_in_efd_.open() )
            return make_status( Errc::Failed, "failed to create VoiceNpuStage barge-in eventfd" );
        own_barge_in_efd_.drain();
    }

    const bool kws_omitted = cfg.kws_model_path.empty();
    KwsIoContract contract {};
    bool kws_mismatch = false;
    Status contract_st {};
    const Status kws_st = load_optional_kws_slot( cfg, ops, contract, kws_mismatch, contract_st );
    if ( !kws_st.ok() )
        return kws_st;

    const bool disable_kws = kws_omitted || kws_mismatch;
    cfg_ = cfg;
    ops_ = ops;
    log_ = log;
    kws_contract_ = disable_kws ? KwsIoContract {} : contract;
    active_barge_in_efd_.store( external_barge_in_efd != nullptr ? external_barge_in_efd : &own_barge_in_efd_,
                                std::memory_order_release );
    abort_req_.store( false, std::memory_order_release );
    abort_req_us_.store( 0, std::memory_order_release );
    stats_ = VoiceNpuStats {};
    stats_.kws_loaded = !disable_kws;
    kws_disabled_ = disable_kws;
    vocos_priority_enabled_.store( cfg_.vocos_priority_enabled, std::memory_order_release );
    vocos_priority_active_.store( false, std::memory_order_release );
    deferred_by_vocos_priority_.store( 0u, std::memory_order_release );
    predictor_vetoed_.store( 0u, std::memory_order_release );
    set_state_locked( VoiceState::IdleListening );
    started_ = true;

    log_kws_start_status( log_, kws_omitted, kws_mismatch, contract_st );
    return {};
}

void VoiceNpuStage::stop() noexcept
{
    abort_req_.store( true, std::memory_order_release );
    const light_ai::platform::EventFd* const efd = active_barge_in_efd_.load( std::memory_order_acquire );
    if ( efd != nullptr && efd->valid() )
        efd->signal();

    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( !started_ )
        return;

    if ( stats_.predictor_loaded )
    {
        ops_.unload( ops_.ctx, VoiceModelSlot::Predictor );
        stats_.predictor_loaded = false;
    }
    if ( stats_.tts_loaded )
    {
        ops_.unload( ops_.ctx, VoiceModelSlot::Tts );
        stats_.tts_loaded = false;
    }
    if ( stats_.asr_loaded )
    {
        ops_.unload( ops_.ctx, VoiceModelSlot::Asr );
        stats_.asr_loaded = false;
    }
    if ( stats_.kws_loaded )
    {
        ops_.unload( ops_.ctx, VoiceModelSlot::Kws );
        stats_.kws_loaded = false;
    }

    vocos_priority_active_.store( false, std::memory_order_release );
    vocos_priority_enabled_.store( false, std::memory_order_release );
    set_state_locked( VoiceState::Stopped );
    started_ = false;
    kws_disabled_ = false;
    kws_contract_ = KwsIoContract {};
    active_barge_in_efd_.store( nullptr, std::memory_order_release );
    ops_ = VoiceNpuOps {};
    log_ = nullptr;
}

Status VoiceNpuStage::read_available_mem_locked( uint64_t& out_kib ) const noexcept
{
    if ( ops_.read_mem_available_kib != nullptr )
        return ops_.read_mem_available_kib( ops_.ctx, out_kib );
    return read_mem_available_kib( out_kib, cfg_.proc_meminfo_path.c_str() );
}

Status VoiceNpuStage::ensure_lazy_slot_locked( VoiceModelSlot slot, const std::string& path, bool& loaded_flag ) noexcept
{
    if ( !started_ )
        return make_status( Errc::Invalid, "VoiceNpuStage is not started" );
    if ( loaded_flag )
        return {};
    if ( path.empty() )
        return make_status( Errc::Absent, "lazy-load model path is not configured" );

    uint64_t avail_kib = 0;
    const Status mem_st = read_available_mem_locked( avail_kib );
    if ( !mem_st.ok() )
    {
        ++stats_.lazy_load_denials;
        stats_.last_error = mem_st.code();
        return mem_st;
    }
    stats_.last_mem_available_kib = avail_kib;

    const Status budget_st = check_lazy_load_budget( avail_kib, cfg_.min_mem_available_kib );
    if ( !budget_st.ok() )
    {
        ++stats_.lazy_load_denials;
        stats_.last_error = budget_st.code();
        if ( log_ != nullptr )
        {
            log_->warn() << "voice_npu: lazy-load denied (MemAvailable=" << avail_kib
                         << " KiB < " << cfg_.min_mem_available_kib << " KiB)\n";
        }
        return budget_st;
    }

    const int eff_slots = effective_voice_input_slots( slot, cfg_.input_slots );
    if ( eff_slots < kVoiceMinInputSlots )
        return make_status( Errc::Invalid, "VoiceModelSlot has invalid DMA32 input slot cap" );
    const Status load_st = ops_.load( ops_.ctx, slot, path.c_str(),
                                      kVoiceNpuCoreMask, eff_slots, cfg_.require_dma32 );
    if ( !load_st.ok() )
    {
        stats_.last_error = load_st.code();
        return load_st;
    }
    loaded_flag = true;
    return {};
}

Status VoiceNpuStage::run_kws( const void* mel_data, std::size_t mel_bytes,
                               void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept
{
    if ( mel_data == nullptr || mel_bytes == 0u || out_data == nullptr || out_cap == 0u )
        return make_status( Errc::Invalid, "run_kws requires valid input and output buffers" );

    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( !started_ || kws_disabled_ || !stats_.kws_loaded )
        return make_status( Errc::Invalid, "KWS slot is not active" );
    if ( kws_contract_.valid && mel_bytes != kws_contract_.expected_in_bytes )
    {
        stats_.last_error = Errc::Invalid;
        return make_status( Errc::Invalid, "KWS input byte size does not match model contract" );
    }
    if ( kws_contract_.valid && out_cap < kws_contract_.expected_out_bytes )
    {
        stats_.last_error = Errc::NoMemory;
        return make_status( Errc::NoMemory, "KWS output buffer smaller than model contract" );
    }

    std::size_t produced = 0;
    const Status st = ops_.infer( ops_.ctx, VoiceModelSlot::Kws, 0,
                                  mel_data, mel_bytes, out_data, out_cap, produced );
    if ( !st.ok() )
    {
        stats_.last_error = st.code();
        return st;
    }
    if ( kws_contract_.valid && produced != kws_contract_.expected_out_bytes )
    {
        stats_.last_error = Errc::Failed;
        return make_status( Errc::Failed, "KWS output byte size does not match model contract" );
    }
    out_bytes = produced;
    ++stats_.kws_runs;
    if ( stats_.state == VoiceState::Stopped )
        set_state_locked( VoiceState::IdleListening );
    return {};
}

bool VoiceNpuStage::kws_disabled() const noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    return kws_disabled_;
}

Status VoiceNpuStage::kws_io_contract( KwsIoContract& out_contract ) const noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( !started_ || !kws_contract_.valid )
        return make_status( Errc::Absent, "KWS I/O contract is not available" );
    out_contract = kws_contract_;
    return {};
}

Status VoiceNpuStage::ensure_asr_loaded() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    return ensure_lazy_slot_locked( VoiceModelSlot::Asr, cfg_.asr_model_path, stats_.asr_loaded );
}

Status VoiceNpuStage::run_asr( const void* mel_data, std::size_t mel_bytes,
                               void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept
{
    if ( mel_data == nullptr || mel_bytes == 0u || out_data == nullptr || out_cap == 0u )
        return make_status( Errc::Invalid, "run_asr requires valid input and output buffers" );

    if ( vocos_priority_enabled_.load( std::memory_order_acquire ) &&
         vocos_priority_active_.load( std::memory_order_acquire ) &&
         !abort_req_.load( std::memory_order_acquire ) )
    {
        deferred_by_vocos_priority_.fetch_add( 1u, std::memory_order_relaxed );
        return make_status( Errc::Busy, "run_asr deferred by active Vocos priority on CORE_2" );
    }

    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    const Status load_st = ensure_lazy_slot_locked( VoiceModelSlot::Asr, cfg_.asr_model_path, stats_.asr_loaded );
    if ( !load_st.ok() )
        return load_st;

    std::size_t produced = 0;
    const Status st = ops_.infer( ops_.ctx, VoiceModelSlot::Asr, 0,
                                  mel_data, mel_bytes, out_data, out_cap, produced );
    if ( !st.ok() )
    {
        stats_.last_error = st.code();
        return st;
    }
    out_bytes = produced;
    ++stats_.asr_runs;
    set_state_locked( VoiceState::AsrActive );
    return {};
}

Status VoiceNpuStage::ensure_tts_loaded() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    return ensure_lazy_slot_locked( VoiceModelSlot::Tts, cfg_.tts_model_path, stats_.tts_loaded );
}

void VoiceNpuStage::set_state_locked( VoiceState next ) noexcept
{
    stats_.state = next;
    state_.store( next, std::memory_order_release );
}

void VoiceNpuStage::complete_barge_in_locked() noexcept
{
    const int64_t req_us = abort_req_us_.load( std::memory_order_acquire );
    const int64_t now_us = steady_now_us();
    const uint64_t elapsed_us = ( req_us > 0 && now_us >= req_us ) ? static_cast<uint64_t>( now_us - req_us ) : 0u;
    stats_.barge_in_last_us = elapsed_us;
    stats_.barge_in_max_us = std::max( stats_.barge_in_max_us, elapsed_us );
    ++stats_.barge_in_aborts;
    if ( log_ != nullptr && elapsed_us > ( static_cast<uint64_t>( cfg_.barge_in_hard_gate_ms ) * 1000u ) )
        log_->warn() << "voice_npu: barge-in abort exceeded gate (" << elapsed_us << " us)\n";
    set_state_locked( VoiceState::IdleListening );
}

Status VoiceNpuStage::run_tts_step( const void* token_data, std::size_t token_bytes,
                                    void* out_pcm, std::size_t out_cap, std::size_t& out_bytes,
                                    bool& out_aborted ) noexcept
{
    if ( token_data == nullptr || token_bytes == 0u || out_pcm == nullptr || out_cap == 0u )
        return make_status( Errc::Invalid, "run_tts_step requires valid input and output buffers" );

    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( !started_ )
        return make_status( Errc::Invalid, "VoiceNpuStage is not started" );

    if ( abort_req_.load( std::memory_order_acquire ) )
    {
        out_bytes = 0;
        out_aborted = true;
        complete_barge_in_locked();
        return {};
    }

    const Status load_st = ensure_lazy_slot_locked( VoiceModelSlot::Tts, cfg_.tts_model_path, stats_.tts_loaded );
    if ( !load_st.ok() )
        return load_st;
    if ( abort_req_.load( std::memory_order_acquire ) )
    {
        out_bytes = 0;
        out_aborted = true;
        complete_barge_in_locked();
        return {};
    }

    set_state_locked( VoiceState::TtsSynthesizing );
    std::size_t produced = 0;
    const Status st = ops_.infer( ops_.ctx, VoiceModelSlot::Tts, 0,
                                  token_data, token_bytes, out_pcm, out_cap, produced );
    if ( !st.ok() )
    {
        stats_.last_error = st.code();
        set_state_locked( VoiceState::IdleListening );
        return st;
    }

    if ( abort_req_.load( std::memory_order_acquire ) )
    {
        out_bytes = 0;
        out_aborted = true;
        complete_barge_in_locked();
        return {};
    }

    out_bytes = produced;
    out_aborted = false;
    ++stats_.tts_chunks;
    return {};
}

void VoiceNpuStage::request_barge_in() noexcept
{
    int64_t expected = 0;
    abort_req_us_.compare_exchange_strong( expected, steady_now_us(),
                                           std::memory_order_release, std::memory_order_relaxed );
    abort_req_.store( true, std::memory_order_release );
    const light_ai::platform::EventFd* const efd = active_barge_in_efd_.load( std::memory_order_acquire );
    if ( efd != nullptr && efd->valid() )
        efd->signal();
}

void VoiceNpuStage::clear_barge_in() noexcept
{
    abort_req_us_.store( 0, std::memory_order_release );
    abort_req_.store( false, std::memory_order_release );
}

void VoiceNpuStage::set_vocos_priority_active( const bool active ) noexcept
{
    vocos_priority_active_.store( active, std::memory_order_release );
}

bool VoiceNpuStage::vocos_priority_active() const noexcept
{
    return vocos_priority_active_.load( std::memory_order_acquire );
}

Status VoiceNpuStage::run_serialized_core2( Status ( *const fn )( const void* ) noexcept, const void* const ctx ) noexcept
{
    if ( fn == nullptr )
        return make_status( Errc::Invalid, "voice_npu_stage: null core2 callback" );
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( !started_ )
        return make_status( Errc::Absent, "voice_npu_stage: not started" );
    return fn( ctx );
}

void VoiceNpuStage::unload_tts() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( started_ && stats_.tts_loaded )
    {
        ops_.unload( ops_.ctx, VoiceModelSlot::Tts );
        stats_.tts_loaded = false;
        if ( stats_.state == VoiceState::TtsSynthesizing )
            set_state_locked( VoiceState::IdleListening );
    }
}

Status VoiceNpuStage::ensure_predictor_loaded() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    return ensure_lazy_slot_locked( VoiceModelSlot::Predictor, cfg_.predictor_model_path, stats_.predictor_loaded );
}

Status VoiceNpuStage::run_predictor( const void* const feat_data, const std::size_t feat_bytes,
                                     void* const out_data, const std::size_t out_cap,
                                     std::size_t& out_bytes ) noexcept
{
    if ( feat_data == nullptr || feat_bytes == 0u || out_data == nullptr || out_cap == 0u )
        return make_status( Errc::Invalid, "run_predictor requires valid input and output buffers" );

    // Pre-lock fast veto check on barge-in abort or active Vocos priority.
    const bool pre_abort = abort_req_.load( std::memory_order_acquire );
    const bool pre_vocos = vocos_priority_enabled_.load( std::memory_order_acquire ) &&
                           vocos_priority_active_.load( std::memory_order_acquire );
    if ( pre_abort || pre_vocos )
    {
        predictor_vetoed_.fetch_add( 1u, std::memory_order_relaxed );
        if ( pre_vocos )
            deferred_by_vocos_priority_.fetch_add( 1u, std::memory_order_relaxed );
        return make_status( Errc::Busy, "run_predictor vetoed before CORE_2 lock" );
    }

    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( !started_ )
        return make_status( Errc::Invalid, "VoiceNpuStage is not started" );

    // Post-lock re-check to close the TOCTOU window while waiting on npu_mx_.
    const bool post_abort = abort_req_.load( std::memory_order_acquire );
    const bool post_vocos = vocos_priority_enabled_.load( std::memory_order_acquire ) &&
                            vocos_priority_active_.load( std::memory_order_acquire );
    if ( post_abort || post_vocos )
    {
        predictor_vetoed_.fetch_add( 1u, std::memory_order_relaxed );
        if ( post_vocos )
            deferred_by_vocos_priority_.fetch_add( 1u, std::memory_order_relaxed );
        return make_status( Errc::Busy, "run_predictor vetoed after CORE_2 lock" );
    }

    const Status load_st = ensure_lazy_slot_locked( VoiceModelSlot::Predictor,
                                                    cfg_.predictor_model_path, stats_.predictor_loaded );
    if ( !load_st.ok() )
        return load_st;

    std::size_t produced = 0u;
    const Status st = ops_.infer( ops_.ctx, VoiceModelSlot::Predictor, 0,
                                  feat_data, feat_bytes, out_data, out_cap, produced );
    if ( !st.ok() )
    {
        stats_.last_error = st.code();
        return st;
    }

    const bool post_infer_abort = abort_req_.load( std::memory_order_acquire );
    const bool post_infer_vocos = vocos_priority_enabled_.load( std::memory_order_acquire ) &&
                                  vocos_priority_active_.load( std::memory_order_acquire );
    if ( post_infer_abort || post_infer_vocos )
    {
        predictor_vetoed_.fetch_add( 1u, std::memory_order_relaxed );
        if ( post_infer_vocos )
            deferred_by_vocos_priority_.fetch_add( 1u, std::memory_order_relaxed );
        return make_status( Errc::Busy, "run_predictor result discarded by barge-in or Vocos priority" );
    }

    out_bytes = produced;
    ++stats_.predictor_runs;
    return {};
}

void VoiceNpuStage::unload_predictor() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( started_ && stats_.predictor_loaded )
    {
        ops_.unload( ops_.ctx, VoiceModelSlot::Predictor );
        stats_.predictor_loaded = false;
    }
}

void VoiceNpuStage::unload_asr() noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    if ( started_ && stats_.asr_loaded )
    {
        ops_.unload( ops_.ctx, VoiceModelSlot::Asr );
        stats_.asr_loaded = false;
        if ( stats_.state == VoiceState::AsrActive )
            set_state_locked( VoiceState::IdleListening );
    }
}

VoiceNpuStats VoiceNpuStage::stats() const noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    VoiceNpuStats out = stats_;
    out.deferred_by_vocos_priority = deferred_by_vocos_priority_.load( std::memory_order_relaxed );
    out.predictor_vetoed = predictor_vetoed_.load( std::memory_order_relaxed );
    return out;
}

VoiceState VoiceNpuStage::state() const noexcept
{
    return state_.load( std::memory_order_acquire );
}

int VoiceNpuStage::barge_in_fd() const noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lock( npu_mx_ );
    const light_ai::platform::EventFd* const efd = active_barge_in_efd_.load( std::memory_order_acquire );
    return ( efd != nullptr ) ? efd->fd() : -1;
}

}  // namespace light_ai::audio
