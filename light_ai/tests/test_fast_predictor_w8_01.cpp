// SPDX-License-Identifier: MIT
// tests/test_fast_predictor_w8_01.cpp
// Wave 8 (PR-W8-01) unit + TSan tests: 4th CORE_2 slot DMA32 caps, double veto check,
// TelemetrySnapshotShm offset 504 ABI, RO --bio-shm-name freshness gate, RPE clamp & <= 4 Hz feedback.

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

#include "audio/fast_predictor_ipc.hpp"
#include "audio/voice_npu_stage.hpp"
#include "check.hpp"
#include "core/ipc_contracts.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"

namespace
{

using light_ai::audio::BioShmFreshnessInput;
using light_ai::audio::BioShmFreshnessResult;
using light_ai::audio::BioShmRoValidator;
using light_ai::audio::FastPredictorFeedbackSender;
using light_ai::audio::VoiceModelSlot;
using light_ai::audio::VoiceNpuConfig;
using light_ai::audio::VoiceNpuOps;
using light_ai::audio::VoiceNpuStage;
using light_ai::audio::VoiceNpuStats;

struct W8MockNpu
{
    std::array<int, light_ai::audio::kVoiceModelSlotCount> loaded_slots {};
    std::array<bool, light_ai::audio::kVoiceModelSlotCount> is_loaded {};
    std::atomic<uint32_t> predictor_infer_calls { 0u };
    uint64_t avail_mem_kib = 2000u * 1024u;
};

Status w8_mock_load( void* const ctx, const VoiceModelSlot slot, const char* const /*path*/,
                     const unsigned core_mask, const int input_slots, const bool /*require_dma32*/ ) noexcept
{
    auto* const m = static_cast<W8MockNpu*>( ctx );
    if ( m == nullptr || core_mask != light_ai::audio::kVoiceNpuCoreMask )
        return make_status( Errc::Invalid, "bad core mask" );
    const auto idx = static_cast<std::size_t>( slot );
    if ( idx >= light_ai::audio::kVoiceModelSlotCount )
        return make_status( Errc::Invalid, "bad slot" );
    m->loaded_slots[idx] = input_slots;
    m->is_loaded[idx] = true;
    return {};
}

void w8_mock_unload( void* const ctx, const VoiceModelSlot slot ) noexcept
{
    auto* const m = static_cast<W8MockNpu*>( ctx );
    const auto idx = static_cast<std::size_t>( slot );
    if ( m != nullptr && idx < light_ai::audio::kVoiceModelSlotCount )
    {
        m->is_loaded[idx] = false;
        m->loaded_slots[idx] = 0;
    }
}

Status w8_mock_infer( void* const ctx, const VoiceModelSlot slot, const int /*in_slot*/,
                      const void* const in_data, const std::size_t in_bytes,
                      void* const out_data, const std::size_t out_cap, std::size_t& out_bytes ) noexcept
{
    auto* const m = static_cast<W8MockNpu*>( ctx );
    if ( m == nullptr || in_data == nullptr || out_data == nullptr || out_cap < in_bytes )
        return make_status( Errc::Invalid, "bad infer args" );
    if ( slot == VoiceModelSlot::Predictor )
        m->predictor_infer_calls.fetch_add( 1u, std::memory_order_relaxed );
    std::memcpy( out_data, in_data, in_bytes );
    out_bytes = in_bytes;
    return {};
}

Status w8_mock_mem( const void* const ctx, uint64_t& out_kib ) noexcept
{
    const auto* const m = static_cast<const W8MockNpu*>( ctx );
    if ( m == nullptr )
        return make_status( Errc::Invalid, "null ctx" );
    out_kib = m->avail_mem_kib;
    return {};
}

VoiceNpuOps make_w8_ops( W8MockNpu& mock ) noexcept
{
    VoiceNpuOps ops {};
    ops.ctx = &mock;
    ops.load = &w8_mock_load;
    ops.unload = &w8_mock_unload;
    ops.infer = &w8_mock_infer;
    ops.read_mem_available_kib = &w8_mock_mem;
    return ops;
}

struct PostLockGateCtx
{
    VoiceNpuStage* stage = nullptr;
    std::atomic<bool>* entered = nullptr;
    std::atomic<bool>* release = nullptr;
    bool trigger_abort = false;
};

Status hold_core2_and_veto( const void* const raw ) noexcept
{
    const auto* const c = static_cast<const PostLockGateCtx*>( raw );
    c->entered->store( true, std::memory_order_release );
    while ( !c->release->load( std::memory_order_acquire ) )
        std::this_thread::yield();
    if ( c->trigger_abort )
        c->stage->request_barge_in();
    if ( !c->trigger_abort )
        c->stage->set_vocos_priority_active( true );
    return {};
}

void test_abi_and_dma32_caps( TestRun& t )
{
    CHECK_EQ( t, sizeof( ipc::TelemetrySnapshotShm ), 4096u );
    CHECK_EQ( t, offsetof( ipc::TelemetrySnapshotShm, predictor_last_mono_ns ), 504u );
    CHECK_EQ( t, offsetof( ipc::TelemetrySnapshotShm, predictor_veto_mask ), 512u );
    CHECK_EQ( t, offsetof( ipc::TelemetrySnapshotShm, predictor_trust_q16 ), 516u );
    CHECK_EQ( t, offsetof( ipc::TelemetrySnapshotShm, predictor_active_class ), 518u );
    CHECK_EQ( t, offsetof( ipc::TelemetrySnapshotShm, predictor_inferences ), 520u );
    CHECK_EQ( t, offsetof( ipc::TelemetrySnapshotShm, predictor_veto_drops ), 524u );
    CHECK_EQ( t, offsetof( ipc::TelemetrySnapshotShm, predictor_last_rpe ), 528u );
    CHECK_EQ( t, offsetof( ipc::TelemetrySnapshotShm, padding_to_4096 ), 536u );
    CHECK_EQ( t, ipc::kTelemExtPredictor, ( 1u << 8u ) );
    CHECK_EQ( t, sizeof( ipc::FastPredictorFeedback ), 24u );
    CHECK_EQ( t, static_cast<uint16_t>( ipc::VoiceToCoreType::FastPredictorFeedback ), 9u );
    CHECK_EQ( t, light_ai::audio::kVoiceMaxRssBudgetMiB, 260u );
    CHECK_EQ( t, light_ai::audio::kVoiceModelSlotCount, 4u );

    CHECK_EQ( t, light_ai::audio::voice_slot_input_cap( VoiceModelSlot::Kws ), 1 );
    CHECK_EQ( t, light_ai::audio::voice_slot_input_cap( VoiceModelSlot::Asr ), 2 );
    CHECK_EQ( t, light_ai::audio::voice_slot_input_cap( VoiceModelSlot::Tts ), 2 );
    CHECK_EQ( t, light_ai::audio::voice_slot_input_cap( VoiceModelSlot::Predictor ), 1 );

    W8MockNpu mock {};
    VoiceNpuStage stage;
    VoiceNpuConfig cfg {};
    cfg.kws_model_path = "/models/kws.rknn";
    cfg.asr_model_path = "/models/asr.rknn";
    cfg.tts_model_path = "/models/tts.rknn";
    cfg.predictor_model_path = "/models/pred.rknn";
    cfg.input_slots = 2;
    cfg.vocos_priority_enabled = true;

    CHECK( t, stage.start( cfg, make_w8_ops( mock ) ).ok() );
    CHECK( t, stage.ensure_asr_loaded().ok() );
    CHECK( t, stage.ensure_tts_loaded().ok() );
    CHECK( t, stage.ensure_predictor_loaded().ok() );

    CHECK_EQ( t, mock.loaded_slots[0], 1 );
    CHECK_EQ( t, mock.loaded_slots[1], 2 );
    CHECK_EQ( t, mock.loaded_slots[2], 2 );
    CHECK_EQ( t, mock.loaded_slots[3], 1 );
    const int total = mock.loaded_slots[0] + mock.loaded_slots[1] + mock.loaded_slots[2] + mock.loaded_slots[3];
    CHECK( t, total <= light_ai::audio::kVoiceMaxTotalDma32Slots );

    const std::array<uint8_t, 16> in_buf { 1u, 2u, 3u, 4u };
    std::array<uint8_t, 16> out_buf {};
    std::size_t out_bytes = 99u;
    CHECK( t, stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK_EQ( t, out_bytes, 16u );
    CHECK_EQ( t, mock.predictor_infer_calls.load(), 1u );

    stage.stop();
    CHECK( t, !mock.is_loaded[3] );
}

void test_double_veto_pre_and_post_lock( TestRun& t )
{
    W8MockNpu mock {};
    VoiceNpuStage stage;
    VoiceNpuConfig cfg {};
    cfg.predictor_model_path = "/models/pred.rknn";
    cfg.vocos_priority_enabled = true;
    CHECK( t, stage.start( cfg, make_w8_ops( mock ) ).ok() );

    const std::array<uint8_t, 8> in_buf { 7u, 8u };
    std::array<uint8_t, 8> out_buf {};

    // Pre-lock abort veto.
    stage.request_barge_in();
    std::size_t out_bytes = 77u;
    const Status pre_abort = stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes );
    CHECK_EQ( t, pre_abort.code(), Errc::Busy );
    CHECK_EQ( t, out_bytes, 77u );
    stage.clear_barge_in();

    // Pre-lock Vocos priority veto.
    stage.set_vocos_priority_active( true );
    const Status pre_vocos = stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes );
    CHECK_EQ( t, pre_vocos.code(), Errc::Busy );
    CHECK_EQ( t, out_bytes, 77u );
    stage.set_vocos_priority_active( false );

    // Post-lock race veto under TSan: holder acquires npu_mx_, sets abort_req_ before unlocking.
    std::atomic<bool> entered { false };
    std::atomic<bool> release { false };
    const PostLockGateCtx ctx { &stage, &entered, &release, true };
    Status holder_st {};
    std::thread holder( [&stage, &ctx, &holder_st]() {
        holder_st = stage.run_serialized_core2( &hold_core2_and_veto, &ctx );
    } );
    while ( !entered.load( std::memory_order_acquire ) )
        std::this_thread::yield();

    Status waiter_st {};
    std::size_t waiter_bytes = 55u;
    std::thread waiter( [&]() {
        waiter_st = stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), waiter_bytes );
    } );
    std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
    release.store( true, std::memory_order_release );
    holder.join();
    waiter.join();

    CHECK( t, holder_st.ok() );
    CHECK_EQ( t, waiter_st.code(), Errc::Busy );
    CHECK_EQ( t, waiter_bytes, 55u );
    CHECK_EQ( t, mock.predictor_infer_calls.load(), 0u );

    const VoiceNpuStats st = stage.stats();
    CHECK( t, st.predictor_vetoed >= 3u );
    stage.stop();
}

void test_freshness_validator_and_ro_shm( TestRun& t )
{
    BioShmFreshnessInput in {};
    in.now_mono_ns = 10'000'000'000uLL;
    in.expected_core_epoch = 4u;
    in.observed_core_epoch = 4u;
    in.core_heartbeat_ns = 8'500'000'000uLL;  // 1.5 s <= 3 s
    in.snapshot_valid = true;
    in.snapshot.abi_magic = ipc::kTelemetryMagic;
    in.snapshot.abi_version = ipc::kTelemetryAbiVersion;
    in.snapshot.ts_mono_ns = 9'700'000'000uLL;  // 300 ms <= 500 ms
    in.snapshot.bio_phase = static_cast<uint8_t>( ipc::BioPhase::Awake );

    const BioShmFreshnessResult ok = light_ai::audio::evaluate_bio_shm_freshness( in );
    CHECK( t, ok.allowed );
    CHECK_EQ( t, ok.veto_mask, light_ai::audio::kFastPredVetoNone );

    // Heartbeat stale (> 3 s).
    BioShmFreshnessInput hb_stale = in;
    hb_stale.core_heartbeat_ns = 6'999'999'999uLL;
    const BioShmFreshnessResult r_hb = light_ai::audio::evaluate_bio_shm_freshness( hb_stale );
    CHECK( t, !r_hb.allowed );
    CHECK( t, ( r_hb.veto_mask & light_ai::audio::kFastPredVetoCoreHeartbeatStale ) != 0u );

    // Telemetry stale (> 500 ms).
    BioShmFreshnessInput ts_stale = in;
    ts_stale.snapshot.ts_mono_ns = 9'499'999'999uLL;
    const BioShmFreshnessResult r_ts = light_ai::audio::evaluate_bio_shm_freshness( ts_stale );
    CHECK( t, !r_ts.allowed );
    CHECK( t, ( r_ts.veto_mask & light_ai::audio::kFastPredVetoTelemStale ) != 0u );

    // Epoch mismatch.
    BioShmFreshnessInput ep_bad = in;
    ep_bad.observed_core_epoch = 5u;
    const BioShmFreshnessResult r_ep = light_ai::audio::evaluate_bio_shm_freshness( ep_bad );
    CHECK( t, !r_ep.allowed );
    CHECK( t, ( r_ep.veto_mask & light_ai::audio::kFastPredVetoEpochMismatch ) != 0u );

    // Real POSIX SHM read-only attach + validate.
    const std::string shm_name = "/light_ai_w8_test_" + std::to_string( static_cast<long>( ::getpid() ) );
    ::shm_unlink( shm_name.c_str() );
    const light_ai::platform::UniqueFd fd( ::shm_open( shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600 ) );
    CHECK( t, fd.valid() );
    if ( !fd.valid() )
    {
        ::shm_unlink( shm_name.c_str() );
        return;
    }
    const int trunc_rc = ::ftruncate( fd.get(), static_cast<off_t>( sizeof( ipc::TelemetrySnapshotShm ) ) );
    CHECK_EQ( t, trunc_rc, 0 );
    if ( trunc_rc != 0 )
    {
        ::shm_unlink( shm_name.c_str() );
        return;
    }
    void* const rw_ptr = ::mmap( nullptr, sizeof( ipc::TelemetrySnapshotShm ), PROT_READ | PROT_WRITE, MAP_SHARED, fd.get(), 0 );
    CHECK( t, rw_ptr != reinterpret_cast<void*>( -1 ) && rw_ptr != nullptr );
    if ( rw_ptr == reinterpret_cast<void*>( -1 ) || rw_ptr == nullptr )
    {
        ::shm_unlink( shm_name.c_str() );
        return;
    }
    auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( rw_ptr );
    std::memset( rw_ptr, 0, sizeof( ipc::TelemetrySnapshotShm ) );
    ipc::seqlock_write( *box, in.snapshot );

    ipc::SharedControlBlock ctrl {};
    ipc::atomic_store_release( ctrl.core_epoch, 4u );
    ipc::atomic_store_release( ctrl.core_heartbeat_ns, 8'500'000'000uLL );

    BioShmRoValidator ro;
    CHECK( t, ro.attach( shm_name ).ok() );
    ipc::TelemetrySnapshotShm out_snap {};
    const BioShmFreshnessResult ro_ok = ro.validate( 10'000'000'000uLL, 4u, &ctrl, &out_snap );
    CHECK( t, ro_ok.allowed );
    CHECK_EQ( t, out_snap.ts_mono_ns, in.snapshot.ts_mono_ns );

    const BioShmFreshnessResult ro_stale = ro.validate( 10'600'000'000uLL, 4u, &ctrl, nullptr );
    CHECK( t, !ro_stale.allowed );
    CHECK( t, ( ro_stale.veto_mask & light_ai::audio::kFastPredVetoTelemStale ) != 0u );

    ro.detach();
    ::munmap( rw_ptr, sizeof( ipc::TelemetrySnapshotShm ) );
    ::shm_unlink( shm_name.c_str() );
}

void test_feedback_rpe_clamp_and_rate_limit( TestRun& t )
{
    CHECK_EQ( t, light_ai::audio::clamp_fast_predictor_rpe( 0.9f ), 0.25f );
    CHECK_EQ( t, light_ai::audio::clamp_fast_predictor_rpe( -0.9f ), -0.25f );
    CHECK_EQ( t, light_ai::audio::clamp_fast_predictor_rpe( 0.12f ), 0.12f );
    CHECK_EQ( t, light_ai::audio::clamp_fast_predictor_rpe( std::numeric_limits<float>::quiet_NaN() ), 0.0f );
    CHECK_EQ( t, light_ai::audio::clamp_fast_predictor_rpe( std::numeric_limits<float>::infinity() ), 0.0f );

    ipc::MpmcRing256<64> ring {};
    ipc::ring_init( ring );
    FastPredictorFeedbackSender sender;

    ipc::FastPredictorFeedback sent {};
    CHECK( t, sender.try_send( ring, 1'000'000'000uLL, 0.75f, 3u, 60000u, 0u, 1200u, &sent ).ok() );
    CHECK_EQ( t, sent.rpe_clamped, 0.25f );
    CHECK_EQ( t, sender.sent_count(), 1u );

    // 249 ms later -> rate-limited (> 4 Hz).
    const Status lim = sender.try_send( ring, 1'249'000'000uLL, -0.5f, 3u, 60000u, 0u, 1200u );
    CHECK_EQ( t, lim.code(), Errc::Busy );
    CHECK_EQ( t, sender.rate_limited_count(), 1u );

    // 250 ms later -> allowed (== 4 Hz).
    CHECK( t, sender.try_send( ring, 1'250'000'000uLL, -0.8f, 2u, 55000u, 0u, 900u, &sent ).ok() );
    CHECK_EQ( t, sent.rpe_clamped, -0.25f );
    CHECK_EQ( t, sender.sent_count(), 2u );

    uint16_t type = 0u;
    uint16_t bytes = 0u;
    uint8_t raw[ipc::kRingPayloadMaxBytes] {};
    ipc::FastPredictorFeedback popped {};
    CHECK( t, ipc::ring_try_pop( ring, type, bytes, raw ) );
    CHECK_EQ( t, type, static_cast<uint16_t>( ipc::VoiceToCoreType::FastPredictorFeedback ) );
    CHECK_EQ( t, bytes, sizeof( ipc::FastPredictorFeedback ) );
    std::memcpy( &popped, raw, sizeof( popped ) );
    CHECK_EQ( t, popped.rpe_clamped, 0.25f );
    CHECK_EQ( t, popped.pred_class, 3u );
}

}  // namespace

void test_fast_predictor_w8_01( TestRun& t )
{
    test_abi_and_dma32_caps( t );
    test_double_veto_pre_and_post_lock( t );
    test_freshness_validator_and_ro_shm( t );
    test_feedback_rpe_clamp_and_rate_limit( t );
}
