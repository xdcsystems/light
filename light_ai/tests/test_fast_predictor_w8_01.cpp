// SPDX-License-Identifier: MIT
// tests/test_fast_predictor_w8_01.cpp
// Wave 8 (PR-W8-01) unit + TSan tests: 4th CORE_2 slot DMA32 caps, multi-stage veto checks,
// TelemetrySnapshotShm offset 504 ABI, RO --bio-shm-name freshness gate, RPE clamp & <= 4 Hz feedback.

#include <array>
#include <atomic>
#include <chrono>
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
    VoiceNpuStage* hook_stage = nullptr;
    bool veto_vocos_on_predictor_load = false;
    bool veto_abort_on_predictor_infer = false;
    bool veto_vocos_on_predictor_infer = false;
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
    if ( slot == VoiceModelSlot::Predictor && m->veto_vocos_on_predictor_load && m->hook_stage != nullptr )
        m->hook_stage->set_vocos_priority_active( true );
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
    {
        m->predictor_infer_calls.fetch_add( 1u, std::memory_order_relaxed );
        if ( m->veto_abort_on_predictor_infer && m->hook_stage != nullptr )
            m->hook_stage->request_barge_in();
        if ( m->veto_vocos_on_predictor_infer && m->hook_stage != nullptr )
            m->hook_stage->set_vocos_priority_active( true );
    }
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

BioShmFreshnessInput make_valid_freshness_input() noexcept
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
    return in;
}

void run_post_lock_case( TestRun& t, VoiceNpuStage& stage, const bool trigger_abort )
{
    const std::array<uint8_t, 8> in_buf { 7u, 8u };
    std::array<uint8_t, 8> out_buf {};

    std::atomic<bool> holder_entered { false };
    std::atomic<bool> waiter_started { false };
    std::atomic<bool> release { false };
    const PostLockGateCtx ctx { &stage, &holder_entered, &release, trigger_abort };

    Status holder_st {};
    std::thread holder( [&stage, &ctx, &holder_st]() {
        holder_st = stage.run_serialized_core2( &hold_core2_and_veto, &ctx );
    } );
    while ( !holder_entered.load( std::memory_order_acquire ) )
        std::this_thread::yield();

    Status waiter_st {};
    std::size_t waiter_bytes = 55u;
    std::thread waiter( [&]() {
        waiter_started.store( true, std::memory_order_release );
        waiter_st = stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), waiter_bytes );
    } );
    while ( !waiter_started.load( std::memory_order_acquire ) )
        std::this_thread::yield();
    std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
    release.store( true, std::memory_order_release );
    holder.join();
    waiter.join();

    CHECK( t, holder_st.ok() );
    CHECK_EQ( t, waiter_st.code(), Errc::Busy );
    CHECK_EQ( t, waiter_bytes, 55u );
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
    const std::array<uint8_t, 8> in_buf { 7u, 8u };
    std::array<uint8_t, 8> out_buf {};
    std::size_t out_bytes = 77u;

    // NB5: !started_ must return Errc::Invalid before incrementing veto/deferral counters.
    stage.request_barge_in();
    stage.set_vocos_priority_active( true );
    const Status stopped_st = stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes );
    CHECK_EQ( t, stopped_st.code(), Errc::Invalid );
    CHECK_EQ( t, out_bytes, 77u );
    CHECK_EQ( t, stage.stats().predictor_vetoed, 0u );
    CHECK_EQ( t, stage.stats().deferred_by_vocos_priority, 0u );

    VoiceNpuConfig cfg {};
    cfg.predictor_model_path = "/models/pred.rknn";
    cfg.vocos_priority_enabled = true;
    CHECK( t, stage.start( cfg, make_w8_ops( mock ) ).ok() );

    // Pre-lock abort veto.
    stage.request_barge_in();
    CHECK_EQ( t, stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).code(), Errc::Busy );
    CHECK_EQ( t, out_bytes, 77u );
    stage.clear_barge_in();

    // Pre-lock Vocos priority veto.
    stage.set_vocos_priority_active( true );
    CHECK_EQ( t, stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).code(), Errc::Busy );
    CHECK_EQ( t, out_bytes, 77u );
    stage.set_vocos_priority_active( false );

    // Post-lock abort veto and post-lock Vocos priority veto under TSan.
    run_post_lock_case( t, stage, true );
    stage.clear_barge_in();
    run_post_lock_case( t, stage, false );
    stage.set_vocos_priority_active( false );

    CHECK_EQ( t, mock.predictor_infer_calls.load(), 0u );
    const VoiceNpuStats st = stage.stats();
    CHECK_EQ( t, st.predictor_vetoed, 4u );
    CHECK_EQ( t, st.deferred_by_vocos_priority, 2u );
    stage.stop();
}

void test_deterministic_post_load_and_post_infer_veto( TestRun& t )
{
    W8MockNpu mock {};
    VoiceNpuStage stage;
    mock.hook_stage = &stage;
    mock.veto_vocos_on_predictor_load = true;

    VoiceNpuConfig cfg {};
    cfg.predictor_model_path = "/models/pred.rknn";
    cfg.vocos_priority_enabled = true;
    CHECK( t, stage.start( cfg, make_w8_ops( mock ) ).ok() );

    const std::array<uint8_t, 8> in_buf { 3u, 4u };
    std::array<uint8_t, 8> out_buf {};
    std::size_t out_bytes = 66u;

    // NB2: Vocos raised during lazy load must veto BEFORE ops_.infer().
    const Status post_load = stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes );
    CHECK_EQ( t, post_load.code(), Errc::Busy );
    CHECK_EQ( t, out_bytes, 66u );
    CHECK_EQ( t, mock.predictor_infer_calls.load(), 0u );
    CHECK_EQ( t, stage.stats().deferred_by_vocos_priority, 1u );
    mock.veto_vocos_on_predictor_load = false;
    stage.set_vocos_priority_active( false );

    // Post-infer barge-in veto discards output without updating out_bytes.
    mock.veto_abort_on_predictor_infer = true;
    const Status post_inf_abort = stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes );
    CHECK_EQ( t, post_inf_abort.code(), Errc::Busy );
    CHECK_EQ( t, out_bytes, 66u );
    CHECK_EQ( t, mock.predictor_infer_calls.load(), 1u );
    mock.veto_abort_on_predictor_infer = false;
    stage.clear_barge_in();

    // Post-infer Vocos veto increments deferred_by_vocos_priority.
    mock.veto_vocos_on_predictor_infer = true;
    const Status post_inf_vocos = stage.run_predictor( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes );
    CHECK_EQ( t, post_inf_vocos.code(), Errc::Busy );
    CHECK_EQ( t, out_bytes, 66u );
    CHECK_EQ( t, mock.predictor_infer_calls.load(), 2u );
    CHECK_EQ( t, stage.stats().predictor_vetoed, 3u );
    CHECK_EQ( t, stage.stats().deferred_by_vocos_priority, 2u );
    stage.stop();
}

void test_freshness_evaluator_edge_cases( TestRun& t )
{
    const BioShmFreshnessInput base = make_valid_freshness_input();

    // Allowed allowlist bio_phase values: Awake, QuietWatch, WakeOnDemand.
    const std::array<uint8_t, 3> allowed_phases {
        static_cast<uint8_t>( ipc::BioPhase::Awake ),
        static_cast<uint8_t>( ipc::BioPhase::QuietWatch ),
        static_cast<uint8_t>( ipc::BioPhase::WakeOnDemand ),
    };
    for ( const uint8_t ph : allowed_phases )
    {
        BioShmFreshnessInput in = base;
        in.snapshot.bio_phase = ph;
        const BioShmFreshnessResult res = light_ai::audio::evaluate_bio_shm_freshness( in );
        CHECK( t, res.allowed );
        CHECK_EQ( t, res.veto_mask, light_ai::audio::kFastPredVetoNone );
    }

    // Disallowed known + unknown/corrupted bio_phase values must fail closed (B2 allowlist).
    const std::array<uint8_t, 5> blocked_phases {
        static_cast<uint8_t>( ipc::BioPhase::SleepConsolidation ),
        static_cast<uint8_t>( ipc::BioPhase::DegradedFreeze ),
        static_cast<uint8_t>( ipc::BioPhase::DegradedSlowTime ),
        6u,
        0xFFu,
    };
    for ( const uint8_t ph : blocked_phases )
    {
        BioShmFreshnessInput in = base;
        in.snapshot.bio_phase = ph;
        const BioShmFreshnessResult res = light_ai::audio::evaluate_bio_shm_freshness( in );
        CHECK( t, !res.allowed );
        CHECK( t, ( res.veto_mask & light_ai::audio::kFastPredVetoBioPhaseDisallowed ) != 0u );
    }

    // ABI magic / version mismatch.
    BioShmFreshnessInput bad_magic = base;
    bad_magic.snapshot.abi_magic ^= 1u;
    CHECK( t, ( light_ai::audio::evaluate_bio_shm_freshness( bad_magic ).veto_mask & light_ai::audio::kFastPredVetoInvalidAbi ) != 0u );
    BioShmFreshnessInput bad_ver = base;
    bad_ver.snapshot.abi_version += 1u;
    CHECK( t, ( light_ai::audio::evaluate_bio_shm_freshness( bad_ver ).veto_mask & light_ai::audio::kFastPredVetoInvalidAbi ) != 0u );

    // Heartbeat / telemetry stale + clock underflow (now < ts) + epoch mismatch.
    BioShmFreshnessInput hb_stale = base;
    hb_stale.core_heartbeat_ns = 6'999'999'999uLL;
    CHECK( t, ( light_ai::audio::evaluate_bio_shm_freshness( hb_stale ).veto_mask &
                light_ai::audio::kFastPredVetoCoreHeartbeatStale ) != 0u );

    BioShmFreshnessInput hb_underflow = base;
    hb_underflow.core_heartbeat_ns = base.now_mono_ns + 1uLL;
    CHECK( t, ( light_ai::audio::evaluate_bio_shm_freshness( hb_underflow ).veto_mask &
                light_ai::audio::kFastPredVetoCoreHeartbeatStale ) != 0u );

    BioShmFreshnessInput ts_stale = base;
    ts_stale.snapshot.ts_mono_ns = 9'499'999'999uLL;
    CHECK( t, ( light_ai::audio::evaluate_bio_shm_freshness( ts_stale ).veto_mask & light_ai::audio::kFastPredVetoTelemStale ) != 0u );

    BioShmFreshnessInput ts_underflow = base;
    ts_underflow.snapshot.ts_mono_ns = base.now_mono_ns + 1uLL;
    CHECK( t, ( light_ai::audio::evaluate_bio_shm_freshness( ts_underflow ).veto_mask & light_ai::audio::kFastPredVetoTelemStale ) != 0u );

    BioShmFreshnessInput ep_bad = base;
    ep_bad.observed_core_epoch = 5u;
    CHECK( t, ( light_ai::audio::evaluate_bio_shm_freshness( ep_bad ).veto_mask & light_ai::audio::kFastPredVetoEpochMismatch ) != 0u );
}

void test_ro_shm_and_concurrent_seqlock_tsan( TestRun& t )
{
    const BioShmFreshnessInput base = make_valid_freshness_input();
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
    ipc::seqlock_write( *box, base.snapshot );

    ipc::SharedControlBlock ctrl {};
    ipc::atomic_store_release( ctrl.core_epoch, 4u );
    ipc::atomic_store_release( ctrl.core_heartbeat_ns, 8'500'000'000uLL );

    BioShmRoValidator ro;
    CHECK( t, ro.attach( shm_name ).ok() );
    ipc::TelemetrySnapshotShm out_snap {};
    const BioShmFreshnessResult ro_ok = ro.validate( 10'000'000'000uLL, 4u, &ctrl, &out_snap );
    CHECK( t, ro_ok.allowed );
    CHECK_EQ( t, out_snap.ts_mono_ns, base.snapshot.ts_mono_ns );

    const BioShmFreshnessResult ro_stale = ro.validate( 10'600'000'000uLL, 4u, &ctrl, nullptr );
    CHECK( t, !ro_stale.allowed );
    CHECK( t, ( ro_stale.veto_mask & light_ai::audio::kFastPredVetoTelemStale ) != 0u );

    // Concurrent SeqlockBox + core_epoch + core_heartbeat_ns updates under TSan (B1 bracket).
    std::atomic<bool> done { false };
    std::thread writer( [&]() {
        ipc::TelemetrySnapshotShm s = base.snapshot;
        for ( uint32_t i = 0u; i < 200u; ++i )
        {
            const uint32_t ep = ( i < 100u ) ? 4u : 5u;
            s.ts_mono_ns = 9'700'000'000uLL + static_cast<uint64_t>( i ) * 1000uLL;
            ipc::atomic_store_release( ctrl.core_epoch, ep );
            ipc::atomic_store_release( ctrl.core_heartbeat_ns, 8'500'000'000uLL + static_cast<uint64_t>( i ) * 1000uLL );
            ipc::seqlock_write( *box, s );
            std::this_thread::yield();
        }
        done.store( true, std::memory_order_release );
    } );
    uint32_t observed_checks = 0u;
    while ( !done.load( std::memory_order_acquire ) )
    {
        ipc::TelemetrySnapshotShm rd {};
        const BioShmFreshnessResult r = ro.validate( 10'000'000'000uLL, 4u, &ctrl, &rd );
        if ( r.allowed )
            CHECK_EQ( t, rd.abi_magic, ipc::kTelemetryMagic );
        ++observed_checks;
    }
    writer.join();
    CHECK( t, observed_checks > 0u );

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

    // now_mono_ns == 0 -> Errc::Invalid.
    CHECK_EQ( t, sender.try_send( ring, 0uLL, 0.2f, 1u, 1000u, 0u, 100u ).code(), Errc::Invalid );
    CHECK_EQ( t, sender.sent_count(), 0u );

    ipc::FastPredictorFeedback sent {};
    CHECK( t, sender.try_send( ring, 1'000'000'000uLL, 0.75f, 3u, 60000u, 0u, 1200u, &sent ).ok() );
    CHECK_EQ( t, sent.rpe_clamped, 0.25f );
    CHECK_EQ( t, sender.sent_count(), 1u );

    // Backward timestamp -> rate-limited (Errc::Busy).
    CHECK_EQ( t, sender.try_send( ring, 999'000'000uLL, 0.1f, 3u, 60000u, 0u, 1200u ).code(), Errc::Busy );
    CHECK_EQ( t, sender.rate_limited_count(), 1u );

    // 249 ms later -> rate-limited (> 4 Hz).
    CHECK_EQ( t, sender.try_send( ring, 1'249'000'000uLL, -0.5f, 3u, 60000u, 0u, 1200u ).code(), Errc::Busy );
    CHECK_EQ( t, sender.rate_limited_count(), 2u );

    // 250 ms later with veto_mask != 0 -> allowed (== 4 Hz), NB5 forces rpe_clamped == 0.0f.
    CHECK( t, sender.try_send( ring, 1'250'000'000uLL, -0.8f, 2u, 55000u, light_ai::audio::kFastPredVetoTelemStale, 900u, &sent ).ok() );
    CHECK_EQ( t, sent.rpe_clamped, 0.0f );
    CHECK_EQ( t, sender.sent_count(), 2u );

    // Fill remaining ring slots and verify Errc::NoMemory does not advance last_emit_mono_ns_.
    const ipc::FastPredictorFeedback filler {};
    for ( std::size_t i = 0u; i < 100u; ++i )
    {
        if ( !ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::FastPredictorFeedback ), filler ) )
            break;
    }
    const uint64_t last_before_full = sender.last_emit_mono_ns();
    CHECK_EQ( t, sender.try_send( ring, 2'000'000'000uLL, 0.2f, 1u, 1000u, 0u, 100u ).code(), Errc::NoMemory );
    CHECK_EQ( t, sender.last_emit_mono_ns(), last_before_full );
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
    test_deterministic_post_load_and_post_infer_veto( t );
    test_freshness_evaluator_edge_cases( t );
    test_ro_shm_and_concurrent_seqlock_tsan( t );
    test_feedback_rpe_clamp_and_rate_limit( t );
}
