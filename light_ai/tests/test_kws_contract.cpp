// SPDX-License-Identifier: MIT
// tests/test_kws_contract.cpp
// Host unit tests (SDK-free, ASan+UBSan) for PR-FIX-03a:
// 1. KWS tensor contract validation ([1, T, 80] FP16/FP32, exact size/stride, scalar output)
// 2. Graceful KWS disable on incompatible model (B1) + strict input/output byte checks (N3)
// 3. FP32 <-> FP16 packing and dtype-aware evaluate_kws_wake (FP16 2 B / FP32 4 B)
// 4. Option B fixed-capacity zero-heap KwsMelWindowRing (push/pack split, wrap-around, B2 backlog)

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>

#include "audio/kws_mel_window.hpp"
#include "audio/voice_daemon_helpers.hpp"
#include "audio/voice_npu_stage.hpp"
#include "check.hpp"
#include "core/fp16.hpp"
#include "core/log.hpp"
#include "suites.hpp"

namespace
{

using light_ai::audio::AudioFrame;
using light_ai::audio::KwsIoContract;
using light_ai::audio::KwsMelWindowRing;
using light_ai::audio::KwsWakeConfig;
using light_ai::audio::KwsWakeState;
using light_ai::audio::MelFrame;
using light_ai::audio::MelFrontend;
using light_ai::audio::VoiceModelSlot;
using light_ai::audio::VoiceNpuConfig;
using light_ai::audio::VoiceNpuOps;
using light_ai::audio::VoiceNpuStage;
using light_ai::audio::VoiceState;
using rknn_tensor::TensorAttrDesc;
using rknn_tensor::TensorDType;

TensorAttrDesc make_kws_in_desc( const uint32_t frames, const TensorDType dtype ) noexcept
{
    TensorAttrDesc d {};
    d.n_dims = 3u;
    d.dims = { 1u, frames, static_cast<uint32_t>( light_ai::audio::kMelBins ), 0u };
    d.n_elems = frames * static_cast<uint32_t>( light_ai::audio::kMelBins );
    const uint32_t elem_b = rknn_tensor::elem_bytes_for( dtype );
    d.size = d.n_elems * elem_b;
    d.size_with_stride = d.size;
    d.type = dtype;
    return d;
}

TensorAttrDesc make_kws_out_desc( const TensorDType dtype, const uint32_t elems = 1u ) noexcept
{
    TensorAttrDesc d {};
    d.n_dims = 2u;
    d.dims = { 1u, elems, 0u, 0u };
    d.n_elems = elems;
    const uint32_t elem_b = rknn_tensor::elem_bytes_for( dtype );
    d.size = elems * elem_b;
    d.size_with_stride = d.size;
    d.type = dtype;
    return d;
}

struct MockKwsCtx
{
    TensorAttrDesc in_desc {};
    TensorAttrDesc out_desc {};
    std::array<uint8_t, 8u> reply_bytes {};
    std::size_t reply_len = 0u;
    int load_calls = 0;
    int unload_calls = 0;
    int infer_calls = 0;
    int kws_load_calls = 0;
    int kws_unload_calls = 0;
    mutable int kws_query_calls = 0;
    bool fail_kws_load = false;
    std::size_t last_in_bytes = 0u;
};

Status mock_load( void* const ctx, const VoiceModelSlot slot, const char*,
                  const unsigned, const int, const bool ) noexcept
{
    auto* const m = static_cast<MockKwsCtx*>( ctx );
    ++m->load_calls;
    if ( slot == VoiceModelSlot::Kws )
    {
        ++m->kws_load_calls;
        if ( m->fail_kws_load )
            return make_status( Errc::Absent, "mock KWS model load failure" );
    }
    return {};
}

void mock_unload( void* const ctx, const VoiceModelSlot slot ) noexcept
{
    auto* const m = static_cast<MockKwsCtx*>( ctx );
    ++m->unload_calls;
    if ( slot == VoiceModelSlot::Kws )
        ++m->kws_unload_calls;
}

Status mock_infer( void* const ctx, const VoiceModelSlot, const int,
                   const void*, const std::size_t in_bytes,
                   void* const out_data, const std::size_t out_cap, std::size_t& out_bytes ) noexcept
{
    auto* const m = static_cast<MockKwsCtx*>( ctx );
    ++m->infer_calls;
    m->last_in_bytes = in_bytes;
    if ( m->reply_len > out_cap )
        return make_status( Errc::NoMemory, "mock out_cap too small" );
    if ( m->reply_len > 0u )
        std::memcpy( out_data, m->reply_bytes.data(), m->reply_len );
    out_bytes = m->reply_len;
    return {};
}

Status mock_mem_ok( const void*, uint64_t& out_kib ) noexcept
{
    out_kib = 2048u * 1024u;
    return {};
}

Status mock_query_io( const void* const ctx, const VoiceModelSlot slot,
                      TensorAttrDesc& out_in, TensorAttrDesc& out_out ) noexcept
{
    const auto* const m = static_cast<const MockKwsCtx*>( ctx );
    if ( slot == VoiceModelSlot::Kws )
        ++m->kws_query_calls;
    out_in = m->in_desc;
    out_out = m->out_desc;
    return {};
}

MelFrame make_tagged_mel_frame( const std::size_t frame_idx ) noexcept
{
    MelFrame mf {};
    for ( std::size_t b = 0u; b < light_ai::audio::kMelBins; ++b )
        mf.bins[b] = static_cast<float>( frame_idx * 100u + b ) * 0.01f;
    return mf;
}

bool same_contract( const KwsIoContract& a, const KwsIoContract& b ) noexcept
{
    return a.window_frames == b.window_frames && a.expected_in_bytes == b.expected_in_bytes &&
           a.expected_out_bytes == b.expected_out_bytes && a.in_dtype == b.in_dtype &&
           a.out_dtype == b.out_dtype && a.valid == b.valid;
}

void run_kws_contract_validation( TestRun& t )
{
    KwsIoContract c {};
    const Status fp16_ok = light_ai::audio::validate_kws_io_contract(
        make_kws_in_desc( 16u, TensorDType::Fp16 ), make_kws_out_desc( TensorDType::Fp16 ), c );
    CHECK( t, fp16_ok.ok() );
    CHECK( t, c.valid && c.window_frames == 16u );
    CHECK( t, c.expected_in_bytes == 16u * 80u * 2u && c.expected_out_bytes == 2u );
    CHECK( t, c.in_dtype == TensorDType::Fp16 && c.out_dtype == TensorDType::Fp16 );

    KwsIoContract c_fp32 {};
    const Status fp32_ok = light_ai::audio::validate_kws_io_contract(
        make_kws_in_desc( 32u, TensorDType::Fp32 ), make_kws_out_desc( TensorDType::Fp32 ), c_fp32 );
    CHECK( t, fp32_ok.ok() );
    CHECK( t, c_fp32.expected_in_bytes == 32u * 80u * 4u && c_fp32.expected_out_bytes == 4u );

    // Reject wrong feature width (96 instead of 80 -- actual incompatible CoolPi model [1, 16, 96]).
    KwsIoContract sentinel = c;
    TensorAttrDesc bad_96 = make_kws_in_desc( 16u, TensorDType::Fp16 );
    bad_96.dims[2] = 96u;
    bad_96.n_elems = 16u * 96u;
    bad_96.size = bad_96.n_elems * 2u;
    CHECK( t, !light_ai::audio::validate_kws_io_contract( bad_96, make_kws_out_desc( TensorDType::Fp16 ), sentinel ).ok() );

    // Reject batch != 1, T == 0, T > kMaxKwsFrames, Int8 input, non-scalar output.
    TensorAttrDesc bad_batch = make_kws_in_desc( 16u, TensorDType::Fp16 );
    bad_batch.dims[0] = 2u;
    CHECK( t, !light_ai::audio::validate_kws_io_contract( bad_batch, make_kws_out_desc( TensorDType::Fp16 ), sentinel ).ok() );

    const TensorAttrDesc bad_t0 = make_kws_in_desc( 0u, TensorDType::Fp16 );
    CHECK( t, !light_ai::audio::validate_kws_io_contract( bad_t0, make_kws_out_desc( TensorDType::Fp16 ), sentinel ).ok() );

    const TensorAttrDesc bad_tmax =
        make_kws_in_desc( static_cast<uint32_t>( light_ai::audio::kMaxKwsFrames + 1u ), TensorDType::Fp16 );
    CHECK( t, !light_ai::audio::validate_kws_io_contract( bad_tmax, make_kws_out_desc( TensorDType::Fp16 ), sentinel ).ok() );

    const TensorAttrDesc bad_int8 = make_kws_in_desc( 16u, TensorDType::Int8 );
    CHECK( t, !light_ai::audio::validate_kws_io_contract( bad_int8, make_kws_out_desc( TensorDType::Fp16 ), sentinel ).ok() );

    CHECK( t, !light_ai::audio::validate_kws_io_contract(
                  make_kws_in_desc( 16u, TensorDType::Fp16 ), make_kws_out_desc( TensorDType::Fp16, 2u ), sentinel )
                   .ok() );
    CHECK( t, same_contract( sentinel, c ) );
}

void run_kws_contract_size_and_dtype_edges( TestRun& t )
{
    KwsIoContract ref {};
    CHECK( t, light_ai::audio::validate_kws_io_contract(
                  make_kws_in_desc( 16u, TensorDType::Fp16 ), make_kws_out_desc( TensorDType::Fp16 ), ref )
                  .ok() );
    KwsIoContract sentinel = ref;

    // N1: size_with_stride == 0 with exact size == packed_bytes is accepted.
    TensorAttrDesc stride_zero = make_kws_in_desc( 16u, TensorDType::Fp16 );
    stride_zero.size_with_stride = 0u;
    TensorAttrDesc out_stride_zero = make_kws_out_desc( TensorDType::Fp16 );
    out_stride_zero.size_with_stride = 0u;
    KwsIoContract ok_zero {};
    CHECK( t, light_ai::audio::validate_kws_io_contract( stride_zero, out_stride_zero, ok_zero ).ok() );

    // N1: Reject input size == 0, size < packed, size > packed, or non-zero stride mismatch.
    TensorAttrDesc bad_in = make_kws_in_desc( 16u, TensorDType::Fp16 );
    bad_in.size = 0u;
    CHECK( t, !light_ai::audio::validate_kws_io_contract( bad_in, make_kws_out_desc( TensorDType::Fp16 ), sentinel ).ok() );
    bad_in.size = 16u;
    CHECK( t, !light_ai::audio::validate_kws_io_contract( bad_in, make_kws_out_desc( TensorDType::Fp16 ), sentinel ).ok() );
    bad_in.size = 16u * 80u * 2u + 2u;
    CHECK( t, !light_ai::audio::validate_kws_io_contract( bad_in, make_kws_out_desc( TensorDType::Fp16 ), sentinel ).ok() );
    bad_in = make_kws_in_desc( 16u, TensorDType::Fp16 );
    bad_in.size_with_stride = bad_in.size + 64u;
    CHECK( t, !light_ai::audio::validate_kws_io_contract( bad_in, make_kws_out_desc( TensorDType::Fp16 ), sentinel ).ok() );

    // N1: Reject output size == 0, size > elem_bytes, or non-zero stride mismatch.
    TensorAttrDesc bad_out = make_kws_out_desc( TensorDType::Fp16 );
    bad_out.size = 0u;
    CHECK( t, !light_ai::audio::validate_kws_io_contract( make_kws_in_desc( 16u, TensorDType::Fp16 ), bad_out, sentinel ).ok() );
    bad_out.size = 4u;
    CHECK( t, !light_ai::audio::validate_kws_io_contract( make_kws_in_desc( 16u, TensorDType::Fp16 ), bad_out, sentinel ).ok() );
    bad_out = make_kws_out_desc( TensorDType::Fp16 );
    bad_out.size_with_stride = 8u;
    CHECK( t, !light_ai::audio::validate_kws_io_contract( make_kws_in_desc( 16u, TensorDType::Fp16 ), bad_out, sentinel ).ok() );

    // N7: Unsupported output dtypes (Int8, Uint8, Unknown) fail closed without mutating sentinel.
    const std::array<TensorDType, 3u> bad_dtypes { TensorDType::Int8, TensorDType::Uint8, TensorDType::Unknown };
    for ( const TensorDType dt : bad_dtypes )
    {
        CHECK( t, !light_ai::audio::validate_kws_io_contract(
                      make_kws_in_desc( 16u, TensorDType::Fp16 ), make_kws_out_desc( dt ), sentinel )
                       .ok() );
    }
    CHECK( t, same_contract( sentinel, ref ) );
}

void run_kws_stage_graceful_disable( TestRun& t )
{
    // B1: Incompatible [1, 16, 96] KWS model -> start() unloads KWS once, marks kws_disabled(),
    // keeps stage started in IdleListening so ASR/TTS/S2S continue working.
    MockKwsCtx bad_ctx {};
    bad_ctx.in_desc = make_kws_in_desc( 16u, TensorDType::Fp16 );
    bad_ctx.in_desc.dims[2] = 96u;
    bad_ctx.in_desc.n_elems = 16u * 96u;
    bad_ctx.in_desc.size = bad_ctx.in_desc.n_elems * 2u;
    bad_ctx.in_desc.size_with_stride = bad_ctx.in_desc.size;
    bad_ctx.out_desc = make_kws_out_desc( TensorDType::Fp16 );
    bad_ctx.reply_bytes[0] = 0x42u;
    bad_ctx.reply_len = 1u;

    VoiceNpuOps ops {};
    ops.ctx = &bad_ctx;
    ops.load = &mock_load;
    ops.unload = &mock_unload;
    ops.infer = &mock_infer;
    ops.read_mem_available_kib = &mock_mem_ok;
    ops.query_slot_io = &mock_query_io;

    VoiceNpuConfig cfg {};
    cfg.kws_model_path = "/opt/light_ai/models/kws.rknn";
    cfg.asr_model_path = "/opt/light_ai/models/asr.rknn";

    VoiceNpuStage stage;
    CHECK( t, stage.start( cfg, ops ).ok() );
    CHECK( t, bad_ctx.load_calls == 1 && bad_ctx.unload_calls == 1 );
    CHECK( t, stage.kws_disabled() && !stage.stats().kws_loaded );
    CHECK( t, stage.state() == VoiceState::IdleListening );

    KwsIoContract got {};
    const Status c_st = stage.kws_io_contract( got );
    CHECK( t, !c_st.ok() && c_st.code() == Errc::Absent && !got.valid );

    std::array<uint8_t, 16u> in_buf {};
    std::array<uint8_t, 8u> out_buf { 0xAAu, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    std::size_t out_bytes = 77u;
    CHECK( t, !stage.run_kws( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, bad_ctx.infer_calls == 0 && out_bytes == 77u && out_buf[0] == 0xAAu );

    // Lazy-loaded ASR continues working while KWS is disabled.
    CHECK( t, stage.run_asr( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, bad_ctx.load_calls == 2 && bad_ctx.infer_calls == 1 && out_bytes == 1u );

    // stop() resets kws_disabled() and unloads ASR only (no double-unload of KWS).
    stage.stop();
    CHECK( t, !stage.kws_disabled() && bad_ctx.unload_calls == 2 );
}

void run_strict_input_bytes_and_stage_contract( TestRun& t )
{
    CHECK( t, light_ai::audio::validate_exact_input_bytes( 2560u, 2560u, 4096u ).ok() );
    CHECK( t, !light_ai::audio::validate_exact_input_bytes( 320u, 2560u, 4096u ).ok() );
    CHECK( t, !light_ai::audio::validate_exact_input_bytes( 2562u, 2560u, 4096u ).ok() );
    CHECK( t, !light_ai::audio::validate_exact_input_bytes( 0u, 2560u, 4096u ).ok() );
    CHECK( t, !light_ai::audio::validate_exact_input_bytes( 2560u, 2560u, 2048u ).ok() );

    // Valid [1, 4, 80] FP16 contract: reject short 320 B input and undersized out_cap (N3) before infer().
    MockKwsCtx ok_ctx {};
    ok_ctx.in_desc = make_kws_in_desc( 4u, TensorDType::Fp16 );
    ok_ctx.out_desc = make_kws_out_desc( TensorDType::Fp16 );
    const uint16_t score_fp16 = float_to_fp16( 0.75f );
    std::memcpy( ok_ctx.reply_bytes.data(), &score_fp16, sizeof( score_fp16 ) );
    ok_ctx.reply_len = sizeof( score_fp16 );

    VoiceNpuOps ops {};
    ops.ctx = &ok_ctx;
    ops.load = &mock_load;
    ops.unload = &mock_unload;
    ops.infer = &mock_infer;
    ops.query_slot_io = &mock_query_io;

    VoiceNpuConfig cfg {};
    cfg.kws_model_path = "/opt/light_ai/models/kws.rknn";
    VoiceNpuStage stage;
    CHECK( t, stage.start( cfg, ops ).ok() );
    CHECK( t, !stage.kws_disabled() );

    KwsIoContract got {};
    CHECK( t, stage.kws_io_contract( got ).ok() );
    CHECK( t, got.window_frames == 4u && got.expected_in_bytes == 4u * 80u * 2u && got.expected_out_bytes == 2u );

    std::array<uint8_t, 4u * 80u * 2u> in_buf {};
    std::array<uint8_t, 8u> out_buf { 0xAAu, 0xBBu, 0xCCu, 0xDDu, 0u, 0u, 0u, 0u };
    std::size_t out_bytes = 99u;
    CHECK( t, !stage.run_kws( in_buf.data(), 320u, out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, ok_ctx.infer_calls == 0 && out_bytes == 99u && out_buf[0] == 0xAAu );

    // N3: out_cap < expected_out_bytes rejected before invoking infer().
    CHECK( t, !stage.run_kws( in_buf.data(), in_buf.size(), out_buf.data(), 1u, out_bytes ).ok() );
    CHECK( t, ok_ctx.infer_calls == 0 && out_bytes == 99u && out_buf[0] == 0xAAu );

    CHECK( t, stage.run_kws( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, ok_ctx.infer_calls == 1 && ok_ctx.last_in_bytes == 640u && out_bytes == 2u );

    // Wrong output byte size returned by backend fails closed without mutating out_bytes.
    ok_ctx.reply_len = 4u;
    out_bytes = 55u;
    CHECK( t, !stage.run_kws( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, out_bytes == 55u );
    stage.stop();
}

void run_fp16_and_fp32_wake_decode( TestRun& t )
{
    const KwsWakeConfig cfg { 0.5f, 1000000000uLL };
    KwsWakeState state {};

    // FP16 0x3800 == 0.5f -> triggers wake at threshold 0.5.
    const uint16_t h_half = 0x3800u;
    std::array<uint8_t, 2u> b_half {};
    std::memcpy( b_half.data(), &h_half, sizeof( h_half ) );
    CHECK( t, light_ai::audio::evaluate_kws_wake(
                  b_half.data(), b_half.size(), TensorDType::Fp16, cfg, 5000000000uLL, state ) );
    CHECK( t, state.has_wake && state.last_wake_ns == 5000000000uLL );

    // Refractory cooldown blocks immediate re-trigger.
    CHECK( t, !light_ai::audio::evaluate_kws_wake(
                  b_half.data(), b_half.size(), TensorDType::Fp16, cfg, 5500000000uLL, state ) );

    // Below threshold (0x37FF < 0.5f), NaN (0x7E00), +Inf (0x7C00), negative (0xBC00), >1.0 (0x3C01) all fail closed.
    const std::array<uint16_t, 5u> bad_fp16 { 0x37FFu, 0x7E00u, 0x7C00u, 0xBC00u, 0x3C01u };
    for ( const uint16_t h : bad_fp16 )
    {
        std::array<uint8_t, 2u> raw {};
        std::memcpy( raw.data(), &h, sizeof( h ) );
        CHECK( t, !light_ai::audio::evaluate_kws_wake(
                      raw.data(), raw.size(), TensorDType::Fp16, cfg, 7000000000uLL, state ) );
    }
    CHECK( t, state.last_wake_ns == 5000000000uLL );

    // Wrong byte lengths for FP16 (1 B, 4 B) and unsupported dtype (Int8) fail closed.
    const std::array<uint8_t, 4u> four_b { 0x00u, 0x38u, 0x00u, 0x00u };
    CHECK( t, !light_ai::audio::evaluate_kws_wake( four_b.data(), 1u, TensorDType::Fp16, cfg, 7000000000uLL, state ) );
    CHECK( t, !light_ai::audio::evaluate_kws_wake( four_b.data(), 4u, TensorDType::Fp16, cfg, 7000000000uLL, state ) );
    CHECK( t, !light_ai::audio::evaluate_kws_wake( b_half.data(), 2u, TensorDType::Int8, cfg, 7000000000uLL, state ) );

    // FP32 after cooldown succeeds.
    const float f_score = 0.85f;
    std::array<uint8_t, 4u> b_fp32 {};
    std::memcpy( b_fp32.data(), &f_score, sizeof( f_score ) );
    CHECK( t, light_ai::audio::evaluate_kws_wake(
                  b_fp32.data(), b_fp32.size(), TensorDType::Fp32, cfg, 7000000000uLL, state ) );
    CHECK( t, state.last_wake_ns == 7000000000uLL );

    // decode_kws_score rejects NaN/+Inf directly without mutating out_score.
    float sentinel = 0.25f;
    const uint16_t h_nan = 0x7E00u;
    std::array<uint8_t, 2u> b_nan {};
    std::memcpy( b_nan.data(), &h_nan, sizeof( h_nan ) );
    CHECK( t, !light_ai::audio::decode_kws_score( b_nan.data(), b_nan.size(), TensorDType::Fp16, sentinel ) );
    CHECK( t, sentinel == 0.25f );
    const float f_inf = std::numeric_limits<float>::infinity();
    std::array<uint8_t, 4u> b_inf {};
    std::memcpy( b_inf.data(), &f_inf, sizeof( f_inf ) );
    CHECK( t, !light_ai::audio::decode_kws_score( b_inf.data(), b_inf.size(), TensorDType::Fp32, sentinel ) );
    CHECK( t, sentinel == 0.25f );
}

void run_kws_mel_window_ring( TestRun& t )
{
    KwsMelWindowRing ring;
    CHECK( t, !ring.configured() && !ring.ready() );
    CHECK( t, !ring.configure( 0u, TensorDType::Fp16 ).ok() );
    CHECK( t, !ring.configure( light_ai::audio::kMaxKwsFrames + 1u, TensorDType::Fp16 ).ok() );
    CHECK( t, !ring.configure( 4u, TensorDType::Int8 ).ok() );
    CHECK( t, ring.configure( 4u, TensorDType::Fp16 ).ok() );

    // Failed reconfigure must not corrupt prior valid configuration.
    CHECK( t, !ring.configure( 0u, TensorDType::Fp16 ).ok() );
    CHECK( t, ring.configured() && ring.window_frames() == 4u && ring.expected_in_bytes() == 4u * 80u * 2u );

    // N7: Invalid push arguments fail closed without mutating buffered_frames.
    const MelFrame f99 = make_tagged_mel_frame( 99u );
    CHECK( t, !ring.push( nullptr, light_ai::audio::kMelBins ) );
    CHECK( t, !ring.push( f99.bins.data(), light_ai::audio::kMelBins - 1u ) );
    CHECK( t, ring.buffered_frames() == 0u );

    std::array<uint8_t, light_ai::audio::kMaxKwsPackedBytes> packed {};
    packed[0] = 0x5Au;
    CHECK( t, !ring.pack( packed.data(), packed.size() ) && packed[0] == 0x5Au );

    // Warmup frames 0, 1, 2 -> not ready.
    for ( std::size_t f = 0u; f < 3u; ++f )
    {
        const MelFrame mf = make_tagged_mel_frame( f );
        CHECK( t, ring.push( mf.bins.data(), mf.bins.size() ) );
        CHECK( t, !ring.ready() && !ring.pack( packed.data(), packed.size() ) );
    }

    // Frame 3 completes window [0, 1, 2, 3]; invalid pack args still fail closed.
    const MelFrame f3 = make_tagged_mel_frame( 3u );
    CHECK( t, ring.push( f3.bins.data(), f3.bins.size() ) && ring.ready() );
    CHECK( t, !ring.pack( nullptr, packed.size() ) );
    CHECK( t, !ring.pack( packed.data(), 16u ) );
    CHECK( t, ring.pack( packed.data(), packed.size() ) );

    // Wrap-around past 2*T: push frames 4..10 -> window must be [7, 8, 9, 10] chronologically.
    for ( std::size_t f = 4u; f <= 10u; ++f )
    {
        const MelFrame mf = make_tagged_mel_frame( f );
        CHECK( t, ring.push( mf.bins.data(), mf.bins.size() ) );
    }
    CHECK( t, ring.pack( packed.data(), packed.size() ) );
    for ( std::size_t r = 0u; r < 4u; ++r )
    {
        const MelFrame expected = make_tagged_mel_frame( 7u + r );
        for ( std::size_t b = 0u; b < light_ai::audio::kMelBins; ++b )
        {
            uint16_t got_h = 0u;
            const std::size_t off = ( r * light_ai::audio::kMelBins + b ) * sizeof( uint16_t );
            std::memcpy( &got_h, packed.data() + off, sizeof( got_h ) );
            CHECK( t, got_h == float_to_fp16( expected.bins[b] ) );
        }
    }

    // N7: Reset returns cleanly to warmup, and re-pack after filling new frames [20..23] works.
    ring.reset();
    CHECK( t, ring.configured() && !ring.ready() && ring.buffered_frames() == 0u );
    CHECK( t, !ring.pack( packed.data(), packed.size() ) );
    for ( std::size_t f = 20u; f <= 23u; ++f )
    {
        const MelFrame mf = make_tagged_mel_frame( f );
        CHECK( t, ring.push( mf.bins.data(), mf.bins.size() ) );
    }
    CHECK( t, ring.ready() && ring.pack( packed.data(), packed.size() ) );
    uint16_t first_h = 0u;
    std::memcpy( &first_h, packed.data(), sizeof( first_h ) );
    CHECK( t, first_h == float_to_fp16( make_tagged_mel_frame( 20u ).bins[0] ) );
}

void run_kws_mel_window_ring_fp32_wrap( TestRun& t )
{
    KwsMelWindowRing ring;
    std::array<uint8_t, light_ai::audio::kMaxKwsPackedBytes> packed {};

    // Boundary T = 1 FP32 packing.
    CHECK( t, ring.configure( 1u, TensorDType::Fp32 ).ok() );
    const MelFrame f42 = make_tagged_mel_frame( 42u );
    CHECK( t, ring.push( f42.bins.data(), f42.bins.size() ) && ring.pack( packed.data(), packed.size() ) );
    CHECK( t, ring.expected_in_bytes() == 80u * sizeof( float ) );
    float bin79 = 0.0f;
    std::memcpy( &bin79, packed.data() + 79u * sizeof( float ), sizeof( float ) );
    CHECK( t, std::fabs( bin79 - f42.bins[79] ) < 1e-6f );

    // N7: FP32 wrap-around with T = 4 (push 0..6 -> window [3, 4, 5, 6] chronologically).
    CHECK( t, ring.configure( 4u, TensorDType::Fp32 ).ok() );
    for ( std::size_t f = 0u; f <= 6u; ++f )
    {
        const MelFrame mf = make_tagged_mel_frame( f );
        CHECK( t, ring.push( mf.bins.data(), mf.bins.size() ) );
    }
    CHECK( t, ring.ready() && ring.pack( packed.data(), packed.size() ) );
    for ( std::size_t r = 0u; r < 4u; ++r )
    {
        const MelFrame expected = make_tagged_mel_frame( 3u + r );
        for ( std::size_t b = 0u; b < light_ai::audio::kMelBins; ++b )
        {
            float got_f = 0.0f;
            const std::size_t off = ( r * light_ai::audio::kMelBins + b ) * sizeof( float );
            std::memcpy( &got_f, packed.data() + off, sizeof( got_f ) );
            CHECK( t, std::fabs( got_f - expected.bins[b] ) < 1e-6f );
        }
    }
}

void run_drain_mel_window_backlog( TestRun& t )
{
    // B2: 16-frame backlog drain in a single tick must push EVERY Mel frame into KwsMelWindowRing
    // before applying the 4-per-tick KWS inference cap, and warmup frames must not consume the cap.
    MelFrontend mel;
    KwsMelWindowRing ring;
    CHECK( t, ring.configure( 8u, TensorDType::Fp32 ).ok() );

    // Prime MelFrontend so every subsequent AudioFrame yields a MelFrame (16-in -> 16-out).
    for ( std::size_t p = 0u; p < 3u; ++p )
    {
        AudioFrame prime {};
        prime.sample_count = static_cast<uint16_t>( light_ai::audio::kAudioFrameSamples );
        prime.pcm.fill( static_cast<int16_t>( 100 + p * 50 ) );
        MelFrame discard {};
        static_cast<void>( mel.push_frame( prime, discard ) );
    }

    // Tick 1: 16-frame burst from empty ring (T = 8). First 7 frames warm up ring (no cap usage),
    // frames 8..11 invoke on_kws (4 runs), frames 12..16 are pushed to ring and counted as skipped (5).
    std::size_t idx = 0u;
    std::size_t mel_pushed = 0u;
    std::size_t kws_calls = 0u;
    std::size_t kws_skipped = 99u;
    std::array<MelFrame, 16u> captured_mels {};
    const std::size_t drained1 = light_ai::audio::drain_voice_capture_frames(
        [&]( AudioFrame& out ) noexcept -> bool {
            if ( idx >= 16u )
                return false;
            out.sample_count = static_cast<uint16_t>( light_ai::audio::kAudioFrameSamples );
            out.pcm.fill( static_cast<int16_t>( 500 + static_cast<int>( idx ) * 25 ) );
            ++idx;
            return true;
        },
        mel, false, []( const AudioFrame& ) noexcept {},
        [&]( const AudioFrame&, const MelFrame& mf ) noexcept -> bool {
            captured_mels[mel_pushed] = mf;
            ++mel_pushed;
            static_cast<void>( ring.push( mf.bins.data(), mf.bins.size() ) );
            return ring.ready();
        },
        [&]( const AudioFrame&, const MelFrame& ) noexcept { ++kws_calls; },
        &kws_skipped );

    CHECK( t, drained1 == 16u && mel_pushed == 16u && kws_calls == 4u && kws_skipped == 5u );
    std::array<uint8_t, light_ai::audio::kMaxKwsPackedBytes> packed {};
    CHECK( t, ring.pack( packed.data(), packed.size() ) );
    for ( std::size_t r = 0u; r < 8u; ++r )
    {
        float got_bin0 = 0.0f;
        std::memcpy( &got_bin0, packed.data() + r * light_ai::audio::kMelBins * sizeof( float ), sizeof( float ) );
        CHECK( t, std::fabs( got_bin0 - captured_mels[8u + r].bins[0] ) < 1e-6f );
    }

    // Tick 2: Already-warm ring + 16-frame burst -> 16 pushed, 4 KWS runs, 12 skipped, exact last 8 packed.
    idx = 0u;
    mel_pushed = 0u;
    kws_calls = 0u;
    kws_skipped = 99u;
    const std::size_t drained2 = light_ai::audio::drain_voice_capture_frames(
        [&]( AudioFrame& out ) noexcept -> bool {
            if ( idx >= 16u )
                return false;
            out.sample_count = static_cast<uint16_t>( light_ai::audio::kAudioFrameSamples );
            out.pcm.fill( static_cast<int16_t>( 1200 + static_cast<int>( idx ) * 30 ) );
            ++idx;
            return true;
        },
        mel, false, []( const AudioFrame& ) noexcept {},
        [&]( const AudioFrame&, const MelFrame& mf ) noexcept -> bool {
            captured_mels[mel_pushed] = mf;
            ++mel_pushed;
            static_cast<void>( ring.push( mf.bins.data(), mf.bins.size() ) );
            return ring.ready();
        },
        [&]( const AudioFrame&, const MelFrame& ) noexcept { ++kws_calls; },
        &kws_skipped );

    CHECK( t, drained2 == 16u && mel_pushed == 16u && kws_calls == 4u && kws_skipped == 12u );
    CHECK( t, ring.pack( packed.data(), packed.size() ) );
    for ( std::size_t r = 0u; r < 8u; ++r )
    {
        float got_bin0 = 0.0f;
        std::memcpy( &got_bin0, packed.data() + r * light_ai::audio::kMelBins * sizeof( float ), sizeof( float ) );
        CHECK( t, std::fabs( got_bin0 - captured_mels[8u + r].bins[0] ) < 1e-6f );
    }
}


struct Core2Counter
{
    int* hits = nullptr;
};

Status mock_serialized_cb( const void* const raw ) noexcept
{
    const auto* const c = static_cast<const Core2Counter*>( raw );
    if ( c != nullptr && c->hits != nullptr )
        ++( *c->hits );
    return {};
}

void run_kws_omitted_and_explicit_load_fail( TestRun& t )
{
    // 1. Omitted --kws-model (empty path): start succeeds, 0 KWS load/query/unload, 1 warning logged,
    //    run_kws fails without mutating output, ASR + run_serialized_core2 + stop/restart keep working.
    MockKwsCtx ctx {};
    ctx.reply_bytes[0] = 0x55u;
    ctx.reply_len = 1u;

    VoiceNpuOps ops {};
    ops.ctx = &ctx;
    ops.load = &mock_load;
    ops.unload = &mock_unload;
    ops.infer = &mock_infer;
    ops.read_mem_available_kib = &mock_mem_ok;
    ops.query_slot_io = &mock_query_io;

    VoiceNpuConfig cfg {};
    cfg.kws_model_path = "";
    cfg.asr_model_path = "/opt/light_ai/models/asr.rknn";

    std::ostringstream log_out;
    std::ostringstream log_err;
    const Log log( log_out, log_err, Log::Level::Warn );

    VoiceNpuStage stage;
    CHECK( t, stage.start( cfg, ops, &log ).ok() );
    CHECK( t, ctx.kws_load_calls == 0 && ctx.kws_query_calls == 0 && ctx.kws_unload_calls == 0 );
    CHECK( t, stage.kws_disabled() && !stage.stats().kws_loaded );
    CHECK( t, stage.state() == VoiceState::IdleListening );

    const std::string warn_text = log_out.str() + log_err.str();
    const std::size_t first_warn = warn_text.find( "KWS disabled" );
    CHECK( t, first_warn != std::string::npos );
    CHECK( t, warn_text.find( "KWS disabled", first_warn + 1u ) == std::string::npos );

    KwsIoContract got {};
    const Status c_st = stage.kws_io_contract( got );
    CHECK( t, !c_st.ok() && c_st.code() == Errc::Absent && !got.valid );

    std::array<uint8_t, 16u> in_buf {};
    std::array<uint8_t, 8u> out_buf { 0xCCu, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    std::size_t out_bytes = 88u;
    CHECK( t, !stage.run_kws( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, ctx.infer_calls == 0 && out_bytes == 88u && out_buf[0] == 0xCCu );

    // On-demand ASR and run_serialized_core2 work cleanly with KWS omitted.
    CHECK( t, stage.run_asr( in_buf.data(), in_buf.size(), out_buf.data(), out_buf.size(), out_bytes ).ok() );
    CHECK( t, ctx.load_calls == 1 && ctx.infer_calls == 1 && out_bytes == 1u );

    int core2_hits = 0;
    const Core2Counter core2_ctx { &core2_hits };
    CHECK( t, stage.run_serialized_core2( &mock_serialized_cb, &core2_ctx ).ok() );
    CHECK( t, core2_hits == 1 );

    // stop() and restart without KWS still perform 0 KWS load/query/unload.
    stage.stop();
    CHECK( t, !stage.kws_disabled() && ctx.kws_unload_calls == 0 );
    CHECK( t, stage.start( cfg, ops, &log ).ok() );
    CHECK( t, stage.kws_disabled() && !stage.stats().kws_loaded );
    CHECK( t, ctx.kws_load_calls == 0 && ctx.kws_query_calls == 0 && ctx.kws_unload_calls == 0 );
    stage.stop();

    // 2. Explicit --kws-model load failure must fail start() (must NOT silently disable KWS).
    MockKwsCtx fail_ctx {};
    fail_ctx.fail_kws_load = true;
    VoiceNpuOps fail_ops = ops;
    fail_ops.ctx = &fail_ctx;

    VoiceNpuConfig explicit_cfg {};
    explicit_cfg.kws_model_path = "/opt/light_ai/models/missing_kws.rknn";
    const Status fail_st = stage.start( explicit_cfg, fail_ops, &log );
    CHECK( t, !fail_st.ok() );
    CHECK( t, fail_ctx.kws_load_calls == 1 && !stage.kws_disabled() && !stage.stats().kws_loaded );
}

void run_kws_cli_option_parsing( TestRun& t )
{
    VoiceNpuConfig cfg {};
    cfg.kws_model_path = "/initial/kws.rknn";

    // Empty value rejected without mutating cfg.kws_model_path.
    CHECK( t, !light_ai::audio::apply_voice_kws_model_option( "", cfg ) );
    CHECK( t, cfg.kws_model_path == "/initial/kws.rknn" );

    // Non-empty path accepted.
    CHECK( t, light_ai::audio::apply_voice_kws_model_option( "/opt/models/kws.rknn", cfg ) );
    CHECK( t, cfg.kws_model_path == "/opt/models/kws.rknn" );
}

void run_pr_kws_01_slovo_t96_fp16_contract( TestRun& t )
{
    constexpr std::size_t t96_frames = 96u;
    constexpr std::size_t expected_in = t96_frames * light_ai::audio::kMelBins * sizeof( uint16_t );
    constexpr std::size_t expected_out = sizeof( uint16_t );

    const TensorAttrDesc in_desc = make_kws_in_desc( static_cast<uint32_t>( t96_frames ), TensorDType::Fp16 );
    const TensorAttrDesc out_desc = make_kws_out_desc( TensorDType::Fp16, 1u );
    KwsIoContract contract {};
    CHECK( t, light_ai::audio::validate_kws_io_contract( in_desc, out_desc, contract ).ok() );
    CHECK( t, contract.valid );
    CHECK_EQ( t, contract.window_frames, t96_frames );
    CHECK_EQ( t, contract.expected_in_bytes, expected_in );
    CHECK_EQ( t, contract.expected_out_bytes, expected_out );
    CHECK( t, contract.in_dtype == TensorDType::Fp16 );
    CHECK( t, contract.out_dtype == TensorDType::Fp16 );

    KwsMelWindowRing ring {};
    CHECK( t, ring.configure( contract.window_frames, contract.in_dtype ).ok() );
    CHECK_EQ( t, ring.expected_in_bytes(), expected_in );

    std::array<float, light_ai::audio::kMelBins> mel {};
    for ( std::size_t f = 0u; f < t96_frames; ++f )
    {
        mel.fill( static_cast<float>( f ) * 0.01f );
        CHECK( t, ring.push( mel.data(), mel.size() ) );
        CHECK_EQ( t, ring.ready(), ( f + 1u ) == t96_frames );
    }

    std::array<uint8_t, expected_in> packed {};
    CHECK( t, ring.pack( packed.data(), packed.size() ) );
    uint16_t first_bits = 0u;
    uint16_t last_bits = 0u;
    std::memcpy( &first_bits, packed.data(), sizeof( uint16_t ) );
    std::memcpy( &last_bits, packed.data() + ( expected_in - sizeof( uint16_t ) ), sizeof( uint16_t ) );
    CHECK_EQ( t, first_bits, float_to_fp16( 0.0f ) );
    CHECK_EQ( t, last_bits, float_to_fp16( 0.95f ) );

    // Wrap-around on frame 97 shifts window oldest frame to index 1 (0.01f) and newest to 0.96f.
    mel.fill( 0.96f );
    CHECK( t, ring.push( mel.data(), mel.size() ) );
    CHECK( t, ring.pack( packed.data(), packed.size() ) );
    std::memcpy( &first_bits, packed.data(), sizeof( uint16_t ) );
    std::memcpy( &last_bits, packed.data() + ( expected_in - sizeof( uint16_t ) ), sizeof( uint16_t ) );
    CHECK_EQ( t, first_bits, float_to_fp16( 0.01f ) );
    CHECK_EQ( t, last_bits, float_to_fp16( 0.96f ) );

    // evaluate_kws_wake at PR-KWS-01 threshold=0.9 (below, wake, cooldown suppress, post-cooldown wake).
    const KwsWakeConfig wake_cfg { 0.9f, light_ai::audio::kDefaultKwsCooldownNs };
    KwsWakeState wake_st {};
    const uint16_t score_low = float_to_fp16( 0.85f );
    const uint16_t score_hi = float_to_fp16( 0.95f );
    std::array<uint8_t, 2u> out_low {};
    std::array<uint8_t, 2u> out_hi {};
    std::memcpy( out_low.data(), &score_low, sizeof( uint16_t ) );
    std::memcpy( out_hi.data(), &score_hi, sizeof( uint16_t ) );

    CHECK( t, !light_ai::audio::evaluate_kws_wake( out_low.data(), out_low.size(), TensorDType::Fp16,
                                                   wake_cfg, 1000000000uLL, wake_st ) );
    CHECK( t, light_ai::audio::evaluate_kws_wake( out_hi.data(), out_hi.size(), TensorDType::Fp16,
                                                  wake_cfg, 2000000000uLL, wake_st ) );
    CHECK( t, !light_ai::audio::evaluate_kws_wake( out_hi.data(), out_hi.size(), TensorDType::Fp16,
                                                   wake_cfg, 2500000000uLL, wake_st ) );
    CHECK( t, light_ai::audio::evaluate_kws_wake( out_hi.data(), out_hi.size(), TensorDType::Fp16,
                                                  wake_cfg, 4000000000uLL, wake_st ) );
}

}  // namespace

void test_kws_contract( TestRun& t )
{
    run_kws_contract_validation( t );
    run_kws_contract_size_and_dtype_edges( t );
    run_kws_stage_graceful_disable( t );
    run_strict_input_bytes_and_stage_contract( t );
    run_fp16_and_fp32_wake_decode( t );
    run_kws_mel_window_ring( t );
    run_kws_mel_window_ring_fp32_wrap( t );
    run_drain_mel_window_backlog( t );
    run_kws_omitted_and_explicit_load_fail( t );
    run_kws_cli_option_parsing( t );
    run_pr_kws_01_slovo_t96_fp16_contract( t );
}
