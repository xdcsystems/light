// SPDX-License-Identifier: MIT
// tests/test_vocos_contract.cpp
// Non-tautological unit tests for SDK-free Vocos RKNN tensor contract, Mel-100 packing,
// 513-bin log-mag/phase unpacking, hop pacing grid, and VoiceNpuStage CORE_2 serialization.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>

#include "audio/vocos_contract.hpp"
#include "audio/voice_daemon_config.hpp"
#include "audio/voice_daemon_helpers.hpp"
#include "audio/voice_npu_stage.hpp"
#include "check.hpp"
#include "core/fp16.hpp"

namespace
{

using light_ai::audio::kLatentMelBins;
using light_ai::audio::kVocosFreqBins;
using light_ai::audio::kVocosMagClampMax;
using light_ai::audio::kVocosMagClampMin;
using light_ai::audio::VocosIoContract;
using light_ai::audio::VocosOutputLayout;
using rknn_tensor::TensorAttrDesc;
using rknn_tensor::TensorDType;

TensorAttrDesc make_desc_2d( const uint32_t d0, const uint32_t d1, const TensorDType dtype ) noexcept
{
    TensorAttrDesc desc {};
    desc.n_dims = 2u;
    desc.dims[0] = d0;
    desc.dims[1] = d1;
    desc.n_elems = d0 * d1;
    desc.size = desc.n_elems * ( dtype == TensorDType::Fp32 ? 4u : 2u );
    desc.size_with_stride = desc.size;
    desc.type = dtype;
    return desc;
}

TensorAttrDesc make_desc_3d( const uint32_t d0, const uint32_t d1, const uint32_t d2,
                             const TensorDType dtype ) noexcept
{
    TensorAttrDesc desc {};
    desc.n_dims = 3u;
    desc.dims[0] = d0;
    desc.dims[1] = d1;
    desc.dims[2] = d2;
    desc.n_elems = d0 * d1 * d2;
    desc.size = desc.n_elems * ( dtype == TensorDType::Fp32 ? 4u : 2u );
    desc.size_with_stride = desc.size;
    desc.type = dtype;
    return desc;
}

bool vocos_contract_equal( const VocosIoContract& a, const VocosIoContract& b ) noexcept
{
    return a.input_frames == b.input_frames &&
           a.expected_in_bytes == b.expected_in_bytes &&
           a.expected_out0_bytes == b.expected_out0_bytes &&
           a.expected_out1_bytes == b.expected_out1_bytes &&
           a.in_dtype == b.in_dtype &&
           a.out0_dtype == b.out0_dtype &&
           a.out1_dtype == b.out1_dtype &&
           a.out_layout == b.out_layout &&
           a.valid == b.valid;
}

void check_contract_valid_split_and_packed( TestRun& t )
{
    const TensorAttrDesc in_fp16 = make_desc_3d( 1u, static_cast<uint32_t>( kLatentMelBins ), 1u, TensorDType::Fp16 );
    const std::array<TensorAttrDesc, 2u> outs_split = {
        make_desc_3d( 1u, static_cast<uint32_t>( kVocosFreqBins ), 1u, TensorDType::Fp16 ),
        make_desc_3d( 1u, static_cast<uint32_t>( kVocosFreqBins ), 1u, TensorDType::Fp32 ),
    };
    VocosIoContract c {};
    const Status st1 = light_ai::audio::validate_vocos_io_contract( in_fp16, outs_split.data(), outs_split.size(), c );
    CHECK( t, st1.ok() );
    CHECK( t, c.valid );
    CHECK_EQ( t, c.out_layout, VocosOutputLayout::SplitTwoTensors );
    CHECK_EQ( t, c.expected_in_bytes, static_cast<std::size_t>( 200u ) );
    CHECK_EQ( t, c.expected_out0_bytes, static_cast<std::size_t>( 1026u ) );
    CHECK_EQ( t, c.expected_out1_bytes, static_cast<std::size_t>( 2052u ) );

    const TensorAttrDesc in_fp32 = make_desc_3d( 1u, 1u, static_cast<uint32_t>( kLatentMelBins ), TensorDType::Fp32 );
    const TensorAttrDesc out_packed =
        make_desc_3d( 1u, 2u, static_cast<uint32_t>( kVocosFreqBins ), TensorDType::Fp16 );
    VocosIoContract c2 {};
    const Status st2 = light_ai::audio::validate_vocos_io_contract( in_fp32, &out_packed, 1u, c2 );
    CHECK( t, st2.ok() );
    CHECK( t, c2.valid );
    CHECK_EQ( t, c2.out_layout, VocosOutputLayout::PackedSingleTensor );
    CHECK_EQ( t, c2.expected_in_bytes, static_cast<std::size_t>( 400u ) );
    CHECK_EQ( t, c2.expected_out0_bytes, static_cast<std::size_t>( 2052u ) );
    CHECK_EQ( t, c2.expected_out1_bytes, static_cast<std::size_t>( 0u ) );

    // Positive 2D shape coverage: [1, 100] with [1, 513] split and [1, 1026] packed.
    const TensorAttrDesc in_2d = make_desc_2d( 1u, static_cast<uint32_t>( kLatentMelBins ), TensorDType::Fp16 );
    const std::array<TensorAttrDesc, 2u> outs_2d_split = {
        make_desc_2d( 1u, static_cast<uint32_t>( kVocosFreqBins ), TensorDType::Fp16 ),
        make_desc_2d( 1u, static_cast<uint32_t>( kVocosFreqBins ), TensorDType::Fp32 ),
    };
    VocosIoContract c3 {};
    CHECK( t, light_ai::audio::validate_vocos_io_contract( in_2d, outs_2d_split.data(), 2u, c3 ).ok() );
    CHECK_EQ( t, c3.out_layout, VocosOutputLayout::SplitTwoTensors );

    const TensorAttrDesc out_2d_packed =
        make_desc_2d( 1u, static_cast<uint32_t>( 2u * kVocosFreqBins ), TensorDType::Fp16 );
    VocosIoContract c4 {};
    CHECK( t, light_ai::audio::validate_vocos_io_contract( in_2d, &out_2d_packed, 1u, c4 ).ok() );
    CHECK_EQ( t, c4.out_layout, VocosOutputLayout::PackedSingleTensor );
}

void check_contract_rejects_invalid_no_mutation( TestRun& t )
{
    VocosIoContract sentinel {};
    sentinel.expected_in_bytes = 777u;
    sentinel.valid = true;
    const VocosIoContract saved = sentinel;

    const TensorAttrDesc good_in = make_desc_3d( 1u, static_cast<uint32_t>( kLatentMelBins ), 1u, TensorDType::Fp16 );
    const TensorAttrDesc good_out = make_desc_3d( 1u, 2u, static_cast<uint32_t>( kVocosFreqBins ), TensorDType::Fp16 );

    TensorAttrDesc bad_batch = good_in;
    bad_batch.dims[0] = 2u;
    const TensorAttrDesc bad_mel = make_desc_3d( 1u, 80u, 1u, TensorDType::Fp16 );
    const TensorAttrDesc bad_dtype = make_desc_3d( 1u, static_cast<uint32_t>( kLatentMelBins ), 1u, TensorDType::Int8 );
    TensorAttrDesc bad_stride = good_in;
    bad_stride.size_with_stride = good_in.size + 16u;
    const TensorAttrDesc bad_out_elems = make_desc_3d( 1u, 2u, 256u, TensorDType::Fp16 );
    const TensorAttrDesc bad_interleaved_out =
        make_desc_3d( 1u, static_cast<uint32_t>( kVocosFreqBins ), 2u, TensorDType::Fp16 );
    const TensorAttrDesc bad_in_factor = make_desc_3d( 1u, 10u, 10u, TensorDType::Fp16 );
    const std::array<TensorAttrDesc, 2u> bad_split_factor = {
        make_desc_3d( 1u, 27u, 19u, TensorDType::Fp16 ),
        make_desc_3d( 1u, static_cast<uint32_t>( kVocosFreqBins ), 1u, TensorDType::Fp16 ),
    };

    CHECK( t, !light_ai::audio::validate_vocos_io_contract( good_in, nullptr, 1u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( good_in, &good_out, 0u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( good_in, &good_out, 3u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( bad_batch, &good_out, 1u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( bad_mel, &good_out, 1u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( bad_dtype, &good_out, 1u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( bad_stride, &good_out, 1u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( good_in, &bad_out_elems, 1u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( good_in, &bad_interleaved_out, 1u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( bad_in_factor, &good_out, 1u, sentinel ).ok() );
    CHECK( t, !light_ai::audio::validate_vocos_io_contract( good_in, bad_split_factor.data(), 2u, sentinel ).ok() );
    CHECK( t, vocos_contract_equal( sentinel, saved ) );
}

void check_pack_mel_roundtrip_and_nan_guard( TestRun& t )
{
    const TensorAttrDesc in_fp32 = make_desc_3d( 1u, static_cast<uint32_t>( kLatentMelBins ), 1u, TensorDType::Fp32 );
    const TensorAttrDesc out_packed =
        make_desc_3d( 1u, 2u, static_cast<uint32_t>( kVocosFreqBins ), TensorDType::Fp32 );
    VocosIoContract c {};
    CHECK( t, light_ai::audio::validate_vocos_io_contract( in_fp32, &out_packed, 1u, c ).ok() );

    std::array<uint16_t, kLatentMelBins> mel {};
    for ( std::size_t i = 0u; i < kLatentMelBins; ++i )
        mel[i] = float_to_fp16( -2.0f + ( 0.05f * static_cast<float>( i ) ) );

    std::array<uint8_t, kLatentMelBins * sizeof( float )> packed_in {};
    CHECK( t, light_ai::audio::pack_vocos_mel_frame( c, mel.data(), packed_in.data(), packed_in.size() ).ok() );
    float first_f32 = 0.0f;
    float last_f32 = 0.0f;
    std::memcpy( &first_f32, packed_in.data(), sizeof( float ) );
    std::memcpy( &last_f32, packed_in.data() + ( ( kLatentMelBins - 1u ) * sizeof( float ) ), sizeof( float ) );
    CHECK_NEAR( t, first_f32, fp16_to_float( mel[0] ), 1e-6f );
    CHECK_NEAR( t, last_f32, fp16_to_float( mel[99] ), 1e-6f );

    // FP16 -> FP16 bit-exact pack path.
    const TensorAttrDesc in_fp16 = make_desc_2d( 1u, static_cast<uint32_t>( kLatentMelBins ), TensorDType::Fp16 );
    VocosIoContract c_fp16 {};
    CHECK( t, light_ai::audio::validate_vocos_io_contract( in_fp16, &out_packed, 1u, c_fp16 ).ok() );
    std::array<uint8_t, kLatentMelBins * sizeof( uint16_t )> packed_fp16 {};
    CHECK( t, light_ai::audio::pack_vocos_mel_frame( c_fp16, mel.data(), packed_fp16.data(), packed_fp16.size() ).ok() );
    CHECK_EQ( t, std::memcmp( packed_fp16.data(), mel.data(), packed_fp16.size() ), 0 );

    // NaN input must fail closed with zero dst mutation.
    mel[50] = 0x7E00u;
    std::array<uint8_t, kLatentMelBins * sizeof( float )> sentinel_in {};
    sentinel_in.fill( 0xA5u );
    const auto saved_in = sentinel_in;
    CHECK( t, !light_ai::audio::pack_vocos_mel_frame( c, mel.data(), sentinel_in.data(), sentinel_in.size() ).ok() );
    CHECK( t, sentinel_in == saved_in );
}

void check_unpack_mag_phase_roundtrip_and_guards( TestRun& t )
{
    const TensorAttrDesc in_fp32 = make_desc_3d( 1u, static_cast<uint32_t>( kLatentMelBins ), 1u, TensorDType::Fp32 );
    const TensorAttrDesc out_packed =
        make_desc_3d( 1u, 2u, static_cast<uint32_t>( kVocosFreqBins ), TensorDType::Fp32 );
    VocosIoContract c {};
    CHECK( t, light_ai::audio::validate_vocos_io_contract( in_fp32, &out_packed, 1u, c ).ok() );

    // Unpack packed FP32 output with gain_scale = 2.0 (+ln(2)) and clamp boundaries.
    std::array<float, 2u * kVocosFreqBins> raw_out {};
    for ( std::size_t i = 0u; i < kVocosFreqBins; ++i )
    {
        raw_out[i] = ( i == 0u ) ? 25.0f : ( i == 512u ? -40.0f : 1.0f );
        raw_out[kVocosFreqBins + i] = -3.0f + ( 0.01f * static_cast<float>( i ) );
    }
    std::array<uint16_t, kVocosFreqBins> mag_fp16 {};
    std::array<uint16_t, kVocosFreqBins> phase_fp16 {};
    const auto* const raw_bytes = static_cast<const uint8_t*>( static_cast<const void*>( raw_out.data() ) );
    const Status ust = light_ai::audio::unpack_vocos_mag_phase(
        c, 2.0f, raw_bytes, raw_out.size() * sizeof( float ), nullptr, 0u, mag_fp16.data(), phase_fp16.data() );
    CHECK( t, ust.ok() );
    CHECK_NEAR( t, fp16_to_float( mag_fp16[0] ), kVocosMagClampMax, 1e-2f );
    CHECK_NEAR( t, fp16_to_float( mag_fp16[512] ), kVocosMagClampMin, 1e-2f );
    CHECK_NEAR( t, fp16_to_float( mag_fp16[10] ), 1.0f + std::log( 2.0f ), 1e-2f );
    CHECK_NEAR( t, fp16_to_float( phase_fp16[512] ), raw_out[kVocosFreqBins + 512u], 1e-2f );

    // NaN output and FP32->FP16 phase overflow must fail closed without mutating caller buffers.
    const auto saved_mag = mag_fp16;
    const auto saved_phase = phase_fp16;
    raw_out[kVocosFreqBins + 17u] = std::nanf( "" );
    CHECK( t, !light_ai::audio::unpack_vocos_mag_phase(
                  c, 1.0f, raw_bytes, raw_out.size() * sizeof( float ), nullptr, 0u, mag_fp16.data(), phase_fp16.data() )
                   .ok() );
    CHECK( t, mag_fp16 == saved_mag );
    CHECK( t, phase_fp16 == saved_phase );

    raw_out[kVocosFreqBins + 17u] = 70000.0f;
    CHECK( t, !light_ai::audio::unpack_vocos_mag_phase(
                  c, 1.0f, raw_bytes, raw_out.size() * sizeof( float ), nullptr, 0u, mag_fp16.data(), phase_fp16.data() )
                   .ok() );
    CHECK( t, mag_fp16 == saved_mag );
    CHECK( t, phase_fp16 == saved_phase );

    // Invalid gain_scale (< 0 or non-finite) fails closed without mutating buffers.
    raw_out[kVocosFreqBins + 17u] = 0.0f;
    CHECK( t, !light_ai::audio::unpack_vocos_mag_phase(
                  c, -0.1f, raw_bytes, raw_out.size() * sizeof( float ), nullptr, 0u, mag_fp16.data(), phase_fp16.data() )
                   .ok() );
    CHECK( t, mag_fp16 == saved_mag );
    CHECK( t, phase_fp16 == saved_phase );

    // Silent gain_scale == 0.0f clamps all magnitudes to kVocosMagClampMin.
    CHECK( t, light_ai::audio::unpack_vocos_mag_phase(
                  c, 0.0f, raw_bytes, raw_out.size() * sizeof( float ), nullptr, 0u, mag_fp16.data(), phase_fp16.data() )
                  .ok() );
    CHECK_NEAR( t, fp16_to_float( mag_fp16[10] ), kVocosMagClampMin, 1e-2f );
}

void check_split_tensor_unpack_and_bad_out1( TestRun& t )
{
    const TensorAttrDesc in_fp16 = make_desc_3d( 1u, static_cast<uint32_t>( kLatentMelBins ), 1u, TensorDType::Fp16 );
    const std::array<TensorAttrDesc, 2u> outs = {
        make_desc_3d( 1u, static_cast<uint32_t>( kVocosFreqBins ), 1u, TensorDType::Fp16 ),
        make_desc_3d( 1u, static_cast<uint32_t>( kVocosFreqBins ), 1u, TensorDType::Fp32 ),
    };
    VocosIoContract c {};
    CHECK( t, light_ai::audio::validate_vocos_io_contract( in_fp16, outs.data(), outs.size(), c ).ok() );

    std::array<uint16_t, kVocosFreqBins> raw_mag {};
    std::array<float, kVocosFreqBins> raw_phase {};
    for ( std::size_t i = 0u; i < kVocosFreqBins; ++i )
    {
        raw_mag[i] = float_to_fp16( -1.5f );
        raw_phase[i] = 0.25f;
    }
    std::array<uint16_t, kVocosFreqBins> mag_fp16 {};
    std::array<uint16_t, kVocosFreqBins> phase_fp16 {};
    const auto* const m_bytes = static_cast<const uint8_t*>( static_cast<const void*>( raw_mag.data() ) );
    const auto* const p_bytes = static_cast<const uint8_t*>( static_cast<const void*>( raw_phase.data() ) );
    CHECK( t, light_ai::audio::unpack_vocos_mag_phase(
                  c, 1.0f, m_bytes, raw_mag.size() * sizeof( uint16_t ),
                  p_bytes, raw_phase.size() * sizeof( float ), mag_fp16.data(), phase_fp16.data() )
                  .ok() );
    CHECK_NEAR( t, fp16_to_float( mag_fp16[0] ), -1.5f, 1e-2f );
    CHECK_NEAR( t, fp16_to_float( phase_fp16[512] ), 0.25f, 1e-2f );

    // Truncated out1_bytes fails closed without mutating outputs.
    const auto saved_mag = mag_fp16;
    const auto saved_phase = phase_fp16;
    CHECK( t, !light_ai::audio::unpack_vocos_mag_phase(
                  c, 1.0f, m_bytes, raw_mag.size() * sizeof( uint16_t ),
                  p_bytes, ( raw_phase.size() * sizeof( float ) ) - 1u, mag_fp16.data(), phase_fp16.data() )
                   .ok() );
    CHECK( t, mag_fp16 == saved_mag );
    CHECK( t, phase_fp16 == saved_phase );
}

void check_vocos_grid_and_poll_timeout( TestRun& t )
{
    using light_ai::audio::advance_vocos_hop_ns;
    using light_ai::audio::kVoicePollTimeoutMs;
    using light_ai::audio::kVoicePollTimeoutS2sMs;
    using light_ai::audio::kVoicePollTimeoutVocosMs;
    using light_ai::audio::kVoiceVocosHopIntervalNs;
    using light_ai::audio::kVoiceVocosMaxCatchupLagNs;
    using light_ai::audio::select_voice_poll_timeout_ms;

    CHECK_EQ( t, select_voice_poll_timeout_ms( false, false ), kVoicePollTimeoutMs );
    CHECK_EQ( t, select_voice_poll_timeout_ms( true, false ), kVoicePollTimeoutS2sMs );
    CHECK_EQ( t, select_voice_poll_timeout_ms( false, true ), kVoicePollTimeoutVocosMs );
    CHECK_EQ( t, select_voice_poll_timeout_ms( true, true ), kVoicePollTimeoutVocosMs );

    const int64_t t0 = 1000000000LL;
    const int64_t next1 = advance_vocos_hop_ns( 0LL, t0 );
    CHECK_EQ( t, next1, t0 + kVoiceVocosHopIntervalNs );
    const int64_t next2 = advance_vocos_hop_ns( next1, next1 + 1000000LL );
    CHECK_EQ( t, next2, next1 + kVoiceVocosHopIntervalNs );
    const int64_t stall_now = next2 + kVoiceVocosMaxCatchupLagNs + 1000000LL;
    const int64_t next3 = advance_vocos_hop_ns( next2, stall_now );
    CHECK_EQ( t, next3, stall_now + kVoiceVocosHopIntervalNs );
}

Status mock_npu_load( void*, light_ai::audio::VoiceModelSlot, const char*, unsigned, int, bool ) noexcept
{
    return {};
}

void mock_npu_unload( void*, light_ai::audio::VoiceModelSlot ) noexcept {}

Status mock_npu_infer( void*, light_ai::audio::VoiceModelSlot, int, const void*, std::size_t,
                       void*, std::size_t, std::size_t& out_bytes ) noexcept
{
    out_bytes = 0u;
    return {};
}

struct MockCore2Counter
{
    uint32_t* calls = nullptr;
};

Status mock_core2_cb( const void* const ctx ) noexcept
{
    const auto* const state = static_cast<const MockCore2Counter*>( ctx );
    if ( state != nullptr && state->calls != nullptr )
        ++( *state->calls );
    return {};
}

void check_voice_npu_stage_serialized_core2( TestRun& t )
{
    light_ai::audio::VoiceNpuStage stage;
    uint32_t calls = 0u;
    const MockCore2Counter counter { &calls };
    CHECK_EQ( t, stage.run_serialized_core2( nullptr, &counter ).code(), Errc::Invalid );
    CHECK_EQ( t, stage.run_serialized_core2( &mock_core2_cb, &counter ).code(), Errc::Absent );
    CHECK_EQ( t, calls, 0u );

    light_ai::audio::VoiceNpuConfig cfg {};
    cfg.kws_model_path = "/tmp/mock_kws.rknn";
    light_ai::audio::VoiceNpuOps ops {};
    ops.load = &mock_npu_load;
    ops.unload = &mock_npu_unload;
    ops.infer = &mock_npu_infer;
    CHECK( t, stage.start( cfg, ops ).ok() );
    CHECK( t, stage.run_serialized_core2( &mock_core2_cb, &counter ).ok() );
    CHECK_EQ( t, calls, 1u );

    // Multi-threaded TSan mutual-exclusion test on non-atomic counter under run_serialized_core2().
    constexpr uint32_t iters_per_thread = 250u;
    std::array<std::thread, 3u> workers {};
    for ( auto& th : workers )
    {
        th = std::thread(
            [&stage, &counter]() noexcept
            {
                for ( uint32_t i = 0u; i < iters_per_thread; ++i )
                    (void)stage.run_serialized_core2( &mock_core2_cb, &counter );
            } );
    }
    for ( auto& th : workers )
        th.join();
    CHECK_EQ( t, calls, 1u + ( 3u * iters_per_thread ) );

    stage.stop();
    CHECK_EQ( t, stage.run_serialized_core2( &mock_core2_cb, &counter ).code(), Errc::Absent );
    CHECK_EQ( t, calls, 1u + ( 3u * iters_per_thread ) );
}

}  // namespace

void test_vocos_contract( TestRun& t )
{
    check_contract_valid_split_and_packed( t );
    check_contract_rejects_invalid_no_mutation( t );
    check_pack_mel_roundtrip_and_nan_guard( t );
    check_unpack_mag_phase_roundtrip_and_guards( t );
    check_split_tensor_unpack_and_bad_out1( t );
    check_vocos_grid_and_poll_timeout( t );
    check_voice_npu_stage_serialized_core2( t );
}
