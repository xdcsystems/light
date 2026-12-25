// SPDX-License-Identifier: MIT
// src/audio/vocos_contract.cpp
// SDK-free Vocos RKNN tensor contract validation, Mel-100 packing, and 513-bin unpacking.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "audio/vocos_contract.hpp"
#include "core/fp16.hpp"

namespace light_ai::audio
{

namespace
{

bool is_vocos_float_dtype( const rknn_tensor::TensorDType dtype ) noexcept
{
    return dtype == rknn_tensor::TensorDType::Fp16 || dtype == rknn_tensor::TensorDType::Fp32;
}

bool is_unpacked_1d_shape( const rknn_tensor::TensorAttrDesc& desc, const uint32_t expected_elems ) noexcept
{
    if ( desc.n_dims == 2u )
        return desc.dims[1] == expected_elems;
    if ( desc.n_dims == 3u )
        return ( desc.dims[1] == expected_elems && desc.dims[2] == 1u ) ||
               ( desc.dims[1] == 1u && desc.dims[2] == expected_elems );
    return false;
}

bool is_packed_vocos_output_shape( const rknn_tensor::TensorAttrDesc& desc ) noexcept
{
    const uint32_t total = static_cast<uint32_t>( 2u * kVocosFreqBins );
    if ( is_unpacked_1d_shape( desc, total ) )
        return true;
    return desc.n_dims == 3u && desc.dims[1] == 2u && desc.dims[2] == static_cast<uint32_t>( kVocosFreqBins );
}

Status validate_exact_packed_tensor( const rknn_tensor::TensorAttrDesc& desc,
                                     const uint32_t expected_elems,
                                     const bool allow_packed_2x513,
                                     std::size_t& out_bytes ) noexcept
{
    const Status batch_st = rknn_tensor::validate_batch_one( desc );
    if ( !batch_st.ok() )
        return batch_st;
    if ( !is_vocos_float_dtype( desc.type ) )
        return make_status( Errc::Unsupported, "Vocos tensor dtype must be FP16 or FP32" );
    if ( desc.n_dims < 2u || desc.n_dims > 3u )
        return make_status( Errc::Invalid, "Vocos tensor n_dims must be 2 or 3" );
    const bool shape_ok = allow_packed_2x513 ? is_packed_vocos_output_shape( desc )
                                             : is_unpacked_1d_shape( desc, expected_elems );
    if ( !shape_ok )
        return make_status( Errc::Invalid, "Vocos tensor shape unsupported" );

    uint32_t elems = 0u;
    const Status elems_st = rknn_tensor::compute_tensor_elems( desc, elems );
    if ( !elems_st.ok() )
        return elems_st;
    if ( elems != expected_elems )
        return make_status( Errc::Invalid, "Vocos tensor element count mismatch" );

    const uint32_t elem_bytes = rknn_tensor::elem_bytes_for( desc.type );
    const std::size_t packed = static_cast<std::size_t>( elems ) * static_cast<std::size_t>( elem_bytes );
    if ( desc.size != packed )
        return make_status( Errc::Invalid, "Vocos tensor byte size mismatch" );
    if ( desc.size_with_stride != 0u && desc.size_with_stride != packed )
        return make_status( Errc::Invalid, "Vocos tensor padded stride unsupported" );

    out_bytes = packed;
    return {};
}

float read_vocos_elem( const uint8_t* const base,
                       const std::size_t idx,
                       const rknn_tensor::TensorDType dtype ) noexcept
{
    if ( dtype == rknn_tensor::TensorDType::Fp16 )
    {
        uint16_t raw = 0u;
        std::memcpy( &raw, base + ( idx * sizeof( uint16_t ) ), sizeof( uint16_t ) );
        return fp16_to_float( raw );
    }
    float val = 0.0f;
    std::memcpy( &val, base + ( idx * sizeof( float ) ), sizeof( float ) );
    return val;
}

Status decode_vocos_bins( const uint8_t* const mag_base,
                          const rknn_tensor::TensorDType mag_dtype,
                          const uint8_t* const phase_base,
                          const rknn_tensor::TensorDType phase_dtype,
                          const float gain_scale,
                          std::array<uint16_t, kVocosFreqBins>& tmp_mag,
                          std::array<uint16_t, kVocosFreqBins>& tmp_phase ) noexcept
{
    const bool silent = ( gain_scale == 0.0f );
    const float log_gain = silent ? 0.0f : std::log( gain_scale );
    if ( !std::isfinite( log_gain ) )
        return make_status( Errc::Invalid, "Vocos gain_scale log is non-finite" );

    for ( std::size_t i = 0u; i < kVocosFreqBins; ++i )
    {
        const float mag_raw = read_vocos_elem( mag_base, i, mag_dtype );
        const float phase_raw = read_vocos_elem( phase_base, i, phase_dtype );
        if ( !std::isfinite( mag_raw ) || !std::isfinite( phase_raw ) )
            return make_status( Errc::Invalid, "Vocos output contains non-finite value" );
        const float mag_adj = silent ? kVocosMagClampMin : ( mag_raw + log_gain );
        const float mag_clamped = std::clamp( mag_adj, kVocosMagClampMin, kVocosMagClampMax );
        const uint16_t phase_fp16 = float_to_fp16( phase_raw );
        if ( !std::isfinite( fp16_to_float( phase_fp16 ) ) )
            return make_status( Errc::Invalid, "Vocos phase overflows FP16" );
        tmp_mag[i] = float_to_fp16( mag_clamped );
        tmp_phase[i] = phase_fp16;
    }
    return {};
}

Status resolve_vocos_phase_base( const VocosIoContract& contract,
                                 const uint8_t* const out0,
                                 const std::size_t out0_bytes,
                                 const uint8_t* const out1,
                                 const std::size_t out1_bytes,
                                 const uint8_t*& phase_base ) noexcept
{
    const std::size_t out0_eb = static_cast<std::size_t>( rknn_tensor::elem_bytes_for( contract.out0_dtype ) );
    const std::size_t out1_eb = static_cast<std::size_t>( rknn_tensor::elem_bytes_for( contract.out1_dtype ) );
    if ( contract.out_layout == VocosOutputLayout::SplitTwoTensors )
    {
        const std::size_t req_out0 = kVocosFreqBins * out0_eb;
        const std::size_t req_out1 = kVocosFreqBins * out1_eb;
        if ( out0_bytes < req_out0 || out0_bytes < contract.expected_out0_bytes )
            return make_status( Errc::Invalid, "Vocos output 0 byte size too small" );
        if ( out1 == nullptr || out1_bytes < req_out1 || out1_bytes < contract.expected_out1_bytes )
            return make_status( Errc::Invalid, "Vocos output 1 missing or too small" );
        phase_base = out1;
        return {};
    }
    if ( contract.out_layout == VocosOutputLayout::PackedSingleTensor )
    {
        if ( contract.out1_dtype != contract.out0_dtype )
            return make_status( Errc::Invalid, "Vocos packed output dtype mismatch" );
        const std::size_t req_packed = ( 2u * kVocosFreqBins ) * out0_eb;
        if ( out0_bytes < req_packed || out0_bytes < contract.expected_out0_bytes )
            return make_status( Errc::Invalid, "Vocos packed output byte size too small" );
        phase_base = out0 + ( kVocosFreqBins * out0_eb );
        return {};
    }
    return make_status( Errc::Invalid, "Vocos output layout invalid" );
}

}  // namespace

Status validate_vocos_io_contract( const rknn_tensor::TensorAttrDesc& in_desc,
                                   const rknn_tensor::TensorAttrDesc* const out_descs,
                                   const std::size_t out_count,
                                   VocosIoContract& out_contract ) noexcept
{
    if ( out_descs == nullptr || ( out_count != 1u && out_count != 2u ) )
        return make_status( Errc::Invalid, "Vocos model must expose 1 or 2 output tensors" );

    rknn_tensor::TensorBytePlan in_plan {};
    const Status gen_st = rknn_tensor::validate_generic_input( in_desc, in_plan );
    if ( !gen_st.ok() )
        return gen_st;

    std::size_t in_bytes = 0u;
    const Status in_st =
        validate_exact_packed_tensor( in_desc, static_cast<uint32_t>( kLatentMelBins ), false, in_bytes );
    if ( !in_st.ok() )
        return in_st;

    VocosIoContract next {};
    next.input_frames = 1u;
    next.expected_in_bytes = in_bytes;
    next.in_n_dims = in_desc.n_dims;
    next.in_dims = in_desc.dims;
    next.in_dtype = in_desc.type;

    if ( out_count == 2u )
    {
        const Status o0_st = validate_exact_packed_tensor(
            out_descs[0], static_cast<uint32_t>( kVocosFreqBins ), false, next.expected_out0_bytes );
        if ( !o0_st.ok() )
            return o0_st;
        const Status o1_st = validate_exact_packed_tensor(
            out_descs[1], static_cast<uint32_t>( kVocosFreqBins ), false, next.expected_out1_bytes );
        if ( !o1_st.ok() )
            return o1_st;
        next.out0_n_dims = out_descs[0].n_dims;
        next.out0_dims = out_descs[0].dims;
        next.out1_n_dims = out_descs[1].n_dims;
        next.out1_dims = out_descs[1].dims;
        next.out0_dtype = out_descs[0].type;
        next.out1_dtype = out_descs[1].type;
        next.out_layout = VocosOutputLayout::SplitTwoTensors;
        next.valid = true;
        out_contract = next;
        return {};
    }

    const Status packed_st = validate_exact_packed_tensor(
        out_descs[0], static_cast<uint32_t>( 2u * kVocosFreqBins ), true, next.expected_out0_bytes );
    if ( !packed_st.ok() )
        return packed_st;
    next.expected_out1_bytes = 0u;
    next.out0_n_dims = out_descs[0].n_dims;
    next.out0_dims = out_descs[0].dims;
    next.out1_n_dims = 0u;
    next.out0_dtype = out_descs[0].type;
    next.out1_dtype = out_descs[0].type;
    next.out_layout = VocosOutputLayout::PackedSingleTensor;
    next.valid = true;
    out_contract = next;
    return {};
}

Status pack_vocos_mel_frame( const VocosIoContract& contract,
                             const uint16_t* const mel_100_fp16,
                             uint8_t* const dst,
                             const std::size_t dst_cap ) noexcept
{
    if ( !contract.valid || mel_100_fp16 == nullptr || dst == nullptr )
        return make_status( Errc::Invalid, "Vocos mel pack invalid arguments" );
    if ( !is_vocos_float_dtype( contract.in_dtype ) )
        return make_status( Errc::Unsupported, "Vocos input dtype unsupported" );
    const std::size_t elem_bytes = static_cast<std::size_t>( rknn_tensor::elem_bytes_for( contract.in_dtype ) );
    const std::size_t req_in_bytes = kLatentMelBins * elem_bytes;
    if ( dst_cap < req_in_bytes || dst_cap < contract.expected_in_bytes )
        return make_status( Errc::Invalid, "Vocos input buffer too small" );

    std::array<float, kLatentMelBins> mel_f32 {};
    for ( std::size_t i = 0u; i < kLatentMelBins; ++i )
    {
        const float v = fp16_to_float( mel_100_fp16[i] );
        if ( !std::isfinite( v ) )
            return make_status( Errc::Invalid, "Vocos mel input contains non-finite value" );
        mel_f32[i] = v;
    }

    if ( contract.in_dtype == rknn_tensor::TensorDType::Fp16 )
    {
        std::memcpy( dst, mel_100_fp16, kLatentMelBins * sizeof( uint16_t ) );
        return {};
    }
    std::memcpy( dst, mel_f32.data(), kLatentMelBins * sizeof( float ) );
    return {};
}

Status unpack_vocos_mag_phase( const VocosIoContract& contract,
                               const float gain_scale,
                               const uint8_t* const out0,
                               const std::size_t out0_bytes,
                               const uint8_t* const out1,
                               const std::size_t out1_bytes,
                               uint16_t* const out_mag_513_fp16,
                               uint16_t* const out_phase_513_fp16 ) noexcept
{
    if ( !contract.valid || out0 == nullptr || out_mag_513_fp16 == nullptr || out_phase_513_fp16 == nullptr )
        return make_status( Errc::Invalid, "Vocos unpack invalid arguments" );
    if ( !std::isfinite( gain_scale ) || gain_scale < 0.0f )
        return make_status( Errc::Invalid, "Vocos gain_scale must be finite and non-negative" );
    if ( !is_vocos_float_dtype( contract.out0_dtype ) || !is_vocos_float_dtype( contract.out1_dtype ) )
        return make_status( Errc::Unsupported, "Vocos output dtype unsupported" );

    const uint8_t* phase_base = nullptr;
    const Status base_st = resolve_vocos_phase_base( contract, out0, out0_bytes, out1, out1_bytes, phase_base );
    if ( !base_st.ok() )
        return base_st;

    std::array<uint16_t, kVocosFreqBins> tmp_mag {};
    std::array<uint16_t, kVocosFreqBins> tmp_phase {};
    const Status dec_st = decode_vocos_bins(
        out0, contract.out0_dtype, phase_base, contract.out1_dtype, gain_scale, tmp_mag, tmp_phase );
    if ( !dec_st.ok() )
        return dec_st;

    std::memcpy( out_mag_513_fp16, tmp_mag.data(), kVocosFreqBins * sizeof( uint16_t ) );
    std::memcpy( out_phase_513_fp16, tmp_phase.data(), kVocosFreqBins * sizeof( uint16_t ) );
    return {};
}

}  // namespace light_ai::audio
