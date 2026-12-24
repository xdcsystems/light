// SPDX-License-Identifier: MIT
// include/audio/kws_mel_window.hpp
// SDK-free KWS tensor contract validation and fixed-capacity zero-heap Mel-80 sliding window
// ring buffer ([1, T, 80] FP16/FP32) for Option B single-stage wake-word detection.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "audio/mel_frontend.hpp"
#include "core/fp16.hpp"
#include "core/status.hpp"
#include "npu/rknn_tensor_attr.hpp"

namespace light_ai::audio
{

constexpr std::size_t kMaxKwsFrames = 128u;
constexpr std::size_t kMaxKwsPackedBytes = kMaxKwsFrames * kMelBins * sizeof( float );

struct KwsIoContract
{
    std::size_t window_frames = 0u;
    std::size_t expected_in_bytes = 0u;
    std::size_t expected_out_bytes = 0u;
    rknn_tensor::TensorDType in_dtype = rknn_tensor::TensorDType::Unknown;
    rknn_tensor::TensorDType out_dtype = rknn_tensor::TensorDType::Unknown;
    bool valid = false;
};

constexpr bool is_supported_kws_dtype( const rknn_tensor::TensorDType dtype ) noexcept
{
    switch ( dtype )
    {
        case rknn_tensor::TensorDType::Fp16:
        case rknn_tensor::TensorDType::Fp32:
            return true;
        case rknn_tensor::TensorDType::Int8:
        case rknn_tensor::TensorDType::Uint8:
        case rknn_tensor::TensorDType::Unknown:
        default:
            return false;
    }
}

// Strict fail-closed byte-size check for GenericTensor inputs (zero silent memset padding).
inline Status validate_exact_input_bytes( const std::size_t in_bytes,
                                          const std::size_t expected_bytes,
                                          const std::size_t tensor_cap ) noexcept
{
    if ( expected_bytes == 0u || in_bytes == 0u )
        return make_status( Errc::Invalid, "voice tensor input byte size must be > 0" );
    if ( in_bytes != expected_bytes )
        return make_status( Errc::Invalid, "voice input byte size does not match tensor contract" );
    if ( in_bytes > tensor_cap )
        return make_status( Errc::Invalid, "voice input exceeds GenericTensor capacity" );
    return {};
}

inline Status validate_kws_tensor_bytes( const rknn_tensor::TensorAttrDesc& desc,
                                         const uint32_t packed_bytes,
                                         const char* const size_msg,
                                         const char* const stride_msg ) noexcept
{
    if ( desc.size != packed_bytes )
        return make_status( Errc::Invalid, size_msg );
    if ( desc.size_with_stride != 0u && desc.size_with_stride != packed_bytes )
        return make_status( Errc::Invalid, stride_msg );
    return {};
}

// Validates Option B KWS input [1, T, 80] and scalar output [1, 1] / [1] contracts.
// Never mutates out_contract on error.
inline Status validate_kws_io_contract( const rknn_tensor::TensorAttrDesc& in_desc,
                                        const rknn_tensor::TensorAttrDesc& out_desc,
                                        KwsIoContract& out_contract ) noexcept
{
    const Status batch_st = rknn_tensor::validate_batch_one( in_desc );
    if ( !batch_st.ok() )
        return batch_st;
    if ( !is_supported_kws_dtype( in_desc.type ) )
        return make_status( Errc::Unsupported, "KWS input dtype must be FP16 or FP32" );
    if ( in_desc.n_dims != 3u || in_desc.dims[0] != 1u || in_desc.dims[2] != kMelBins )
        return make_status( Errc::Unsupported, "KWS input shape must be [1, T, 80]" );
    if ( in_desc.dims[1] == 0u || in_desc.dims[1] > kMaxKwsFrames )
        return make_status( Errc::Unsupported, "KWS input frame window T out of [1, 128]" );

    rknn_tensor::TensorBytePlan in_plan {};
    const Status in_st = rknn_tensor::validate_generic_input( in_desc, in_plan );
    if ( !in_st.ok() )
        return in_st;
    const Status in_bytes_st = validate_kws_tensor_bytes(
        in_desc, in_plan.packed_bytes,
        "KWS input tensor byte size does not match packed tensor",
        "KWS input tensor stride size does not match packed tensor" );
    if ( !in_bytes_st.ok() )
        return in_bytes_st;

    const Status out_batch_st = rknn_tensor::validate_batch_one( out_desc );
    if ( !out_batch_st.ok() )
        return out_batch_st;
    if ( !is_supported_kws_dtype( out_desc.type ) )
        return make_status( Errc::Unsupported, "KWS output dtype must be FP16 or FP32" );

    uint32_t out_elems = 0u;
    const Status out_elems_st = rknn_tensor::compute_tensor_elems( out_desc, out_elems );
    if ( !out_elems_st.ok() )
        return out_elems_st;
    if ( out_elems != 1u )
        return make_status( Errc::Unsupported, "KWS output tensor must be a single scalar element" );

    const uint32_t out_elem_bytes = rknn_tensor::elem_bytes_for( out_desc.type );
    const Status out_bytes_st = validate_kws_tensor_bytes(
        out_desc, out_elem_bytes,
        "KWS output tensor byte size does not match element width",
        "KWS output tensor stride size does not match element width" );
    if ( !out_bytes_st.ok() )
        return out_bytes_st;

    out_contract.window_frames = static_cast<std::size_t>( in_desc.dims[1] );
    out_contract.expected_in_bytes = static_cast<std::size_t>( in_plan.packed_bytes );
    out_contract.expected_out_bytes = static_cast<std::size_t>( out_elem_bytes );
    out_contract.in_dtype = in_desc.type;
    out_contract.out_dtype = out_desc.type;
    out_contract.valid = true;
    return {};
}

// Fixed-capacity sliding window of T Mel-80 frames with chronological packing to FP16 or FP32.
// Zero post-init heap allocations; fail-closed warmup returns false without mutating out_bytes.
class KwsMelWindowRing
{
public:
    Status configure( const std::size_t target_frames, const rknn_tensor::TensorDType in_dtype ) noexcept
    {
        if ( target_frames == 0u || target_frames > kMaxKwsFrames )
            return make_status( Errc::Invalid, "KwsMelWindowRing target_frames out of [1, 128]" );
        if ( !is_supported_kws_dtype( in_dtype ) )
            return make_status( Errc::Unsupported, "KwsMelWindowRing dtype must be FP16 or FP32" );
        window_frames_ = target_frames;
        in_dtype_ = in_dtype;
        head_ = 0u;
        count_ = 0u;
        configured_ = true;
        return {};
    }

    void reset() noexcept
    {
        head_ = 0u;
        count_ = 0u;
    }

    bool configured() const noexcept { return configured_; }
    bool ready() const noexcept { return configured_ && count_ == window_frames_; }
    std::size_t window_frames() const noexcept { return window_frames_; }
    std::size_t buffered_frames() const noexcept { return count_; }
    rknn_tensor::TensorDType in_dtype() const noexcept { return in_dtype_; }

    std::size_t expected_in_bytes() const noexcept
    {
        if ( !configured_ )
            return 0u;
        return window_frames_ * kMelBins * static_cast<std::size_t>( rknn_tensor::elem_bytes_for( in_dtype_ ) );
    }

    bool push( const float* const mel80, const std::size_t mel_bins ) noexcept
    {
        if ( !configured_ || mel80 == nullptr || mel_bins != kMelBins )
            return false;
        std::size_t slot = head_;
        if ( count_ < window_frames_ )
        {
            slot = ( head_ + count_ ) % window_frames_;
            ++count_;
        }
        else
        {
            head_ = ( head_ + 1u ) % window_frames_;
        }
        std::memcpy( frames_[slot].data(), mel80, kMelBins * sizeof( float ) );
        return true;
    }

    bool pack( uint8_t* const dst, const std::size_t dst_cap ) const noexcept
    {
        if ( !ready() || dst == nullptr )
            return false;
        const std::size_t need_bytes = expected_in_bytes();
        if ( need_bytes == 0u || dst_cap < need_bytes )
            return false;
        pack_chronological( dst );
        return true;
    }

private:
    void pack_fp32( uint8_t* const dst ) const noexcept
    {
        constexpr std::size_t row_bytes = kMelBins * sizeof( float );
        std::size_t offset = 0u;
        for ( std::size_t i = 0u; i < window_frames_; ++i )
        {
            const std::size_t slot = ( head_ + i ) % window_frames_;
            std::memcpy( dst + offset, frames_[slot].data(), row_bytes );
            offset += row_bytes;
        }
    }

    void pack_fp16( uint8_t* const dst ) const noexcept
    {
        std::size_t offset = 0u;
        for ( std::size_t i = 0u; i < window_frames_; ++i )
        {
            const std::size_t slot = ( head_ + i ) % window_frames_;
            const auto& row = frames_[slot];
            for ( std::size_t b = 0u; b < kMelBins; ++b )
            {
                const uint16_t h = float_to_fp16( row[b] );
                std::memcpy( dst + offset, &h, sizeof( h ) );
                offset += sizeof( h );
            }
        }
    }

    void pack_chronological( uint8_t* const dst ) const noexcept
    {
        switch ( in_dtype_ )
        {
            case rknn_tensor::TensorDType::Fp32:
                pack_fp32( dst );
                break;
            case rknn_tensor::TensorDType::Fp16:
                pack_fp16( dst );
                break;
            default:
                break;
        }
    }

private:
    std::array<std::array<float, kMelBins>, kMaxKwsFrames> frames_ {};
    std::size_t window_frames_ = 0u;
    std::size_t head_ = 0u;
    std::size_t count_ = 0u;
    rknn_tensor::TensorDType in_dtype_ = rknn_tensor::TensorDType::Unknown;
    bool configured_ = false;
};

}  // namespace light_ai::audio
