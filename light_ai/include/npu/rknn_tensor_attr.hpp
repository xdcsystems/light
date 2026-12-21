// SPDX-License-Identifier: MIT
// include/npu/rknn_tensor_attr.hpp
// SDK-free pure C++17 input tensor layout, byte-plan, and NPU core-mask validation shared
// between RknnEngine (CoolPi RK3588) and host-side unit tests (tests/test_rknn_tensor_attr.cpp).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "core/rga_limits.hpp"
#include "core/status.hpp"

enum class InputLayout : uint8_t
{
    Rgb888Image = 0,
    GenericTensor = 1,
};

namespace rknn_tensor
{
    inline constexpr uint32_t kMaxTensorDims = 4u;
    inline constexpr size_t kPageSizeBytes = 4096u;
    inline constexpr uint32_t kVisionEmbMinDim = 128u;
    inline constexpr uint32_t kVisionEmbMaxDim = 512u;

    // Explicit RK3588 NPU core mask bit values matching rknn_core_mask in rknn_api.h.
    // RKNN_NPU_CORE_AUTO (0) is intentionally excluded and rejected fail-closed.
    inline constexpr unsigned kCoreMaskAuto = 0u;
    inline constexpr unsigned kCoreMask0 = 1u;
    inline constexpr unsigned kCoreMask1 = 2u;
    inline constexpr unsigned kCoreMask01 = 3u;
    inline constexpr unsigned kCoreMask2 = 4u;
    inline constexpr unsigned kCoreMask012 = 7u;

    enum class TensorDType : uint8_t
    {
        Unknown = 0,
        Int8 = 1,
        Uint8 = 2,
        Fp16 = 3,
        Fp32 = 4,
    };

    struct TensorAttrDesc
    {
        uint32_t n_dims = 0u;
        std::array<uint32_t, kMaxTensorDims> dims {};
        uint32_t n_elems = 0u;
        uint32_t size = 0u;
        uint32_t size_with_stride = 0u;
        uint32_t w_stride = 0u;
        TensorDType type = TensorDType::Unknown;
    };

    struct TensorBytePlan
    {
        uint32_t elem_bytes = 0u;
        uint32_t packed_bytes = 0u;
        uint32_t alloc_bytes = 0u;
        uint32_t stride_bytes = 0u;
    };

    constexpr uint32_t elem_bytes_for( const TensorDType type ) noexcept
    {
        switch ( type )
        {
            case TensorDType::Int8:
            case TensorDType::Uint8:
                return 1u;
            case TensorDType::Fp16:
                return 2u;
            case TensorDType::Fp32:
                return 4u;
            default:
                return 0u;
        }
    }

    constexpr bool is_valid_core_mask( const unsigned mask ) noexcept
    {
        switch ( mask )
        {
            case kCoreMask0:
            case kCoreMask1:
            case kCoreMask01:
            case kCoreMask2:
            case kCoreMask012:
                return true;
            default:
                return false;
        }
    }

    inline Status validate_core_mask( const unsigned mask ) noexcept
    {
        if ( mask == kCoreMaskAuto )
        {
            return make_status( Errc::Invalid, "core mask AUTO (0) is not allowed" );
        }
        if ( !is_valid_core_mask( mask ) )
        {
            return make_status( Errc::Invalid, "invalid core mask" );
        }
        return {};
    }

    // PR-W4-09 (AC-09-N5): Vision models must strictly run on CORE_0 / CORE_1 / CORE_0_1.
    // CORE_2 is reserved for audio/voice; touching CORE_2 from vision risks rknpu v0.9.8 kernel#329.
    constexpr bool is_valid_vision_core_mask( const unsigned mask ) noexcept
    {
        switch ( mask )
        {
            case kCoreMask0:
            case kCoreMask1:
            case kCoreMask01:
                return true;
            default:
                return false;
        }
    }

    inline Status validate_vision_core_mask( const unsigned mask ) noexcept
    {
        if ( mask == kCoreMaskAuto )
        {
            return make_status( Errc::Invalid, "vision core mask AUTO (0) is not allowed" );
        }
        if ( !is_valid_vision_core_mask( mask ) )
        {
            return make_status( Errc::Invalid, "vision core mask must be CORE_0, CORE_1, or CORE_0_1 (0 CORE_2)" );
        }
        return {};
    }

    // PR-W4-09: Fail-closed batch == 1 guard for batched (2D..4D) RKNN tensors.
    inline Status validate_batch_one( const TensorAttrDesc& desc ) noexcept
    {
        if ( desc.n_dims < 1u || desc.n_dims > kMaxTensorDims )
        {
            return make_status( Errc::Unsupported, "tensor n_dims must be 1..4" );
        }
        if ( desc.n_dims >= 2u && desc.dims[0] != 1u )
        {
            return make_status( Errc::Unsupported, "tensor batch size must be 1" );
        }
        return {};
    }

    constexpr size_t align_page_4k( const size_t bytes ) noexcept
    {
        const size_t mask = kPageSizeBytes - 1u;
        if ( bytes == 0u || bytes > ( std::numeric_limits<size_t>::max() - mask ) )
        {
            return 0u;
        }
        return ( bytes + mask ) & ~mask;
    }

    inline Status compute_tensor_elems( const TensorAttrDesc& desc, uint32_t& out_elems ) noexcept
    {
        if ( desc.n_dims < 1u || desc.n_dims > kMaxTensorDims )
        {
            return make_status( Errc::Unsupported, "generic tensor n_dims must be 1..4" );
        }
        uint32_t elems = 1u;
        for ( uint32_t i = 0u; i < desc.n_dims; ++i )
        {
            const uint32_t d = desc.dims[i];
            if ( d == 0u )
            {
                return make_status( Errc::Invalid, "generic tensor dimension must be > 0" );
            }
            if ( elems > ( std::numeric_limits<uint32_t>::max() / d ) )
            {
                return make_status( Errc::Invalid, "generic tensor element count overflow" );
            }
            elems *= d;
        }
        if ( desc.n_elems != 0u && desc.n_elems != elems )
        {
            return make_status( Errc::Invalid, "generic tensor n_elems does not match product of dims" );
        }
        out_elems = elems;
        return {};
    }

    // PR-W4-09: Validates penultimate vision embedding output tensor (batch == 1, dim in [128, 512]).
    // Never mutates out_dim on error.
    inline Status validate_vision_embedding_output( const TensorAttrDesc& desc, uint32_t& out_dim ) noexcept
    {
        if ( const Status st = validate_batch_one( desc ); !st.ok() )
        {
            return st;
        }
        uint32_t elems = 0u;
        if ( const Status st = compute_tensor_elems( desc, elems ); !st.ok() )
        {
            return st;
        }
        if ( elem_bytes_for( desc.type ) == 0u )
        {
            return make_status( Errc::Unsupported, "vision embedding dtype must be INT8/UINT8/FP16/FP32" );
        }
        if ( elems < kVisionEmbMinDim || elems > kVisionEmbMaxDim )
        {
            return make_status( Errc::Invalid, "vision embedding dim must be in [128, 512]" );
        }
        out_dim = elems;
        return {};
    }

    // Validates a 1D/2D/3D/4D INT8/UINT8/FP16/FP32 generic input tensor and computes its byte plan.
    // Never mutates out_plan on error.
    inline Status validate_generic_input( const TensorAttrDesc& desc, TensorBytePlan& out_plan ) noexcept
    {
        uint32_t elems = 0u;
        if ( const Status st = compute_tensor_elems( desc, elems ); !st.ok() )
        {
            return st;
        }
        const uint32_t eb = elem_bytes_for( desc.type );
        if ( eb == 0u )
        {
            return make_status( Errc::Unsupported, "generic tensor type must be INT8/UINT8/FP16/FP32" );
        }
        if ( elems > ( std::numeric_limits<uint32_t>::max() / eb ) )
        {
            return make_status( Errc::Invalid, "generic tensor byte size overflow" );
        }
        const uint32_t packed = elems * eb;
        const uint32_t raw_sz = ( desc.size_with_stride != 0u ) ? desc.size_with_stride : desc.size;
        const uint32_t alloc = ( raw_sz >= packed ) ? raw_sz : packed;
        if ( align_page_4k( static_cast<size_t>( alloc ) ) == 0u )
        {
            return make_status( Errc::Invalid, "generic tensor page-aligned size overflow" );
        }
        out_plan = TensorBytePlan { eb, packed, alloc, 0u };
        return {};
    }

    // Validates a 4D RGB888 image input tensor (batch == 1, matching RGA 16-pixel stride alignment).
    // Never mutates out_plan or out_row_px on error.
    inline Status validate_rgb888_input( const TensorAttrDesc& desc,
                                         const int in_w,
                                         const int in_h,
                                         const int in_c,
                                         int& out_row_px,
                                         TensorBytePlan& out_plan ) noexcept
    {
        if ( desc.n_dims != 4u || in_w <= 0 || in_h <= 0 || in_c <= 0 )
        {
            return make_status( Errc::Unsupported, "input tensor is not 4-D NHWC/NCHW" );
        }
        if ( desc.dims[0] != 1u )
        {
            return make_status( Errc::Unsupported, "input batch size must be 1" );
        }
        if ( in_c != 3 )
        {
            return make_status( Errc::Unsupported, "input tensor is not 3-channel RGB" );
        }
        if ( desc.w_stride > static_cast<uint32_t>( std::numeric_limits<int>::max() ) )
        {
            return make_status( Errc::Invalid, "input row stride overflow" );
        }
        const int row_px = ( static_cast<int>( desc.w_stride ) > in_w ) ? static_cast<int>( desc.w_stride ) : in_w;
        if ( row_px <= 0 || static_cast<uint32_t>( row_px ) > ( std::numeric_limits<uint32_t>::max() / 3u ) )
        {
            return make_status( Errc::Invalid, "input row stride overflow" );
        }
        const uint32_t row_bytes = static_cast<uint32_t>( row_px ) * 3u;
        if ( !rga_limits::rgb888_stride_ok( row_bytes, in_w ) )
        {
            return make_status( Errc::Unsupported, "input row stride not usable by RGA" );
        }
        if ( row_bytes > ( std::numeric_limits<uint32_t>::max() / static_cast<uint32_t>( in_h ) ) )
        {
            return make_status( Errc::Invalid, "input image byte size overflow" );
        }
        const uint32_t packed_u8 = row_bytes * static_cast<uint32_t>( in_h );
        const uint32_t raw_sz = ( desc.size_with_stride != 0u ) ? desc.size_with_stride : desc.size;
        const bool byte_native = ( desc.type == TensorDType::Uint8 ) || ( desc.type == TensorDType::Int8 );
        const uint32_t alloc = byte_native ? ( ( raw_sz >= packed_u8 ) ? raw_sz : packed_u8 ) : packed_u8;
        out_row_px = row_px;
        out_plan = TensorBytePlan { 1u, packed_u8, alloc, row_bytes };
        return {};
    }

    // Validates a single shared dma-buf input slot before release_io() / import.
    inline Status validate_shared_input_slot( const int fd,
                                              const void* const data,
                                              const size_t size,
                                              const bool dma32,
                                              const uint32_t min_bytes,
                                              const bool require_dma32 ) noexcept
    {
        if ( fd < 0 || !data || min_bytes == 0u || size < static_cast<size_t>( min_bytes ) )
        {
            return make_status( Errc::Invalid, "invalid shared input tensor" );
        }
        if ( require_dma32 && !dma32 )
        {
            return make_status( Errc::Invalid, "shared input tensor is not dma32" );
        }
        return {};
    }
}  // namespace rknn_tensor
