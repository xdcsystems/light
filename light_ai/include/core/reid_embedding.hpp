// SDK-free Re-ID output tensor dequantization and L2 normalization.
// Shared between production ReidWorker and the on-board tools/reid_smoke probe
// so both paths stay locked to the exact same conversion and finiteness rules.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "core/fp16.hpp"

namespace reid_cfg
{
    enum class ReidTensorType : uint8_t
    {
        Float32,
        Float16,
        Int8,
        Uint8,
        Unsupported,
    };

    enum class ReidExtractErr : uint8_t
    {
        Ok,
        NullInput,
        BadDim,
        UnsupportedType,
        NonFinite,
        NormTooSmall,
    };

    struct ReidExtractSpec
    {
        ReidTensorType type = ReidTensorType::Unsupported;
        int dim = 0;
        int zp = 0;
        float scale = 1.0f;
        float min_norm = 1e-6f;
    };

    inline bool decode_reid_elem( const ReidExtractSpec& spec, const uint8_t* bytes, size_t idx, float& out ) noexcept
    {
        switch ( spec.type )
        {
            case ReidTensorType::Float32:
            {
                float v = 0.0f;
                std::memcpy( &v, bytes + idx * sizeof( float ), sizeof( float ) );
                out = v;
                return true;
            }
            case ReidTensorType::Float16:
            {
                uint16_t h = 0;
                std::memcpy( &h, bytes + idx * sizeof( uint16_t ), sizeof( uint16_t ) );
                out = fp16_to_float( h );
                return true;
            }
            case ReidTensorType::Int8:
            {
                int8_t q = 0;
                std::memcpy( &q, bytes + idx, sizeof( q ) );
                out = static_cast<float>( static_cast<int>( q ) - spec.zp ) * spec.scale;
                return true;
            }
            case ReidTensorType::Uint8:
            {
                const uint8_t q = bytes[idx];
                out = static_cast<float>( static_cast<int>( q ) - spec.zp ) * spec.scale;
                return true;
            }
            case ReidTensorType::Unsupported:
                return false;
        }
        return false;
    }

    // Dequantizes `spec.dim` elements from `raw` into `dst[0..dim)` and L2-normalizes in place.
    // On NormTooSmall, `pre_norm_out` (if non-null) still receives the computed pre-normalization norm.
    inline ReidExtractErr extract_reid_embedding( const ReidExtractSpec& spec,
                                                  const void* raw,
                                                  float* dst,
                                                  int cap,
                                                  float* pre_norm_out = nullptr ) noexcept
    {
        if ( raw == nullptr || dst == nullptr )
            return ReidExtractErr::NullInput;
        if ( cap <= 0 || spec.dim <= 0 || spec.dim > cap )
            return ReidExtractErr::BadDim;
        if ( spec.type == ReidTensorType::Unsupported )
            return ReidExtractErr::UnsupportedType;

        const auto* bytes = static_cast<const uint8_t*>( raw );
        const size_t n = static_cast<size_t>( spec.dim );
        double sq = 0.0;
        for ( size_t i = 0; i < n; ++i )
        {
            float v = 0.0f;
            if ( !decode_reid_elem( spec, bytes, i, v ) )
                return ReidExtractErr::UnsupportedType;
            if ( !std::isfinite( v ) )
                return ReidExtractErr::NonFinite;
            dst[i] = v;
            sq += static_cast<double>( v ) * static_cast<double>( v );
        }

        const double norm_d = std::sqrt( sq );
        const float norm = static_cast<float>( norm_d );
        if ( pre_norm_out != nullptr )
            *pre_norm_out = norm;
        if ( !( norm_d > 0.0 ) || !( norm > spec.min_norm ) )
            return ReidExtractErr::NormTooSmall;

        const float inv = static_cast<float>( 1.0 / norm_d );
        for ( size_t i = 0; i < n; ++i )
            dst[i] *= inv;
        return ReidExtractErr::Ok;
    }

}  // namespace reid_cfg
