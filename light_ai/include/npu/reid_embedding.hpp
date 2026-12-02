// RKNN tensor adapter for reid_cfg::extract_reid_embedding().

#pragma once

#include <cstdint>
#include <rknn_api.h>

#include "core/reid_embedding.hpp"

namespace reid_npu
{
    inline reid_cfg::ReidTensorType to_reid_tensor_type( rknn_tensor_type tp ) noexcept
    {
        switch ( tp )
        {
            case RKNN_TENSOR_FLOAT32:
                return reid_cfg::ReidTensorType::Float32;
            case RKNN_TENSOR_FLOAT16:
                return reid_cfg::ReidTensorType::Float16;
            case RKNN_TENSOR_INT8:
                return reid_cfg::ReidTensorType::Int8;
            case RKNN_TENSOR_UINT8:
                return reid_cfg::ReidTensorType::Uint8;
            default:
                return reid_cfg::ReidTensorType::Unsupported;
        }
    }

    inline bool is_supported_reid_output_type( rknn_tensor_type tp ) noexcept
    {
        return to_reid_tensor_type( tp ) != reid_cfg::ReidTensorType::Unsupported;
    }

    inline reid_cfg::ReidExtractErr extract_rknn_reid_embedding( const rknn_tensor_attr& attr,
                                                                 const int8_t* raw,
                                                                 float* dst,
                                                                 int cap,
                                                                 float min_norm = 1e-6f,
                                                                 float* pre_norm_out = nullptr ) noexcept
    {
        if ( raw == nullptr || dst == nullptr )
            return reid_cfg::ReidExtractErr::NullInput;
        if ( cap <= 0 || attr.n_elems == 0 || attr.n_elems > static_cast<uint32_t>( cap ) )
            return reid_cfg::ReidExtractErr::BadDim;
        const reid_cfg::ReidExtractSpec spec {
            to_reid_tensor_type( attr.type ),
            static_cast<int>( attr.n_elems ),
            attr.zp,
            attr.scale,
            min_norm,
        };
        return reid_cfg::extract_reid_embedding( spec, raw, dst, cap, pre_norm_out );
    }

}  // namespace reid_npu
