// SPDX-License-Identifier: MIT
// tests/test_rknn_tensor_attr.cpp
// Host-side unit tests for SDK-free RKNN tensor attribute validation, GenericTensor vs Rgb888Image
// byte plans, 4 KiB page alignment, and fail-closed NPU core-mask validation.

#include <cstddef>
#include <cstdint>
#include <limits>

#include "check.hpp"
#include "npu/rknn_tensor_attr.hpp"
#include "suites.hpp"

namespace
{
    struct GenericValidCase
    {
        rknn_tensor::TensorAttrDesc desc {};
        uint32_t expect_eb = 0u;
        uint32_t expect_packed = 0u;
        uint32_t expect_alloc = 0u;
    };

    struct GenericErrorCase
    {
        rknn_tensor::TensorAttrDesc desc {};
        Errc expect_code = Errc::Invalid;
    };

    void test_generic_valid_shapes_and_types( TestRun& t )
    {
        const GenericValidCase cases[] = {
            // 1D INT8 audio embedding (256 elems)
            { { 1u, { 256u, 0u, 0u, 0u }, 256u, 256u, 256u, 0u, rknn_tensor::TensorDType::Int8 },
              1u, 256u, 256u },
            // 2D FP32 EC / mel-band frame (1x80), n_elems omitted (0)
            { { 2u, { 1u, 80u, 0u, 0u }, 0u, 320u, 0u, 0u, rknn_tensor::TensorDType::Fp32 },
              4u, 320u, 320u },
            // 3D FP16 audio spectrogram (1x80x100 = 8000 elems = 16000 B), padded size_with_stride
            { { 3u, { 1u, 80u, 100u, 0u }, 8000u, 16000u, 16384u, 0u, rknn_tensor::TensorDType::Fp16 },
              2u, 16000u, 16384u },
            // 4D UINT8 generic tensor (1x4x16x16 = 1024 B), raw size smaller than packed -> clamped up
            { { 4u, { 1u, 4u, 16u, 16u }, 1024u, 512u, 0u, 0u, rknn_tensor::TensorDType::Uint8 },
              1u, 1024u, 1024u },
        };
        for ( const GenericValidCase& c : cases )
        {
            rknn_tensor::TensorBytePlan plan {};
            const Status st = rknn_tensor::validate_generic_input( c.desc, plan );
            CHECK( t, st.ok() );
            CHECK_EQ( t, plan.elem_bytes, c.expect_eb );
            CHECK_EQ( t, plan.packed_bytes, c.expect_packed );
            CHECK_EQ( t, plan.alloc_bytes, c.expect_alloc );
            CHECK_EQ( t, plan.stride_bytes, 0u );
        }
    }

    void test_generic_fail_closed_and_no_mutation( TestRun& t )
    {
        constexpr uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
        const GenericErrorCase cases[] = {
            // n_dims == 0
            { { 0u, { 1u, 0u, 0u, 0u }, 0u, 0u, 0u, 0u, rknn_tensor::TensorDType::Int8 },
              Errc::Unsupported },
            // n_dims == 5
            { { 5u, { 1u, 1u, 1u, 1u }, 1u, 1u, 1u, 0u, rknn_tensor::TensorDType::Int8 },
              Errc::Unsupported },
            // zero dimension
            { { 3u, { 1u, 0u, 80u, 0u }, 0u, 0u, 0u, 0u, rknn_tensor::TensorDType::Fp16 },
              Errc::Invalid },
            // n_elems mismatch
            { { 2u, { 1u, 80u, 0u, 0u }, 81u, 160u, 160u, 0u, rknn_tensor::TensorDType::Fp16 },
              Errc::Invalid },
            // dims product overflow
            { { 2u, { 65536u, 65536u, 0u, 0u }, 0u, 0u, 0u, 0u, rknn_tensor::TensorDType::Uint8 },
              Errc::Invalid },
            // unsupported dtype
            { { 1u, { 64u, 0u, 0u, 0u }, 64u, 64u, 64u, 0u, rknn_tensor::TensorDType::Unknown },
              Errc::Unsupported },
            // byte size overflow (elems * 4 > UINT32_MAX)
            { { 1u, { ( max_u32 / 2u ) + 1u, 0u, 0u, 0u }, 0u, 0u, 0u, 0u, rknn_tensor::TensorDType::Fp32 },
              Errc::Invalid },
        };
        for ( const GenericErrorCase& c : cases )
        {
            rknn_tensor::TensorBytePlan sentinel { 9u, 99u, 999u, 9999u };
            const Status st = rknn_tensor::validate_generic_input( c.desc, sentinel );
            CHECK( t, !st.ok() );
            CHECK_EQ( t, st.code(), c.expect_code );
            CHECK_EQ( t, sentinel.elem_bytes, 9u );
            CHECK_EQ( t, sentinel.packed_bytes, 99u );
            CHECK_EQ( t, sentinel.alloc_bytes, 999u );
            CHECK_EQ( t, sentinel.stride_bytes, 9999u );
        }
    }

    void test_rgb888_layout_and_stride( TestRun& t )
    {
        // Valid 640x640x3 UINT8 NHWC (16-px aligned, padded w_stride=656)
        rknn_tensor::TensorAttrDesc desc {};
        desc.n_dims = 4u;
        desc.dims = { 1u, 640u, 640u, 3u };
        desc.w_stride = 656u;
        desc.type = rknn_tensor::TensorDType::Uint8;
        int row_px = 0;
        rknn_tensor::TensorBytePlan plan {};
        CHECK( t, rknn_tensor::validate_rgb888_input( desc, 640, 640, 3, row_px, plan ).ok() );
        CHECK_EQ( t, row_px, 656 );
        CHECK_EQ( t, plan.stride_bytes, 656u * 3u );
        CHECK_EQ( t, plan.alloc_bytes, 656u * 3u * 640u );

        // Native FP16 model converted to UINT8 input must NOT inflate slot by 2x
        desc.type = rknn_tensor::TensorDType::Fp16;
        desc.w_stride = 0u;
        desc.size_with_stride = 640u * 640u * 3u * 2u;
        CHECK( t, rknn_tensor::validate_rgb888_input( desc, 640, 640, 3, row_px, plan ).ok() );
        CHECK_EQ( t, row_px, 640 );
        CHECK_EQ( t, plan.alloc_bytes, 640u * 640u * 3u );

        // Non-3-channel rejected without mutating outputs
        rknn_tensor::TensorBytePlan sentinel { 7u, 77u, 777u, 7777u };
        int sentinel_row = 42;
        const Status st_c = rknn_tensor::validate_rgb888_input( desc, 640, 640, 1, sentinel_row, sentinel );
        CHECK_EQ( t, st_c.code(), Errc::Unsupported );
        CHECK_EQ( t, sentinel_row, 42 );
        CHECK_EQ( t, sentinel.elem_bytes, 7u );
        CHECK_EQ( t, sentinel.packed_bytes, 77u );
        CHECK_EQ( t, sentinel.alloc_bytes, 777u );
        CHECK_EQ( t, sentinel.stride_bytes, 7777u );

        // Unaligned RGB888 width (642 px) and w_stride > INT_MAX rejected
        const Status st_align = rknn_tensor::validate_rgb888_input( desc, 642, 640, 3, sentinel_row, sentinel );
        CHECK_EQ( t, st_align.code(), Errc::Unsupported );
        desc.w_stride = static_cast<uint32_t>( std::numeric_limits<int>::max() ) + 1u;
        const Status st_stride = rknn_tensor::validate_rgb888_input( desc, 640, 640, 3, sentinel_row, sentinel );
        CHECK_EQ( t, st_stride.code(), Errc::Invalid );
        CHECK_EQ( t, sentinel_row, 42 );
        CHECK_EQ( t, sentinel.alloc_bytes, 777u );
    }

    void test_core_mask_and_page_align( TestRun& t )
    {
        // RKNN_NPU_CORE_AUTO (0) must fail closed with Errc::Invalid
        CHECK_EQ( t, rknn_tensor::validate_core_mask( rknn_tensor::kCoreMaskAuto ).code(), Errc::Invalid );
        CHECK( t, !rknn_tensor::is_valid_core_mask( 0u ) );

        const unsigned valid_masks[] = {
            rknn_tensor::kCoreMask0,
            rknn_tensor::kCoreMask1,
            rknn_tensor::kCoreMask01,
            rknn_tensor::kCoreMask2,
            rknn_tensor::kCoreMask012,
        };
        for ( const unsigned m : valid_masks )
        {
            CHECK( t, rknn_tensor::validate_core_mask( m ).ok() );
        }

        const unsigned bad_masks[] = { 0u, 5u, 6u, 8u, 0xFFu };
        for ( const unsigned m : bad_masks )
        {
            CHECK_EQ( t, rknn_tensor::validate_core_mask( m ).code(), Errc::Invalid );
        }

        CHECK_EQ( t, rknn_tensor::align_page_4k( 0u ), static_cast<size_t>( 0u ) );
        CHECK_EQ( t, rknn_tensor::align_page_4k( 1u ), static_cast<size_t>( 4096u ) );
        CHECK_EQ( t, rknn_tensor::align_page_4k( 4096u ), static_cast<size_t>( 4096u ) );
        CHECK_EQ( t, rknn_tensor::align_page_4k( 4097u ), static_cast<size_t>( 8192u ) );
        CHECK_EQ( t, rknn_tensor::align_page_4k( std::numeric_limits<size_t>::max() ), static_cast<size_t>( 0u ) );
    }

    void test_vision_core_mask_and_batch_one( TestRun& t )
    {
        // PR-W4-09 (AC-09-N5): Vision strictly allows CORE_0, CORE_1, CORE_0_1; rejects AUTO, CORE_2, CORE_0_1_2.
        CHECK( t, rknn_tensor::validate_vision_core_mask( rknn_tensor::kCoreMask0 ).ok() );
        CHECK( t, rknn_tensor::validate_vision_core_mask( rknn_tensor::kCoreMask1 ).ok() );
        CHECK( t, rknn_tensor::validate_vision_core_mask( rknn_tensor::kCoreMask01 ).ok() );
        CHECK_EQ( t, rknn_tensor::validate_vision_core_mask( rknn_tensor::kCoreMaskAuto ).code(), Errc::Invalid );
        CHECK_EQ( t, rknn_tensor::validate_vision_core_mask( rknn_tensor::kCoreMask2 ).code(), Errc::Invalid );
        CHECK_EQ( t, rknn_tensor::validate_vision_core_mask( rknn_tensor::kCoreMask012 ).code(), Errc::Invalid );

        // PR-W4-09: Fail-closed batch == 1 check on RGB888 input and vision embedding output.
        rknn_tensor::TensorAttrDesc rgb_b2 {};
        rgb_b2.n_dims = 4u;
        rgb_b2.dims = { 2u, 640u, 640u, 3u };
        rgb_b2.type = rknn_tensor::TensorDType::Uint8;
        int sentinel_row = 77;
        rknn_tensor::TensorBytePlan sentinel_plan { 3u, 33u, 333u, 3333u };
        CHECK_EQ( t, rknn_tensor::validate_rgb888_input( rgb_b2, 640, 640, 3, sentinel_row, sentinel_plan ).code(),
                  Errc::Unsupported );
        CHECK_EQ( t, sentinel_row, 77 );
        CHECK_EQ( t, sentinel_plan.alloc_bytes, 333u );

        rknn_tensor::TensorAttrDesc emb_ok {};
        emb_ok.n_dims = 2u;
        emb_ok.dims = { 1u, 256u, 0u, 0u };
        emb_ok.type = rknn_tensor::TensorDType::Fp16;
        uint32_t out_dim = 999u;
        CHECK( t, rknn_tensor::validate_vision_embedding_output( emb_ok, out_dim ).ok() );
        CHECK_EQ( t, out_dim, 256u );

        // Reject batch == 2, dim < 128, dim > 512 without mutating out_dim.
        out_dim = 555u;
        emb_ok.dims = { 2u, 256u, 0u, 0u };
        CHECK_EQ( t, rknn_tensor::validate_vision_embedding_output( emb_ok, out_dim ).code(), Errc::Unsupported );
        CHECK_EQ( t, out_dim, 555u );

        emb_ok.dims = { 1u, 64u, 0u, 0u };
        CHECK_EQ( t, rknn_tensor::validate_vision_embedding_output( emb_ok, out_dim ).code(), Errc::Invalid );
        CHECK_EQ( t, out_dim, 555u );

        emb_ok.dims = { 1u, 1024u, 0u, 0u };
        CHECK_EQ( t, rknn_tensor::validate_vision_embedding_output( emb_ok, out_dim ).code(), Errc::Invalid );
        CHECK_EQ( t, out_dim, 555u );
    }

    void test_shared_slot_validation( TestRun& t )
    {
        const int dummy = 0;
        const void* const ptr = &dummy;
        CHECK( t, rknn_tensor::validate_shared_input_slot( 0, ptr, 4096u, true, 4096u, true ).ok() );
        CHECK( t, rknn_tensor::validate_shared_input_slot( 3, ptr, 4096u, true, 4096u, true ).ok() );
        CHECK_EQ( t, rknn_tensor::validate_shared_input_slot( -1, ptr, 4096u, true, 4096u, true ).code(), Errc::Invalid );
        CHECK_EQ( t, rknn_tensor::validate_shared_input_slot( 3, nullptr, 4096u, true, 4096u, true ).code(), Errc::Invalid );
        CHECK_EQ( t, rknn_tensor::validate_shared_input_slot( 3, ptr, 0u, true, 0u, true ).code(), Errc::Invalid );
        CHECK_EQ( t, rknn_tensor::validate_shared_input_slot( 3, ptr, 4095u, true, 4096u, true ).code(), Errc::Invalid );
        CHECK_EQ( t, rknn_tensor::validate_shared_input_slot( 3, ptr, 4096u, false, 4096u, true ).code(), Errc::Invalid );
        CHECK( t, rknn_tensor::validate_shared_input_slot( 3, ptr, 4096u, false, 4096u, false ).ok() );
    }
}  // namespace

void test_rknn_tensor_attr( TestRun& t )
{
    test_generic_valid_shapes_and_types( t );
    test_generic_fail_closed_and_no_mutation( t );
    test_rgb888_layout_and_stride( t );
    test_core_mask_and_page_align( t );
    test_vision_core_mask_and_batch_one( t );
    test_shared_slot_validation( t );
}
