#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <rknn_api.h>

#include "core/frame_view.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "npu/dup_context_tag.hpp"
#include "npu/rknn_tensor_attr.hpp"

class RknnEngine : private NonCopyable<RknnEngine>
{
public:
    // log: the diagnostics sink (the model / attribute lines, the io-mem and core-mask failures).
    RknnEngine( const char* model_path, const Log& log );
    // A second context of master's model (rknn_dup_context): the runtime does not load the file again. Only the
    // context is taken from master: the tensor attributes are queried on the new one, and the new engine has no IO
    // memory until setup_io() / setup_io_shared(). master stays unchanged and must outlive the new engine (the pool
    // destroys the engines in reverse order). Throws std::runtime_error.
    RknnEngine( DupContextTag, const RknnEngine& master, const Log& log );
    ~RknnEngine();

    // Non-copyable by design (the NonCopyable base):
    // rknn_context and the io-mem pointers are runtime-owned handles;
    // a copy would destroy them twice and invalidate the InferencePool engine references.
    // The pool reserves vector capacity up front and never reallocates;
    // the missing copy turns any violation of that contract into a compile-time error
    // instead of a silent NPU handle corruption.
    // Move-only: vector<RknnEngine> requires MoveInsertable for reserve().
    // The move transfers the rknn handles; the moved-from engine becomes
    // an inert shell (ctx_ == 0 makes the dtor and every method a no-op),
    // so a stray move can never double-destroy an NPU context.
    RknnEngine( RknnEngine&& o ) noexcept
      : ctx_( o.ctx_ )
      , in_mems_( std::move( o.in_mems_ ) )
      , in_dma_( std::move( o.in_dma_ ) )
      , in_is_dma32_( std::move( o.in_is_dma32_ ) )
      , out_mems_( std::move( o.out_mems_ ) )
      , queried_in_attr_( o.queried_in_attr_ )
      , in_attr_( o.in_attr_ )
      , queried_out_attrs_( std::move( o.queried_out_attrs_ ) )
      , out_attrs_( std::move( o.out_attrs_ ) )
      , in_w_( o.in_w_ )
      , in_h_( o.in_h_ )
      , in_c_( o.in_c_ )
      , in_stride_bytes_( o.in_stride_bytes_ )
      , input_layout_( o.input_layout_ )
      , log_( o.log_ )
    {
        o.ctx_ = 0;
        o.in_mems_.clear();
        o.in_dma_.clear();
        o.in_is_dma32_.clear();
        o.out_mems_.clear();
        o.in_w_ = 0;
        o.in_h_ = 0;
        o.in_c_ = 0;
        o.in_stride_bytes_ = 0;
        o.input_layout_ = InputLayout::Rgb888Image;
    }

    RknnEngine& operator=( RknnEngine&& ) = delete;

    Status setup_io( bool keep_native_outputs = false,
                     int input_slots = 1,
                     InputLayout layout = InputLayout::Rgb888Image,
                     bool require_dma32 = true );
    Status setup_io_shared( const TensorSet& shared_inputs,
                            bool keep_native_outputs = false,
                            InputLayout layout = InputLayout::Rgb888Image,
                            bool require_dma32 = true );
    Status bind_input_slot( int slot ) noexcept;
    [[nodiscard]] Status sync_output( size_t i ) const noexcept;
    // Before a run() on an input slot that RGA filled: brackets the slot's buffer with DMA_BUF_IOCTL_SYNC (read) and
    // drops its CPU cache lines (dma::cache_drop, DC CIVAC). No-op for an invalid or unallocated slot.
    // https://docs.kernel.org/driver-api/dma-buf.html
    void sync_input_from_device( int slot ) const noexcept;
    // Before a run() on an input slot that CPU wrote (e.g. GenericTensor audio/EC buffers): brackets the slot's buffer
    // with DMA_BUF_IOCTL_SYNC (write) and cleans its CPU cache lines (dma::cache_clean, DC CVAC). No-op if invalid.
    void sync_input_to_device( int slot ) const noexcept;
    Status run() const;

    // Pin inference to NPU core(s) via rknn_set_core_mask. mask: an explicit rknn_core_mask
    // value -- RKNN_NPU_CORE_0 / _1 / _2 (1/2/4), _0_1 (3), or _0_1_2 (7).
    // RKNN_NPU_CORE_AUTO (0) and any other value fail closed with Errc::Invalid (no SDK call).
    Status set_core_mask( unsigned mask ) const;

    TensorRef input_tensor( int slot ) const noexcept;
    uint32_t input_stride_bytes() const noexcept { return in_stride_bytes_; }
    InputLayout input_layout() const noexcept { return input_layout_; }

    const rknn_tensor_attr& input_attr() const { return in_attr_; }
    // Model input geometry -- parsed from the native tensor layout (NHWC or NCHW);
    // 0 when the tensor is not 4-D.
    int input_width() const { return in_w_; }
    int input_height() const { return in_h_; }
    const std::vector<rknn_tensor_attr>& output_attrs() const { return out_attrs_; }
    // Output i as raw model-type bytes (int8_t here is just a byte view;
    // the real type is out_attrs_[i].type -- the model yields fp16).
    const int8_t* output_data( size_t i ) const
    {
        return ( i < out_mems_.size() && out_mems_[i] ) ? static_cast<const int8_t*>( out_mems_[i]->virt_addr )
                                                        : nullptr;
    }

private:
    struct Dma32Buf
    {
        int fd = -1;
        void* ptr = nullptr;
        size_t size = 0;
    };

    // Both ctors (a throwing ctor runs no dtor): destroys the context of a successful rknn_init or
    // rknn_dup_context unless release() hands it over to ~RknnEngine().
    class RknnCtxGuard : private NonMovable<RknnCtxGuard>
    {
    public:
        explicit RknnCtxGuard( rknn_context ctx ) noexcept : ctx_( ctx ) {}
        ~RknnCtxGuard()
        {
            if ( ctx_ )
                rknn_destroy( ctx_ );
        }
        void release() noexcept { ctx_ = 0; }

    private:
        rknn_context ctx_;
    };

private:
    // The constructors' second step: the input / output attributes of ctx_ and the input dims. Throws.
    void query_attrs();
    void parse_input_dims();
    void release_io();
    Status alloc_input_slot( int slot, uint32_t in_size, bool require_dma32, bool& warned_fallback );
    Status prepare_input_attr( rknn_tensor_attr& out_attr,
                               uint32_t& out_in_size,
                               uint32_t& out_row_bytes,
                               InputLayout layout ) const;
    Status setup_outputs( bool keep_native_outputs, std::vector<rknn_tensor_attr>& out_bound_attrs );
    Status finish_setup_io( rknn_tensor_attr& candidate_in_attr,
                            InputLayout candidate_layout,
                            bool keep_native_outputs,
                            uint32_t row_bytes );

private:
    rknn_context ctx_ = 0;
    std::vector<rknn_tensor_mem*> in_mems_;
    std::vector<Dma32Buf> in_dma_;
    // Per input slot (in_dma_ indices do not follow slots after a partial fallback):
    // nonzero = the slot's buffer comes from the system-dma32 heap.
    std::vector<uint8_t> in_is_dma32_;
    std::vector<rknn_tensor_mem*> out_mems_;
    rknn_tensor_attr queried_in_attr_ {};
    rknn_tensor_attr in_attr_ {};
    std::vector<rknn_tensor_attr> queried_out_attrs_;
    std::vector<rknn_tensor_attr> out_attrs_;
    int in_w_ = 0;
    int in_h_ = 0;
    int in_c_ = 0;
    uint32_t in_stride_bytes_ = 0;
    InputLayout input_layout_ = InputLayout::Rgb888Image;
    const Log& log_;  // owned by main(); outlives every engine
};

namespace rknn_tensor
{

inline TensorDType to_tensor_dtype( const rknn_tensor_type type ) noexcept
{
    switch ( type )
    {
        case RKNN_TENSOR_INT8:
            return TensorDType::Int8;
        case RKNN_TENSOR_UINT8:
            return TensorDType::Uint8;
        case RKNN_TENSOR_FLOAT16:
            return TensorDType::Fp16;
        case RKNN_TENSOR_FLOAT32:
            return TensorDType::Fp32;
        default:
            return TensorDType::Unknown;
    }
}

inline TensorAttrDesc to_attr_desc( const rknn_tensor_attr& raw ) noexcept
{
    TensorAttrDesc desc {};
    desc.n_dims = raw.n_dims;
    const uint32_t copy_dims = ( raw.n_dims < kMaxTensorDims ) ? raw.n_dims : kMaxTensorDims;
    for ( uint32_t i = 0u; i < copy_dims; ++i )
        desc.dims[i] = raw.dims[i];
    desc.n_elems = raw.n_elems;
    desc.size = raw.size;
    desc.size_with_stride = raw.size_with_stride;
    desc.w_stride = raw.w_stride;
    desc.type = to_tensor_dtype( raw.type );
    return desc;
}

}  // namespace rknn_tensor
