#include <cerrno>
#include <cstdint>
#include <ios>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

#include "npu/rknn_engine.hpp"
#include "media/dma_heap.hpp"
// Rule 9: the input slots are cacheable system-dma32 buffers that RGA writes by non-coherent DMA, so the CPU cache is
// synced and dropped before the NPU reads them (rationale: media/dma_sync.hpp).
// https://docs.kernel.org/driver-api/dma-buf.html
#include "media/dma_sync.hpp"

RknnEngine::RknnEngine( const char* model_path, const Log& log ) : log_( log )
{
    log_.info() << "loading model: " << model_path << '\n';

    // rknn_init takes the model as a non-const void*; with size 0 it is the .rknn path, which it only reads.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast,custom-no-const-cast): SDK signature, read-only path
    if ( rknn_init( &ctx_, const_cast<char*>( model_path ), 0, 0, nullptr ) != RKNN_SUCC )
    {
        ctx_ = 0;
        throw std::runtime_error( std::string( "rknn_init failed for " ) + model_path );
    }
    RknnCtxGuard ctx_guard( ctx_ );
    query_attrs();
    ctx_guard.release();
}

RknnEngine::RknnEngine( DupContextTag, const RknnEngine& master, const Log& log ) : log_( log )
{
    // rknn_context is a value handle and the SDK takes a pointer to it: a copy keeps master const.
    rknn_context src = master.ctx_;
    if ( src == 0 )
        throw std::runtime_error( "rknn_dup_context: no master context" );
    if ( const int rc = rknn_dup_context( &src, &ctx_ ); rc != RKNN_SUCC )
    {
        ctx_ = 0;
        throw std::runtime_error( "rknn_dup_context failed (rc " + std::to_string( rc ) + ")" );
    }
    RknnCtxGuard ctx_guard( ctx_ );
    query_attrs();
    ctx_guard.release();
}

void RknnEngine::query_attrs()
{
    rknn_input_output_num io_num {};
    if ( rknn_query( ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof( io_num ) ) != RKNN_SUCC || io_num.n_input < 1 || io_num.n_output < 1 )
        throw std::runtime_error( "rknn_query IN_OUT_NUM failed" );

    queried_in_attr_ = {};
    queried_in_attr_.index = 0;
    if ( rknn_query( ctx_, RKNN_QUERY_INPUT_ATTR, &queried_in_attr_, sizeof( queried_in_attr_ ) ) != RKNN_SUCC )
        throw std::runtime_error( "rknn_query INPUT_ATTR failed" );
    in_attr_ = queried_in_attr_;
    parse_input_dims();

    queried_out_attrs_.resize( io_num.n_output );
    for ( uint32_t i = 0; i < io_num.n_output; ++i )
    {
        queried_out_attrs_[i] = {};
        queried_out_attrs_[i].index = i;
        if ( rknn_query( ctx_, RKNN_QUERY_OUTPUT_ATTR, &queried_out_attrs_[i], sizeof( queried_out_attrs_[i] ) ) != RKNN_SUCC )
            throw std::runtime_error( "rknn_query OUTPUT_ATTR[" + std::to_string( i ) + "] failed" );
    }
    out_attrs_ = queried_out_attrs_;
}

RknnEngine::~RknnEngine()
{
    if ( !ctx_ )
        return;
    release_io();
    rknn_destroy( ctx_ );
    ctx_ = 0;
}

void RknnEngine::parse_input_dims()
{
    in_w_ = 0;
    in_h_ = 0;
    in_c_ = 0;

    if ( in_attr_.n_dims != 4 )
        return;

    if ( in_attr_.fmt == RKNN_TENSOR_NHWC )
    {
        in_h_ = static_cast<int>( in_attr_.dims[1] );
        in_w_ = static_cast<int>( in_attr_.dims[2] );
        in_c_ = static_cast<int>( in_attr_.dims[3] );

        return;
    }

    if ( in_attr_.fmt == RKNN_TENSOR_NCHW )
    {
        in_c_ = static_cast<int>( in_attr_.dims[1] );
        in_h_ = static_cast<int>( in_attr_.dims[2] );
        in_w_ = static_cast<int>( in_attr_.dims[3] );
    }
}

void RknnEngine::release_io()
{
    if ( !ctx_ )
        return;
    for ( auto* m : in_mems_ )
    {
        if ( m )
            rknn_destroy_mem( ctx_, m );
    }
    in_mems_.clear();
    for ( const Dma32Buf& b : in_dma_ )
    {
        if ( b.ptr != nullptr )
            ::munmap( b.ptr, b.size );
        if ( b.fd >= 0 )
            ::close( b.fd );
    }
    in_dma_.clear();
    in_is_dma32_.clear();
    for ( auto* m : out_mems_ )
    {
        if ( m )
            rknn_destroy_mem( ctx_, m );
    }
    out_mems_.clear();
    in_attr_ = queried_in_attr_;
    out_attrs_ = queried_out_attrs_;
    input_layout_ = InputLayout::Rgb888Image;
    in_stride_bytes_ = 0;
}

namespace
{
    int alloc_dma32_buf( const size_t aligned, void*& out_ptr, int& out_err ) noexcept
    {
        out_ptr = nullptr;
        out_err = 0;
        const int fd = dma::alloc_dma_heap_fd( "/dev/dma_heap/system-dma32", aligned );
        if ( fd < 0 )
        {
            out_err = errno;
            return -1;
        }
        void* const ptr = ::mmap( nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0 );
        if ( ptr == reinterpret_cast<void*>( -1 ) )
        {
            out_err = errno;
            ::close( fd );
            return -1;
        }
        out_ptr = ptr;
        return fd;
    }

    rknn_tensor::TensorDType to_tensor_dtype( const rknn_tensor_type tp ) noexcept
    {
        switch ( tp )
        {
            case RKNN_TENSOR_INT8:
                return rknn_tensor::TensorDType::Int8;
            case RKNN_TENSOR_UINT8:
                return rknn_tensor::TensorDType::Uint8;
            case RKNN_TENSOR_FLOAT16:
                return rknn_tensor::TensorDType::Fp16;
            case RKNN_TENSOR_FLOAT32:
                return rknn_tensor::TensorDType::Fp32;
            default:
                return rknn_tensor::TensorDType::Unknown;
        }
    }

    rknn_tensor::TensorAttrDesc to_attr_desc( const rknn_tensor_attr& attr ) noexcept
    {
        rknn_tensor::TensorAttrDesc desc {};
        desc.n_dims = attr.n_dims;
        const uint32_t copy_dims = ( attr.n_dims < rknn_tensor::kMaxTensorDims ) ? attr.n_dims : rknn_tensor::kMaxTensorDims;
        for ( uint32_t i = 0u; i < copy_dims; ++i )
        {
            desc.dims[i] = attr.dims[i];
        }
        desc.n_elems = attr.n_elems;
        desc.size = attr.size;
        desc.size_with_stride = attr.size_with_stride;
        desc.w_stride = attr.w_stride;
        desc.type = to_tensor_dtype( attr.type );
        return desc;
    }

    // Bytes per element; 0: unknown or sub-byte (INT4), no whole-byte size.
    uint32_t tensor_elem_bytes( const rknn_tensor_type tp ) noexcept
    {
        if ( const uint32_t common = rknn_tensor::elem_bytes_for( to_tensor_dtype( tp ) ); common > 0u )
            return common;
        switch ( tp )
        {
            case RKNN_TENSOR_BOOL:
                return sizeof( uint8_t );
            case RKNN_TENSOR_BFLOAT16:
            case RKNN_TENSOR_INT16:
            case RKNN_TENSOR_UINT16:
                return sizeof( uint16_t );
            case RKNN_TENSOR_INT32:
            case RKNN_TENSOR_UINT32:
                return sizeof( uint32_t );
            case RKNN_TENSOR_INT64:
                return sizeof( uint64_t );
            default:
                return 0;
        }
    }

    // The attr output idx is bound with. Without keep_native_outputs it is
    // switched to FP16; with it the queried type stays and size only grows to
    // hold n_elems of that type.
    Status prepare_output_attr( rknn_tensor_attr& attr, bool keep_native_outputs, size_t idx, const Log& log ) noexcept
    {
        const bool to_fp16 = !keep_native_outputs && attr.type != RKNN_TENSOR_FLOAT16;
        const rknn_tensor_type type = keep_native_outputs ? attr.type : RKNN_TENSOR_FLOAT16;
        const uint32_t eb = tensor_elem_bytes( type );
        if ( eb == 0 )
        {
            log.error() << "rknn: output " << idx << " has unsupported tensor type " << static_cast<int>( type ) << '\n';
            return make_status( Errc::Unsupported, "unsupported output tensor type" );
        }
        if ( attr.n_elems > UINT32_MAX / eb )
        {
            log.error() << "rknn: output " << idx << " size overflow (n_elems=" << attr.n_elems << ")\n";
            return make_status( Errc::Invalid, "output tensor size overflow" );
        }
        const uint32_t need = attr.n_elems * eb;
        if ( to_fp16 )
        {
            attr.type = RKNN_TENSOR_FLOAT16;
            attr.size = need;
            attr.size_with_stride = need;
        }
        if ( keep_native_outputs && attr.size < need )
        {
            attr.size = need;
            attr.size_with_stride = need;
        }
        if ( attr.size_with_stride < attr.size )
            attr.size_with_stride = attr.size;
        return {};
    }

    Status validate_output_attrs( const std::vector<rknn_tensor_attr>& queried,
                                  const bool keep_native_outputs,
                                  const Log& log ) noexcept
    {
        for ( size_t i = 0; i < queried.size(); ++i )
        {
            rknn_tensor_attr candidate = queried[i];
            if ( const Status st = prepare_output_attr( candidate, keep_native_outputs, i, log ); !st.ok() )
                return st;
        }
        return {};
    }
}  // namespace

Status RknnEngine::setup_outputs( const bool keep_native_outputs, std::vector<rknn_tensor_attr>& out_bound_attrs )
{
    std::vector<rknn_tensor_attr> candidate = queried_out_attrs_;
    out_mems_.assign( candidate.size(), nullptr );
    for ( size_t i = 0; i < candidate.size(); ++i )
    {
        if ( const Status st = prepare_output_attr( candidate[i], keep_native_outputs, i, log_ ); !st.ok() )
            return st;
        out_mems_[i] = rknn_create_mem( ctx_, candidate[i].size );
        if ( !out_mems_[i] )
        {
            log_.error() << "rknn_create_mem (output " << i << ") failed\n";
            return make_status( Errc::NoMemory, "rknn_create_mem failed" );
        }
        if ( const int rc = rknn_set_io_mem( ctx_, out_mems_[i], &candidate[i] ); rc != RKNN_SUCC )
        {
            log_.error() << "rknn_set_io_mem (output " << i << ") failed\n";
            return sdk_status( Errc::Failed, "rknn_set_io_mem failed", rc );
        }
    }
    out_bound_attrs = std::move( candidate );
    return {};
}

// Every consumer of the input tensor (RGA, GpuBoxDrawer, CalDumper,
// NetPreview) reads it as RGB888 rows of stride_bytes: whole pixels,
// 16-aligned for RGA. The row width comes from the queried w_stride
// (0 = tight) and is decided BEFORE allocation: setup_io sizes the buffers
// for it and binds an attr that carries it (was: w_stride zeroed first, so
// a model that pads its rows got undersized buffers and a tight
// stride_bytes). A layout no consumer can read fails here, at startup.
// Never mutates member state; caller commits out_attr only after setup succeeds.
Status RknnEngine::prepare_input_attr( rknn_tensor_attr& out_attr,
                                       uint32_t& out_in_size,
                                       uint32_t& out_row_bytes,
                                       const InputLayout layout ) const
{
    rknn_tensor_attr candidate = queried_in_attr_;
    const rknn_tensor::TensorAttrDesc desc = to_attr_desc( candidate );
    rknn_tensor::TensorBytePlan plan {};
    if ( layout == InputLayout::GenericTensor )
    {
        if ( const Status st = rknn_tensor::validate_generic_input( desc, plan ); !st.ok() )
        {
            log_.error() << "rknn: generic input rejected: " << st.what() << "\n";
            return st;
        }
        candidate.pass_through = 0;
        candidate.size = plan.alloc_bytes;
        candidate.size_with_stride = plan.alloc_bytes;
        out_attr = candidate;
        out_in_size = plan.alloc_bytes;
        out_row_bytes = plan.stride_bytes;
        return {};
    }

    int row_px = 0;
    if ( const Status st = rknn_tensor::validate_rgb888_input( desc, in_w_, in_h_, in_c_, row_px, plan ); !st.ok() )
    {
        log_.error() << "rknn: RGB888 input rejected: " << st.what() << "\n";
        return st;
    }
    candidate.fmt = RKNN_TENSOR_NHWC;
    candidate.type = RKNN_TENSOR_UINT8;
    candidate.pass_through = 0;
    candidate.w_stride = ( row_px == in_w_ ) ? 0u : static_cast<uint32_t>( row_px );
    candidate.h_stride = 0;
    candidate.size = plan.alloc_bytes;
    candidate.size_with_stride = plan.alloc_bytes;
    out_attr = candidate;
    out_in_size = plan.alloc_bytes;
    out_row_bytes = plan.stride_bytes;
    return {};
}

Status RknnEngine::finish_setup_io( rknn_tensor_attr& candidate_in_attr,
                                    const InputLayout candidate_layout,
                                    const bool keep_native_outputs,
                                    const uint32_t row_bytes )
{
    if ( const int rc = rknn_set_io_mem( ctx_, in_mems_[0], &candidate_in_attr ); rc != RKNN_SUCC )
    {
        log_.error() << "rknn_set_io_mem (input) failed\n";
        release_io();
        return sdk_status( Errc::Failed, "rknn_set_io_mem failed", rc );
    }

    std::vector<rknn_tensor_attr> bound_out_attrs;
    if ( const Status st = setup_outputs( keep_native_outputs, bound_out_attrs ); !st.ok() )
    {
        release_io();
        return st;
    }

    in_attr_ = candidate_in_attr;
    input_layout_ = candidate_layout;
    out_attrs_ = std::move( bound_out_attrs );
    in_stride_bytes_ = row_bytes;

    if ( input_layout_ == InputLayout::GenericTensor )
    {
        log_.info() << "model input: " << in_attr_.n_dims << "D " << in_attr_.size << "B " << get_type_string( in_attr_.type )
                    << " zp=" << in_attr_.zp << " scale=" << in_attr_.scale << ", outputs: " << out_attrs_.size() << "\n";
    }
    else
    {
        log_.info() << "model input: " << in_w_ << 'x' << in_h_ << ' ' << get_type_string( in_attr_.type ) << " zp=" << in_attr_.zp
                    << " scale=" << in_attr_.scale << ", outputs: " << out_attrs_.size() << "\n";
    }
    for ( size_t i = 0; i < out_attrs_.size(); ++i )
    {
        log_.info() << "  out[" << i << "]: " << out_attrs_[i].n_elems << " elems, " << get_type_string( out_attrs_[i].type ) << "\n";
    }

    return {};
}

Status RknnEngine::setup_io( const bool keep_native_outputs,
                             const int input_slots,
                             const InputLayout layout,
                             const bool require_dma32 )
{
    if ( !ctx_ )
        return make_status( Errc::Failed, "engine not initialized" );
    if ( input_slots <= 0 )
        return make_status( Errc::Invalid, "input_slots must be >= 1" );

    rknn_tensor_attr candidate_in_attr {};
    uint32_t in_size = 0;
    uint32_t row_bytes = 0;
    if ( const Status st = prepare_input_attr( candidate_in_attr, in_size, row_bytes, layout ); !st.ok() )
        return st;
    if ( const Status st = validate_output_attrs( queried_out_attrs_, keep_native_outputs, log_ ); !st.ok() )
        return st;
    release_io();

    in_mems_.assign( static_cast<size_t>( input_slots ), nullptr );
    in_dma_.reserve( static_cast<size_t>( input_slots ) );
    in_is_dma32_.assign( static_cast<size_t>( input_slots ), 0 );
    bool warned_fallback = false;
    for ( int s = 0; s < input_slots; ++s )
    {
        if ( const Status st = alloc_input_slot( s, in_size, require_dma32, warned_fallback ); !st.ok() )
        {
            release_io();
            return st;
        }
    }

    return finish_setup_io( candidate_in_attr, layout, keep_native_outputs, row_bytes );
}

Status RknnEngine::setup_io_shared( const TensorSet& shared_inputs,
                                    const bool keep_native_outputs,
                                    const InputLayout layout,
                                    const bool require_dma32 )
{
    if ( !ctx_ )
        return make_status( Errc::Failed, "engine not initialized" );
    if ( shared_inputs.n <= 0 || shared_inputs.n > TensorSet::cap )
        return make_status( Errc::Invalid, "shared_inputs count out of range" );

    rknn_tensor_attr candidate_in_attr {};
    uint32_t in_size = 0;
    uint32_t row_bytes = 0;
    if ( const Status st = prepare_input_attr( candidate_in_attr, in_size, row_bytes, layout ); !st.ok() )
        return st;

    for ( int s = 0; s < shared_inputs.n; ++s )
    {
        const TensorRef& t = shared_inputs.d[s];
        if ( const Status st = rknn_tensor::validate_shared_input_slot( t.fd, t.data, t.size, t.dma32, in_size, require_dma32 ); !st.ok() )
        {
            log_.error() << "rknn: shared input slot " << s << " rejected: " << st.what() << " (fd=" << t.fd << ", size=" << t.size
                         << ", dma32=" << ( t.dma32 ? 1 : 0 ) << ")\n";
            return st;
        }
    }

    if ( const Status st = validate_output_attrs( queried_out_attrs_, keep_native_outputs, log_ ); !st.ok() )
        return st;

    release_io();

    // Engines[1..n-1] import dma-buf fds owned by engines_[0] without taking
    // ownership of in_dma_ (release_io destroys only this context's mem handles).
    in_mems_.assign( static_cast<size_t>( shared_inputs.n ), nullptr );
    in_is_dma32_.assign( static_cast<size_t>( shared_inputs.n ), 0 );
    for ( int s = 0; s < shared_inputs.n; ++s )
    {
        const TensorRef& t = shared_inputs.d[s];
        rknn_tensor_mem* const mem = rknn_create_mem_from_fd( ctx_, t.fd, t.data, t.size, 0 );
        if ( !mem )
        {
            log_.error() << "rknn_create_mem_from_fd (shared input " << s << ") failed\n";
            release_io();
            return make_status( Errc::NoMemory, "rknn_create_mem_from_fd failed" );
        }
        in_mems_[static_cast<size_t>( s )] = mem;
        in_is_dma32_[static_cast<size_t>( s )] = t.dma32 ? 1 : 0;
    }

    return finish_setup_io( candidate_in_attr, layout, keep_native_outputs, row_bytes );
}

Status RknnEngine::alloc_input_slot( const int slot,
                                     const uint32_t in_size,
                                     const bool require_dma32,
                                     bool& warned_fallback )
{
    const size_t aligned = rknn_tensor::align_page_4k( static_cast<size_t>( in_size ) );
    if ( aligned == 0u )
        return make_status( Errc::Invalid, "input buffer size invalid" );
    void* ptr = nullptr;
    int dma_err = 0;
    const int fd = alloc_dma32_buf( aligned, ptr, dma_err );
    if ( fd >= 0 )
    {
        rknn_tensor_mem* const mem = rknn_create_mem_from_fd( ctx_, fd, ptr, in_size, 0 );
        if ( !mem )
        {
            ::munmap( ptr, aligned );
            ::close( fd );
            log_.error() << "rknn_create_mem_from_fd (input " << slot << ") failed\n";
            return make_status( Errc::NoMemory, "rknn_create_mem_from_fd failed" );
        }
        in_dma_.push_back( Dma32Buf { fd, ptr, aligned } );
        in_mems_[static_cast<size_t>( slot )] = mem;
        in_is_dma32_[static_cast<size_t>( slot )] = 1;
        return {};
    }
    if ( require_dma32 )
    {
        log_.error() << "rknn: /dev/dma_heap/system-dma32 allocation failed for slot " << slot << " (errno=" << dma_err
                     << ", require_dma32=true)\n";
        return errno_status( Errc::NoMemory, "system-dma32 allocation failed", dma_err );
    }
    if ( !warned_fallback )
    {
        warned_fallback = true;
        log_.warn() << "rknn: /dev/dma_heap/system-dma32 unavailable, falling back to rknn_create_mem\n";
    }
    rknn_tensor_mem* const mem = rknn_create_mem( ctx_, in_size );
    if ( !mem )
    {
        log_.error() << "rknn_create_mem (input " << slot << ") failed\n";
        return make_status( Errc::NoMemory, "rknn_create_mem failed" );
    }
    in_mems_[static_cast<size_t>( slot )] = mem;
    return {};
}

Status RknnEngine::bind_input_slot( int slot ) noexcept
{
    if ( !ctx_ || slot < 0 || slot >= static_cast<int>( in_mems_.size() ) || !in_mems_[slot] )
        return make_status( Errc::Invalid, "invalid input slot" );
    const int rc = rknn_set_io_mem( ctx_, in_mems_[slot], &in_attr_ );
    return rc == RKNN_SUCC ? Status {} : sdk_status( Errc::Failed, "rknn_set_io_mem failed", rc );
}

TensorRef RknnEngine::input_tensor( int slot ) const noexcept
{
    if ( slot < 0 || slot >= static_cast<int>( in_mems_.size() ) || !in_mems_[slot] )
        return {};
    const bool dma32 = static_cast<size_t>( slot ) < in_is_dma32_.size() && in_is_dma32_[static_cast<size_t>( slot )] != 0;
    return { in_mems_[slot]->fd, in_mems_[slot]->virt_addr, in_mems_[slot]->size, in_stride_bytes_, dma32 };
}

Status RknnEngine::sync_output( size_t i ) const noexcept
{
    if ( ctx_ == 0 || i >= out_mems_.size() || out_mems_[i] == nullptr )
        return make_status( Errc::Invalid, "invalid output slot" );
    const int rc = rknn_mem_sync( ctx_, out_mems_[i], RKNN_MEMORY_SYNC_FROM_DEVICE );
    if ( rc != RKNN_SUCC )
        return sdk_status( Errc::Failed, "rknn_mem_sync failed", rc );
    return {};
}

void RknnEngine::sync_input_from_device( const int slot ) const noexcept
{
    if ( !ctx_ || slot < 0 || slot >= static_cast<int>( in_mems_.size() ) || !in_mems_[static_cast<size_t>( slot )] )
        return;
    const rknn_tensor_mem* const m = in_mems_[static_cast<size_t>( slot )];
    if ( m->virt_addr == nullptr || m->size == 0 )
        return;
    if ( m->fd >= 0 )
    {
        const dma::DmaSync sync( m->fd, false );
        dma::cache_drop( m->virt_addr, m->size );
        return;
    }
    dma::cache_drop( m->virt_addr, m->size );
}

void RknnEngine::sync_input_to_device( const int slot ) const noexcept
{
    if ( !ctx_ || slot < 0 || slot >= static_cast<int>( in_mems_.size() ) || !in_mems_[static_cast<size_t>( slot )] )
        return;
    const rknn_tensor_mem* const m = in_mems_[static_cast<size_t>( slot )];
    if ( m->virt_addr == nullptr || m->size == 0 )
        return;
    if ( m->fd >= 0 )
    {
        const dma::DmaSync sync( m->fd, true );
        dma::cache_clean( m->virt_addr, m->size );
        return;
    }
    dma::cache_clean( m->virt_addr, m->size );
}

Status RknnEngine::run() const
{
    if ( !ctx_ )
        return make_status( Errc::Failed, "engine not initialized" );
    if ( in_mems_.empty() || out_mems_.empty() )
        return make_status( Errc::Failed, "engine IO not initialized" );
    const int rc = rknn_run( ctx_, nullptr );
    return rc == RKNN_SUCC ? Status {} : sdk_status( Errc::Failed, "rknn_run failed", rc );
}

Status RknnEngine::set_core_mask( const unsigned mask ) const
{
    if ( !ctx_ )
        return make_status( Errc::Failed, "engine not initialized" );

    if ( const Status st = rknn_tensor::validate_core_mask( mask ); !st.ok() )
    {
        log_.warn() << "rknn_set_core_mask: rejected mask 0x" << std::hex << mask << std::dec << " (" << st.what() << ")\n";
        return st;
    }
    if ( const int rc = rknn_set_core_mask( ctx_, static_cast<rknn_core_mask>( mask ) ); rc != RKNN_SUCC )
    {
        log_.warn() << "rknn_set_core_mask(0x" << std::hex << mask << std::dec << ") failed\n";
        return sdk_status( Errc::Failed, "rknn_set_core_mask failed", rc );
    }
    return {};
}
