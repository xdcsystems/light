#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include "core/fp16.hpp"
#include "sys/cpu_affinity.hpp"
#include "npu/reid_worker.hpp"

namespace
{
    // reid_cfg::choose_reid_core_mask() (SDK-free) returns these rknn_core_mask values as plain numbers.
    static_assert( static_cast<unsigned>( RKNN_NPU_CORE_0 ) == 1U && static_cast<unsigned>( RKNN_NPU_CORE_2 ) == 4U &&
                           static_cast<unsigned>( RKNN_NPU_CORE_0_1_2 ) == 7U,
                   "rknn_core_mask values drifted" );

    // The output types extract_embedding() converts: keep the two in step.
    bool is_supported_reid_output_type( rknn_tensor_type tp ) noexcept
    {
        switch ( tp )
        {
            case RKNN_TENSOR_FLOAT32:
            case RKNN_TENSOR_FLOAT16:
            case RKNN_TENSOR_INT8:
            case RKNN_TENSOR_UINT8:
                return true;
            default:
                return false;
        }
    }

    RknnEngine make_reid_engine( const char* model_path, int pool_size, int infer_core, const Log& log )
    {
        RknnEngine eng( model_path, log );
        const Status io_st = eng.setup_io( true, reid_cfg::kReidSlots );
        if ( !io_st.ok() )
            throw std::runtime_error( std::string( "reid: setup_io failed: " ) + io_st.what() );

        // Always one fixed core, never AUTO; where a YOLO engine may use it too, the two run() calls are serialized.
        const unsigned mask = reid_cfg::choose_reid_core_mask( pool_size, infer_core );
        const Status mask_st = eng.set_core_mask( mask );
        if ( !mask_st.ok() )
            throw std::runtime_error( std::string( "reid: set_core_mask failed: " ) + mask_st.what() );

        if ( eng.input_width() < 32 || eng.input_height() < 32 )
            throw std::runtime_error( "reid: invalid model input geometry" );

        const auto& outs = eng.output_attrs();
        if ( outs.size() != 1 || outs[0].n_elems == 0 || outs[0].n_elems > reid_cfg::kReidDimMax )
            throw std::runtime_error( "reid: unsupported output tensor count or dimension" );
        if ( !is_supported_reid_output_type( outs[0].type ) )
            throw std::runtime_error( "reid: unsupported output tensor type" );

        const int out_dim = static_cast<int>( outs[0].n_elems );
        log.info() << "reid: active (" << eng.input_width() << 'x' << eng.input_height()
                   << " -> " << out_dim << "-D, slots=" << reid_cfg::kReidSlots
                   << ", core_mask=0x" << std::hex << mask << std::dec << ")\n";
        return eng;
    }

    // engine.run(), under mx when a YOLO engine shares the NPU core (nullptr: no lock). The lock covers run() alone.
    // https://github.com/rockchip-linux/kernel/issues/329
    Status run_locked( const RknnEngine& engine, light_ai::platform::PiMutex* mx ) noexcept
    {
        if ( mx == nullptr )
            return engine.run();
        const std::lock_guard<light_ai::platform::PiMutex> lk( *mx );
        return engine.run();
    }

    void log_reid_err( const Log* log, const char* op, int slot, const Status& st, uint64_t& err_cnt ) noexcept
    {
        ++err_cnt;
        if ( log != nullptr && ( err_cnt == 1 || ( err_cnt & 63U ) == 0U ) )
            log->warn() << "reid: " << op << "(slot " << slot << ") failed: " << st << " (count=" << err_cnt << ")\n";
    }

    void update_max_ns( std::atomic<uint64_t>* max_ns, std::chrono::steady_clock::time_point t0 ) noexcept
    {
        if ( max_ns == nullptr )
            return;
        const auto ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>( std::chrono::steady_clock::now() - t0 ).count() );
        uint64_t cur = max_ns->load( std::memory_order_relaxed );
        while ( ns > cur )
        {
            if ( max_ns->compare_exchange_weak( cur, ns, std::memory_order_relaxed ) )
                break;
        }
    }

    bool extract_embedding( const rknn_tensor_attr& attr, const int8_t* raw, ReidResult& res ) noexcept
    {
        if ( !raw )
            return false;
        const int dim = static_cast<int>( attr.n_elems );
        if ( dim <= 0 || dim > reid_cfg::kReidDimMax )
            return false;

        const int zp = attr.zp;
        const float sc = attr.scale;
        switch ( attr.type )
        {
            case RKNN_TENSOR_FLOAT32:
                std::memcpy( res.feat.data(), raw, static_cast<std::size_t>( dim ) * sizeof( float ) );
                break;
            case RKNN_TENSOR_FLOAT16:
            {
                const auto* fp16 = reinterpret_cast<const uint16_t*>( raw );
                std::transform( fp16, fp16 + dim, res.feat.begin(), fp16_to_float );
                break;
            }
            case RKNN_TENSOR_INT8:
                std::transform( raw, raw + dim, res.feat.begin(), [zp, sc]( int8_t q ) {
                    return static_cast<float>( static_cast<int>( q ) - zp ) * sc;
                } );
                break;
            case RKNN_TENSOR_UINT8:
            {
                const auto* u8 = reinterpret_cast<const uint8_t*>( raw );
                std::transform( u8, u8 + dim, res.feat.begin(), [zp, sc]( uint8_t q ) {
                    return static_cast<float>( static_cast<int>( q ) - zp ) * sc;
                } );
                break;
            }
            default: return false;
        }

        res.dim = dim;
        return l2_normalize( res.feat.data(), dim );
    }

}  // namespace

bool ReidWorker::EngineRunner::operator()( const ReidJob& job, ReidResult& res ) noexcept
{
    if ( !engine )
        return false;
    const auto t0 = std::chrono::steady_clock::now();
    engine->sync_input_from_device( job.slot );  // RGA wrote the crop by DMA
    const Status bind_st = engine->bind_input_slot( job.slot );
    if ( !bind_st.ok() )
    {
        log_reid_err( log, "bind_input_slot", job.slot, bind_st, err_cnt );
        update_max_ns( max_ns, t0 );
        return false;
    }
    const Status run_st = run_locked( *engine, npu_core_mx );
    if ( !run_st.ok() )
    {
        log_reid_err( log, "rknn_run", job.slot, run_st, err_cnt );
        update_max_ns( max_ns, t0 );
        return false;
    }
    const Status sync_st = engine->sync_output( 0 );
    if ( !sync_st.ok() )
    {
        log_reid_err( log, "sync_output", job.slot, sync_st, err_cnt );
        update_max_ns( max_ns, t0 );
        return false;
    }
    const auto& outs = engine->output_attrs();
    const bool ok = !outs.empty() && extract_embedding( outs[0], engine->output_data( 0 ), res );
    update_max_ns( max_ns, t0 );
    return ok;
}

double ReidWorker::take_max_ms() noexcept
{
    const uint64_t ns = max_ns_.exchange( 0, std::memory_order_relaxed );
    return static_cast<double>( ns ) * 1e-6;
}

void ReidWorker::LittleCorePin::operator()() const noexcept
{
    if ( log == nullptr )
        return;
    // Once at the reid worker thread start (BasicReidQueue::worker_loop, before its job loop), not the frame path.
    prefault_current_thread_stack();
    // Rule 9: the CPU work here (ioctls, a 512-D L2 norm) is under 0.05 ms, so the A55 cluster keeps it off the RT
    // threads on the A76 cores; the PTHREAD_PRIO_INHERIT of the core-2 PiMutex prevents priority inversion.
    // Links: sys/cpu_affinity.hpp.
    pin_current_thread_to_little_cores( "reid worker", *log );
}

ReidWorker::ReidWorker( const char* model_path, int pool_size, int infer_core, const Log& log,
                        light_ai::platform::PiMutex* npu_core_mx )
  : engine_( make_reid_engine( model_path, pool_size, infer_core, log ) )
  , queue_( EngineRunner { &engine_, &max_ns_, npu_core_mx, &log, 0 }, LittleCorePin { &log } )
{
}
