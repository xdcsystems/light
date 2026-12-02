#include <chrono>
#include <mutex>
#include <stdexcept>
#include <string>

#include "npu/reid_embedding.hpp"
#include "npu/reid_worker.hpp"
#include "sys/cpu_affinity.hpp"

namespace
{
    // reid_cfg::choose_reid_core_mask() (SDK-free) returns these rknn_core_mask values as plain numbers.
    static_assert( static_cast<unsigned>( RKNN_NPU_CORE_0 ) == 1U && static_cast<unsigned>( RKNN_NPU_CORE_2 ) == 4U &&
                           static_cast<unsigned>( RKNN_NPU_CORE_0_1_2 ) == 7U,
                   "rknn_core_mask values drifted" );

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
        if ( !reid_npu::is_supported_reid_output_type( outs[0].type ) )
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

    void log_reid_err( const Log* log, const char* op, int slot, const Status& st, ErrorThrottle& err ) noexcept
    {
        if ( err.hit() && log != nullptr )
            log->warn() << "reid: " << op << "(slot " << slot << ") failed: " << st << " (count=" << err.count() << ")\n";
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
        log_reid_err( log, "bind_input_slot", job.slot, bind_st, err );
        update_max_ns( max_ns, t0 );
        return false;
    }
    const Status run_st = run_locked( *engine, npu_core_mx );
    if ( !run_st.ok() )
    {
        log_reid_err( log, "rknn_run", job.slot, run_st, err );
        update_max_ns( max_ns, t0 );
        return false;
    }
    const Status sync_st = engine->sync_output( 0 );
    if ( !sync_st.ok() )
    {
        log_reid_err( log, "sync_output", job.slot, sync_st, err );
        update_max_ns( max_ns, t0 );
        return false;
    }
    const auto& outs = engine->output_attrs();
    const bool ok = !outs.empty() &&
                    reid_npu::extract_rknn_reid_embedding(
                        outs[0], engine->output_data( 0 ), res.feat.data(), reid_cfg::kReidDimMax ) ==
                        reid_cfg::ReidExtractErr::Ok;
    if ( ok )
        res.dim = static_cast<int>( outs[0].n_elems );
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
  , queue_( EngineRunner { &engine_, &max_ns_, npu_core_mx, &log, ErrorThrottle {} }, LittleCorePin { &log } )
{
}
