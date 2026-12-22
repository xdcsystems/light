// SPDX-License-Identifier: MIT
// src/app/bio_runtime_stage.cpp
// BioEngine A76 RT runtime stage: startup Recovery Ladder, POSIX SHM ABI v3 telemetry writer,
// SCHED_FIFO | SCHED_RESET_ON_FORK A76 execution loop, and deterministic shutdown checkpoint.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "app/bio_runtime_stage.hpp"
#include "sys/cpu_affinity.hpp"

namespace light_ai::app
{
    namespace
    {
        constexpr std::size_t kTelemetryShmBytes = sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> );
        constexpr std::size_t kExportReserveBytes = 256u * 1024u;
        constexpr uint64_t kNsPerMs = 1000000uLL;
        constexpr uint64_t kNsPerSec = 1000000000uLL;
        constexpr uint64_t kMaxSleepChunkMs = 20uLL;

        uint64_t now_mono_ns() noexcept
        {
            struct timespec ts {};
            if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 )
                return 0uLL;
            return static_cast<uint64_t>( ts.tv_sec ) * kNsPerSec + static_cast<uint64_t>( ts.tv_nsec );
        }

        uint64_t now_utc_ns() noexcept
        {
            struct timespec ts {};
            if ( ::clock_gettime( CLOCK_REALTIME, &ts ) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 )
                return 0uLL;
            return static_cast<uint64_t>( ts.tv_sec ) * kNsPerSec + static_cast<uint64_t>( ts.tv_nsec );
        }

        void sleep_monotonic_ns( const uint64_t duration_ns ) noexcept
        {
            if ( duration_ns == 0uLL )
                return;
            struct timespec req {};
            req.tv_sec = static_cast<time_t>( duration_ns / kNsPerSec );
            req.tv_nsec = static_cast<long>( duration_ns % kNsPerSec );
            struct timespec rem {};
            while ( ::clock_nanosleep( CLOCK_MONOTONIC, 0, &req, &rem ) == EINTR )
                req = rem;
        }

        biocore::BionAbConfig make_ab_config( const BioConfig& cfg )
        {
            biocore::BionAbConfig ab {};
            ab.state_dir = cfg.state_dir;
            ab.emmc_backup_dir = cfg.emmc_backup_dir;
            ab.seed_genome_path = cfg.seed_genome_path;
            ab.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
            ab.min_free_margin_bytes = biocore::kBionMinFreeMarginBytes;
            return ab;
        }

        bool is_valid_shm_name( const std::string& name ) noexcept
        {
            if ( name.size() < 2u || name[0] != '/' )
                return false;
            return name.find( '/', 1u ) == std::string::npos;
        }

        uint32_t clamp_u32( const uint64_t v ) noexcept
        {
            const uint64_t hi = static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
            return static_cast<uint32_t>( std::min( v, hi ) );
        }

        float finite_or_zero( const double v ) noexcept
        {
            const float f = static_cast<float>( v );
            return std::isfinite( f ) ? f : 0.0f;
        }

        float run_engine_tick( biocore::BioEngine& engine,
                               const biocore::FastStepConfig& step_cfg,
                               const biocore::SensorySpikeBatch& empty_spikes,
                               std::atomic<uint64_t>& ticks_completed,
                               std::atomic<bool>& faulted ) noexcept
        {
            float step_wall_ms = 0.0f;
            if ( !engine.faulted() )
            {
                biocore::FastStepMetrics metrics {};
                const Status st = engine.step_fused( step_cfg, empty_spikes, metrics );
                step_wall_ms = metrics.wall_time_ms;
                if ( st.ok() )
                    ticks_completed.fetch_add( 1uLL, std::memory_order_release );
            }
            if ( engine.faulted() )
                faulted.store( true, std::memory_order_release );
            return step_wall_ms;
        }

        void sleep_tick_remainder( const uint64_t tick_start_ns,
                                   const uint64_t tick_done_ns,
                                   const uint64_t period_ns,
                                   const std::atomic<bool>& local_stop,
                                   const StopFlag& stop ) noexcept
        {
            const uint64_t elapsed_ns = ( tick_done_ns >= tick_start_ns ) ? ( tick_done_ns - tick_start_ns ) : 0uLL;
            uint64_t rem_ns = ( period_ns > elapsed_ns ) ? ( period_ns - elapsed_ns ) : 0uLL;
            const uint64_t chunk_ns = kMaxSleepChunkMs * kNsPerMs;
            while ( rem_ns > 0uLL && !local_stop.load( std::memory_order_acquire ) && !stop.requested() )
            {
                const uint64_t nap_ns = std::min( rem_ns, chunk_ns );
                sleep_monotonic_ns( nap_ns );
                rem_ns -= nap_ns;
            }
        }
    }  // namespace

    BioRuntimeStage::BioRuntimeStage( const BioConfig& cfg, const StopFlag& stop, const Log& log )
      : cfg_( cfg ), stop_( stop ), log_( log ), ab_writer_( make_ab_config( cfg ) )
    {
    }

    BioRuntimeStage::~BioRuntimeStage()
    {
        static_cast<void>( shutdown() );
    }

    bool BioRuntimeStage::stop_requested() const noexcept
    {
        return local_stop_.load( std::memory_order_acquire ) || stop_.requested();
    }

    Status BioRuntimeStage::open_telemetry_shm() noexcept
    {
        if ( !is_valid_shm_name( cfg_.shm_name ) )
            return make_status( Errc::Invalid, "bio_runtime: invalid POSIX SHM name" );
        const int fd = ::shm_open( cfg_.shm_name.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0640 );
        if ( fd < 0 )
            return errno_status( Errc::Failed, "bio_runtime: shm_open failed", errno );
        const int flags = ::fcntl( fd, F_GETFD );
        if ( flags >= 0 )
            static_cast<void>( ::fcntl( fd, F_SETFD, flags | FD_CLOEXEC ) );
        struct stat st {};
        const int fstat_rc = ::fstat( fd, &st );
        if ( fstat_rc != 0 || !S_ISREG( st.st_mode ) )
        {
            const int err = ( fstat_rc != 0 ) ? errno : EINVAL;
            ::close( fd );
            if ( cfg_.unlink_shm_on_exit )
                static_cast<void>( ::shm_unlink( cfg_.shm_name.c_str() ) );
            return errno_status( Errc::Failed, "bio_runtime: SHM fstat regular-file check failed", err );
        }
        if ( ::ftruncate( fd, static_cast<off_t>( kTelemetryShmBytes ) ) != 0 )
        {
            const int err = errno;
            ::close( fd );
            if ( cfg_.unlink_shm_on_exit )
                static_cast<void>( ::shm_unlink( cfg_.shm_name.c_str() ) );
            return errno_status( Errc::Failed, "bio_runtime: ftruncate telemetry SHM failed", err );
        }
        void* const ptr = ::mmap( nullptr, kTelemetryShmBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0 );
        const int mmap_err = errno;
        ::close( fd );
        if ( ptr == reinterpret_cast<void*>( -1 ) || ptr == nullptr )
        {
            if ( cfg_.unlink_shm_on_exit )
                static_cast<void>( ::shm_unlink( cfg_.shm_name.c_str() ) );
            return errno_status( Errc::NoMemory, "bio_runtime: mmap telemetry SHM failed", mmap_err );
        }
        shm_map_ = ptr;
        shm_bytes_ = kTelemetryShmBytes;
        return {};
    }

    void BioRuntimeStage::close_telemetry_shm() noexcept
    {
        if ( shm_map_ != nullptr )
        {
            static_cast<void>( ::munmap( shm_map_, shm_bytes_ ) );
            shm_map_ = nullptr;
            shm_bytes_ = 0u;
        }
        if ( cfg_.unlink_shm_on_exit && is_valid_shm_name( cfg_.shm_name ) )
            static_cast<void>( ::shm_unlink( cfg_.shm_name.c_str() ) );
    }

    Status BioRuntimeStage::init_backend_and_engine()
    {
        biocore::BionRecoveryResult rec {};
        const Status rec_st = ab_writer_.recover_latest( rec );
        if ( rec_st.ok() )
        {
            const Status imp_st = backend_.import_bion_v15( rec.bytes.data(), rec.bytes.size() );
            if ( !imp_st.ok() )
                return imp_st;
            log_.info() << "bio: recovered .bion generation " << rec.generation_id << " from " << rec.loaded_path << '\n';
        }
        if ( !rec_st.ok() )
        {
            if ( rec_st.code() != Errc::Absent )
                return rec_st;
            biocore::BioBackendInitConfig bcfg {};
            bcfg.active_neurons = static_cast<uint16_t>( cfg_.neurons );
            bcfg.active_compartments = static_cast<uint16_t>( cfg_.neurons * cfg_.comps_per_neuron );
            bcfg.active_synapses = static_cast<uint16_t>( cfg_.synapses );
            const Status init_st = backend_.init( bcfg );
            if ( !init_st.ok() )
                return init_st;
            const Status arm_st = ab_writer_.arm_fresh_state();
            if ( !arm_st.ok() )
                return arm_st;
            log_.info() << "bio: armed fresh state_dir=" << cfg_.state_dir << " neurons=" << bcfg.active_neurons << '\n';
        }
        const uint16_t cpn = std::max<uint16_t>( 1u, backend_.comps_per_neuron() );
        const uint16_t cap_by_comps = static_cast<uint16_t>( biocore::kBioEngineWorstComps / cpn );
        const uint16_t max_n = std::min<uint16_t>( biocore::kBioEngineWorstNeurons, cap_by_comps );
        const uint16_t max_c = static_cast<uint16_t>( max_n * cpn );
        const uint16_t max_s = biocore::kBioEngineWorstSynapses;
        return engine_.init( backend_, max_n, max_c, max_s );
    }

    Status BioRuntimeStage::init()
    {
        if ( !cfg_.enabled )
            return {};
        if ( initialized_ )
            return make_status( Errc::Busy, "bio_runtime: already initialized" );
        if ( cfg_.state_dir.empty() || cfg_.state_dir.size() > 1007u )
            return make_status( Errc::Invalid, "bio_runtime: invalid state_dir length" );
        std::error_code ec;
        std::filesystem::create_directories( cfg_.state_dir, ec );
        if ( ec )
            return errno_status( Errc::Failed, "bio_runtime: failed to create state_dir", ec.value() );
        const Status shm_st = open_telemetry_shm();
        if ( !shm_st.ok() )
            return shm_st;
        try
        {
            bion_export_buf_.reserve( kExportReserveBytes );
            const Status eng_st = init_backend_and_engine();
            if ( !eng_st.ok() )
            {
                close_telemetry_shm();
                return eng_st;
            }
        }
        catch ( const std::exception& )
        {
            close_telemetry_shm();
            throw;
        }
        initialized_ = true;
        shutdown_done_ = false;
        faulted_.store( engine_.faulted(), std::memory_order_release );
        emergency_ckpt_req_.store( false, std::memory_order_release );
        emergency_ckpt_ack_.store( false, std::memory_order_release );
        local_stop_.store( false, std::memory_order_release );
        publish_snapshot( now_mono_ns(), 0uLL, 0.0f );
        return {};
    }

    Status BioRuntimeStage::start()
    {
        if ( !cfg_.enabled )
            return {};
        if ( !initialized_ )
            return make_status( Errc::Failed, "bio_runtime: start() called before init()" );
        if ( running_.load( std::memory_order_acquire ) )
            return make_status( Errc::Busy, "bio_runtime: already running" );
        local_stop_.store( false, std::memory_order_release );
        running_.store( true, std::memory_order_release );
        try
        {
            rt_thread_.start( [this]() noexcept { run_rt_loop(); } );
        }
        catch ( const std::exception& )
        {
            running_.store( false, std::memory_order_release );
            throw;
        }
        return {};
    }

    void BioRuntimeStage::note_vision_frame( const uint64_t capture_mono_ns,
                                             const uint32_t dropped_frames,
                                             const uint32_t stale_frames,
                                             const float vision_to_brain_p99_ms,
                                             const uint32_t foa_clamp_events,
                                             const float vision_fps ) noexcept
    {
        if ( !cfg_.enabled )
            return;
        uint64_t effective_capture_ns = capture_mono_ns;
        if ( capture_mono_ns > 0uLL && capture_mono_ns < last_vision_capture_ns_ )
        {
            ++local_stale_frames_;
            effective_capture_ns = last_vision_capture_ns_;
        }
        if ( capture_mono_ns >= last_vision_capture_ns_ )
            last_vision_capture_ns_ = capture_mono_ns;
        VisionTelemetryInput in {};
        in.dropped_frames = dropped_frames;
        in.stale_frames = stale_frames + local_stale_frames_;
        in.vision_to_brain_p99_ms = std::isfinite( vision_to_brain_p99_ms ) ? vision_to_brain_p99_ms : 0.0f;
        in.foa_clamp_events = foa_clamp_events;
        in.vision_fps = std::isfinite( vision_fps ) ? vision_fps : 0.0f;
        in.capture_mono_ns = effective_capture_ns;
        ipc::seqlock_write( vision_box_, in );
    }

    void BioRuntimeStage::publish_snapshot( const uint64_t mono_ns,
                                            const uint64_t brain_inject_ns,
                                            const float step_wall_ms ) noexcept
    {
        if ( shm_map_ == nullptr )
            return;
        ipc::TelemetrySnapshotShm snap {};
        snap.abi_magic = ipc::kTelemetryMagic;
        snap.abi_version = ipc::kTelemetryAbiVersion;
        snap.ts_mono_ns = mono_ns;

        const biocore::NeuromodulatorState mods = backend_.neuromodulators();
        snap.da_level = finite_or_zero( mods.da );
        snap.sht_level = finite_or_zero( mods.sht );
        snap.ne_level = finite_or_zero( mods.ne );
        snap.ach_level = finite_or_zero( mods.ach );
        snap.adenosine_level = finite_or_zero( mods.adenosine );
        snap.melatonin_level = finite_or_zero( mods.melatonin );

        const biocore::BioEngineCounts counts = engine_.active_counts();
        snap.bio_phase = static_cast<uint8_t>( engine_.phase() );
        snap.active_neurons = counts.neurons;
        snap.active_compartments = counts.comps;
        snap.active_synapses = counts.active_synapses;
        snap.w_hot_bytes = clamp_u32( engine_.last_w_hot_bytes() );
        snap.gpu_wall_ms = std::isfinite( step_wall_ms ) ? step_wall_ms : 0.0f;
        snap.biocore_time_scale = engine_.faulted() ? 0.0f : 1.0f;
        snap.bion_generation_id = ab_writer_.active_generation_id();

        const biocore::BioInvariantTelemetry inv = engine_.last_invariant_telemetry();
        snap.inv_flags = inv.flags;
        snap.inv_fault_count = inv.fault_count;
        snap.inv_first_fault_comp = inv.first_fault_compartment;
        snap.inv_max_abs_vm = inv.max_abs_vm;
        snap.inv_max_abs_dv_dt = inv.max_abs_dv_dt;
        snap.inv_min_ion_conc = inv.min_ion_conc;

        snap.bion_active_slot = static_cast<uint8_t>( ab_writer_.active_slot() );

        VisionTelemetryInput vis {};
        if ( ipc::seqlock_read( vision_box_, vis ) )
        {
            snap.vision_fps = vis.vision_fps;
            snap.vision_dropped_frames = vis.dropped_frames;
            snap.vision_stale_frames = vis.stale_frames;
            snap.vision_to_brain_p99_ms = vis.vision_to_brain_p99_ms;
            snap.foa_clamp_events = vis.foa_clamp_events;
            snap.vision_capture_mono_ns = vis.capture_mono_ns;
            snap.vision_brain_inject_mono_ns = ( vis.capture_mono_ns > 0uLL ) ? std::max( brain_inject_ns, vis.capture_mono_ns ) : 0uLL;
        }

        snap.ext_flags = ipc::kTelemExtInvariants | ipc::kTelemExtBionSlot | ipc::kTelemExtVision;
        auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm_map_ );
        ipc::seqlock_write( *box, snap );
        snapshots_published_.fetch_add( 1uLL, std::memory_order_release );
    }

    void BioRuntimeStage::run_rt_loop() noexcept
    {
        prefault_current_thread_stack( kRtStackPrefaultBytes );
        pin_current_thread_rt( "bio_engine", cfg_.cpu, cfg_.rt_prio, log_ );

        const uint64_t period_ns = static_cast<uint64_t>( std::max( 1, cfg_.step_ms ) ) * kNsPerMs;
        const biocore::FastStepConfig step_cfg {};
        const biocore::SensorySpikeBatch empty_spikes {};
        uint64_t last_seen_capture_ns = 0uLL;
        uint64_t last_inject_ns = 0uLL;

        while ( !stop_requested() )
        {
            const uint64_t tick_start_ns = now_mono_ns();
            const float step_wall_ms = run_engine_tick( engine_, step_cfg, empty_spikes, ticks_completed_, faulted_ );
            if ( emergency_ckpt_req_.exchange( false, std::memory_order_acq_rel ) && write_final_checkpoint().ok() )
                emergency_ckpt_ack_.store( true, std::memory_order_release );
            const uint64_t tick_done_ns = now_mono_ns();
            VisionTelemetryInput vis {};
            if ( ipc::seqlock_read( vision_box_, vis ) && vis.capture_mono_ns > last_seen_capture_ns )
            {
                last_seen_capture_ns = vis.capture_mono_ns;
                last_inject_ns = std::max( tick_done_ns, vis.capture_mono_ns );
            }
            last_inject_ns_ = last_inject_ns;
            last_step_wall_ms_ = step_wall_ms;
            publish_snapshot( tick_done_ns, last_inject_ns, step_wall_ms );

            sleep_tick_remainder( tick_start_ns, tick_done_ns, period_ns, local_stop_, stop_ );
        }
        running_.store( false, std::memory_order_release );
    }

    Status BioRuntimeStage::write_final_checkpoint() noexcept
    {
        if ( engine_.faulted() || !ab_writer_.ready_for_writes() )
            return {};
        const uint64_t next_gen = ab_writer_.active_generation_id() + 1uLL;
        biocore::BionSlotId written_slot = biocore::BionSlotId::None;
        try
        {
            const Status exp_st = backend_.export_bion_v15( next_gen, now_utc_ns(), bion_export_buf_ );
            if ( !exp_st.ok() )
                return exp_st;
            const Status wr_st = ab_writer_.write_next_slot( bion_export_buf_.data(), bion_export_buf_.size(), written_slot );
            if ( !wr_st.ok() )
                return wr_st;
        }
        catch ( const std::exception& )
        {
            return make_status( Errc::NoMemory, "bio_runtime: exception during final .bion export" );
        }
        publish_snapshot( now_mono_ns(), last_inject_ns_, last_step_wall_ms_ );
        try
        {
            log_.info() << "bio: checkpointed .bion generation " << next_gen << " to slot "
                        << static_cast<unsigned>( written_slot ) << '\n';
        }
        catch ( const std::exception& )
        {
        }
        return {};
    }

    Status BioRuntimeStage::shutdown() noexcept
    {
        if ( !cfg_.enabled || !initialized_ || shutdown_done_ )
            return {};
        shutdown_done_ = true;

        // 1. Stop RT bio loop before draining post-mortem or writing final .bion checkpoint.
        local_stop_.store( true, std::memory_order_release );
        rt_thread_.join();
        running_.store( false, std::memory_order_release );

        // 2. Drain any staged quarantined post-mortem snapshot off the RT path.
        Status final_st {};
        if ( engine_.postmortem_slot_state() == biocore::kPmSlotReady )
        {
            std::string pm_path;
            const Status pm_st = engine_.drain_postmortem( cfg_.state_dir, pm_path );
            if ( pm_st.ok() )
            {
                try
                {
                    last_pm_path_ = pm_path;
                    log_.warn() << "bio: drained quarantined post-mortem to " << last_pm_path_ << '\n';
                }
                catch ( const std::exception& )
                {
                }
            }
            if ( !pm_st.ok() && final_st.ok() )
                final_st = pm_st;
        }

        // 3. Write final atomic .bion A/B checkpoint (skipped if engine is faulted).
        const Status ckpt_st = write_final_checkpoint();
        if ( !ckpt_st.ok() && final_st.ok() )
            final_st = ckpt_st;

        // 4. Close telemetry SHM after final snapshot publish.
        close_telemetry_shm();
        initialized_ = false;
        return final_st;
    }
}  // namespace light_ai::app
