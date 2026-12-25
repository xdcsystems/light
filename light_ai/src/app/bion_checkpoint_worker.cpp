// SPDX-License-Identifier: MIT
// src/app/bion_checkpoint_worker.cpp
#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <exception>
#include <mutex>

#include "app/bion_checkpoint_worker.hpp"
#include "sys/cpu_affinity.hpp"

namespace light_ai::app
{
    namespace
    {
        constexpr int kWorkerNiceValue = 19;
        constexpr uint64_t kNsPerSec = 1000000000uLL;

        uint64_t worker_now_mono_ns() noexcept
        {
            struct timespec ts {};
            if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 )
            {
                return 0uLL;
            }
            return static_cast<uint64_t>( ts.tv_sec ) * kNsPerSec + static_cast<uint64_t>( ts.tv_nsec );
        }
    }  // namespace

    BionCheckpointWorker::~BionCheckpointWorker() noexcept
    {
        stop();
    }

    Status BionCheckpointWorker::start( biocore::BionAbWriter& ab_writer,
                                        const BionCheckpointWorkerConfig& cfg,
                                        const Log& log ) noexcept
    {
        if ( started_.load( std::memory_order_acquire ) )
        {
            return make_status( Errc::Busy, "bion_ckpt_worker: already started" );
        }
        try
        {
            const std::size_t cap = std::max<std::size_t>( cfg.initial_buf_reserve_bytes, 65536u );
            bufs_[0].clear();
            bufs_[1].clear();
            bufs_[0].reserve( cap );
            bufs_[1].reserve( cap );
            if ( cfg.v16_wrap.enabled )
            {
                const std::size_t v16_cap = std::max<std::size_t>( cfg.v16_wrap.v16_reserve_bytes, cap );
                v16_scratch_buf_.clear();
                v16_reexport_buf_.clear();
                v16_scratch_buf_.reserve( v16_cap );
                v16_reexport_buf_.reserve( v16_cap );
            }
        }
        catch ( const std::exception& )
        {
            return make_status( Errc::NoMemory, "bion_ckpt_worker: failed to reserve checkpoint buffers" );
        }

        ab_writer_ = &ab_writer;
        cfg_ = cfg;
        log_ = &log;
        stage_idx_ = 0u;
        write_idx_ = 1u;
        pending_idx_ = 0u;
        staging_ = false;
        writing_ = false;
        has_pending_ = false;
        stop_requested_ = false;
        last_sync_status_ = {};

        active_slot_.store( static_cast<uint8_t>( ab_writer.active_slot() ), std::memory_order_release );
        active_generation_id_.store( ab_writer.active_generation_id(), std::memory_order_release );
        last_written_gen_.store( ab_writer.active_generation_id(), std::memory_order_release );
        completed_.store( 0uLL, std::memory_order_release );
        failed_.store( 0uLL, std::memory_order_release );
        export_failed_.store( 0uLL, std::memory_order_release );
        export_failed_logged_.store( 0uLL, std::memory_order_release );
        last_export_fail_gen_.store( 0uLL, std::memory_order_release );
        last_export_fail_kind_.store( 0u, std::memory_order_release );
        last_export_fail_code_.store( 0u, std::memory_order_release );
        has_pending_export_log_ = false;
        ready_for_writes_.store( ab_writer.ready_for_writes(), std::memory_order_release );
        busy_.store( false, std::memory_order_release );
        last_fail_mono_ns_.store( 0uLL, std::memory_order_release );

        started_.store( true, std::memory_order_release );
        try
        {
            worker_.start( [this]() noexcept { worker_main(); } );
        }
        catch ( const std::exception& )
        {
            started_.store( false, std::memory_order_release );
            ab_writer_ = nullptr;
            return make_status( Errc::Failed, "bion_ckpt_worker: failed to spawn worker thread" );
        }
        return {};
    }

    void BionCheckpointWorker::stop() noexcept
    {
        if ( !started_.load( std::memory_order_acquire ) )
        {
            return;
        }
        {
            const std::lock_guard<platform::PiMutex> lk( mu_ );
            stop_requested_ = true;
        }
        cv_.notify_one();
        worker_.join();
        started_.store( false, std::memory_order_release );
        ab_writer_ = nullptr;
    }

    std::vector<uint8_t>* BionCheckpointWorker::try_acquire_stage_buffer() noexcept
    {
        if ( !started_.load( std::memory_order_acquire ) )
        {
            return nullptr;
        }
        if ( !mu_.try_lock() )
        {
            return nullptr;
        }
        if ( stop_requested_ || staging_ || has_pending_ )
        {
            mu_.unlock();
            return nullptr;
        }
        const uint8_t chosen = writing_ ? static_cast<uint8_t>( 1u - write_idx_ ) : 0u;
        stage_idx_ = chosen;
        staging_ = true;
        mu_.unlock();
        return &bufs_[chosen];
    }

    void BionCheckpointWorker::publish_staged( const BionCheckpointRequestMeta& meta ) noexcept
    {
        {
            const std::lock_guard<platform::PiMutex> lk( mu_ );
            if ( !staging_ )
            {
                return;
            }
            staging_ = false;
            pending_idx_ = stage_idx_;
            pending_meta_ = meta;
            has_pending_ = true;
            busy_.store( true, std::memory_order_release );
        }
        cv_.notify_one();
    }

    void BionCheckpointWorker::cancel_staging() noexcept
    {
        bool notify = false;
        {
            const std::lock_guard<platform::PiMutex> lk( mu_ );
            if ( staging_ )
            {
                staging_ = false;
                notify = true;
            }
        }
        if ( notify )
        {
            idle_cv_.notify_all();
        }
    }

    void BionCheckpointWorker::record_export_failure( const BionCheckpointKind kind,
                                                      const uint64_t generation_id,
                                                      const Errc code ) noexcept
    {
        last_export_fail_kind_.store( static_cast<uint8_t>( kind ), std::memory_order_relaxed );
        last_export_fail_gen_.store( generation_id, std::memory_order_relaxed );
        last_export_fail_code_.store( static_cast<uint8_t>( code ), std::memory_order_relaxed );
        export_failed_.fetch_add( 1uLL, std::memory_order_release );
        if ( mu_.try_lock() )
        {
            has_pending_export_log_ = true;
            mu_.unlock();
            cv_.notify_one();
        }
    }

    std::size_t BionCheckpointWorker::stage_buffer_capacity( const std::size_t slot ) const noexcept
    {
        if ( slot >= bufs_.size() )
        {
            return 0u;
        }
        const std::lock_guard<platform::PiMutex> lk( mu_ );
        return bufs_[slot].capacity();
    }

    const uint8_t* BionCheckpointWorker::stage_buffer_data( const std::size_t slot ) const noexcept
    {
        if ( slot >= bufs_.size() )
        {
            return nullptr;
        }
        const std::lock_guard<platform::PiMutex> lk( mu_ );
        return bufs_[slot].data();
    }

    void BionCheckpointWorker::wait_idle() noexcept
    {
        if ( !started_.load( std::memory_order_acquire ) )
        {
            return;
        }
        std::unique_lock<platform::PiMutex> lk( mu_ );
        while ( writing_ || has_pending_ )
        {
            idle_cv_.wait( lk );
        }
    }

    Status BionCheckpointWorker::submit_and_wait( const BionCheckpointRequestMeta& meta,
                                                  std::vector<uint8_t>& in_buf ) noexcept
    {
        if ( !started_.load( std::memory_order_acquire ) )
        {
            return make_status( Errc::Failed, "bion_ckpt_worker: not started" );
        }
        {
            std::unique_lock<platform::PiMutex> lk( mu_ );
            while ( writing_ || has_pending_ || staging_ )
            {
                idle_cv_.wait( lk );
            }
            if ( stop_requested_ )
            {
                return make_status( Errc::Failed, "bion_ckpt_worker: stopping" );
            }
            const uint8_t idx = 0u;
            bufs_[idx].swap( in_buf );
            pending_idx_ = idx;
            pending_meta_ = meta;
            has_pending_ = true;
            busy_.store( true, std::memory_order_release );
        }
        cv_.notify_one();

        Status out_st {};
        {
            std::unique_lock<platform::PiMutex> lk( mu_ );
            while ( writing_ || has_pending_ )
            {
                idle_cv_.wait( lk );
            }
            out_st = last_sync_status_;
            in_buf.swap( bufs_[0] );
        }
        return out_st;
    }

    bool BionCheckpointWorker::retry_due( const uint64_t now_mono_ns ) const noexcept
    {
        const uint64_t prev_fail = last_fail_mono_ns_.load( std::memory_order_acquire );
        if ( prev_fail == 0uLL )
        {
            return true;
        }
        if ( now_mono_ns < prev_fail )
        {
            return false;
        }
        return ( now_mono_ns - prev_fail ) >= cfg_.retry_min_interval_ns;
    }

    void BionCheckpointWorker::apply_low_priority() const noexcept
    {
        if ( !cfg_.lower_thread_priority )
        {
            return;
        }
        if ( log_ != nullptr )
        {
            pin_current_thread_to_little_cores( "bion-ckpt", *log_ );
        }
        static_cast<void>( ::setpriority( PRIO_PROCESS, 0u, kWorkerNiceValue ) );
    }

    Status BionCheckpointWorker::rewrap_to_v16_if_needed( const std::vector<uint8_t>& v15_buf,
                                                          const uint8_t*& out_ptr,
                                                          std::size_t& out_len ) noexcept
    {
        out_ptr = v15_buf.data();
        out_len = v15_buf.size();
        if ( !cfg_.v16_wrap.enabled || cfg_.v16_wrap.tier1_raw_sections == nullptr )
        {
            return {};
        }
        const auto& secs = *cfg_.v16_wrap.tier1_raw_sections;
        bion::Tier1SectionBlobs blobs {};
        blobs.csr_data = secs[0].empty() ? nullptr : secs[0].data();
        blobs.csr_bytes = secs[0].size();
        blobs.adex_data = secs[1].empty() ? nullptr : secs[1].data();
        blobs.adex_bytes = secs[1].size();
        blobs.shadow_data = secs[2].empty() ? nullptr : secs[2].data();
        blobs.shadow_bytes = secs[2].size();
        const Status rw_st = bion::rewrap_v15_to_v16_preserving_flags_noalloc(
            v15_buf.data(), v15_buf.size(), blobs, cfg_.v16_wrap.tier1_section_flags,
            v16_scratch_buf_, v16_reexport_buf_ );
        if ( !rw_st.ok() )
        {
            return rw_st;
        }
        out_ptr = v16_reexport_buf_.data();
        out_len = v16_reexport_buf_.size();
        return {};
    }

    Status BionCheckpointWorker::execute_write_locked_slot( const std::size_t idx,
                                                            biocore::BionSlotId& out_slot ) noexcept
    {
        out_slot = biocore::BionSlotId::None;
        const uint8_t* write_ptr = nullptr;
        std::size_t write_len = 0u;
        const Status rw_st = rewrap_to_v16_if_needed( bufs_[idx], write_ptr, write_len );
        if ( !rw_st.ok() )
        {
            return rw_st;
        }
        if ( cfg_.write_fn != nullptr )
        {
            return cfg_.write_fn( write_ptr, write_len, out_slot, cfg_.write_ctx );
        }
        if ( ab_writer_ == nullptr || !ab_writer_->ready_for_writes() )
        {
            return make_status( Errc::Failed, "bion_ckpt_worker: ab_writer not ready" );
        }
        return ab_writer_->write_next_slot( write_ptr, write_len, out_slot );
    }

    void BionCheckpointWorker::log_write_outcome( const BionCheckpointRequestMeta& meta,
                                                  const Status& wr_st,
                                                  const biocore::BionSlotId written_slot ) const noexcept
    {
        if ( log_ == nullptr )
        {
            return;
        }
        try
        {
            if ( !wr_st.ok() )
            {
                log_->warn() << "bio: async .bion checkpoint failed (gen=" << meta.generation_id
                             << ", kind=" << static_cast<unsigned>( meta.kind ) << "): " << wr_st << '\n';
                return;
            }
            const unsigned ver = cfg_.v16_wrap.enabled ? 16u : 15u;
            log_->info() << "bio: checkpointed .bion v" << ver << " generation " << meta.generation_id
                         << " to slot " << static_cast<unsigned>( written_slot ) << '\n';
        }
        catch ( const std::exception& )
        {
        }
    }

    void BionCheckpointWorker::record_write_outcome( const BionCheckpointRequestMeta& meta,
                                                     const Status& wr_st,
                                                     const biocore::BionSlotId written_slot ) noexcept
    {
        if ( wr_st.ok() )
        {
            active_slot_.store( static_cast<uint8_t>( written_slot ), std::memory_order_release );
            active_generation_id_.store( meta.generation_id, std::memory_order_release );
            last_written_gen_.store( meta.generation_id, std::memory_order_release );
            last_fail_mono_ns_.store( 0uLL, std::memory_order_release );
            completed_.fetch_add( 1uLL, std::memory_order_release );
        }
        if ( !wr_st.ok() )
        {
            last_fail_mono_ns_.store( worker_now_mono_ns(), std::memory_order_release );
            failed_.fetch_add( 1uLL, std::memory_order_release );
        }
        log_write_outcome( meta, wr_st, written_slot );
        if ( cfg_.done_fn != nullptr )
        {
            cfg_.done_fn( meta, wr_st, written_slot, cfg_.done_ctx );
        }
    }

    void BionCheckpointWorker::log_pending_export_failures() noexcept
    {
        const uint64_t total = export_failed_.load( std::memory_order_acquire );
        const uint64_t prev = export_failed_logged_.load( std::memory_order_relaxed );
        if ( total <= prev )
        {
            return;
        }
        export_failed_logged_.store( total, std::memory_order_relaxed );
        if ( log_ == nullptr )
        {
            return;
        }
        const uint64_t gen_id = last_export_fail_gen_.load( std::memory_order_relaxed );
        const uint8_t kind_raw = last_export_fail_kind_.load( std::memory_order_relaxed );
        const uint8_t code_raw = last_export_fail_code_.load( std::memory_order_relaxed );
        const char* const kind_s =
            ( kind_raw == static_cast<uint8_t>( BionCheckpointKind::Emergency ) ) ? "emergency" : "periodic";
        try
        {
            log_->warn() << "bio_runtime: async " << kind_s << " .bion export failed (gen=" << gen_id
                         << " code=" << static_cast<unsigned>( code_raw ) << " total_failures=" << total << ")\n";
        }
        catch ( const std::exception& )
        {
            // Non-fatal off-RT logging failure.
        }
    }

    void BionCheckpointWorker::worker_main() noexcept
    {
        apply_low_priority();
        bool keep_running = true;
        while ( keep_running )
        {
            uint8_t idx = 0u;
            BionCheckpointRequestMeta meta {};
            bool do_write = false;
            bool do_export_log = false;
            {
                std::unique_lock<platform::PiMutex> lk( mu_ );
                while ( !has_pending_ && !has_pending_export_log_ && !stop_requested_ )
                {
                    cv_.wait( lk );
                }
                if ( has_pending_export_log_ )
                {
                    has_pending_export_log_ = false;
                    do_export_log = true;
                }
                if ( has_pending_ )
                {
                    idx = pending_idx_;
                    meta = pending_meta_;
                    has_pending_ = false;
                    write_idx_ = idx;
                    writing_ = true;
                    do_write = true;
                }
                if ( !do_write && !do_export_log && stop_requested_ )
                {
                    keep_running = false;
                    continue;
                }
            }

            if ( do_export_log )
            {
                log_pending_export_failures();
            }
            if ( !do_write )
            {
                continue;
            }

            biocore::BionSlotId written_slot = biocore::BionSlotId::None;
            const Status wr_st = execute_write_locked_slot( idx, written_slot );
            record_write_outcome( meta, wr_st, written_slot );
            log_pending_export_failures();

            bool notify_idle = false;
            {
                const std::lock_guard<platform::PiMutex> lk( mu_ );
                last_sync_status_ = wr_st;
                writing_ = false;
                if ( !has_pending_ )
                {
                    busy_.store( false, std::memory_order_release );
                    notify_idle = true;
                }
            }
            if ( notify_idle )
            {
                idle_cv_.notify_all();
            }
        }
    }
}  // namespace light_ai::app
