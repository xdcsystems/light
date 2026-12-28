// SPDX-License-Identifier: MIT
// src/speech/voice_backup_worker.cpp
// Low-priority non-RT worker thread for paired eMMC backup (.bion + episodic.db) in light-ai-voice.

#include <array>
#include <cerrno>
#include <exception>
#include <mutex>
#include <sys/resource.h>

#include "speech/voice_backup_worker.hpp"
#include "sys/cpu_affinity.hpp"

namespace light_ai::speech
{
namespace
{

constexpr int kBackupWorkerNice = 19;

void log_info_safe( const Log* const log, const char* const msg ) noexcept
{
    if ( log == nullptr )
    {
        return;
    }
    try
    {
        log->info() << msg << '\n';
    }
    catch ( const std::exception& )
    {
        // Logging failure must not escape noexcept worker path.
    }
}

void log_warn_status_safe( const Log* const log,
                           const char* const prefix,
                           const uint64_t gen_id,
                           const Status& st ) noexcept
{
    if ( log == nullptr )
    {
        return;
    }
    try
    {
        log->warn() << prefix << gen_id << " failed: " << st << '\n';
    }
    catch ( const std::exception& )
    {
        // Logging failure must not escape noexcept worker path.
    }
}

void log_complete_safe( const Log* const log, const EmmcBackupResult& res ) noexcept
{
    if ( log == nullptr )
    {
        return;
    }
    try
    {
        log->info() << "light-ai-voice: paired eMMC backup complete gen=" << res.bion_generation_id
                    << " dir=" << res.final_dir << " pruned=" << res.pruned_count << '\n';
    }
    catch ( const std::exception& )
    {
        // Logging failure must not escape noexcept worker path.
    }
}

}  // namespace

VoiceBackupWorker::~VoiceBackupWorker() noexcept
{
    stop();
}

Status VoiceBackupWorker::start( const VoiceBackupWorkerConfig& cfg, const Log& log ) noexcept
{
    std::unique_lock<platform::PiMutex> lk( mu_ );
    if ( started_ )
    {
        return make_status( Errc::Busy, "voice_backup_worker_already_started" );
    }
    try
    {
        cfg_ = cfg;
    }
    catch ( const std::exception& )
    {
        return make_status( Errc::NoMemory, "voice_backup_worker_cfg_alloc_failed" );
    }
    log_ = &log;
    stop_requested_ = false;
    has_pending_ = false;
    pending_cmd_ = {};
    pending_epoch_sec_ = 0;
    remap_queue_ = {};
    remap_queue_count_ = 0u;
    remap_stalled_ = false;
    remap_ack_queue_ = {};
    remap_ack_count_ = 0u;
    remap_overflows_.store( 0u, std::memory_order_relaxed );
    remap_resync_needed_.store( false, std::memory_order_release );
    started_ = true;
    lk.unlock();

    try
    {
        worker_.start( [this]() { worker_main(); } );
    }
    catch ( const std::exception& )
    {
        const std::unique_lock<platform::PiMutex> roll( mu_ );
        started_ = false;
        stop_requested_ = true;
        log_ = nullptr;
        return make_status( Errc::Failed, "voice_backup_worker_thread_start_failed" );
    }
    return Status {};
}

void VoiceBackupWorker::stop() noexcept
{
    {
        const std::unique_lock<platform::PiMutex> lk( mu_ );
        if ( !started_ )
        {
            return;
        }
        stop_requested_ = true;
    }
    cv_.notify_all();
    worker_.join();
    const std::unique_lock<platform::PiMutex> lk( mu_ );
    started_ = false;
    has_pending_ = false;
    remap_queue_count_ = 0u;
    remap_ack_count_ = 0u;
    log_ = nullptr;
}

bool VoiceBackupWorker::submit( const ipc::CmdConsolidateEpisodes& cmd, const int64_t epoch_sec ) noexcept
{
    std::unique_lock<platform::PiMutex> lk( mu_ );
    if ( !started_ || stop_requested_ )
    {
        return false;
    }
    if ( has_pending_ )
    {
        coalesced_.fetch_add( 1u, std::memory_order_relaxed );
    }
    pending_cmd_ = cmd;
    pending_epoch_sec_ = epoch_sec;
    has_pending_ = true;
    remap_stalled_ = false;
    submitted_.fetch_add( 1u, std::memory_order_relaxed );
    lk.unlock();
    cv_.notify_one();
    return true;
}

VoiceBackupWorkerStats VoiceBackupWorker::stats() const noexcept
{
    VoiceBackupWorkerStats out {};
    out.submitted = submitted_.load( std::memory_order_relaxed );
    out.coalesced = coalesced_.load( std::memory_order_relaxed );
    out.completed = completed_.load( std::memory_order_acquire );
    out.failed = failed_.load( std::memory_order_relaxed );
    out.last_completed_gen = last_completed_gen_.load( std::memory_order_relaxed );
    out.remap_submitted = remap_submitted_.load( std::memory_order_relaxed );
    out.remap_coalesced = remap_coalesced_.load( std::memory_order_relaxed );
    out.remap_completed = remap_completed_.load( std::memory_order_acquire );
    out.remap_failed = remap_failed_.load( std::memory_order_relaxed );
    out.remap_overflows = remap_overflows_.load( std::memory_order_relaxed );
    out.last_remapped_gen = last_remapped_gen_.load( std::memory_order_relaxed );
    out.remap_resync_needed = remap_resync_needed_.load( std::memory_order_acquire );
    return out;
}

bool VoiceBackupWorker::submit_remap( const ipc::MemoryRemapMailbox& batch ) noexcept
{
    if ( batch.bion_generation_id == 0uLL || batch.entry_count > ipc::kMemoryRemapMaxEntries )
    {
        return false;
    }
    std::unique_lock<platform::PiMutex> lk( mu_ );
    if ( !started_ || stop_requested_ )
    {
        return false;
    }
    remap_stalled_ = false;
    for ( size_t i = 0u; i < remap_queue_count_; ++i )
    {
        if ( remap_queue_[i].bion_generation_id == batch.bion_generation_id )
        {
            remap_queue_[i] = batch;
            remap_coalesced_.fetch_add( 1u, std::memory_order_relaxed );
            remap_submitted_.fetch_add( 1u, std::memory_order_relaxed );
            lk.unlock();
            cv_.notify_one();
            return true;
        }
    }
    if ( remap_queue_count_ >= kVoiceBackupRemapQueueCapacity )
    {
        lk.unlock();
        cv_.notify_one();
        remap_overflows_.fetch_add( 1u, std::memory_order_relaxed );
        remap_resync_needed_.store( true, std::memory_order_release );
        return false;
    }
    size_t insert_pos = remap_queue_count_;
    while ( insert_pos > 0u && remap_queue_[insert_pos - 1u].bion_generation_id > batch.bion_generation_id )
    {
        remap_queue_[insert_pos] = remap_queue_[insert_pos - 1u];
        --insert_pos;
    }
    remap_queue_[insert_pos] = batch;
    ++remap_queue_count_;
    remap_submitted_.fetch_add( 1u, std::memory_order_relaxed );
    lk.unlock();
    cv_.notify_one();
    return true;
}

bool VoiceBackupWorker::take_completed_remap_ack( uint64_t& out_gen_id, uint32_t& out_status_code ) noexcept
{
    const std::unique_lock<platform::PiMutex> lk( mu_ );
    if ( remap_ack_count_ == 0u )
    {
        return false;
    }
    out_gen_id = remap_ack_queue_[0].gen_id;
    out_status_code = remap_ack_queue_[0].status_code;
    for ( size_t i = 1u; i < remap_ack_count_; ++i )
    {
        remap_ack_queue_[i - 1u] = remap_ack_queue_[i];
    }
    --remap_ack_count_;
    remap_ack_queue_[remap_ack_count_] = VoiceRemapAckEntry {};
    return true;
}

void VoiceBackupWorker::remove_remap_locked( const uint64_t gen_id ) noexcept
{
    size_t kept = 0u;
    for ( size_t i = 0u; i < remap_queue_count_; ++i )
    {
        if ( remap_queue_[i].bion_generation_id == gen_id )
        {
            continue;
        }
        if ( kept != i )
        {
            remap_queue_[kept] = remap_queue_[i];
        }
        ++kept;
    }
    remap_queue_count_ = kept;
}

void VoiceBackupWorker::push_remap_ack_locked( const uint64_t gen_id, const uint32_t status_code ) noexcept
{
    if ( remap_ack_count_ >= kVoiceBackupRemapQueueCapacity )
    {
        for ( size_t i = 1u; i < remap_ack_count_; ++i )
        {
            remap_ack_queue_[i - 1u] = remap_ack_queue_[i];
        }
        --remap_ack_count_;
        remap_resync_needed_.store( true, std::memory_order_release );
    }
    remap_ack_queue_[remap_ack_count_] = VoiceRemapAckEntry { gen_id, status_code };
    ++remap_ack_count_;
}

bool VoiceBackupWorker::running() const noexcept
{
    const std::unique_lock<platform::PiMutex> lk( mu_ );
    return started_ && !stop_requested_;
}

void VoiceBackupWorker::apply_low_priority() const noexcept
{
    if ( !cfg_.lower_thread_priority )
    {
        return;
    }
    if ( log_ != nullptr )
    {
        pin_current_thread_to_little_cores( "voice-backup", *log_ );
    }
    if ( ::setpriority( PRIO_PROCESS, 0u, kBackupWorkerNice ) != 0 )
    {
        const int err = errno;
        if ( log_ != nullptr )
        {
            try
            {
                log_->debug() << "light-ai-voice: backup worker setpriority(19) skipped errno=" << err << '\n';
            }
            catch ( const std::exception& )
            {
                // Ignore logging errors on best-effort priority drop.
            }
        }
    }
}

bool VoiceBackupWorker::open_worker_store() noexcept
{
    if ( store_.is_open() )
    {
        return true;
    }
    if ( cfg_.episodic_db_path.empty() )
    {
        return false;
    }
    SqliteConfig scfg {};
    scfg.db_path = cfg_.episodic_db_path.c_str();
    scfg.busy_timeout_ms = cfg_.busy_timeout_ms;
    const Status st = store_.open( scfg );
    if ( !st.ok() )
    {
        log_warn_status_safe( log_, "light-ai-voice: backup worker SQLite open gen=", 0uLL, st );
        return false;
    }
    log_info_safe( log_, "light-ai-voice: backup worker opened independent SQLite WAL store" );
    return true;
}

void VoiceBackupWorker::run_one( const ipc::CmdConsolidateEpisodes& cmd, const int64_t epoch_sec ) noexcept
{
    if ( cfg_.bion_state_dir.empty() || cfg_.emmc_backup_dir.empty() )
    {
        failed_.fetch_add( 1u, std::memory_order_relaxed );
        return;
    }
    if ( cfg_.run_fn == nullptr && !open_worker_store() )
    {
        failed_.fetch_add( 1u, std::memory_order_relaxed );
        return;
    }
    EmmcBackupResult res {};
    const Status st =
        ( cfg_.run_fn != nullptr )
            ? cfg_.run_fn( cmd,
                           cfg_.bion_state_dir,
                           cfg_.emmc_backup_dir,
                           epoch_sec,
                           cfg_.enforce_used_limit_75pct,
                           store_,
                           res,
                           cfg_.run_ctx )
            : execute_consolidate_backup_cmd( cmd,
                                              cfg_.bion_state_dir,
                                              cfg_.emmc_backup_dir,
                                              epoch_sec,
                                              cfg_.enforce_used_limit_75pct,
                                              store_,
                                              res,
                                              cfg_.max_retained_backups );
    if ( st.ok() )
    {
        last_completed_gen_.store( res.bion_generation_id, std::memory_order_relaxed );
        completed_.fetch_add( 1u, std::memory_order_release );
        log_complete_safe( log_, res );
        return;
    }
    failed_.fetch_add( 1u, std::memory_order_relaxed );
    log_warn_status_safe( log_, "light-ai-voice: paired eMMC backup gen=", cmd.bion_generation_id, st );
}

void VoiceBackupWorker::finish_remap( const uint64_t gen_id, const Status& st ) noexcept
{
    // A permanently invalid batch G (Errc::Invalid) cannot succeed on retry: it is dropped with
    // ack status=1 and remap_resync_needed_=true while later queued G+1 may still proceed so the
    // worker does not deadlock waiting for an unrecoverable batch; full resync reconciles the gap.
    const bool rejected = st.code() == Errc::Invalid;
    {
        const std::unique_lock<platform::PiMutex> lk( mu_ );
        if ( st.ok() || rejected )
        {
            remove_remap_locked( gen_id );
            push_remap_ack_locked( gen_id, st.ok() ? 0u : 1u );
        }
        else
        {
            remap_stalled_ = true;
        }
    }
    if ( st.ok() )
    {
        uint64_t prev_gen = last_remapped_gen_.load( std::memory_order_relaxed );
        bool updated = false;
        while ( !updated && prev_gen < gen_id )
        {
            updated = last_remapped_gen_.compare_exchange_weak(
                prev_gen, gen_id, std::memory_order_relaxed, std::memory_order_relaxed );
        }
        remap_completed_.fetch_add( 1u, std::memory_order_release );
        return;
    }
    if ( rejected )
    {
        remap_resync_needed_.store( true, std::memory_order_release );
    }
    remap_failed_.fetch_add( 1u, std::memory_order_relaxed );
    log_warn_status_safe( log_, "light-ai-voice: Tier-1 remap batch gen=", gen_id, st );
}

void VoiceBackupWorker::run_one_remap( const ipc::MemoryRemapMailbox& batch ) noexcept
{
    if ( !open_worker_store() )
    {
        finish_remap( batch.bion_generation_id, make_status( Errc::Failed, "voice_backup_worker_store_unavailable" ) );
        return;
    }
    std::array<Tier1RemapPair, ipc::kMemoryRemapMaxEntries> pairs {};
    const size_t count = static_cast<size_t>( batch.entry_count );
    for ( size_t i = 0u; i < count; ++i )
    {
        pairs[i].old_attr_id = batch.entries[i].old_attr_id;
        pairs[i].new_attr_id = batch.entries[i].new_attr_id;
    }
    bool applied = false;
    finish_remap( batch.bion_generation_id,
                  store_.apply_tier1_remap_batch( batch.bion_generation_id, pairs.data(), count, applied ) );
}

void VoiceBackupWorker::worker_main() noexcept
{
    apply_low_priority();
    if ( cfg_.run_fn == nullptr && !cfg_.episodic_db_path.empty() )
    {
        (void)open_worker_store();
    }
    bool keep_running = true;
    while ( keep_running )
    {
        bool do_backup = false;
        bool do_remap = false;
        ipc::CmdConsolidateEpisodes cmd {};
        int64_t epoch_sec = 0;
        ipc::MemoryRemapMailbox remap_batch {};
        {
            std::unique_lock<platform::PiMutex> lk( mu_ );
            cv_.wait( lk, [this]() { return stop_requested_ || has_pending_ || remap_ready_locked(); } );
            if ( stop_requested_ )
            {
                keep_running = false;
                continue;
            }
            if ( remap_ready_locked() )
            {
                remap_batch = remap_queue_[0];
                do_remap = true;
            }
            if ( !do_remap && has_pending_ )
            {
                cmd = pending_cmd_;
                epoch_sec = pending_epoch_sec_;
                has_pending_ = false;
                do_backup = true;
            }
        }
        if ( do_remap )
        {
            run_one_remap( remap_batch );
            continue;
        }
        if ( do_backup )
        {
            run_one( cmd, epoch_sec );
        }
    }
    store_.close();
}

}  // namespace light_ai::speech
