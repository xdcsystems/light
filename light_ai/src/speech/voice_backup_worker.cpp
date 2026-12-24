// SPDX-License-Identifier: MIT
// src/speech/voice_backup_worker.cpp
// Low-priority non-RT worker thread for paired eMMC backup (.bion + episodic.db) in light-ai-voice.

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
    return out;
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
        ipc::CmdConsolidateEpisodes cmd {};
        int64_t epoch_sec = 0;
        {
            std::unique_lock<platform::PiMutex> lk( mu_ );
            cv_.wait( lk, [this]() { return stop_requested_ || has_pending_; } );
            if ( stop_requested_ )
            {
                keep_running = false;
                continue;
            }
            cmd = pending_cmd_;
            epoch_sec = pending_epoch_sec_;
            has_pending_ = false;
        }
        run_one( cmd, epoch_sec );
    }
    store_.close();
}

}  // namespace light_ai::speech
