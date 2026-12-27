// SPDX-License-Identifier: MIT
// include/speech/voice_backup_worker.hpp
// Low-priority non-RT worker thread for paired eMMC backup (.bion + episodic.db) in light-ai-voice.
// Owns its own independent SqliteWalStore connection; never shares handles with the voice loop thread.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "platform/joining_thread.hpp"
#include "platform/pi_mutex.hpp"
#include "speech/emmc_backup.hpp"
#include "speech/sqlite_wal_store.hpp"

namespace light_ai::speech
{

using VoiceBackupRunFn = Status ( * )( const ipc::CmdConsolidateEpisodes& cmd,
                                       const std::string& bion_state_dir,
                                       const std::string& emmc_backup_dir,
                                       int64_t epoch_sec,
                                       bool enforce_used_limit_75pct,
                                       SqliteWalStore& episodic_store,
                                       EmmcBackupResult& out_result,
                                       void* user_ctx ) noexcept;

struct VoiceBackupWorkerConfig
{
    std::string bion_state_dir;
    std::string emmc_backup_dir;
    std::string episodic_db_path;
    int busy_timeout_ms = 2000;
    uint32_t max_retained_backups = kEmmcDefaultMaxRetainedBackups;
    bool enforce_used_limit_75pct = true;
    bool lower_thread_priority = true;
    VoiceBackupRunFn run_fn = nullptr;
    void* run_ctx = nullptr;
};

inline constexpr size_t kVoiceBackupRemapQueueCapacity = 8u;

struct VoiceRemapAckEntry
{
    uint64_t gen_id = 0u;
    uint32_t status_code = 0u;
};

struct VoiceBackupWorkerStats
{
    uint64_t submitted = 0u;
    uint64_t coalesced = 0u;
    uint64_t completed = 0u;
    uint64_t failed = 0u;
    uint64_t last_completed_gen = 0u;
    uint64_t remap_submitted = 0u;
    uint64_t remap_coalesced = 0u;
    uint64_t remap_completed = 0u;
    uint64_t remap_failed = 0u;
    uint64_t remap_overflows = 0u;
    uint64_t last_remapped_gen = 0u;
    bool remap_resync_needed = false;
};

class VoiceBackupWorker : private NonMovable<VoiceBackupWorker>
{
  public:
    VoiceBackupWorker() noexcept = default;
    ~VoiceBackupWorker() noexcept;

    // Copies config once at startup and spawns the low-priority non-RT worker thread.
    // The worker opens and closes its own independent SqliteWalStore on its own thread.
    Status start( const VoiceBackupWorkerConfig& cfg, const Log& log ) noexcept;

    // Idempotent shutdown: signals stop, wakes worker, and joins cleanly before returning.
    void stop() noexcept;

    // Bounded O(1) zero-heap submission from the voice loop (PiMutex held only for 32-byte copy, never I/O).
    // Coalesces rapid triggers to latest cmd. Returns true if queued, false if not running or stopping.
    bool submit( const ipc::CmdConsolidateEpisodes& cmd, int64_t epoch_sec ) noexcept;

    // Bounded zero-heap submission of a Tier-1 remap batch into an ascending bion_generation_id FIFO queue.
    // Coalesces only duplicates of the same bion_generation_id; on overflow sets remap_resync_needed and returns false.
    // A batch that failed for a passing reason stays first in the queue, unacknowledged, and is tried again with the
    // next submission: a later generation is never applied over a missing one.
    bool submit_remap( const ipc::MemoryRemapMailbox& batch ) noexcept;

    // Consumes the oldest completed remap ack {gen_id, status_code} in FIFO order so the voice loop can ack CoreIpcShm.
    bool take_completed_remap_ack( uint64_t& out_gen_id, uint32_t& out_status_code ) noexcept;

    bool remap_resync_needed() const noexcept { return remap_resync_needed_.load( std::memory_order_acquire ); }
    void clear_remap_resync_needed() noexcept { remap_resync_needed_.store( false, std::memory_order_release ); }

    VoiceBackupWorkerStats stats() const noexcept;
    bool running() const noexcept;

  private:
    void worker_main() noexcept;
    void apply_low_priority() const noexcept;
    bool open_worker_store() noexcept;
    void run_one( const ipc::CmdConsolidateEpisodes& cmd, int64_t epoch_sec ) noexcept;
    void run_one_remap( const ipc::MemoryRemapMailbox& batch ) noexcept;
    bool remap_ready_locked() const noexcept { return remap_queue_count_ > 0u && !remap_stalled_; }
    void remove_remap_locked( uint64_t gen_id ) noexcept;
    void finish_remap( uint64_t gen_id, const Status& st ) noexcept;
    void push_remap_ack_locked( uint64_t gen_id, uint32_t status_code ) noexcept;

  private:
    const Log* log_ = nullptr;
    VoiceBackupWorkerConfig cfg_ {};
    SqliteWalStore store_;
    mutable platform::PiMutex mu_;
    platform::PiCondVar cv_;
    bool started_ = false;
    bool stop_requested_ = false;
    bool has_pending_ = false;
    ipc::CmdConsolidateEpisodes pending_cmd_ {};
    int64_t pending_epoch_sec_ = 0;
    std::array<ipc::MemoryRemapMailbox, kVoiceBackupRemapQueueCapacity> remap_queue_ {};
    size_t remap_queue_count_ = 0u;
    bool remap_stalled_ = false;  // the first batch failed; wait for the next submission before trying again
    std::array<VoiceRemapAckEntry, kVoiceBackupRemapQueueCapacity> remap_ack_queue_ {};
    size_t remap_ack_count_ = 0u;
    std::atomic<uint64_t> submitted_ { 0u };
    std::atomic<uint64_t> coalesced_ { 0u };
    std::atomic<uint64_t> completed_ { 0u };
    std::atomic<uint64_t> failed_ { 0u };
    std::atomic<uint64_t> last_completed_gen_ { 0u };
    std::atomic<uint64_t> remap_submitted_ { 0u };
    std::atomic<uint64_t> remap_coalesced_ { 0u };
    std::atomic<uint64_t> remap_completed_ { 0u };
    std::atomic<uint64_t> remap_failed_ { 0u };
    std::atomic<uint64_t> remap_overflows_ { 0u };
    std::atomic<uint64_t> last_remapped_gen_ { 0u };
    std::atomic<bool> remap_resync_needed_ { false };
    JoiningThread worker_;
};

}  // namespace light_ai::speech
