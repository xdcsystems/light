// SPDX-License-Identifier: MIT
// include/app/bion_checkpoint_worker.hpp
// Dedicated non-RT background worker owning BionAbWriter exclusively after init().
// Performs optional v16 rewrapping, disk write, fdatasync, atomic rename, and directory fsync
// off the 20 ms RT bio loop. Follows VoiceBackupWorker pattern (PiMutex + PiCondVar +
// JoiningThread + swappable write hook for deterministic unit tests).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "biocore/bion_ab_writer.hpp"
#include "core/bion_format_v16.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "platform/joining_thread.hpp"
#include "platform/pi_mutex.hpp"

namespace light_ai::app
{
    enum class BionCheckpointKind : uint8_t
    {
        Periodic = 0,
        Emergency = 1,
        Final = 2,
    };

    // Swappable write callback for unit tests (e.g., inject 500 ms disk latency or write failure).
    using BionSlotWriteFn = Status ( * )( const uint8_t* data,
                                           std::size_t len,
                                           biocore::BionSlotId& out_slot,
                                           void* user_ctx ) noexcept;

    struct BionCheckpointRequestMeta
    {
        uint64_t generation_id = 0uLL;
        uint64_t request_seq = 0uLL;
        uint64_t capture_mono_ns = 0uLL;
        uint64_t remap_prep_seq = 0uLL;
        BionCheckpointKind kind = BionCheckpointKind::Periodic;
        bool run_emmc_backup = false;
    };

    // Invoked ONLY on the background worker thread after each write attempt completes.
    using BionCheckpointDoneFn = void ( * )( const BionCheckpointRequestMeta& meta,
                                             const Status& write_status,
                                             biocore::BionSlotId written_slot,
                                             void* user_ctx ) noexcept;

    // Immutable v16 tier-1 raw section references (owned by BioRuntimeStage, constant after init()).
    struct BionV16WrapSpec
    {
        bool enabled = false;
        const std::array<std::vector<uint8_t>, 3>* tier1_raw_sections = nullptr;
        std::array<uint32_t, 3> tier1_section_flags {};
        std::size_t v16_reserve_bytes = 0u;
    };

    struct BionCheckpointWorkerConfig
    {
        std::size_t initial_buf_reserve_bytes = 256u * 1024u;
        uint64_t retry_min_interval_ns = 500000000uLL;  // 500 ms rate-limited retry
        bool lower_thread_priority = true;
        BionV16WrapSpec v16_wrap {};
        BionSlotWriteFn write_fn = nullptr;
        void* write_ctx = nullptr;
        BionCheckpointDoneFn done_fn = nullptr;
        void* done_ctx = nullptr;
    };

    class BionCheckpointWorker : private NonMovable<BionCheckpointWorker>
    {
    public:
        BionCheckpointWorker() noexcept = default;
        ~BionCheckpointWorker() noexcept;

        // Takes exclusive post-init ownership of ab_writer. Pre-allocates both RT capture buffers
        // and (if v16 enabled) worker-side v16 rewrap scratch/output buffers.
        Status start( biocore::BionAbWriter& ab_writer,
                      const BionCheckpointWorkerConfig& cfg,
                      const Log& log ) noexcept;

        // Idempotent shutdown: waits for in-flight write, stops & joins background thread.
        void stop() noexcept;

        // Non-blocking, zero-alloc, zero-wait RT handoff:
        // - Returns nullptr if mutex is briefly contended or a pending/staging slot is occupied.
        // - Otherwise returns a pre-allocated buffer owned by the RT thread until publish_staged()
        //   or cancel_staging().
        std::vector<uint8_t>* try_acquire_stage_buffer() noexcept;
        void publish_staged( const BionCheckpointRequestMeta& meta ) noexcept;
        void cancel_staging() noexcept;
        // Lock-free / try-lock RT notification of an export error so the worker logs it off the RT thread.
        void record_export_failure( BionCheckpointKind kind, uint64_t generation_id, Errc code ) noexcept;

        // Blocks until no write is pending or in flight (call from shutdown() after RT thread stops).
        void wait_idle() noexcept;

        // Synchronous write through the worker thread (only when RT thread is stopped, e.g. shutdown).
        // Moves bytes from in_buf into an idle slot, wakes worker, waits for completion, and returns
        // the disk write status.
        Status submit_and_wait( const BionCheckpointRequestMeta& meta,
                                std::vector<uint8_t>& in_buf ) noexcept;

        // Thread-safe atomic getters for RT telemetry & control thread.
        biocore::BionSlotId active_slot() const noexcept
        {
            return static_cast<biocore::BionSlotId>( active_slot_.load( std::memory_order_acquire ) );
        }
        uint64_t active_generation_id() const noexcept
        {
            return active_generation_id_.load( std::memory_order_acquire );
        }
        uint64_t last_written_generation_id() const noexcept
        {
            return last_written_gen_.load( std::memory_order_acquire );
        }
        uint64_t completed_count() const noexcept
        {
            return completed_.load( std::memory_order_acquire );
        }
        uint64_t failed_count() const noexcept
        {
            return failed_.load( std::memory_order_acquire );
        }
        uint64_t export_failed_count() const noexcept
        {
            return export_failed_.load( std::memory_order_acquire );
        }
        std::size_t stage_buffer_capacity( std::size_t slot ) const noexcept;
        const uint8_t* stage_buffer_data( std::size_t slot ) const noexcept;
        bool ready_for_writes() const noexcept
        {
            return ready_for_writes_.load( std::memory_order_acquire );
        }
        bool is_busy() const noexcept
        {
            return busy_.load( std::memory_order_acquire );
        }
        bool retry_due( uint64_t now_mono_ns ) const noexcept;

    private:
        void worker_main() noexcept;
        void apply_low_priority() const noexcept;
        Status execute_write_locked_slot( std::size_t idx, biocore::BionSlotId& out_slot ) noexcept;
        Status rewrap_to_v16_if_needed( const std::vector<uint8_t>& v15_buf,
                                        const uint8_t*& out_ptr,
                                        std::size_t& out_len ) noexcept;
        void record_write_outcome( const BionCheckpointRequestMeta& meta,
                                   const Status& wr_st,
                                   biocore::BionSlotId written_slot ) noexcept;
        void log_write_outcome( const BionCheckpointRequestMeta& meta,
                                const Status& wr_st,
                                biocore::BionSlotId written_slot ) const noexcept;
        void log_pending_export_failures() noexcept;

        biocore::BionAbWriter* ab_writer_ = nullptr;
        BionCheckpointWorkerConfig cfg_ {};
        const Log* log_ = nullptr;

        std::array<std::vector<uint8_t>, 2> bufs_ {};
        std::vector<uint8_t> v16_scratch_buf_ {};
        std::vector<uint8_t> v16_reexport_buf_ {};
        uint8_t stage_idx_ = 0u;
        uint8_t write_idx_ = 1u;
        uint8_t pending_idx_ = 0u;
        bool staging_ = false;
        bool writing_ = false;
        bool has_pending_ = false;
        bool has_pending_export_log_ = false;
        BionCheckpointRequestMeta pending_meta_ {};
        Status last_sync_status_ {};

        mutable platform::PiMutex mu_ {};
        platform::PiCondVar cv_ {};
        platform::PiCondVar idle_cv_ {};
        std::atomic<bool> started_ { false };
        bool stop_requested_ = false;
        JoiningThread worker_ {};

        std::atomic<uint8_t> active_slot_ { 0u };
        std::atomic<uint64_t> active_generation_id_ { 0uLL };
        std::atomic<uint64_t> last_written_gen_ { 0uLL };
        std::atomic<uint64_t> completed_ { 0uLL };
        std::atomic<uint64_t> failed_ { 0uLL };
        std::atomic<uint64_t> export_failed_ { 0uLL };
        std::atomic<uint64_t> export_failed_logged_ { 0uLL };
        std::atomic<uint64_t> last_export_fail_gen_ { 0uLL };
        std::atomic<uint8_t> last_export_fail_kind_ { 0u };
        std::atomic<uint8_t> last_export_fail_code_ { 0u };
        std::atomic<bool> ready_for_writes_ { false };
        std::atomic<bool> busy_ { false };
        std::atomic<uint64_t> last_fail_mono_ns_ { 0uLL };
    };
}  // namespace light_ai::app
