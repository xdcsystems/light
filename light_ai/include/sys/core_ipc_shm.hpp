// SPDX-License-Identifier: MIT
// include/sys/core_ipc_shm.hpp
// Cross-process POSIX SHM host/client wrapper for ipc::CoreIpcShm (40 KiB, ABI v3).
// Enforces cache-line write ownership: CoreIpcShmHost writes ONLY CL2 (light_ai),
// CoreIpcShmClient writes ONLY CL1 (light-ai-voice), zero post-init heap allocations.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "platform/unique_fd.hpp"

class Log;

namespace light_ai::sys
{
    inline constexpr const char* kDefaultCoreIpcShmName = "/light_ai_core_ipc_v1";

    bool is_valid_posix_shm_name( std::string_view name ) noexcept;

    // Safe POSIX SHM create-or-open helper: creates with O_CREAT|O_EXCL|O_NOFOLLOW and holds
    // an exclusive non-blocking flock(2) on out_fd for the lifetime of the mapping. On EEXIST,
    // verifies S_ISREG, non-world-writable, and euid ownership; if unlocked and size mismatches,
    // unlinks the stale segment, logs one warning (when log != nullptr), and recreates it.
    Status open_or_create_shm_rw( const std::string& shm_name,
                                  std::size_t expected_bytes,
                                  uint32_t mode,
                                  void*& out_ptr,
                                  platform::UniqueFd& out_fd,
                                  bool& out_created,
                                  const Log* log = nullptr ) noexcept;
    void close_shm_mapping( void*& ptr,
                            std::size_t& bytes,
                            platform::UniqueFd& fd,
                            const std::string& shm_name,
                            bool unlink_on_exit ) noexcept;

    class CoreIpcShmHost : private NonMovable<CoreIpcShmHost>
    {
    public:
        CoreIpcShmHost() noexcept = default;
        ~CoreIpcShmHost();

        // Creates/opens and maps the 40 KiB CoreIpcShm segment, initializes CL0 + rings if uninitialized,
        // bumps core_epoch, and records core_pid.
        Status open( const std::string& shm_name, bool unlink_on_exit, const Log* log = nullptr ) noexcept;
        void close() noexcept;

        // Writes ONLY CL2 (light-ai-core cache line) with release ordering and acks voice_epoch.
        void publish_core_state( uint64_t mono_ns,
                                 uint32_t bio_phase,
                                 uint32_t circadian_phase,
                                 uint32_t thermal_level ) noexcept;

        // Enqueues a ThermalPolicyUpdate message into the lock-free core_to_voice ring.
        bool push_thermal_policy( const ipc::ThermalPolicyUpdate& upd ) noexcept;

        // Enqueues a CmdConsolidateEpisodes message into the lock-free core_to_voice ring.
        bool push_consolidate_episodes( const ipc::CmdConsolidateEpisodes& cmd ) noexcept;

        // Enqueues a CuratorDirectivePayload message into the lock-free core_to_voice ring.
        bool push_curator_directive( const ipc::CuratorDirectivePayload& dir ) noexcept;

        // Publishes a versioned Tier 1 remap batch via SeqlockBox + CL2 generation/seq + MemoryRemapReady event.
        Status publish_remap_batch( uint64_t mono_ns,
                                    uint64_t bion_generation_id,
                                    const ipc::MemoryRemapEntry* entries,
                                    uint32_t count ) noexcept;

        // True when light-ai-voice has published a fresh heartbeat within max_stale_ns.
        bool is_voice_alive( uint64_t mono_ns, uint64_t max_stale_ns ) const noexcept;

        // Acquire-loads CL1 fields owned by light-ai-voice.
        void read_voice_state( uint32_t& out_dialog_fsm,
                               uint32_t& out_curiosity_enabled,
                               uint32_t& out_curiosity_facts_today,
                               uint32_t& out_barge_in_seq,
                               uint32_t& out_kws_wake_seq ) const noexcept;

        // Acquire-loads voice remap ack fields from CL1.
        void read_remap_ack( uint64_t& out_acked_gen_id, uint64_t& out_ack_epoch ) const noexcept;

        // True when core has published a remap generation that voice has not acknowledged for core_epoch.
        bool needs_remap_resync() const noexcept;

        bool is_open() const noexcept { return shm_ != nullptr; }
        ipc::CoreIpcShm* shm() noexcept { return shm_; }
        const ipc::CoreIpcShm* shm() const noexcept { return shm_; }

    private:
        std::string shm_name_ {};
        ipc::CoreIpcShm* shm_ = nullptr;
        platform::UniqueFd shm_fd_ {};
        bool unlink_on_exit_ = false;
    };

    class CoreIpcShmClient : private NonMovable<CoreIpcShmClient>
    {
    public:
        CoreIpcShmClient() noexcept = default;
        ~CoreIpcShmClient();

        // Non-fatal attach (no O_CREAT): returns false if segment is absent or ABI-mismatched.
        bool try_attach( const std::string& shm_name ) noexcept;
        void detach() noexcept;

        // Periodically verifies the backing POSIX SHM inode matches our mapping.
        // If light_ai restarted (unlinked/recreated SHM), detaches and re-attaches automatically.
        bool verify_or_reattach( uint64_t mono_ns ) noexcept;

        // Writes ONLY CL1 (light-ai-voice cache line) with release ordering and acks core_epoch.
        void publish_voice_state( uint64_t mono_ns,
                                  uint32_t dialog_fsm,
                                  bool barge_in_event,
                                  bool kws_wake_event ) noexcept;

        // Acquire-loads CL2 state, drains ThermalPolicyUpdate messages from core_to_voice,
        // resets cached policy on core_epoch change, and applies fail-closed thermal gating.
        void poll_core_state( uint32_t& out_bio_phase,
                              uint32_t& out_thermal_level,
                              bool& out_pause_curiosity,
                              bool& out_pause_voice ) noexcept;

        // Polls MemoryRemapMailbox via seqlock_read, verifies CRC32C, detects core_epoch resync,
        // and idempotently ignores stale/duplicate bion_generation_id without mutating out_batch.
        bool try_poll_remap_batch( ipc::MemoryRemapMailbox& out_batch, bool& out_resync_needed ) noexcept;

        // Returns true and consumes the latest CmdConsolidateEpisodes received by poll_core_state().
        bool take_consolidate_episodes( ipc::CmdConsolidateEpisodes& out ) noexcept;

        // Returns true and consumes the latest CuratorDirectivePayload received by poll_core_state().
        bool take_curator_directive( ipc::CuratorDirectivePayload& out ) noexcept;

        // Records remap ack in CL1 and pushes VoiceToCoreType::RemapAck into voice_to_core ring.
        Status ack_remap_batch( uint64_t mono_ns, uint64_t acked_gen_id, uint32_t status_code ) noexcept;

        // Non-blocking push of EventSocialReward into voice_to_core ring.
        bool push_social_reward( const ipc::EventSocialReward& ev ) noexcept;

        bool is_attached() const noexcept { return shm_ != nullptr; }
        ipc::CoreIpcShm* shm() noexcept { return shm_; }
        const ipc::CoreIpcShm* shm() const noexcept { return shm_; }

    private:
        std::string shm_name_ {};
        ipc::CoreIpcShm* shm_ = nullptr;
        uint64_t shm_dev_ = 0uLL;
        uint64_t shm_ino_ = 0uLL;
        uint64_t last_inode_check_ns_ = 0uLL;
        uint32_t last_core_epoch_ = 0u;
        uint64_t last_applied_bion_gen_id_ = 0uLL;
        uint64_t last_seen_core_epoch_ = 0uLL;
        bool last_pause_curiosity_ = false;
        bool last_pause_voice_ = false;
        bool have_policy_update_ = false;
        ipc::CmdConsolidateEpisodes pending_consolidate_ {};
        bool has_pending_consolidate_ = false;
        ipc::CuratorDirectivePayload pending_curator_directive_ {};
        bool has_pending_curator_directive_ = false;
    };
}  // namespace light_ai::sys
