// SPDX-License-Identifier: MIT
// modules/telemetry/shm_reader.hpp
// Strict O_RDONLY + mmap(PROT_READ) reader for 4 KiB TelemetrySnapshotShm SeqlockBox.
#pragma once

#include <sys/types.h>

#include <cstdint>
#include <string>

#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace telemetry
{
    class TelemetryShmReader : private NonMovable<TelemetryShmReader>
    {
    public:
        explicit TelemetryShmReader( std::string shm_name ) noexcept;
        ~TelemetryShmReader();

        Status read_snapshot( uint64_t now_mono_ns, ipc::TelemetrySnapshotShm& out, bool& out_attached ) noexcept;
        bool is_attached() const noexcept;
        void detach() noexcept;

    private:
        bool try_attach( uint64_t now_mono_ns ) noexcept;
        void check_recreate( uint64_t now_mono_ns ) noexcept;

    private:
        std::string shm_name_;
        void* map_ptr_ = nullptr;
        dev_t attached_dev_ = 0;
        ino_t attached_ino_ = 0;
        uint64_t next_retry_mono_ns_ = 0u;
        uint64_t last_inode_check_ns_ = 0u;
        uint32_t backoff_ms_ = 200u;
    };
}  // namespace telemetry
