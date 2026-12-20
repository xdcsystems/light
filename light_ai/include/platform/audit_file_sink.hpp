// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string_view>

#include "core/audit_log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::platform
{
    // Append-only POSIX durable sink for core::AuditRecord (64 B fixed records).
    // Fails closed if an existing file has a partial record or corrupted trailing CRC32C.
    class AuditFileSink : private NonMovable<AuditFileSink>
    {
    public:
        AuditFileSink() noexcept = default;
        ~AuditFileSink() noexcept = default;

        // Opens or creates an append-only audit file (0600, O_NOFOLLOW | O_CLOEXEC).
        // When non-empty, validates exact 64 B alignment and trailing record CRC32C, populating
        // out_last_seq and out_last_crc32c so callers can call AuditLog::seed_chain().
        Status open( std::string_view path, uint64_t& out_last_seq, uint32_t& out_last_crc32c ) noexcept;

        // Appends a single 64 B record via bounded-retry POSIX write (no fsync per record).
        Status write_record( const core::AuditRecord& rec ) noexcept;

        // Drains up to max_records from log into the file and calls fdatasync() if any were written.
        Status flush_ring( core::AuditLog& log, uint32_t max_records = 256u ) noexcept;

        // Explicitly calls fdatasync() on the open file descriptor.
        Status sync() noexcept;

        // Syncs and closes the underlying file descriptor fail-closed.
        Status close() noexcept;

        bool is_open() const noexcept { return static_cast<bool>( fd_ ); }
        bool degraded() const noexcept { return degraded_; }
        bool poisoned() const noexcept { return poisoned_; }
        uint64_t committed_size() const noexcept { return committed_size_; }
        uint64_t bytes_written() const noexcept { return bytes_written_; }
        uint64_t io_errors() const noexcept { return io_errors_; }

    private:
        UniqueFd fd_;
        bool degraded_ { false };
        bool poisoned_ { false };
        uint64_t committed_size_ { 0uLL };
        uint64_t bytes_written_ { 0uLL };
        uint64_t io_errors_ { 0uLL };
    };
}  // namespace light_ai::platform
