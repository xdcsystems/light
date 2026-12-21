// SPDX-License-Identifier: MIT
#include <algorithm>
#include <limits>

#include "core/audit_log.hpp"
#include "core/crc32c.hpp"

namespace core
{
    uint32_t compute_audit_record_crc32c( const AuditRecord& rec ) noexcept
    {
        return crc32c( &rec, offsetof( AuditRecord, crc32c ) );
    }

    bool verify_audit_record( const AuditRecord& rec ) noexcept
    {
        if ( ( rec.magic != kAuditMagic ) || ( rec.version != kAuditVersion ) )
        {
            return false;
        }
        if ( ( rec.kind == 0u ) || ( rec.kind > static_cast<uint16_t>( AuditEventKind::PlasticityFrozen ) ) )
        {
            return false;
        }
        if ( rec.seq == 0uLL )
        {
            return false;
        }
        return rec.crc32c == compute_audit_record_crc32c( rec );
    }

    bool verify_audit_chain( const AuditRecord* const recs, const std::size_t count, const uint64_t expected_first_seq,
                             const uint32_t expected_prev_crc ) noexcept
    {
        if ( count == 0u )
        {
            return true;
        }
        if ( ( recs == nullptr ) || ( expected_first_seq == 0uLL ) )
        {
            return false;
        }
        uint64_t expect_seq = expected_first_seq;
        uint32_t expect_prev = expected_prev_crc;
        for ( std::size_t i = 0u; i < count; ++i )
        {
            const AuditRecord& r = recs[i];
            if ( !verify_audit_record( r ) )
            {
                return false;
            }
            if ( ( r.seq != expect_seq ) || ( r.prev_crc32c != expect_prev ) )
            {
                return false;
            }
            expect_prev = r.crc32c;
            ++expect_seq;
        }
        return true;
    }

    bool AuditLog::seed_chain( const uint64_t last_seq, const uint32_t last_crc32c ) noexcept
    {
        if ( !ring_.empty() || ( stats_.accepted != 0uLL ) )
        {
            return false;
        }
        stats_.last_seq = last_seq;
        stats_.last_crc32c = last_crc32c;
        return true;
    }

    bool AuditLog::record( const AuditEventKind kind, const uint64_t ts_mono_ns, const uint64_t entity_id,
                           const uint64_t payload_a, const int64_t payload_b, const uint32_t payload_c,
                           const uint32_t flags ) noexcept
    {
        if ( ( kind == AuditEventKind::None ) || ( stats_.last_seq == std::numeric_limits<uint64_t>::max() ) )
        {
            return false;
        }
        if ( ring_.full() )
        {
            ++stats_.dropped_full;
            return false;
        }
        AuditRecord rec {};
        rec.magic = kAuditMagic;
        rec.version = kAuditVersion;
        rec.kind = static_cast<uint16_t>( kind );
        rec.seq = stats_.last_seq + 1uLL;
        rec.ts_mono_ns = ts_mono_ns;
        rec.entity_id = entity_id;
        rec.payload_a = payload_a;
        rec.payload_b = payload_b;
        rec.payload_c = payload_c;
        rec.flags = flags;
        rec.prev_crc32c = stats_.last_crc32c;
        rec.crc32c = compute_audit_record_crc32c( rec );
        ring_.push_slot() = rec;
        stats_.last_seq = rec.seq;
        stats_.last_crc32c = rec.crc32c;
        ++stats_.accepted;
        return true;
    }

    Status AuditLog::flush( const AuditWriteFn write_fn, void* const ctx, const uint32_t max_records ) noexcept
    {
        if ( write_fn == nullptr )
        {
            return make_status( Errc::Invalid, "AuditLog::flush: write_fn is null" );
        }
        const uint32_t cap = std::min( max_records, static_cast<uint32_t>( kAuditDefaultCap ) );
        for ( uint32_t i = 0u; ( i < cap ) && !ring_.empty(); ++i )
        {
            const Status st = write_fn( ctx, ring_.front() );
            if ( !st.ok() )
            {
                ++stats_.io_errors;
                return st;
            }
            ring_.pop();
            ++stats_.flushed;
        }
        return {};
    }
}  // namespace core
