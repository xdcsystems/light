// SPDX-License-Identifier: MIT

#include <charconv>
#include <cstring>

#include "guard_protocol.hpp"

namespace light_ai::guard
{
    namespace
    {
        bool is_valid_session_char( const char ch ) noexcept
        {
            const bool upper = ( ch >= 'A' && ch <= 'Z' );
            const bool lower = ( ch >= 'a' && ch <= 'z' );
            const bool digit = ( ch >= '0' && ch <= '9' );
            return upper || lower || digit || ch == '_' || ch == '-';
        }

        bool validate_session_id( const std::string_view sid ) noexcept
        {
            if ( sid.empty() || sid.size() > kWireSessionIdMaxLen )
            {
                return false;
            }
            for ( const char ch : sid )
            {
                if ( !is_valid_session_char( ch ) )
                {
                    return false;
                }
            }
            return true;
        }

        bool parse_strict_u64( const std::string_view field, uint64_t& out ) noexcept
        {
            if ( field.empty() || field.front() < '0' || field.front() > '9' )
            {
                return false;
            }
            uint64_t val = 0ULL;
            const char* const begin = field.data();
            const char* const end = begin + field.size();
            const std::from_chars_result res = std::from_chars( begin, end, val );
            if ( res.ec != std::errc() || res.ptr != end )
            {
                return false;
            }
            out = val;
            return true;
        }

        size_t split_csv_fields( const std::string_view payload,
                                 std::array<std::string_view, 6>& out_fields ) noexcept
        {
            size_t count = 0u;
            size_t pos = 0u;
            while ( count < out_fields.size() )
            {
                const size_t comma = payload.find( ',', pos );
                if ( comma == std::string_view::npos )
                {
                    out_fields[count] = payload.substr( pos );
                    ++count;
                    break;
                }
                out_fields[count] = payload.substr( pos, comma - pos );
                ++count;
                pos = comma + 1u;
            }
            return count;
        }

        Status parse_hb_fields( const std::array<std::string_view, 6>& fields,
                                const size_t count,
                                WireMessage& out_msg ) noexcept
        {
            if ( count != 5u || fields[1] != "1" )
            {
                return make_status( Errc::Invalid, "guard_protocol: invalid HB field count or version" );
            }
            if ( !validate_session_id( fields[2] ) )
            {
                return make_status( Errc::Invalid, "guard_protocol: invalid HB session_id" );
            }
            uint64_t seq = 0ULL;
            uint64_t mono_ms = 0ULL;
            if ( !parse_strict_u64( fields[3], seq ) || seq == 0ULL )
            {
                return make_status( Errc::Invalid, "guard_protocol: invalid HB seq" );
            }
            if ( !parse_strict_u64( fields[4], mono_ms ) )
            {
                return make_status( Errc::Invalid, "guard_protocol: invalid HB mono_ms" );
            }
            WireMessage msg {};
            msg.kind = WireMsgKind::Heartbeat;
            std::memcpy( msg.session_id.data(), fields[2].data(), fields[2].size() );
            msg.session_id_len = static_cast<uint8_t>( fields[2].size() );
            msg.seq = seq;
            msg.host_mono_ms = mono_ms;
            out_msg = msg;
            return Status {};
        }

        Status parse_stop_fields( const std::array<std::string_view, 6>& fields,
                                  const size_t count,
                                  WireMessage& out_msg ) noexcept
        {
            if ( count != 4u || fields[1] != "1" )
            {
                return make_status( Errc::Invalid, "guard_protocol: invalid STOP field count or version" );
            }
            if ( !validate_session_id( fields[2] ) )
            {
                return make_status( Errc::Invalid, "guard_protocol: invalid STOP session_id" );
            }
            uint64_t code = 0ULL;
            if ( !parse_strict_u64( fields[3], code ) || code < 1ULL || code > 17ULL )
            {
                return make_status( Errc::Invalid, "guard_protocol: STOP reason_code out of 1..17" );
            }
            WireMessage msg {};
            msg.kind = WireMsgKind::Stop;
            std::memcpy( msg.session_id.data(), fields[2].data(), fields[2].size() );
            msg.session_id_len = static_cast<uint8_t>( fields[2].size() );
            msg.stop_reason = static_cast<ipc::GuardStopReason>( static_cast<uint32_t>( code ) );
            out_msg = msg;
            return Status {};
        }
    }  // namespace

    Status parse_wire_line( const std::string_view line, WireMessage& out_msg ) noexcept
    {
        if ( line.empty() || line.size() > kWireLineMaxBytes || line.back() != '\n' )
        {
            return make_status( Errc::Invalid, "guard_protocol: line must be non-empty LF-terminated <= 160 B" );
        }
        const std::string_view body = line.substr( 0u, line.size() - 1u );
        for ( const char ch : body )
        {
            const unsigned char uch = static_cast<unsigned char>( ch );
            if ( uch < 0x20u || uch > 0x7Eu )
            {
                return make_status( Errc::Invalid, "guard_protocol: non-printable or non-ASCII byte" );
            }
        }
        std::array<std::string_view, 6> fields {};
        const size_t count = split_csv_fields( body, fields );
        if ( count >= fields.size() )
        {
            return make_status( Errc::Invalid, "guard_protocol: too many CSV fields" );
        }
        if ( fields[0] == "HB" )
        {
            return parse_hb_fields( fields, count, out_msg );
        }
        if ( fields[0] == "STOP" )
        {
            return parse_stop_fields( fields, count, out_msg );
        }
        return make_status( Errc::Invalid, "guard_protocol: unknown command" );
    }

    WireAcceptResult HostWireSession::ingest_line( const std::string_view line ) noexcept
    {
        WireMessage msg {};
        const Status st = parse_wire_line( line, msg );
        if ( !st.ok() )
        {
            return { WireAcceptOutcome::ProtocolViolationStop, ipc::GuardStopReason::HostHeartbeatLost };
        }
        if ( msg.kind == WireMsgKind::Stop )
        {
            if ( locked_ && msg.session_id_view() != locked_session_id() )
            {
                return { WireAcceptOutcome::ProtocolViolationStop, ipc::GuardStopReason::HostHeartbeatLost };
            }
            return { WireAcceptOutcome::StopRequested, msg.stop_reason };
        }
        if ( !locked_ )
        {
            session_id_ = msg.session_id;
            session_id_len_ = msg.session_id_len;
            locked_ = true;
            last_seq_ = msg.seq;
            return { WireAcceptOutcome::AcceptedHeartbeat, ipc::GuardStopReason::None };
        }
        if ( msg.session_id_view() != locked_session_id() )
        {
            return { WireAcceptOutcome::ProtocolViolationStop, ipc::GuardStopReason::HostHeartbeatLost };
        }
        if ( msg.seq <= last_seq_ )
        {
            return { WireAcceptOutcome::ProtocolViolationStop, ipc::GuardStopReason::HostHeartbeatLost };
        }
        last_seq_ = msg.seq;
        return { WireAcceptOutcome::AcceptedHeartbeat, ipc::GuardStopReason::None };
    }
}  // namespace light_ai::guard
