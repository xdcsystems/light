// SPDX-License-Identifier: MIT
// tools/training_session_card.hpp
// T19 session card (gen-0 and training session provenance) and T17 Phase 2 invariants.

#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "core/bion_format.hpp"
#include "core/crc32c.hpp"
#include "core/sha256.hpp"
#include "core/status.hpp"
#include "training/lesson_format.hpp"

namespace training
{
    inline constexpr uint32_t kMaxTrainingPhase = 7u;

    inline constexpr uint32_t kSessionCardFormatVersion = 1u;
    inline constexpr std::size_t kMaxSessionCardBytes = 16u * 1024u;

    enum class SessionCardKind : uint8_t
    {
        Gen0 = 0u,
        Session = 1u
    };

    struct SessionCard
    {
        uint32_t format = kSessionCardFormatVersion;
        SessionCardKind kind = SessionCardKind::Session;
        uint32_t phase = 0u;
        std::string mode;
        uint64_t seed = 0uLL;
        uint64_t base_generation = 0uLL;
        uint64_t result_generation = 0uLL;
        std::string base_sha256;
        uint32_t base_crc32c = 0u;
        std::string lesson_sha256;
        std::string result_sha256;
        uint32_t result_crc32c = 0u;
        // Gen-0 seed provenance fields (T19: gen0_seed_writer parameters).
        uint64_t gen0_seed = 0uLL;
        uint32_t gen0_neurons = 0u;
        uint32_t gen0_compartments = 0u;
        uint32_t gen0_synapses = 0u;
        uint64_t gen0_timestamp_ns = 0uLL;
    };

    // T17: Phase 2 curator feedback comes strictly from the lesson record, never from loop index.
    enum class CuratorFeedbackKind : uint8_t
    {
        Ignored = 0u,
        Replied = 1u
    };

    struct BgChannels34Snapshot
    {
        std::array<double, 2u> go {};
        std::array<double, 2u> no_go {};
        std::array<double, 2u> gpi {};
        std::array<double, 2u> stn_gpe {};
    };

    inline Status resolve_phase2_curator_feedback( const LessonTrial& trial,
                                                   CuratorFeedbackKind& out_kind ) noexcept
    {
        if ( trial.class_id == 0u )
        {
            out_kind = CuratorFeedbackKind::Ignored;
            return {};
        }
        if ( trial.class_id == 1u )
        {
            out_kind = CuratorFeedbackKind::Replied;
            return {};
        }
        return make_status( Errc::Invalid, "Phase 2 lesson class_id must be 0 (ignored) or 1 (replied) (T17)" );
    }

    inline BgChannels34Snapshot capture_bg_channels_3_4( const biocore::BgState& bg ) noexcept
    {
        BgChannels34Snapshot snap {};
        snap.go[0] = bg.go[3];
        snap.go[1] = bg.go[4];
        snap.no_go[0] = bg.no_go[3];
        snap.no_go[1] = bg.no_go[4];
        snap.gpi[0] = bg.gpi[3];
        snap.gpi[1] = bg.gpi[4];
        snap.stn_gpe[0] = bg.stn_gpe[3];
        snap.stn_gpe[1] = bg.stn_gpe[4];
        return snap;
    }

    inline Status verify_bg_channels_3_4_unchanged( const BgChannels34Snapshot& before,
                                                    const biocore::BgState& after ) noexcept
    {
        const BgChannels34Snapshot now = capture_bg_channels_3_4( after );
        if ( ( std::memcmp( before.go.data(), now.go.data(), sizeof( before.go ) ) != 0 ) ||
             ( std::memcmp( before.no_go.data(), now.no_go.data(), sizeof( before.no_go ) ) != 0 ) ||
             ( std::memcmp( before.gpi.data(), now.gpi.data(), sizeof( before.gpi ) ) != 0 ) ||
             ( std::memcmp( before.stn_gpe.data(), now.stn_gpe.data(), sizeof( before.stn_gpe ) ) != 0 ) )
        {
            return make_status( Errc::BlowUpDetected, "Phase 2 mutated forbidden BG channels 3 or 4 (T17)" );
        }
        return {};
    }

    namespace card_detail
    {
        inline std::string hex_u32_lower( const uint32_t v )
        {
            constexpr char hex_digits[] = "0123456789abcdef";
            std::string out( 8u, '0' );
            for ( std::size_t i = 0u; i < 8u; ++i )
            {
                const unsigned shift = static_cast<unsigned>( ( 7u - i ) * 4u );
                out[i] = hex_digits[( v >> shift ) & 0xFu];
            }
            return out;
        }

        inline bool is_lower_hex_64( const std::string_view sv ) noexcept
        {
            if ( sv.size() != kSha256HexLen )
            {
                return false;
            }
            for ( const char ch : sv )
            {
                const bool is_dig = ( ch >= '0' ) && ( ch <= '9' );
                const bool is_low = ( ch >= 'a' ) && ( ch <= 'f' );
                if ( !is_dig && !is_low )
                {
                    return false;
                }
            }
            return true;
        }

        inline bool parse_hex_u32_card( const std::string_view sv, uint32_t& out ) noexcept
        {
            if ( sv.size() != 8u )
            {
                return false;
            }
            uint32_t val = 0u;
            for ( const char ch : sv )
            {
                if ( ( ch >= '0' ) && ( ch <= '9' ) )
                {
                    val = ( val << 4u ) | static_cast<uint32_t>( ch - '0' );
                    continue;
                }
                if ( ( ch < 'a' ) || ( ch > 'f' ) )
                {
                    return false;
                }
                val = ( val << 4u ) | static_cast<uint32_t>( 10 + ( ch - 'a' ) );
            }
            out = val;
            return true;
        }

        inline bool parse_u32_card( const std::string_view sv, uint32_t& out ) noexcept
        {
            if ( sv.empty() )
            {
                return false;
            }
            uint32_t val = 0u;
            const std::from_chars_result r = std::from_chars( sv.data(), sv.data() + sv.size(), val, 10 );
            if ( ( r.ec != std::errc {} ) || ( r.ptr != ( sv.data() + sv.size() ) ) )
            {
                return false;
            }
            out = val;
            return true;
        }

        inline bool parse_u64_card( const std::string_view sv, uint64_t& out ) noexcept
        {
            if ( sv.empty() )
            {
                return false;
            }
            uint64_t val = 0uLL;
            const std::from_chars_result r = std::from_chars( sv.data(), sv.data() + sv.size(), val, 10 );
            if ( ( r.ec != std::errc {} ) || ( r.ptr != ( sv.data() + sv.size() ) ) )
            {
                return false;
            }
            out = val;
            return true;
        }

        inline bool is_valid_card_mode( const std::string_view mode ) noexcept
        {
            return ( mode == "phase0" ) || ( mode == "lesson" ) || ( mode == "shuffled" ) || ( mode == "zero" ) ||
                   ( mode == "gate0" ) || ( mode == "eval" );
        }

        struct CardSeenMask
        {
            uint32_t bits = 0u;
        };

        enum CardFieldBit : uint32_t
        {
            kBitFormat = 1u << 0u,
            kBitKind = 1u << 1u,
            kBitPhase = 1u << 2u,
            kBitMode = 1u << 3u,
            kBitSeed = 1u << 4u,
            kBitBaseGen = 1u << 5u,
            kBitResultGen = 1u << 6u,
            kBitBaseSha = 1u << 7u,
            kBitBaseCrc = 1u << 8u,
            kBitLessonSha = 1u << 9u,
            kBitResultSha = 1u << 10u,
            kBitResultCrc = 1u << 11u,
            kBitGen0Seed = 1u << 12u,
            kBitGen0Neurons = 1u << 13u,
            kBitGen0Compartments = 1u << 14u,
            kBitGen0Synapses = 1u << 15u,
            kBitGen0Timestamp = 1u << 16u
        };

        inline Status mark_seen( CardSeenMask& seen, const uint32_t bit ) noexcept
        {
            if ( ( seen.bits & bit ) != 0u )
            {
                return make_status( Errc::Invalid, "duplicate key in session card" );
            }
            seen.bits |= bit;
            return {};
        }

        inline Status parse_u32_field( CardSeenMask& seen,
                                       const uint32_t bit,
                                       const std::string_view val,
                                       uint32_t& dst,
                                       const char* const err_msg ) noexcept
        {
            const Status st = mark_seen( seen, bit );
            if ( !st.ok() )
            {
                return st;
            }
            if ( !parse_u32_card( val, dst ) )
            {
                return make_status( Errc::Invalid, err_msg );
            }
            return {};
        }

        inline Status parse_u64_field( CardSeenMask& seen,
                                       const uint32_t bit,
                                       const std::string_view val,
                                       uint64_t& dst,
                                       const char* const err_msg ) noexcept
        {
            const Status st = mark_seen( seen, bit );
            if ( !st.ok() )
            {
                return st;
            }
            if ( !parse_u64_card( val, dst ) )
            {
                return make_status( Errc::Invalid, err_msg );
            }
            return {};
        }

        inline Status parse_hex32_field( CardSeenMask& seen,
                                         const uint32_t bit,
                                         const std::string_view val,
                                         uint32_t& dst,
                                         const char* const err_msg ) noexcept
        {
            const Status st = mark_seen( seen, bit );
            if ( !st.ok() )
            {
                return st;
            }
            if ( !parse_hex_u32_card( val, dst ) )
            {
                return make_status( Errc::Invalid, err_msg );
            }
            return {};
        }

        inline Status parse_sha256_field( CardSeenMask& seen,
                                          const uint32_t bit,
                                          const std::string_view val,
                                          std::string& dst,
                                          const bool allow_none,
                                          const char* const err_msg )
        {
            const Status st = mark_seen( seen, bit );
            if ( !st.ok() )
            {
                return st;
            }
            const bool ok_none = allow_none && ( val == "none" );
            if ( !ok_none && !is_lower_hex_64( val ) )
            {
                return make_status( Errc::Invalid, err_msg );
            }
            dst = std::string( val );
            return {};
        }

        inline Status parse_card_kind_field( CardSeenMask& seen,
                                             const std::string_view val,
                                             SessionCardKind& dst ) noexcept
        {
            const Status st = mark_seen( seen, kBitKind );
            if ( !st.ok() )
            {
                return st;
            }
            if ( val == "gen0" )
            {
                dst = SessionCardKind::Gen0;
                return {};
            }
            if ( val == "session" )
            {
                dst = SessionCardKind::Session;
                return {};
            }
            return make_status( Errc::Invalid, "unknown session card kind" );
        }

        inline Status parse_common_card_kv( const std::string_view key,
                                            const std::string_view val,
                                            SessionCard& out,
                                            CardSeenMask& seen,
                                            bool& handled )
        {
            handled = true;
            if ( key == "format" )
            {
                const Status st = parse_u32_field( seen, kBitFormat, val, out.format, "unsupported session card format" );
                if ( !st.ok() )
                {
                    return st;
                }
                if ( out.format != kSessionCardFormatVersion )
                {
                    return make_status( Errc::Invalid, "unsupported session card format" );
                }
                return {};
            }
            if ( key == "kind" )
            {
                return parse_card_kind_field( seen, val, out.kind );
            }
            if ( key == "result_generation" )
            {
                return parse_u64_field( seen, kBitResultGen, val, out.result_generation, "invalid result_generation in session card" );
            }
            if ( key == "result_sha256" )
            {
                return parse_sha256_field( seen, kBitResultSha, val, out.result_sha256, false, "invalid result_sha256 in session card" );
            }
            if ( key == "result_crc32c" )
            {
                return parse_hex32_field( seen, kBitResultCrc, val, out.result_crc32c, "invalid result_crc32c in session card" );
            }
            handled = false;
            return {};
        }

        inline Status parse_session_meta_kv( const std::string_view key,
                                             const std::string_view val,
                                             SessionCard& out,
                                             CardSeenMask& seen,
                                             bool& handled )
        {
            handled = true;
            if ( key == "phase" )
            {
                const Status st = parse_u32_field( seen, kBitPhase, val, out.phase, "invalid phase in session card" );
                if ( !st.ok() )
                {
                    return st;
                }
                if ( out.phase > kMaxTrainingPhase )
                {
                    return make_status( Errc::Invalid, "invalid phase in session card" );
                }
                return {};
            }
            if ( key == "mode" )
            {
                const Status st = mark_seen( seen, kBitMode );
                if ( !st.ok() )
                {
                    return st;
                }
                if ( !is_valid_card_mode( val ) )
                {
                    return make_status( Errc::Invalid, "invalid mode in session card" );
                }
                out.mode = std::string( val );
                return {};
            }
            if ( key == "seed" )
            {
                return parse_u64_field( seen, kBitSeed, val, out.seed, "invalid seed in session card" );
            }
            if ( key == "base_generation" )
            {
                return parse_u64_field( seen, kBitBaseGen, val, out.base_generation, "invalid base_generation in session card" );
            }
            handled = false;
            return {};
        }

        inline Status parse_session_only_kv( const std::string_view key,
                                             const std::string_view val,
                                             SessionCard& out,
                                             CardSeenMask& seen,
                                             bool& handled )
        {
            const Status mst = parse_session_meta_kv( key, val, out, seen, handled );
            if ( !mst.ok() || handled )
            {
                return mst;
            }
            handled = true;
            if ( key == "base_sha256" )
            {
                return parse_sha256_field( seen, kBitBaseSha, val, out.base_sha256, false, "invalid base_sha256 in session card" );
            }
            if ( key == "base_crc32c" )
            {
                return parse_hex32_field( seen, kBitBaseCrc, val, out.base_crc32c, "invalid base_crc32c in session card" );
            }
            if ( key == "lesson_sha256" )
            {
                return parse_sha256_field( seen, kBitLessonSha, val, out.lesson_sha256, true, "invalid lesson_sha256 in session card" );
            }
            handled = false;
            return {};
        }

        inline Status parse_gen0_only_kv( const std::string_view key,
                                          const std::string_view val,
                                          SessionCard& out,
                                          CardSeenMask& seen,
                                          bool& handled )
        {
            handled = true;
            if ( key == "gen0_seed" )
            {
                return parse_u64_field( seen, kBitGen0Seed, val, out.gen0_seed, "invalid gen0_seed in session card" );
            }
            if ( key == "gen0_neurons" )
            {
                return parse_u32_field( seen, kBitGen0Neurons, val, out.gen0_neurons, "invalid gen0_neurons in session card" );
            }
            if ( key == "gen0_compartments" )
            {
                return parse_u32_field( seen, kBitGen0Compartments, val, out.gen0_compartments,
                                        "invalid gen0_compartments in session card" );
            }
            if ( key == "gen0_synapses" )
            {
                return parse_u32_field( seen, kBitGen0Synapses, val, out.gen0_synapses, "invalid gen0_synapses in session card" );
            }
            if ( key == "gen0_timestamp_ns" )
            {
                return parse_u64_field( seen, kBitGen0Timestamp, val, out.gen0_timestamp_ns, "invalid gen0_timestamp_ns in session card" );
            }
            handled = false;
            return {};
        }

        inline Status validate_card_completeness( const SessionCard& card, const CardSeenMask seen ) noexcept
        {
            constexpr uint32_t common_req = kBitFormat | kBitKind | kBitResultGen | kBitResultSha | kBitResultCrc;
            if ( ( seen.bits & common_req ) != common_req )
            {
                return make_status( Errc::Invalid, "session card missing required common fields" );
            }
            if ( card.kind == SessionCardKind::Gen0 )
            {
                constexpr uint32_t gen0_req =
                    common_req | kBitGen0Seed | kBitGen0Neurons | kBitGen0Compartments | kBitGen0Synapses | kBitGen0Timestamp;
                if ( seen.bits != gen0_req )
                {
                    return make_status( Errc::Invalid, "gen0 card fields do not match required schema" );
                }
                if ( ( card.gen0_neurons == 0u ) || ( card.gen0_compartments == 0u ) || ( card.gen0_synapses == 0u ) )
                {
                    return make_status( Errc::Invalid, "gen0 card geometry must be non-zero" );
                }
                return {};
            }
            constexpr uint32_t session_req =
                common_req | kBitPhase | kBitMode | kBitSeed | kBitBaseGen | kBitBaseSha | kBitBaseCrc | kBitLessonSha;
            if ( seen.bits != session_req )
            {
                return make_status( Errc::Invalid, "session card fields do not match required schema" );
            }
            if ( ( card.phase == 0u ) && ( card.lesson_sha256 != "none" ) )
            {
                return make_status( Errc::Invalid, "Phase 0 session card must have lesson_sha256=none" );
            }
            if ( ( card.phase != 0u ) && ( card.lesson_sha256 == "none" ) )
            {
                return make_status( Errc::Invalid, "Phase 1/2 session card requires 64-hex lesson_sha256" );
            }
            return {};
        }
    }  // namespace card_detail

    inline std::string format_session_card( const SessionCard& card )
    {
        std::string out;
        out.reserve( 512u );
        out += "format=" + std::to_string( card.format ) + "\n";
        if ( card.kind == SessionCardKind::Gen0 )
        {
            out += "kind=gen0\n";
            out += "result_generation=" + std::to_string( card.result_generation ) + "\n";
            out += "result_sha256=" + card.result_sha256 + "\n";
            out += "result_crc32c=" + card_detail::hex_u32_lower( card.result_crc32c ) + "\n";
            out += "gen0_seed=" + std::to_string( card.gen0_seed ) + "\n";
            out += "gen0_neurons=" + std::to_string( card.gen0_neurons ) + "\n";
            out += "gen0_compartments=" + std::to_string( card.gen0_compartments ) + "\n";
            out += "gen0_synapses=" + std::to_string( card.gen0_synapses ) + "\n";
            out += "gen0_timestamp_ns=" + std::to_string( card.gen0_timestamp_ns ) + "\n";
            return out;
        }
        out += "kind=session\n";
        out += "phase=" + std::to_string( card.phase ) + "\n";
        out += "mode=" + card.mode + "\n";
        out += "seed=" + std::to_string( card.seed ) + "\n";
        out += "base_generation=" + std::to_string( card.base_generation ) + "\n";
        out += "result_generation=" + std::to_string( card.result_generation ) + "\n";
        out += "base_sha256=" + card.base_sha256 + "\n";
        out += "base_crc32c=" + card_detail::hex_u32_lower( card.base_crc32c ) + "\n";
        out += "lesson_sha256=" + card.lesson_sha256 + "\n";
        out += "result_sha256=" + card.result_sha256 + "\n";
        out += "result_crc32c=" + card_detail::hex_u32_lower( card.result_crc32c ) + "\n";
        return out;
    }

    namespace card_detail
    {
        inline Status parse_card_kv_line( const std::string_view line, SessionCard& parsed, CardSeenMask& seen )
        {
            if ( line.empty() )
            {
                return make_status( Errc::Invalid, "empty line in session card" );
            }
            const std::size_t eq = line.find( '=' );
            if ( ( eq == std::string_view::npos ) || ( eq == 0u ) || ( ( eq + 1u ) >= line.size() ) )
            {
                return make_status( Errc::Invalid, "malformed key=value line in session card" );
            }
            const std::string_view key = line.substr( 0u, eq );
            const std::string_view val = line.substr( eq + 1u );
            bool handled = false;
            const Status s1 = parse_common_card_kv( key, val, parsed, seen, handled );
            if ( !s1.ok() || handled )
            {
                return s1;
            }
            const Status s2 = parse_session_only_kv( key, val, parsed, seen, handled );
            if ( !s2.ok() || handled )
            {
                return s2;
            }
            const Status s3 = parse_gen0_only_kv( key, val, parsed, seen, handled );
            if ( !s3.ok() || handled )
            {
                return s3;
            }
            return make_status( Errc::Invalid, "unknown key in session card" );
        }
    }  // namespace card_detail

    inline Status parse_session_card( const std::string_view text, SessionCard& out )
    {
        if ( text.empty() || ( text.size() > kMaxSessionCardBytes ) )
        {
            return make_status( Errc::Invalid, "session card empty or exceeds 16 KiB limit" );
        }
        SessionCard parsed {};
        card_detail::CardSeenMask seen {};
        std::size_t pos = 0u;
        while ( pos < text.size() )
        {
            const std::size_t nl = text.find( '\n', pos );
            const std::size_t end = ( nl == std::string_view::npos ) ? text.size() : nl;
            const std::string_view line = text.substr( pos, end - pos );
            pos = ( nl == std::string_view::npos ) ? text.size() : ( nl + 1u );
            const Status lst = card_detail::parse_card_kv_line( line, parsed, seen );
            if ( !lst.ok() )
            {
                return lst;
            }
        }
        const Status cst = card_detail::validate_card_completeness( parsed, seen );
        if ( !cst.ok() )
        {
            return cst;
        }
        out = parsed;
        return {};
    }

    inline Status read_session_card_secure( const std::string& path, SessionCard& out )
    {
        if ( path.empty() )
        {
            return make_status( Errc::Invalid, "session card path is required (T19)" );
        }
        const int fd = ::open( path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK );
        if ( fd < 0 )
        {
            return make_status( Errc::Failed, "failed to open session card (T19)" );
        }
        struct stat st_buf {};
        if ( ::fstat( fd, &st_buf ) != 0 )
        {
            static_cast<void>( ::close( fd ) );
            return make_status( Errc::Failed, "fstat failed on session card" );
        }
        if ( !S_ISREG( st_buf.st_mode ) || ( st_buf.st_size <= 0 ) ||
             ( static_cast<uint64_t>( st_buf.st_size ) > kMaxSessionCardBytes ) )
        {
            static_cast<void>( ::close( fd ) );
            return make_status( Errc::Invalid, "session card must be a regular file <= 16 KiB" );
        }
        std::string text;
        text.resize( static_cast<std::size_t>( st_buf.st_size ) );
        std::size_t done = 0u;
        uint32_t retries = 0u;
        constexpr uint32_t max_io_retries = 16u;
        while ( done < text.size() )
        {
            const ssize_t n = ::read( fd, text.data() + done, text.size() - done );
            if ( n < 0 )
            {
                if ( ( errno == EINTR ) && ( retries < max_io_retries ) )
                {
                    ++retries;
                    continue;
                }
                static_cast<void>( ::close( fd ) );
                return make_status( Errc::Failed, "read failed on session card" );
            }
            if ( n == 0 )
            {
                break;
            }
            done += static_cast<std::size_t>( n );
        }
        static_cast<void>( ::close( fd ) );
        if ( done != text.size() )
        {
            return make_status( Errc::Failed, "short read on session card" );
        }
        return parse_session_card( text, out );
    }

    // T19: Verifies that a genome's actual byte-level SHA-256 and CRC-32C match its session/gen0 card.
    // Generation number is informational only; missing card or hash mismatch is always rejected.
    inline Status verify_genome_bytes_against_card( const std::string& card_path,
                                                    const std::vector<uint8_t>& genome_bytes,
                                                    SessionCard& out_card )
    {
        if ( genome_bytes.size() < bion::kHeaderBytes )
        {
            return make_status( Errc::Invalid, "genome too small for session card verification" );
        }
        SessionCard card {};
        const Status rst = read_session_card_secure( card_path, card );
        if ( !rst.ok() )
        {
            return rst;
        }
        const std::string actual_sha = core::sha256_bytes_hex( genome_bytes.data(), genome_bytes.size() );
        if ( actual_sha != card.result_sha256 )
        {
            return make_status( Errc::Invalid, "genome byte-level SHA-256 does not match session card (T19)" );
        }
        const uint32_t actual_crc = core::crc32c( genome_bytes.data(), genome_bytes.size() );
        if ( actual_crc != card.result_crc32c )
        {
            return make_status( Errc::Invalid, "genome CRC-32C does not match session card (T19)" );
        }
        out_card = card;
        return {};
    }
}  // namespace training
