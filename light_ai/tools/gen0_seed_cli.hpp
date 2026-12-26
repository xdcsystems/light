// SPDX-License-Identifier: MIT
#pragma once

#include <charconv>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>

#include "biocore/gen0_seed.hpp"

namespace gen0_cli
{
    inline constexpr int kExitOk = 0;
    inline constexpr int kExitError = 1;
    inline constexpr int kExitBadCli = 2;

    struct CliArgs
    {
        biocore::Gen0SeedConfig cfg {};
        std::string out_path;
        std::string verify_only_path;
        std::string emit_card_existing_path;
        std::string card_path;
        std::string ab_dir;
        std::string audit_path;
        bool help_requested { false };
        bool verify_after_write { false };
        bool seen_out { false };
        bool seen_verify_only { false };
        bool seen_emit_card_existing { false };
        bool seen_card { false };
        bool seen_ab_dir { false };
        bool seen_audit_log { false };
        bool seen_seed { false };
        bool seen_ts { false };
        bool seen_neurons { false };
        bool seen_comps { false };
        bool seen_synapses { false };
        bool seen_min_delay { false };
        bool seen_verify { false };
    };

    inline bool parse_u64( const std::string_view sv, uint64_t& out ) noexcept
    {
        if ( sv.empty() )
        {
            return false;
        }
        int base = 10;
        std::string_view digits = sv;
        if ( ( sv.size() >= 2u ) && ( sv[0] == '0' ) && ( ( sv[1] == 'x' ) || ( sv[1] == 'X' ) ) )
        {
            if ( sv.size() == 2u )
            {
                return false;
            }
            base = 16;
            digits = sv.substr( 2u );
        }
        uint64_t val = 0uLL;
        const auto res = std::from_chars( digits.data(), digits.data() + digits.size(), val, base );
        if ( ( res.ec != std::errc() ) || ( res.ptr != ( digits.data() + digits.size() ) ) )
        {
            return false;
        }
        out = val;
        return true;
    }

    inline bool parse_u16( const std::string_view sv, uint16_t& out ) noexcept
    {
        uint64_t tmp = 0uLL;
        if ( !parse_u64( sv, tmp ) || ( tmp > std::numeric_limits<uint16_t>::max() ) )
        {
            return false;
        }
        out = static_cast<uint16_t>( tmp );
        return true;
    }

    inline bool valid_file_path( const std::string_view p ) noexcept
    {
        return !p.empty() && ( p.find( '\0' ) == std::string_view::npos ) && ( p.back() != '/' );
    }

    inline bool valid_dir_path( const std::string_view p ) noexcept
    {
        return !p.empty() && ( p.find( '\0' ) == std::string_view::npos );
    }

    inline bool assign_string_opt( const std::string_view val, bool& seen, std::string& dst )
    {
        if ( seen )
        {
            return false;
        }
        seen = true;
        dst = std::string( val );
        return true;
    }

    inline bool parse_numeric_opt( const std::string_view arg, const std::string_view val, CliArgs& out ) noexcept
    {
        if ( arg == "--seed" )
        {
            const bool dup = out.seen_seed;
            out.seen_seed = true;
            return !dup && parse_u64( val, out.cfg.seed );
        }
        if ( arg == "--timestamp-ns" )
        {
            const bool dup = out.seen_ts;
            out.seen_ts = true;
            return !dup && parse_u64( val, out.cfg.timestamp_utc_ns );
        }
        if ( arg == "--neurons" )
        {
            const bool dup = out.seen_neurons;
            out.seen_neurons = true;
            return !dup && parse_u16( val, out.cfg.active_neurons );
        }
        if ( arg == "--comps-per-neuron" )
        {
            const bool dup = out.seen_comps;
            out.seen_comps = true;
            return !dup && parse_u16( val, out.cfg.comps_per_neuron );
        }
        if ( arg == "--synapses" )
        {
            const bool dup = out.seen_synapses;
            out.seen_synapses = true;
            return !dup && parse_u16( val, out.cfg.active_synapses );
        }
        if ( arg == "--min-delay" )
        {
            const bool dup = out.seen_min_delay;
            out.seen_min_delay = true;
            return !dup && parse_u16( val, out.cfg.min_axonal_delay_ticks );
        }
        return false;
    }

    inline bool parse_arg_pair( const std::string_view arg, const std::string_view val, CliArgs& out )
    {
        if ( arg == "--out" )
        {
            return assign_string_opt( val, out.seen_out, out.out_path );
        }
        if ( arg == "--verify-only" )
        {
            return assign_string_opt( val, out.seen_verify_only, out.verify_only_path );
        }
        if ( arg == "--emit-card-existing" )
        {
            return assign_string_opt( val, out.seen_emit_card_existing, out.emit_card_existing_path );
        }
        if ( arg == "--card" )
        {
            return assign_string_opt( val, out.seen_card, out.card_path );
        }
        if ( arg == "--ab-dir" )
        {
            return assign_string_opt( val, out.seen_ab_dir, out.ab_dir );
        }
        if ( arg == "--audit-log" )
        {
            return assign_string_opt( val, out.seen_audit_log, out.audit_path );
        }
        return parse_numeric_opt( arg, val, out );
    }

    inline int parse_cli( const int argc, char* const* const argv, CliArgs& out, std::string& err )
    {
        err.clear();
        for ( int i = 1; i < argc; ++i )
        {
            const std::string_view arg( argv[i] );
            if ( ( arg == "-h" ) || ( arg == "--help" ) )
            {
                out.help_requested = true;
                return kExitOk;
            }
            if ( arg == "--verify" )
            {
                if ( out.seen_verify )
                {
                    err = "gen0_seed_writer: duplicate --verify flag";
                    return kExitBadCli;
                }
                out.seen_verify = true;
                out.verify_after_write = true;
                continue;
            }
            if ( ( i + 1 ) >= argc )
            {
                err = "gen0_seed_writer: missing value for " + std::string( arg );
                return kExitBadCli;
            }
            const std::string_view val( argv[i + 1] );
            ++i;
            if ( !parse_arg_pair( arg, val, out ) )
            {
                err = "gen0_seed_writer: invalid or duplicate argument " + std::string( arg ) + " " +
                      std::string( val );
                return kExitBadCli;
            }
        }
        return kExitOk;
    }

    inline int validate_cli( const CliArgs& args, std::string& err )
    {
        err.clear();
        if ( args.seen_verify_only )
        {
            const bool has_write_opts = args.seen_out || args.seen_ab_dir || args.seen_audit_log || args.seen_seed ||
                                        args.seen_ts || args.seen_neurons || args.seen_comps || args.seen_synapses ||
                                        args.seen_min_delay || args.seen_verify || args.seen_card ||
                                        args.seen_emit_card_existing;
            if ( has_write_opts || !valid_file_path( args.verify_only_path ) )
            {
                err = "gen0_seed_writer: --verify-only cannot be combined with write/build/card/audit options";
                return kExitBadCli;
            }
            return kExitOk;
        }
        if ( args.seen_emit_card_existing )
        {
            const bool has_disallowed = args.seen_out || args.seen_ab_dir || args.seen_audit_log || args.seen_verify;
            if ( has_disallowed || !args.seen_card || !valid_file_path( args.emit_card_existing_path ) ||
                 !valid_file_path( args.card_path ) )
            {
                err = "gen0_seed_writer: --emit-card-existing requires --card and forbids --out/--ab-dir/--audit-log";
                return kExitBadCli;
            }
            return kExitOk;
        }
        if ( !valid_file_path( args.out_path ) )
        {
            err = "gen0_seed_writer: --out <path.bion> is required";
            return kExitBadCli;
        }
        if ( args.seen_card && !valid_file_path( args.card_path ) )
        {
            err = "gen0_seed_writer: invalid --card path";
            return kExitBadCli;
        }
        if ( args.seen_ab_dir && !valid_dir_path( args.ab_dir ) )
        {
            err = "gen0_seed_writer: invalid --ab-dir path";
            return kExitBadCli;
        }
        if ( args.seen_audit_log && !valid_file_path( args.audit_path ) )
        {
            err = "gen0_seed_writer: invalid --audit-log path";
            return kExitBadCli;
        }
        return kExitOk;
    }
}  // namespace gen0_cli
