// SPDX-License-Identifier: MIT
// tools/learnability_probe.cpp
// PR-PROBE-01: Honest read-only Learnability Probe (P1-P4, checking H23 & H24) on a copy of gen-0.
// Strictly da_stdp_gate = 0; never opens or writes A/B slots.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/gen0_seed.hpp"
#include "core/bion_format.hpp"
#include "core/file_io.hpp"
#include "gen0_seed_cli.hpp"
#include "learnability_probe_lib.hpp"

namespace
{

constexpr int kExitOk = 0;
constexpr int kExitErr = 1;
constexpr int kExitBadCli = 2;
constexpr std::size_t kMaxBionLoadBytes = 64u * 1024u * 1024u;
constexpr std::size_t kMaxDoubleTokenLen = 63u;

struct CliOptions
{
    std::string bion_path;
    uint64_t gen0_seed { 0x2026122400000001uLL };
    learnability_probe::ProbeConfig cfg {};
    bool use_bion_file { false };
    bool strict_exit { false };
    bool help { false };
};

const char* pass_fail_label( const bool ok ) noexcept
{
    return ok ? "PASS" : "FAIL";
}

int flag_bit( const bool flag ) noexcept
{
    return flag ? 1 : 0;
}

bool parse_double_opt( const std::string_view sv, double& out ) noexcept
{
    if ( sv.empty() || sv.size() > kMaxDoubleTokenLen )
    {
        return false;
    }
    std::array<char, kMaxDoubleTokenLen + 1u> buf {};
    std::copy( sv.begin(), sv.end(), buf.begin() );
    char* end = nullptr;
    const double val = std::strtod( buf.data(), &end );
    if ( end != ( buf.data() + sv.size() ) || !std::isfinite( val ) )
    {
        return false;
    }
    out = val;
    return true;
}

bool parse_u32_opt( const std::string_view sv, uint32_t& out ) noexcept
{
    uint64_t tmp = 0uLL;
    if ( !gen0_cli::parse_u64( sv, tmp ) || tmp > std::numeric_limits<uint32_t>::max() )
    {
        return false;
    }
    out = static_cast<uint32_t>( tmp );
    return true;
}

bool apply_value_opt( const std::string_view arg, const std::string_view val, CliOptions& out )
{
    if ( arg == "--bion" )
    {
        out.bion_path = std::string( val );
        out.use_bion_file = true;
        return !out.bion_path.empty();
    }
    if ( arg == "--seed" )
    {
        return gen0_cli::parse_u64( val, out.gen0_seed );
    }
    if ( arg == "--trials" )
    {
        return parse_u32_opt( val, out.cfg.trials );
    }
    if ( arg == "--ticks-per-trial" )
    {
        return parse_u32_opt( val, out.cfg.ticks_per_trial );
    }
    if ( arg == "--bias-na" )
    {
        return parse_double_opt( val, out.cfg.p2_bias_na );
    }
    if ( arg == "--input-na" )
    {
        return parse_double_opt( val, out.cfg.input_current_na );
    }
    return false;
}

bool parse_cli( const int argc, char* const* const argv, CliOptions& out )
{
    for ( int i = 1; i < argc; ++i )
    {
        const std::string_view arg( argv[i] );
        if ( arg == "--help" || arg == "-h" )
        {
            out.help = true;
            return true;
        }
        if ( arg == "--strict-exit" )
        {
            out.strict_exit = true;
            continue;
        }
        if ( ( i + 1 ) >= argc )
        {
            return false;
        }
        const std::string_view val( argv[++i] );
        if ( !apply_value_opt( arg, val, out ) )
        {
            return false;
        }
    }
    return true;
}

void print_usage( std::ostream& os )
{
    os << "Usage: learnability_probe [--bion <gen0_copy.bion> | --seed <u64>] "
       << "[--trials N] [--ticks-per-trial T] [--bias-na X] [--input-na X] [--strict-exit]\n";
}

void print_p1_section( std::ostream& os, const learnability_probe::ProbeReport& rep )
{
    os << "[P1] Weight Monotonicity Sweep (bias=" << rep.p2.bias_na << " nA):\n";
    for ( const auto& pt : rep.p1.points )
    {
        os << "  w=" << pt.weight << " -> mean=" << pt.stats.mean << " sd=" << pt.stats.stddev
           << " ci95=[" << pt.stats.ci95_low << ", " << pt.stats.ci95_high << "] n=" << pt.stats.n << "\n";
    }
    os << "  P1_VERDICT: " << pass_fail_label( rep.p1.pass )
       << " (strictly_monotonic=" << flag_bit( rep.p1.strictly_monotonic )
       << " non_decreasing=" << flag_bit( rep.p1.non_decreasing ) << ")\n\n";
}

void print_p2_section( std::ostream& os, const learnability_probe::P2Report& p2 )
{
    os << "[P2] Weight Shift 0.45 -> 0.49 (bias=" << p2.bias_na << " nA, n=" << p2.stats_045.n << "):\n";
    os << "  w=0.45 -> mean=" << p2.stats_045.mean << " ci95=["
       << p2.stats_045.ci95_low << ", " << p2.stats_045.ci95_high << "]\n";
    os << "  w=0.49 -> mean=" << p2.stats_049.mean << " ci95=["
       << p2.stats_049.ci95_low << ", " << p2.stats_049.ci95_high << "]\n";
    os << "  P2_VERDICT: " << pass_fail_label( p2.pass )
       << " (ci_disjoint=" << flag_bit( p2.ci_disjoint )
       << " mean_increased=" << flag_bit( p2.mean_increased ) << ")\n\n";
}

void print_p3_section( std::ostream& os, const learnability_probe::P3Report& p3 )
{
    os << "[P3] Subthreshold Bias Sweep (0..8.5 nA; only < 8.0 nA counts for PASS; P1+P2 repeated):\n";
    for ( const auto& pt : p3.sweep )
    {
        const char* const info_tag = pt.informational_only ? " [info]" : "";
        os << "  bias=" << pt.bias_na << " nA" << info_tag
           << ": no_stim_spikes=" << pt.no_stim_spikes
           << " silent=" << flag_bit( pt.silent_without_stim )
           << " p1_pass=" << flag_bit( pt.p1.pass )
           << " p1_nd=" << flag_bit( pt.p1.non_decreasing )
           << " p2_pass=" << flag_bit( pt.p2.pass )
           << " m045=" << pt.p2.stats_045.mean << " m049=" << pt.p2.stats_049.mean << "\n";
    }
    os << "  P3_VERDICT: " << pass_fail_label( p3.pass );
    if ( p3.pass )
    {
        os << " (best_bias_na=" << p3.best_bias_na << ")";
    }
    os << "\n\n";
}

void print_p4_section( std::ostream& os, const learnability_probe::P4Report& p4 )
{
    os << "[P4] BG Channel Selection (" << p4.updates_performed
       << " alternating bg_cognitive_arbiter_step updates, no hints; eval w/o updates, threshold>=0.90):\n"
       << "  after_updates: go0=" << p4.final_go0 << " go1=" << p4.final_go1
       << " gpi0=" << p4.final_gpi0 << " gpi1=" << p4.final_gpi1
       << " stn_brake=" << flag_bit( p4.final_stn_brake_fired ) << "\n";
    os << "  S0: hits=" << p4.sit0.hits << "/" << p4.sit0.trials
       << " rate=" << p4.sit0.rate << " wilson95=["
       << p4.sit0.wilson_low << ", " << p4.sit0.wilson_high
       << "] mode_action=" << static_cast<int>( p4.sit0.mode_action ) << "\n";
    os << "  S1: hits=" << p4.sit1.hits << "/" << p4.sit1.trials
       << " rate=" << p4.sit1.rate << " wilson95=["
       << p4.sit1.wilson_low << ", " << p4.sit1.wilson_high
       << "] mode_action=" << static_cast<int>( p4.sit1.mode_action ) << "\n";
    os << "  P4_DIRECT_ARBITER_SANITY: " << pass_fail_label( p4.direct_arbiter_sanity_ok ) << "\n";
    os << "  P4_VERDICT: " << pass_fail_label( p4.pass ) << "\n";
}

void print_report( std::ostream& os, const learnability_probe::ProbeReport& rep )
{
    os << std::fixed << std::setprecision( 4 );
    os << "PR-PROBE-01 Learnability Probe (da_stdp_gate=0, A/B slots untouched)\n";
    os << "Topology: neurons=" << rep.active_neurons << " synapses=" << rep.active_synapses
       << " target_exc_synapses=" << rep.target_exc_synapses << "\n\n";
    print_p1_section( os, rep );
    print_p2_section( os, rep.p2 );
    print_p3_section( os, rep.p3 );
    print_p4_section( os, rep.p4 );
}

}  // namespace

int main( const int argc, char* const* const argv )
{
    CliOptions opts {};
    if ( !parse_cli( argc, argv, opts ) )
    {
        print_usage( std::cerr );
        return kExitBadCli;
    }
    if ( opts.help )
    {
        print_usage( std::cout );
        return kExitOk;
    }

    std::vector<uint8_t> gen0_bytes;
    if ( opts.use_bion_file )
    {
        if ( learnability_probe::is_forbidden_ab_slot_path( opts.bion_path ) )
        {
            std::cerr << "error: refusing to open A/B slot path directly; pass a copy of gen-0\n";
            return kExitBadCli;
        }
        const Status rd = core::read_file_bytes(
            opts.bion_path, gen0_bytes, sizeof( bion::HeaderV15 ), kMaxBionLoadBytes );
        if ( !rd.ok() )
        {
            std::cerr << "error: failed to read bion copy: " << rd << "\n";
            return kExitErr;
        }
    }
    if ( !opts.use_bion_file )
    {
        biocore::Gen0SeedConfig scfg {};
        scfg.seed = opts.gen0_seed;
        biocore::Gen0SeedResult sres {};
        const Status gen_st = biocore::build_gen0_seed_bion( scfg, gen0_bytes, sres );
        if ( !gen_st.ok() )
        {
            std::cerr << "error: failed to build gen-0 seed copy: " << gen_st << "\n";
            return kExitErr;
        }
    }

    learnability_probe::ProbeReport rep {};
    const Status st = learnability_probe::run_full_learnability_probe( gen0_bytes, opts.cfg, rep );
    if ( !st.ok() )
    {
        std::cerr << "error: probe execution failed: " << st << "\n";
        return kExitErr;
    }
    print_report( std::cout, rep );
    if ( opts.strict_exit && ( !rep.p1.pass || !rep.p2.pass || !rep.p3.pass || !rep.p4.pass ) )
    {
        return kExitErr;
    }
    return kExitOk;
}
