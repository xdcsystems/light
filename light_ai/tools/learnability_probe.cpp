// SPDX-License-Identifier: MIT
// tools/learnability_probe.cpp
// PR-PROBE-05: Honest read-only Learnability Probe (P1-P4, P4 context, RUNAWAY, CPU-only opt-in modes) on gen-0.
// Strictly da_stdp_gate = 0; never opens or writes A/B slots.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "biocore/gen0_seed.hpp"
#include "core/bion_format.hpp"
#include "core/file_io.hpp"
#include "core/perf_clock.hpp"
#include "gen0_seed_cli.hpp"
#include "learnability_probe_lib.hpp"
#include "p4_context_probe.hpp"
#include "p6a_stdp_probe.hpp"
#include "p6d_random_probe.hpp"

namespace
{

constexpr int kExitOk = 0;
constexpr int kExitErr = 1;
constexpr int kExitBadCli = learnability_probe::kExitBadCli;
constexpr std::size_t kMaxBionLoadBytes = 64u * 1024u * 1024u;
constexpr std::size_t kMaxDoubleTokenLen = 63u;

struct CliOptions
{
    std::string bion_path;
    std::string json_out_path;
    std::string commit { "unknown" };
    std::string probe_name {};
    uint64_t gen0_seed { 0x2026122400000001uLL };
    learnability_probe::ProbeConfig cfg {};
    bool use_bion_file { false };
    bool p4_context_only { false };
    bool p6a_stdp_only { false };
    bool p6b_stdp_only { false };
    bool p6d_random_only { false };
    bool p6a_train_pairs_set { false };
    uint64_t master_seed { p6a_stdp_probe::kDefaultMasterSeed };
    uint64_t master_seed_2 { p6a_stdp_probe::kP6cSeed2MasterSeed };
    uint32_t p6a_train_pairs { p6a_stdp_probe::kDefaultTrainPairs };
    uint32_t p6a_control_pairs { p6a_stdp_probe::kDefaultControlPairs };
    uint32_t p6a_eval_trials { p6a_stdp_probe::kDefaultEvalTrialsPerSit };
    double p6a_timeout_sec { p6a_stdp_probe::kDefaultTimeoutSec };
    bool non_p4_flag_passed { false };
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

bool parse_seed_list( const std::string_view sv, std::vector<uint64_t>& out )
{
    if ( sv.empty() )
    {
        return false;
    }
    std::vector<uint64_t> parsed;
    std::size_t pos = 0u;
    while ( pos <= sv.size() )
    {
        const std::size_t comma = sv.find( ',', pos );
        const std::size_t len = ( comma == std::string_view::npos ) ? ( sv.size() - pos ) : ( comma - pos );
        uint64_t val = 0uLL;
        if ( !gen0_cli::parse_u64( sv.substr( pos, len ), val ) )
        {
            return false;
        }
        parsed.push_back( val );
        if ( comma == std::string_view::npos )
        {
            break;
        }
        pos = comma + 1u;
    }
    out = std::move( parsed );
    return true;
}

bool apply_core_value_opt( const std::string_view arg, const std::string_view val, CliOptions& out, bool& matched )
{
    matched = true;
    if ( arg == "--bion" )
    {
        out.bion_path = std::string( val );
        out.use_bion_file = true;
        out.non_p4_flag_passed = true;
        return !out.bion_path.empty();
    }
    if ( arg == "--seed" )
    {
        out.non_p4_flag_passed = true;
        return gen0_cli::parse_u64( val, out.gen0_seed );
    }
    if ( arg == "--trials" )
    {
        out.non_p4_flag_passed = true;
        return parse_u32_opt( val, out.cfg.trials );
    }
    if ( arg == "--warmup-ticks" )
    {
        out.non_p4_flag_passed = true;
        return parse_u32_opt( val, out.cfg.warmup_ticks );
    }
    if ( arg == "--ticks-per-trial" )
    {
        out.non_p4_flag_passed = true;
        return parse_u32_opt( val, out.cfg.ticks_per_trial );
    }
    if ( arg == "--bias-na" )
    {
        out.non_p4_flag_passed = true;
        return parse_double_opt( val, out.cfg.p2_bias_na );
    }
    if ( arg == "--tau-syn-ms" )
    {
        double parsed = 0.0;
        if ( !parse_double_opt( val, parsed ) || parsed < 0.0 )
        {
            return false;
        }
        out.cfg.tau_syn_ms = ( parsed == 0.0 ) ? 0.0 : parsed;
        out.non_p4_flag_passed = true;
        return true;
    }
    if ( arg == "--input-na" )
    {
        out.non_p4_flag_passed = true;
        return parse_double_opt( val, out.cfg.input_current_na );
    }
    if ( arg == "--json-out" )
    {
        out.json_out_path = std::string( val );
        return !out.json_out_path.empty();
    }
    if ( arg == "--commit" )
    {
        out.commit = std::string( val );
        return !out.commit.empty();
    }
    matched = false;
    return false;
}

bool apply_flag_opt( const std::string_view arg, CliOptions& out ) noexcept
{
    if ( arg == "--strict-exit" )
    {
        out.strict_exit = true;
        return true;
    }
    if ( arg == "--async-input" )
    {
        out.cfg.async_input_enabled = true;
        out.non_p4_flag_passed = true;
        return true;
    }
    if ( arg == "--p4-context-only" )
    {
        out.p4_context_only = true;
        return true;
    }
    if ( arg == "--p6a-stdp-only" )
    {
        out.p6a_stdp_only = true;
        return true;
    }
    if ( arg == "--p6b-stdp-only" )
    {
        out.p6b_stdp_only = true;
        return true;
    }
    if ( arg == "--p6d-random-only" )
    {
        out.p6d_random_only = true;
        return true;
    }
    if ( arg == "--skip-p3" )
    {
        out.cfg.skip_p3 = true;
        out.non_p4_flag_passed = true;
        return true;
    }
    if ( arg == "--skip-p4" )
    {
        out.cfg.skip_p4 = true;
        out.non_p4_flag_passed = true;
        return true;
    }
    return false;
}

bool apply_mode_value_opt( const std::string_view arg, const std::string_view val, CliOptions& out )
{
    if ( arg == "--extra-seeds" )
    {
        return parse_seed_list( val, out.cfg.extra_seeds );
    }
    out.non_p4_flag_passed = true;
    if ( arg == "--g-axial" )
    {
        double parsed = 0.0;
        if ( !parse_double_opt( val, parsed ) || parsed <= 0.0 )
        {
            return false;
        }
        out.cfg.axial_conductance = parsed;
        return true;
    }
    if ( arg == "--async-spread" )
    {
        return parse_double_opt( val, out.cfg.async_current_spread );
    }
    if ( arg == "--async-max-delay-ms" )
    {
        return parse_double_opt( val, out.cfg.async_max_delay_ms );
    }
    if ( arg == "--async-seed" )
    {
        return gen0_cli::parse_u64( val, out.cfg.async_seed );
    }
    if ( arg == "--noise-sigma-na" )
    {
        double parsed = 0.0;
        if ( !parse_double_opt( val, parsed ) || parsed < 0.0 )
        {
            return false;
        }
        out.cfg.noise_sigma_na = parsed;
        out.cfg.noise_enabled = ( parsed > 0.0 );
        return true;
    }
    if ( arg == "--noise-tau-ms" )
    {
        return parse_double_opt( val, out.cfg.noise_tau_corr_ms ) && ( out.cfg.noise_tau_corr_ms > 0.0 );
    }
    if ( arg == "--noise-update-ticks" )
    {
        return parse_u32_opt( val, out.cfg.noise_update_ticks );
    }
    if ( arg == "--noise-pre-ticks" )
    {
        return parse_u32_opt( val, out.cfg.noise_pre_ticks );
    }
    if ( arg == "--noise-seed" )
    {
        return gen0_cli::parse_u64( val, out.cfg.noise_seed );
    }
    return false;
}

bool apply_p6a_value_opt( const std::string_view arg, const std::string_view val, CliOptions& out )
{
    if ( arg == "--master-seed" )
    {
        return gen0_cli::parse_u64( val, out.master_seed );
    }
    if ( arg == "--master-seed-2" )
    {
        return gen0_cli::parse_u64( val, out.master_seed_2 );
    }
    if ( arg == "--p6a-train-pairs" )
    {
        out.p6a_train_pairs_set = true;
        return parse_u32_opt( val, out.p6a_train_pairs );
    }
    if ( arg == "--p6a-control-pairs" )
    {
        return parse_u32_opt( val, out.p6a_control_pairs );
    }
    if ( arg == "--p6a-eval-trials" )
    {
        return parse_u32_opt( val, out.p6a_eval_trials );
    }
    if ( arg == "--p6a-timeout-sec" )
    {
        return parse_double_opt( val, out.p6a_timeout_sec ) && ( out.p6a_timeout_sec >= 0.0 );
    }
    if ( arg == "--probe-name" )
    {
        if ( val.empty() )
        {
            return false;
        }
        out.probe_name = std::string( val );
        return true;
    }
    return false;
}

int validate_exclusive_mode_flags( const CliOptions& opts ) noexcept
{
    return p6d_random_probe::validate_exclusive_mode_flags_4_rc(
        opts.p4_context_only, opts.p6a_stdp_only, opts.p6b_stdp_only, opts.p6d_random_only );
}

bool parse_cli( const int argc, const char* const* const argv, CliOptions& out )
{
    for ( int i = 1; i < argc; ++i )
    {
        const std::string_view arg( argv[i] );
        if ( arg == "--help" || arg == "-h" )
        {
            out.help = true;
            return true;
        }
        if ( apply_flag_opt( arg, out ) )
        {
            continue;
        }
        if ( ( i + 1 ) >= argc )
        {
            return false;
        }
        const std::string_view val( argv[++i] );
        bool matched = false;
        const bool core_ok = apply_core_value_opt( arg, val, out, matched );
        if ( matched )
        {
            if ( !core_ok )
            {
                return false;
            }
            continue;
        }
        if ( !apply_mode_value_opt( arg, val, out ) && !apply_p6a_value_opt( arg, val, out ) )
        {
            return false;
        }
    }
    return true;
}

void print_usage( std::ostream& os )
{
    os << "Usage: learnability_probe [--bion <gen0_copy.bion> | --seed <u64>] "
       << "[--trials N] [--warmup-ticks W] [--ticks-per-trial T] "
       << "[--bias-na X] [--input-na X] [--tau-syn-ms X] [--g-axial X] "
       << "[--async-input] [--async-spread X] [--async-max-delay-ms X] [--async-seed <u64>] "
       << "[--noise-sigma-na X] [--noise-tau-ms X] [--noise-update-ticks N] [--noise-pre-ticks N] "
       << "[--noise-seed <u64>] [--extra-seeds s1,s2,s3] [--skip-p3] [--skip-p4] "
       << "[--p4-context-only] [--p6a-stdp-only] [--p6b-stdp-only] [--p6d-random-only] "
       << "[--master-seed <u64>] [--master-seed-2 <u64>] "
       << "[--p6a-train-pairs N] [--p6a-control-pairs N] "
       << "[--p6a-eval-trials N] [--p6a-timeout-sec S] [--probe-name <name>] [--json-out <path>] [--commit <sha>] [--strict-exit]\n";
}

int load_or_build_gen0_bytes( const CliOptions& opts, std::vector<uint8_t>& out_bytes )
{
    if ( opts.use_bion_file )
    {
        if ( learnability_probe::is_forbidden_ab_slot_path( opts.bion_path ) )
        {
            std::cerr << "error: refusing to open A/B slot path directly; pass a copy of gen-0\n";
            return kExitBadCli;
        }
        const Status rd = core::read_file_bytes(
            opts.bion_path, out_bytes, sizeof( bion::HeaderV15 ), kMaxBionLoadBytes );
        if ( !rd.ok() )
        {
            std::cerr << "error: failed to read bion copy: " << rd << "\n";
            return kExitErr;
        }
        return kExitOk;
    }
    biocore::Gen0SeedConfig scfg {};
    scfg.seed = opts.gen0_seed;
    biocore::Gen0SeedResult sres {};
    const Status gen_st = biocore::build_gen0_seed_bion( scfg, out_bytes, sres );
    if ( !gen_st.ok() )
    {
        std::cerr << "error: failed to build gen-0 seed copy: " << gen_st << "\n";
        return kExitErr;
    }
    return kExitOk;
}

void print_p1_section( std::ostream& os, const learnability_probe::P1Report& p1, const double bias_na )
{
    os << "[P1] Weight Monotonicity Sweep (bias=" << bias_na << " nA):\n";
    for ( const auto& pt : p1.points )
    {
        os << "  w=" << pt.weight << " -> mean=" << pt.stats.mean << " sd=" << pt.stats.stddev
           << " ci95=[" << pt.stats.ci95_low << ", " << pt.stats.ci95_high
           << "] in_mean=" << pt.input_stats.mean << " n=" << pt.stats.n << "\n";
    }
    if ( learnability_probe::p1_has_degenerate_ci( p1 ) )
    {
        os << "  note: " << learnability_probe::kDegenerateCiNote << "\n";
    }
    os << "  P1_VERDICT: " << pass_fail_label( p1.pass )
       << " (strictly_monotonic=" << flag_bit( p1.strictly_monotonic )
       << " non_decreasing=" << flag_bit( p1.non_decreasing ) << ")\n\n";
}

void print_p2_section( std::ostream& os, const learnability_probe::P2Report& p2 )
{
    os << "[P2] Weight Shift 0.45 -> 0.49 (bias=" << p2.bias_na << " nA, n=" << p2.stats_045.n << "):\n";
    os << "  w=0.45 -> mean=" << p2.stats_045.mean << " ci95=["
       << p2.stats_045.ci95_low << ", " << p2.stats_045.ci95_high
       << "] in_mean=" << p2.input_stats_045.mean << "\n";
    os << "  w=0.49 -> mean=" << p2.stats_049.mean << " ci95=["
       << p2.stats_049.ci95_low << ", " << p2.stats_049.ci95_high
       << "] in_mean=" << p2.input_stats_049.mean << "\n";
    if ( learnability_probe::p2_has_degenerate_ci( p2 ) )
    {
        os << "  note: " << learnability_probe::kDegenerateCiNote << "\n";
    }
    os << "  P2_VERDICT: " << pass_fail_label( p2.pass )
       << " (ci_disjoint=" << flag_bit( p2.ci_disjoint )
       << " mean_increased=" << flag_bit( p2.mean_increased ) << ")\n\n";
}

void print_p3_section( std::ostream& os, const learnability_probe::P3Report& p3 )
{
    os << "[P3] Subthreshold Bias Sweep (0..8.5 nA; only < 8.0 nA counts for PASS; P1+P2 repeated):\n"
       << "  note: silent checks measurement-window no_stim_spikes only (excludes no_stim_pre_window_spikes)\n";
    for ( const auto& pt : p3.sweep )
    {
        const char* const info_tag = pt.informational_only ? " [info]" : "";
        os << "  bias=" << pt.bias_na << " nA" << info_tag
           << ": no_stim_spikes=" << pt.no_stim_spikes
           << " no_stim_in=" << pt.no_stim_input_spikes
           << " no_stim_pre=" << pt.no_stim_pre_window_spikes
           << " silent=" << flag_bit( pt.silent_without_stim )
           << " p1_pass=" << flag_bit( pt.p1.pass )
           << " p1_nd=" << flag_bit( pt.p1.non_decreasing )
           << " p2_pass=" << flag_bit( pt.p2.pass )
           << " m045=" << pt.p2.stats_045.mean << " m049=" << pt.p2.stats_049.mean
           << " in045=" << pt.p2.input_stats_045.mean << " in049=" << pt.p2.input_stats_049.mean << "\n";
        os << "    p1_means:";
        for ( const auto& wp : pt.p1.points )
        {
            os << " w=" << wp.weight << ":" << wp.stats.mean << "(in=" << wp.input_stats.mean << ")";
        }
        os << "\n";
    }
    os << "  P3_VERDICT: " << pass_fail_label( p3.pass );
    if ( p3.pass )
    {
        os << " (best_bias_na=" << p3.best_bias_na << ")";
    }
    os << " all_criteria_pass=" << flag_bit( p3.all_criteria_pass );
    if ( p3.all_criteria_pass )
    {
        os << " (best_all_criteria_bias_na=" << p3.best_all_criteria_bias_na << ")";
    }
    os << "\n\n";
}

void print_p4_section( std::ostream& os, const learnability_probe::P4Report& p4 )
{
    os << "[P4] BG Channel Selection (" << p4.updates_performed
       << " alternating bg_cognitive_arbiter_step updates, no hints; eval w/o updates, threshold>=0.90):\n"
       << "  note: P4 evaluation repeats an identical deterministic call (Wilson 95% CI is degenerate)\n"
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

void print_extra_seeds_section( std::ostream& os, const std::vector<learnability_probe::ExtraSeedRun>& runs )
{
    if ( runs.empty() )
    {
        return;
    }
    os << "\n[EXTRA_SEEDS] P1 + P2 Repeat across " << runs.size() << " Seeds (all reported):\n";
    for ( std::size_t i = 0u; i < runs.size(); ++i )
    {
        const learnability_probe::ExtraSeedRun& r = runs[i];
        os << "  seed[" << i << "]=" << learnability_probe::format_seed_hex( r.seed )
           << " rng_seed=" << learnability_probe::format_seed_hex( r.rng_seed )
           << " async_seed=" << learnability_probe::format_seed_hex( r.async_seed )
           << " noise_seed=" << learnability_probe::format_seed_hex( r.noise_seed )
           << " p1_pass=" << flag_bit( r.p1.pass )
           << " p1_nd=" << flag_bit( r.p1.non_decreasing )
           << " p2_pass=" << flag_bit( r.p2.pass )
           << " m045=" << r.p2.stats_045.mean << " ci045=[" << r.p2.stats_045.ci95_low << ", " << r.p2.stats_045.ci95_high << "]"
           << " m049=" << r.p2.stats_049.mean << " ci049=[" << r.p2.stats_049.ci95_low << ", " << r.p2.stats_049.ci95_high << "]\n";
        os << "    p1_means:";
        for ( const auto& wp : r.p1.points )
        {
            os << " w=" << wp.weight << ":" << wp.stats.mean;
        }
        os << "\n";
    }
}

void print_runaway_regime( std::ostream& os, const learnability_probe::RunawayRegimeReport& r )
{
    os << "  regime (bias=" << r.bias_na << " nA, w=" << r.weight << "): stim_spikes=" << r.stim_spikes
       << " tail_10ms_spikes=" << r.tail_spikes
       << " peak_hz_stim=" << r.peak_rate_hz_stim << " peak_hz_post=" << r.peak_rate_hz_post
       << " flags=" << r.invariant_flags << " max_abs_vm=" << r.max_abs_vm_mv
       << " runaway=" << flag_bit( r.runaway ) << "\n";
    os << "    post_spikes=" << r.post_spikes << "\n";
}

void print_runaway_section( std::ostream& os, const learnability_probe::RunawayCheckReport& r )
{
    os << "\n[RUNAWAY] Self-Excitation Stability Check (tau_syn_ms=" << r.tau_syn_ms
       << " charge_scale=" << r.charge_scale_factor
       << "x, all neurons, bias in {0, 6, 7.5} nA kept post-stim; synchronous input only, OU noise OFF):\n";
    for ( const auto& reg : r.regimes )
    {
        print_runaway_regime( os, reg );
    }
    os << "  RUNAWAY_VERDICT: " << ( r.any_runaway ? "RUNAWAY_DETECTED" : "STABLE" ) << "\n";
}

void print_report( std::ostream& os,
                   const learnability_probe::ProbeReport& rep,
                   const learnability_probe::ProbeConfig& cfg,
                   const learnability_probe::ProbeJsonMeta& meta )
{
    os << std::fixed << std::setprecision( 4 );
    os << "Learnability Probe (da_stdp_gate=0, CPU-only, A/B slots untouched)\n";
    os << "Meta: commit=" << meta.commit << " seed=" << meta.seed
       << " rng_seed=" << learnability_probe::format_seed_hex( cfg.rng_seed )
       << " gen0_sha256=" << meta.gen0_sha256
       << " tau_syn_ms=" << cfg.tau_syn_ms
       << " g_axial=" << cfg.axial_conductance
       << " warmup_ticks=" << cfg.warmup_ticks
       << " ticks_per_trial=" << cfg.ticks_per_trial
       << " trials=" << cfg.trials
       << " duration_sec=" << meta.duration_sec << "\n";
    os << "Modes: async_input=" << flag_bit( cfg.async_input_enabled )
       << " async_spread=" << cfg.async_current_spread
       << " async_max_delay_ms=" << cfg.async_max_delay_ms
       << " async_seed=" << learnability_probe::format_seed_hex( cfg.async_seed )
       << " noise_enabled=" << flag_bit( cfg.noise_enabled )
       << " noise_sigma_na=" << cfg.noise_sigma_na
       << " noise_tau_ms=" << cfg.noise_tau_corr_ms
       << " noise_update_ticks=" << cfg.noise_update_ticks
       << " noise_pre_ticks=" << cfg.noise_pre_ticks
       << " noise_seed=" << learnability_probe::format_seed_hex( cfg.noise_seed )
       << " skip_p3=" << flag_bit( cfg.skip_p3 )
       << " skip_p4=" << flag_bit( cfg.skip_p4 )
       << " extra_seeds=" << cfg.extra_seeds.size() << "\n";
    os << "Topology: neurons=" << rep.active_neurons << " synapses=" << rep.active_synapses
       << " target_exc_synapses=" << rep.target_exc_synapses << "\n\n";
    print_p1_section( os, rep.p1, rep.p2.bias_na );
    print_p2_section( os, rep.p2 );
    if ( cfg.skip_p3 )
    {
        os << "[P3] SKIPPED\n\n";
    }
    else
    {
        print_p3_section( os, rep.p3 );
    }
    if ( cfg.skip_p4 )
    {
        os << "[P4] SKIPPED\n";
    }
    else
    {
        print_p4_section( os, rep.p4 );
    }
    print_extra_seeds_section( os, rep.extra_seed_runs );
    print_runaway_section( os, rep.runaway );
}

bool write_json_file( const std::string& path,
                      const learnability_probe::ProbeReport& rep,
                      const learnability_probe::ProbeConfig& cfg,
                      const learnability_probe::ProbeJsonMeta& meta )
{
    std::ofstream ofs( path, std::ios::binary | std::ios::trunc );
    if ( !ofs.is_open() )
    {
        return false;
    }
    learnability_probe::format_learnability_json( rep, cfg, meta, ofs );
    ofs.flush();
    ofs.close();
    return ofs.good();
}

bool write_p4_context_json_file( const std::string& path,
                                 const p4_context_probe::P4ContextReport& rep,
                                 const p4_context_probe::P4ContextJsonMeta& meta )
{
    std::ofstream ofs( path, std::ios::binary | std::ios::trunc );
    if ( !ofs.is_open() )
    {
        return false;
    }
    p4_context_probe::format_p4_context_json( rep, meta, ofs );
    ofs.flush();
    ofs.close();
    return ofs.good();
}

int run_p4_context_only_mode( const CliOptions& opts )
{
    if ( opts.non_p4_flag_passed )
    {
        std::cerr << "warning: --p4-context-only ignores non-P4 probe flags "
                  << "(only --extra-seeds, --json-out, --commit, --strict-exit apply)\n";
    }
    const PerfClock::time_point t0 = PerfClock::now();
    const std::vector<uint64_t> seeds = opts.cfg.extra_seeds.empty()
                                            ? p4_context_probe::default_predefined_seeds()
                                            : opts.cfg.extra_seeds;
    p4_context_probe::P4ContextReport rep {};
    const Status st = p4_context_probe::run_p4_context_suite(
        seeds, p4_context_probe::kTrainUpdates, p4_context_probe::kEvalTrialsPerSit, rep );
    if ( !st.ok() )
    {
        std::cerr << "error: p4_context probe failed: " << st << "\n";
        return kExitErr;
    }
    p4_context_probe::P4ContextJsonMeta meta {};
    meta.commit = opts.commit;
    meta.duration_ms = ms_since( t0 );
    meta.duration_sec = meta.duration_ms / 1000.0;
    if ( !opts.json_out_path.empty() && !write_p4_context_json_file( opts.json_out_path, rep, meta ) )
    {
        std::cerr << "error: failed to write json report: " << opts.json_out_path << "\n";
        return kExitErr;
    }
    p4_context_probe::format_p4_context_text( std::cout, rep, meta );
    if ( opts.strict_exit && !rep.overall_pass )
    {
        return kExitErr;
    }
    return kExitOk;
}

bool write_p6a_json_file( const std::string& path,
                          const p6a_stdp_probe::P6aReport& rep,
                          const p6a_stdp_probe::P6aConfig& cfg,
                          const p6a_stdp_probe::P6aJsonMeta& meta )
{
    std::ofstream ofs( path, std::ios::binary | std::ios::trunc );
    if ( !ofs.is_open() )
    {
        return false;
    }
    p6a_stdp_probe::format_p6a_json( rep, cfg, meta, ofs );
    ofs.flush();
    ofs.close();
    return ofs.good();
}

int run_p6a_stdp_only_mode( const CliOptions& opts )
{
    const PerfClock::time_point t0 = PerfClock::now();
    std::vector<uint8_t> gen0_bytes;
    const int load_rc = load_or_build_gen0_bytes( opts, gen0_bytes );
    if ( load_rc != kExitOk )
    {
        return load_rc;
    }
    p6a_stdp_probe::P6aConfig cfg = opts.p6b_stdp_only
                                        ? p6a_stdp_probe::make_default_p6b_config()
                                        : p6a_stdp_probe::make_default_p6a_config();
    if ( opts.p6a_train_pairs_set || !opts.p6b_stdp_only )
    {
        cfg.train_pairs = opts.p6a_train_pairs;
    }
    cfg.control_pairs = opts.p6a_control_pairs;
    cfg.eval_trials_per_sit = opts.p6a_eval_trials;
    cfg.timeout_sec = opts.p6a_timeout_sec;
    cfg.base.warmup_ticks = opts.cfg.warmup_ticks;
    cfg.base.ticks_per_trial = opts.cfg.ticks_per_trial;
    cfg.base.rng_seed = opts.master_seed;
    if ( opts.p6b_stdp_only )
    {
        cfg.check_ref_1000 = p6a_stdp_probe::should_check_ref_1000(
            opts.use_bion_file, opts.gen0_seed, opts.master_seed,
            cfg.base.warmup_ticks, cfg.base.ticks_per_trial, cfg.train_pairs );
    }

    p6a_stdp_probe::P6aReport rep {};
    const Status st = p6a_stdp_probe::run_p6a_stdp_probe( gen0_bytes, opts.gen0_seed, cfg, rep );
    if ( !st.ok() )
    {
        std::cerr << "error: p6a_stdp probe failed: " << st << "\n";
        return kExitErr;
    }
    p6a_stdp_probe::P6aJsonMeta meta {};
    meta.commit = opts.commit;
    meta.probe_name = opts.probe_name;
    meta.duration_ms = ms_since( t0 );
    meta.duration_sec = meta.duration_ms / 1000.0;
    if ( !opts.json_out_path.empty() && !write_p6a_json_file( opts.json_out_path, rep, cfg, meta ) )
    {
        std::cerr << "error: failed to write json report: " << opts.json_out_path << "\n";
        return kExitErr;
    }
    p6a_stdp_probe::format_p6a_text( std::cout, rep, cfg, meta );
    if ( opts.strict_exit && !rep.overall_pass )
    {
        return kExitErr;
    }
    return kExitOk;
}

bool write_p6d_json_file( const std::string& path,
                          const p6d_random_probe::P6dReport& rep,
                          const p6d_random_probe::P6dConfig& cfg,
                          const p6a_stdp_probe::P6aJsonMeta& meta )
{
    std::ofstream ofs( path, std::ios::binary | std::ios::trunc );
    if ( !ofs.is_open() )
    {
        return false;
    }
    const std::string body = p6d_random_probe::format_p6d_json( rep, cfg, meta );
    ofs.write( body.data(), static_cast<std::streamsize>( body.size() ) );
    ofs.flush();
    ofs.close();
    return ofs.good();
}

bool any_extra_seed_failed( const std::vector<learnability_probe::ExtraSeedRun>& runs ) noexcept
{
    return std::any_of( runs.cbegin(), runs.cend(), []( const learnability_probe::ExtraSeedRun& r ) {
        return !r.p1.pass || !r.p2.pass;
    } );
}

bool full_probe_failed( const CliOptions& opts, const learnability_probe::ProbeReport& rep ) noexcept
{
    const bool p3_failed = !opts.cfg.skip_p3 && !rep.p3.pass;
    const bool p4_failed = !opts.cfg.skip_p4 && !rep.p4.pass;
    const bool extra_failed = any_extra_seed_failed( rep.extra_seed_runs );
    return !rep.p1.pass || !rep.p2.pass || p3_failed || p4_failed || rep.runaway.any_runaway || extra_failed;
}

int run_p6d_random_only_mode( const CliOptions& opts )
{
    const PerfClock::time_point t0 = PerfClock::now();
    std::vector<uint8_t> gen0_bytes;
    const int load_rc = load_or_build_gen0_bytes( opts, gen0_bytes );
    if ( load_rc != kExitOk )
    {
        return load_rc;
    }
    p6d_random_probe::P6dConfig cfg = p6d_random_probe::make_default_p6d_config();
    cfg.base.base.warmup_ticks = opts.cfg.warmup_ticks;
    cfg.base.base.ticks_per_trial = opts.cfg.ticks_per_trial;
    cfg.master_seed_1 = opts.master_seed;
    cfg.master_seed_2 = opts.master_seed_2;
    if ( opts.p6a_train_pairs_set )
    {
        cfg.base.train_pairs = opts.p6a_train_pairs;
    }
    cfg.base.eval_trials_per_sit = opts.p6a_eval_trials;
    cfg.base.timeout_sec = opts.p6a_timeout_sec;

    p6d_random_probe::P6dReport rep {};
    const Status st = p6d_random_probe::run_p6d_random_probe( gen0_bytes, opts.gen0_seed, cfg, rep );
    if ( !st.ok() )
    {
        std::cerr << "error: p6d_random probe failed: " << st << "\n";
        return kExitErr;
    }
    p6a_stdp_probe::P6aJsonMeta meta {};
    meta.commit = opts.commit;
    meta.probe_name = opts.probe_name.empty() ? std::string( "PR-PROBE-06d" ) : opts.probe_name;
    meta.duration_ms = ms_since( t0 );
    meta.duration_sec = meta.duration_ms / 1000.0;
    if ( !opts.json_out_path.empty() && !write_p6d_json_file( opts.json_out_path, rep, cfg, meta ) )
    {
        std::cerr << "error: failed to write json report: " << opts.json_out_path << "\n";
        return kExitErr;
    }
    p6d_random_probe::format_p6d_text( std::cout, rep, cfg, meta );
    if ( opts.strict_exit && !rep.overall_pass )
    {
        return kExitErr;
    }
    return kExitOk;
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
    if ( !opts.json_out_path.empty() && learnability_probe::is_forbidden_ab_slot_path( opts.json_out_path ) )
    {
        std::cerr << "error: refusing to write json output to production A/B slot path\n";
        return kExitBadCli;
    }
    const int mode_rc = validate_exclusive_mode_flags( opts );
    if ( mode_rc != kExitOk )
    {
        std::cerr << "error: only one of --p4-context-only, --p6a-stdp-only, --p6b-stdp-only, --p6d-random-only may be specified\n";
        return mode_rc;
    }
    if ( opts.p4_context_only )
    {
        return run_p4_context_only_mode( opts );
    }
    if ( opts.p6a_stdp_only || opts.p6b_stdp_only )
    {
        return run_p6a_stdp_only_mode( opts );
    }
    if ( opts.p6d_random_only )
    {
        return run_p6d_random_only_mode( opts );
    }

    const PerfClock::time_point t0 = PerfClock::now();
    std::vector<uint8_t> gen0_bytes;
    const int load_rc = load_or_build_gen0_bytes( opts, gen0_bytes );
    if ( load_rc != kExitOk )
    {
        return load_rc;
    }

    learnability_probe::ProbeReport rep {};
    const Status st = learnability_probe::run_full_learnability_probe( gen0_bytes, opts.cfg, rep );
    if ( !st.ok() )
    {
        std::cerr << "error: probe execution failed: " << st << "\n";
        return kExitErr;
    }

    learnability_probe::ProbeJsonMeta meta {};
    meta.commit = opts.commit;
    meta.gen0_sha256 = learnability_probe::sha256_hex( gen0_bytes.data(), gen0_bytes.size() );
    meta.seed = opts.use_bion_file ? std::string( "file" ) : learnability_probe::format_seed_hex( opts.gen0_seed );
    meta.duration_ms = ms_since( t0 );
    meta.duration_sec = meta.duration_ms / 1000.0;

    if ( !opts.json_out_path.empty() && !write_json_file( opts.json_out_path, rep, opts.cfg, meta ) )
    {
        std::cerr << "error: failed to write json report: " << opts.json_out_path << "\n";
        return kExitErr;
    }
    print_report( std::cout, rep, opts.cfg, meta );
    if ( opts.strict_exit && full_probe_failed( opts, rep ) )
    {
        return kExitErr;
    }
    return kExitOk;
}
