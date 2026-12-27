// SPDX-License-Identifier: MIT
// tools/speech_00a_probe.cpp
// PR-SPEECH-00a (Experiment A) CLI runner (supports full sieve, self-check-only, and single-cell execution).

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

#include "speech_00a_probe_lib.hpp"

namespace
{

bool parse_u32_arg( const std::string_view text, uint32_t& out ) noexcept
{
    uint32_t val = 0u;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const std::from_chars_result res = std::from_chars( begin, end, val );
    if ( ( res.ec != std::errc {} ) || ( res.ptr != end ) || ( val == 0u ) || ( val > 1000000u ) )
    {
        return false;
    }
    out = val;
    return true;
}

bool parse_conn_type( const std::string_view val, speech_00a::ConnectionType& out ) noexcept
{
    if ( val == "bin1b_frozen" )
    {
        out = speech_00a::ConnectionType::Bin1bFrozen;
        return true;
    }
    if ( val == "int4_frozen" )
    {
        out = speech_00a::ConnectionType::Int4Frozen;
        return true;
    }
    if ( val == "int4_plastic" )
    {
        out = speech_00a::ConnectionType::Int4Plastic;
        return true;
    }
    if ( val == "int16_delta" )
    {
        out = speech_00a::ConnectionType::Int16Delta;
        return true;
    }
    return false;
}

bool parse_run_mode_cell( const std::string_view val, speech_00a::RunMode& out ) noexcept
{
    if ( val == "lesson" )
    {
        out = speech_00a::RunMode::Lesson;
        return true;
    }
    if ( val == "shuffled" )
    {
        out = speech_00a::RunMode::Shuffled;
        return true;
    }
    if ( val == "da_zero" )
    {
        out = speech_00a::RunMode::DaZero;
        return true;
    }
    if ( val == "gate_zero" )
    {
        out = speech_00a::RunMode::GateZero;
        return true;
    }
    return false;
}

bool apply_single_cell_param_flag( const std::string_view arg,
                                   const std::string_view val,
                                   speech_00a::SieveRunConfig& parsed ) noexcept
{
    if ( arg == "--reward-schedule" )
    {
        if ( val == "per_step" )
        {
            parsed.single_reward_schedule = speech_00a::RewardSchedule::PerStep;
            return true;
        }
        if ( val == "per_pair" )
        {
            parsed.single_reward_schedule = speech_00a::RewardSchedule::PerPair;
            return true;
        }
        return false;
    }
    if ( arg == "--density" )
    {
        if ( val == "0.10" )
        {
            parsed.single_density = speech_00a::kDensityLow;
            return true;
        }
        if ( val == "0.30" )
        {
            parsed.single_density = speech_00a::kDensityHigh;
            return true;
        }
        return false;
    }
    if ( arg == "--plastic-fraction" )
    {
        if ( val == "0.07" )
        {
            parsed.plastic_fraction = speech_00a::kPlasticFractionHybrid;
            return true;
        }
        if ( val == "1.0" )
        {
            parsed.plastic_fraction = speech_00a::kPlasticFractionFull;
            return true;
        }
        return false;
    }
    if ( arg == "--seed-idx" )
    {
        uint32_t idx = 0u;
        if ( !parse_u32_arg( val, idx ) || ( idx >= speech_00a::kAllSeeds.size() ) )
        {
            return false;
        }
        parsed.single_seed = speech_00a::kAllSeeds[idx];
        return true;
    }
    return false;
}

bool apply_single_cell_flag( const std::string_view arg,
                             const std::string_view val,
                             speech_00a::SieveRunConfig& parsed ) noexcept
{
    if ( arg == "--run-mode" )
    {
        if ( val == "sieve" )
        {
            parsed.self_check_only = false;
            parsed.single_cell_mode = false;
            return true;
        }
        if ( val == "self_check" )
        {
            parsed.self_check_only = true;
            parsed.single_cell_mode = false;
            return true;
        }
        if ( val == "single_cell" )
        {
            parsed.self_check_only = false;
            parsed.single_cell_mode = true;
            return true;
        }
        return false;
    }
    if ( arg == "--conn-type" )
    {
        return parse_conn_type( val, parsed.single_conn_type );
    }
    if ( arg == "--cell-mode" )
    {
        return parse_run_mode_cell( val, parsed.single_mode );
    }
    return apply_single_cell_param_flag( arg, val, parsed );
}

bool apply_cli_flag( const std::string_view arg, const std::string_view val, speech_00a::SieveRunConfig& parsed )
{
    if ( arg == "--train-trials" )
    {
        return parse_u32_arg( val, parsed.train_trials );
    }
    if ( arg == "--eval-per-word" )
    {
        return parse_u32_arg( val, parsed.eval_per_word );
    }
    if ( arg == "--step-windows" )
    {
        return parse_u32_arg( val, parsed.step_windows );
    }
    if ( arg == "--noise-flips" )
    {
        if ( val == "0" )
        {
            parsed.noise_flips = 0u;
            return true;
        }
        return parse_u32_arg( val, parsed.noise_flips ) && ( parsed.noise_flips <= 16u );
    }
    if ( ( arg == "--json-out" ) && ( !val.empty() ) )
    {
        parsed.json_out_path = std::string( val );
        return true;
    }
    return apply_single_cell_flag( arg, val, parsed );
}

bool parse_cli( const int argc, const char* const* const argv, speech_00a::SieveRunConfig& cfg )
{
    speech_00a::SieveRunConfig parsed = cfg;
    for ( int i = 1; i < argc; i += 2 )
    {
        if ( ( i + 1 ) >= argc )
        {
            return false;
        }
        if ( !apply_cli_flag( argv[i], argv[i + 1], parsed ) )
        {
            return false;
        }
    }
    cfg = parsed;
    return true;
}

}  // namespace

int main( const int argc, char* const* const argv )
{
    speech_00a::SieveRunConfig cfg {};
    if ( !parse_cli( argc, argv, cfg ) )
    {
        std::cerr << "Usage: speech_00a_probe [--run-mode sieve|self_check|single_cell] "
                     "[--conn-type bin1b_frozen|int4_frozen|int4_plastic|int16_delta] "
                     "[--density 0.10|0.30] [--plastic-fraction 0.07|1.0] [--seed-idx 0|1|2] "
                     "[--cell-mode lesson|shuffled|da_zero|gate_zero] [--reward-schedule per_step|per_pair] "
                     "[--train-trials N] [--eval-per-word N] [--step-windows N] [--noise-flips N] [--json-out PATH]\n";
        return 2;
    }
    speech_00a::SieveReport rep {};
    const Status st = speech_00a::run_sieve_experiment( cfg, rep );
    if ( !st.ok() )
    {
        std::cerr << "speech_00a_probe failed: " << st.what() << "\n";
        return 1;
    }
    if ( !cfg.json_out_path.empty() )
    {
        std::ofstream ofs( cfg.json_out_path, std::ios::out | std::ios::trunc );
        if ( !ofs.is_open() )
        {
            std::cerr << "failed to open output json: " << cfg.json_out_path << "\n";
            return 1;
        }
        speech_00a::write_report_json( ofs, rep );
        ofs.flush();
        if ( !ofs.good() )
        {
            std::cerr << "failed to write output json: " << cfg.json_out_path << "\n";
            return 1;
        }
        return rep.self_check.passed ? 0 : 1;
    }
    speech_00a::write_report_json( std::cout, rep );
    std::cout.flush();
    return ( std::cout.good() && rep.self_check.passed ) ? 0 : 1;
}
