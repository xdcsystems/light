// SPDX-License-Identifier: MIT
// tools/speech_00a_probe.cpp
// PR-SPEECH-00a (Experiment A) CLI runner: supports legacy sieve/self_check/single_cell plus
// Experiment A Redesign modes (track_a1_calibrate, track_a2_dev_select, exp_a_controls_dev,
// track_a1, track_a2, track_a1_seed, track_a2_seed, track_a1_aggregate, track_a2_aggregate).

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "speech_00a_exp_a_lib.hpp"

namespace
{

enum class CliMode : uint8_t
{
    LegacySieve = 0u,
    TrackA1Calibrate = 1u,
    TrackA2DevSelect = 2u,
    ExpAControlsDev = 3u,
    TrackA1 = 4u,
    TrackA2 = 5u,
    TrackA1Seed = 6u,
    TrackA2Seed = 7u,
    TrackA1Aggregate = 8u,
    TrackA2Aggregate = 9u
};

struct CliOptions
{
    CliMode mode = CliMode::LegacySieve;
    speech_00a::SieveRunConfig sieve {};
    uint32_t num_words = speech_00a::kTrackA1CalibratedNumWords;
    uint16_t active_hidden = speech_00a::kTrackA1CalibratedActiveHidden;
    uint32_t phase1_words = speech_00a::kTrackA2DefaultPhase1Words;
    uint32_t phase1_trials = speech_00a::kTrackA2DefaultPhase1Trials;
    uint32_t phase2_trials = speech_00a::kTrackA2DefaultPhase2Trials;
    uint32_t exp_seed_idx = 0u;
    double int4_scale_max = speech_00a::kReadoutInt4ScaleMax;
    std::string seed_json_dir {};
    bool num_words_set = false;
    bool active_hidden_set = false;
    bool noise_flips_set = false;
    bool eval_per_word_set = false;
};

bool parse_u32_arg( const std::string_view text, const uint32_t min_value, uint32_t& out ) noexcept
{
    uint32_t val = 0u;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const std::from_chars_result res = std::from_chars( begin, end, val );
    if ( ( res.ec != std::errc {} ) || ( res.ptr != end ) || ( val < min_value ) || ( val > 1000000u ) )
    {
        return false;
    }
    out = val;
    return true;
}

bool parse_positive_double_arg( const std::string_view text,
                                const double min_val,
                                const double max_val,
                                double& out ) noexcept
{
    if ( text.empty() )
    {
        return false;
    }
    const std::string buf( text );
    char* end_ptr = nullptr;
    const double val = std::strtod( buf.c_str(), &end_ptr );
    if ( ( end_ptr != ( buf.c_str() + buf.size() ) ) || ( !std::isfinite( val ) ) || ( val < min_val ) ||
         ( val > max_val ) )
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

bool apply_run_mode_flag( const std::string_view val, CliOptions& parsed ) noexcept
{
    if ( val == "sieve" )
    {
        parsed.mode = CliMode::LegacySieve;
        parsed.sieve.self_check_only = false;
        parsed.sieve.single_cell_mode = false;
        return true;
    }
    if ( val == "self_check" )
    {
        parsed.mode = CliMode::LegacySieve;
        parsed.sieve.self_check_only = true;
        parsed.sieve.single_cell_mode = false;
        return true;
    }
    if ( val == "single_cell" )
    {
        parsed.mode = CliMode::LegacySieve;
        parsed.sieve.self_check_only = false;
        parsed.sieve.single_cell_mode = true;
        return true;
    }
    if ( val == "track_a1_calibrate" )
    {
        parsed.mode = CliMode::TrackA1Calibrate;
        return true;
    }
    if ( val == "track_a2_dev_select" )
    {
        parsed.mode = CliMode::TrackA2DevSelect;
        return true;
    }
    if ( val == "exp_a_controls_dev" )
    {
        parsed.mode = CliMode::ExpAControlsDev;
        return true;
    }
    if ( val == "track_a1" )
    {
        parsed.mode = CliMode::TrackA1;
        return true;
    }
    if ( val == "track_a2" )
    {
        parsed.mode = CliMode::TrackA2;
        return true;
    }
    if ( val == "track_a1_seed" )
    {
        parsed.mode = CliMode::TrackA1Seed;
        return true;
    }
    if ( val == "track_a2_seed" )
    {
        parsed.mode = CliMode::TrackA2Seed;
        return true;
    }
    if ( val == "track_a1_aggregate" )
    {
        parsed.mode = CliMode::TrackA1Aggregate;
        return true;
    }
    if ( val == "track_a2_aggregate" )
    {
        parsed.mode = CliMode::TrackA2Aggregate;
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
        if ( !parse_u32_arg( val, 0u, idx ) || ( idx >= speech_00a::kDevSeeds.size() ) )
        {
            return false;
        }
        parsed.single_seed = speech_00a::kDevSeeds[idx];
        return true;
    }
    return false;
}

bool apply_exp_a_flag( const std::string_view arg, const std::string_view val, CliOptions& parsed )
{
    if ( arg == "--num-words" )
    {
        uint32_t nw = 0u;
        if ( !parse_u32_arg( val, 1u, nw ) || ( nw > speech_00a::kNumOrderedPairs ) )
        {
            return false;
        }
        parsed.num_words = nw;
        parsed.num_words_set = true;
        return true;
    }
    if ( arg == "--active-hidden" )
    {
        uint32_t ah = 0u;
        if ( !parse_u32_arg( val, 1u, ah ) || ( ah > speech_00a::kHiddenCount ) )
        {
            return false;
        }
        parsed.active_hidden = static_cast<uint16_t>( ah );
        parsed.active_hidden_set = true;
        return true;
    }
    if ( arg == "--phase1-words" )
    {
        return parse_u32_arg( val, 1u, parsed.phase1_words );
    }
    if ( arg == "--phase1-trials" )
    {
        return parse_u32_arg( val, 1u, parsed.phase1_trials );
    }
    if ( arg == "--phase2-trials" )
    {
        return parse_u32_arg( val, 1u, parsed.phase2_trials );
    }
    if ( arg == "--exp-seed-idx" )
    {
        uint32_t idx = 0u;
        if ( !parse_u32_arg( val, 0u, idx ) || ( idx >= speech_00a::kTrackA1NumSeeds ) )
        {
            return false;
        }
        parsed.exp_seed_idx = idx;
        return true;
    }
    if ( arg == "--int4-scale-max" )
    {
        return parse_positive_double_arg( val, speech_00a::kReadoutInitScale, speech_00a::kWeightMax,
                                          parsed.int4_scale_max );
    }
    if ( ( arg == "--seed-json-dir" ) && ( !val.empty() ) )
    {
        parsed.seed_json_dir = std::string( val );
        return true;
    }
    return false;
}

bool apply_cli_flag( const std::string_view arg, const std::string_view val, CliOptions& parsed )
{
    if ( arg == "--run-mode" )
    {
        return apply_run_mode_flag( val, parsed );
    }
    if ( arg == "--train-trials" )
    {
        return parse_u32_arg( val, 1u, parsed.sieve.train_trials );
    }
    if ( arg == "--eval-per-word" )
    {
        parsed.eval_per_word_set = true;
        return parse_u32_arg( val, 1u, parsed.sieve.eval_per_word );
    }
    if ( arg == "--step-windows" )
    {
        return parse_u32_arg( val, 1u, parsed.sieve.step_windows );
    }
    if ( arg == "--noise-flips" )
    {
        parsed.noise_flips_set = true;
        return parse_u32_arg( val, 0u, parsed.sieve.noise_flips ) && ( parsed.sieve.noise_flips <= 16u );
    }
    if ( ( arg == "--json-out" ) && ( !val.empty() ) )
    {
        parsed.sieve.json_out_path = std::string( val );
        return true;
    }
    if ( arg == "--conn-type" )
    {
        return parse_conn_type( val, parsed.sieve.single_conn_type );
    }
    if ( arg == "--cell-mode" )
    {
        return parse_run_mode_cell( val, parsed.sieve.single_mode );
    }
    if ( apply_exp_a_flag( arg, val, parsed ) )
    {
        return true;
    }
    return apply_single_cell_param_flag( arg, val, parsed.sieve );
}

bool parse_cli( const int argc, const char* const* const argv, CliOptions& opts )
{
    CliOptions parsed = opts;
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
    opts = parsed;
    return true;
}

template <typename WriteFn>
int emit_json_output( const std::string& path, WriteFn&& write_fn )
{
    if ( path.empty() )
    {
        write_fn( std::cout );
        return 0;
    }
    std::ofstream ofs( path, std::ios::out | std::ios::trunc );
    if ( !ofs.is_open() )
    {
        std::cerr << "failed to open output json: " << path << "\n";
        return 1;
    }
    write_fn( ofs );
    return 0;
}

bool load_json_blobs_from_dir( const std::string& dir_path, std::vector<std::string>& out_blobs )
{
    out_blobs.clear();
    if ( dir_path.empty() )
    {
        return false;
    }
    std::error_code ec {};
    if ( !std::filesystem::is_directory( dir_path, ec ) || ec )
    {
        return false;
    }
    std::vector<std::filesystem::path> files {};
    for ( const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator( dir_path, ec ) )
    {
        if ( ec )
        {
            return false;
        }
        if ( entry.is_regular_file( ec ) && ( entry.path().extension() == ".json" ) )
        {
            files.push_back( entry.path() );
        }
    }
    std::sort( files.begin(), files.end() );
    for ( const std::filesystem::path& p : files )
    {
        std::ifstream ifs( p );
        if ( !ifs.is_open() )
        {
            return false;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        out_blobs.push_back( ss.str() );
    }
    return !out_blobs.empty();
}

speech_00a::TrackA1Config make_track_a1_cfg( const CliOptions& opts,
                                             const uint32_t noise_flips,
                                             const uint32_t eval_pw )
{
    speech_00a::TrackA1Config cfg {};
    cfg.num_words = opts.num_words_set ? opts.num_words : speech_00a::kTrackA1CalibratedNumWords;
    cfg.noise_flips = opts.noise_flips_set ? noise_flips : speech_00a::kTrackA1CalibratedNoiseFlips;
    cfg.active_hidden = opts.active_hidden_set ? opts.active_hidden : speech_00a::kTrackA1CalibratedActiveHidden;
    cfg.train_trials = opts.sieve.train_trials;
    cfg.eval_per_word = eval_pw;
    cfg.step_windows = opts.sieve.step_windows;
    return cfg;
}

speech_00a::TrackA2Config make_track_a2_cfg( const CliOptions& opts,
                                             const uint32_t noise_flips,
                                             const uint32_t eval_pw )
{
    speech_00a::TrackA2Config cfg {};
    cfg.num_words = opts.num_words_set ? opts.num_words : speech_00a::kTrackA2CalibratedNumWords;
    cfg.phase1_words = opts.phase1_words;
    cfg.noise_flips = opts.noise_flips_set ? noise_flips : speech_00a::kTrackA2CalibratedNoiseFlips;
    cfg.active_hidden = opts.active_hidden_set ? opts.active_hidden : speech_00a::kTrackA2CalibratedActiveHidden;
    cfg.phase1_trials = opts.phase1_trials;
    cfg.phase2_trials = opts.phase2_trials;
    cfg.eval_per_word = eval_pw;
    cfg.step_windows = opts.sieve.step_windows;
    cfg.readout_int4_scale_max = opts.int4_scale_max;
    return cfg;
}

int run_exp_a_seed_or_aggregate( const CliOptions& opts, const uint32_t noise_flips, const uint32_t eval_pw )
{
    if ( opts.mode == CliMode::TrackA1Seed )
    {
        const speech_00a::TrackA1Config cfg = make_track_a1_cfg( opts, noise_flips, eval_pw );
        const uint64_t seed = speech_00a::kTrackA1Seeds[opts.exp_seed_idx];
        speech_00a::TrackA1SeedRow row {};
        const Status st = speech_00a::run_track_a1_seed_row( cfg, seed, row );
        if ( !st.ok() )
        {
            std::cerr << "track_a1_seed failed: " << st.what() << "\n";
            return 1;
        }
        return emit_json_output( opts.sieve.json_out_path,
                                 [&]( std::ostream& os ) { speech_00a::write_track_a1_seed_json( os, cfg, row ); } );
    }
    if ( opts.mode == CliMode::TrackA2Seed )
    {
        const speech_00a::TrackA2Config cfg = make_track_a2_cfg( opts, noise_flips, eval_pw );
        const uint64_t seed = speech_00a::kTrackA2Seeds[opts.exp_seed_idx];
        speech_00a::TrackA2SeedRow row {};
        const Status st = speech_00a::run_track_a2_seed_row( cfg, seed, row );
        if ( !st.ok() )
        {
            std::cerr << "track_a2_seed failed: " << st.what() << "\n";
            return 1;
        }
        return emit_json_output( opts.sieve.json_out_path,
                                 [&]( std::ostream& os ) { speech_00a::write_track_a2_seed_json( os, cfg, row ); } );
    }
    std::vector<std::string> blobs {};
    if ( !load_json_blobs_from_dir( opts.seed_json_dir, blobs ) )
    {
        std::cerr << "failed to read seed json directory: " << opts.seed_json_dir << "\n";
        return 1;
    }
    if ( opts.mode == CliMode::TrackA1Aggregate )
    {
        speech_00a::TrackA1Report rep {};
        const Status st = speech_00a::aggregate_track_a1_seed_jsons( blobs, rep );
        if ( !st.ok() )
        {
            std::cerr << "track_a1_aggregate failed: " << st.what() << "\n";
            return 1;
        }
        return emit_json_output( opts.sieve.json_out_path,
                                 [&]( std::ostream& os ) { speech_00a::write_track_a1_report_json( os, rep ); } );
    }
    speech_00a::TrackA2Report rep {};
    const Status st = speech_00a::aggregate_track_a2_seed_jsons( blobs, rep );
    if ( !st.ok() )
    {
        std::cerr << "track_a2_aggregate failed: " << st.what() << "\n";
        return 1;
    }
    return emit_json_output( opts.sieve.json_out_path,
                             [&]( std::ostream& os ) { speech_00a::write_track_a2_report_json( os, rep ); } );
}

int run_exp_a_cli_mode( const CliOptions& opts )
{
    const uint32_t noise_flips = opts.noise_flips_set ? opts.sieve.noise_flips : speech_00a::kTrackA1CalibratedNoiseFlips;
    const uint32_t eval_pw = opts.eval_per_word_set ? opts.sieve.eval_per_word : speech_00a::kTrackA1WinEvalPerWord;
    if ( ( opts.mode == CliMode::TrackA1Seed ) || ( opts.mode == CliMode::TrackA2Seed ) ||
         ( opts.mode == CliMode::TrackA1Aggregate ) || ( opts.mode == CliMode::TrackA2Aggregate ) )
    {
        return run_exp_a_seed_or_aggregate( opts, noise_flips, eval_pw );
    }
    const std::vector<uint64_t> dev_seeds { speech_00a::kDevSeeds.cbegin(), speech_00a::kDevSeeds.cend() };
    if ( opts.mode == CliMode::TrackA1Calibrate )
    {
        const std::vector<speech_00a::TrackA1CalibCandidate> grid {
            { 8u, 3u, 64u, 0.0, 0.0, 0.0, 0.0, false, false },
            { 12u, 3u, 64u, 0.0, 0.0, 0.0, 0.0, false, false },
            { 12u, 4u, 64u, 0.0, 0.0, 0.0, 0.0, false, false },
            { 12u, 5u, 48u, 0.0, 0.0, 0.0, 0.0, false, false },
            { 16u, 4u, 48u, 0.0, 0.0, 0.0, 0.0, false, false },
        };
        speech_00a::TrackA1CalibReport rep {};
        const Status st = speech_00a::run_track_a1_calibrate_ref(
            dev_seeds, opts.sieve.train_trials, eval_pw, opts.sieve.step_windows, grid, rep );
        if ( !st.ok() )
        {
            std::cerr << "track_a1_calibrate failed: " << st.what() << "\n";
            return 1;
        }
        return emit_json_output( opts.sieve.json_out_path,
                                 [&]( std::ostream& os ) { speech_00a::write_track_a1_calib_json( os, rep ); } );
    }
    if ( opts.mode == CliMode::TrackA2DevSelect )
    {
        const speech_00a::TrackA2Config cfg = make_track_a2_cfg( opts, noise_flips, eval_pw );
        speech_00a::TrackA2DevSelectReport rep {};
        const Status st = speech_00a::run_track_a2_dev_select( cfg, dev_seeds, rep );
        if ( !st.ok() )
        {
            std::cerr << "track_a2_dev_select failed: " << st.what() << "\n";
            return 1;
        }
        return emit_json_output( opts.sieve.json_out_path,
                                 [&]( std::ostream& os ) { speech_00a::write_track_a2_dev_select_json( os, rep ); } );
    }
    if ( opts.mode == CliMode::ExpAControlsDev )
    {
        speech_00a::ExpAControlsReport rep {};
        const Status st = speech_00a::run_exp_a_controls(
            dev_seeds, opts.num_words, noise_flips, opts.active_hidden, opts.sieve.train_trials, eval_pw,
            opts.sieve.step_windows, false, rep );
        if ( !st.ok() )
        {
            std::cerr << "exp_a_controls_dev failed: " << st.what() << "\n";
            return 1;
        }
        return emit_json_output( opts.sieve.json_out_path,
                                 [&]( std::ostream& os ) { speech_00a::write_exp_a_controls_json( os, rep ); } );
    }
    if ( opts.mode == CliMode::TrackA1 )
    {
        const speech_00a::TrackA1Config cfg = make_track_a1_cfg( opts, noise_flips, eval_pw );
        speech_00a::TrackA1Report rep {};
        const Status st = speech_00a::run_track_a1_experiment( cfg, rep );
        if ( !st.ok() )
        {
            std::cerr << "track_a1 failed: " << st.what() << "\n";
            return 1;
        }
        return emit_json_output( opts.sieve.json_out_path,
                                 [&]( std::ostream& os ) { speech_00a::write_track_a1_report_json( os, rep ); } );
    }
    const speech_00a::TrackA2Config cfg = make_track_a2_cfg( opts, noise_flips, eval_pw );
    speech_00a::TrackA2Report rep {};
    const Status st = speech_00a::run_track_a2_experiment( cfg, rep );
    if ( !st.ok() )
    {
        std::cerr << "track_a2 failed: " << st.what() << "\n";
        return 1;
    }
    return emit_json_output( opts.sieve.json_out_path,
                             [&]( std::ostream& os ) { speech_00a::write_track_a2_report_json( os, rep ); } );
}

}  // namespace

int main( const int argc, char* const* const argv )
{
    CliOptions opts {};
    if ( !parse_cli( argc, argv, opts ) )
    {
        std::cerr << "Usage: speech_00a_probe [--run-mode sieve|self_check|single_cell|track_a1_calibrate|"
                     "track_a2_dev_select|exp_a_controls_dev|track_a1|track_a2|track_a1_seed|track_a2_seed|"
                     "track_a1_aggregate|track_a2_aggregate] "
                     "[--conn-type bin1b_frozen|int4_frozen|int4_plastic|int16_delta] "
                     "[--density 0.10|0.30] [--plastic-fraction 0.07|1.0] [--seed-idx 0|1] "
                     "[--exp-seed-idx 0..11] [--seed-json-dir DIR] [--int4-scale-max FLOAT] "
                     "[--cell-mode lesson|shuffled|da_zero|gate_zero] [--reward-schedule per_step|per_pair] "
                     "[--num-words N] [--active-hidden N] [--phase1-words N] [--phase1-trials N] [--phase2-trials N] "
                     "[--train-trials N] [--eval-per-word N] [--step-windows N] [--noise-flips N] [--json-out PATH]\n";
        return 2;
    }
    if ( opts.mode != CliMode::LegacySieve )
    {
        return run_exp_a_cli_mode( opts );
    }
    speech_00a::SieveReport rep {};
    const Status st = speech_00a::run_sieve_experiment( opts.sieve, rep );
    if ( !st.ok() )
    {
        std::cerr << "speech_00a_probe failed: " << st.what() << "\n";
        return 1;
    }
    return emit_json_output( opts.sieve.json_out_path,
                             [&]( std::ostream& os ) { speech_00a::write_report_json( os, rep ); } );
}
