// SPDX-License-Identifier: MIT
// tools/speech_00a_probe.cpp
// PR-SPEECH-00a (Experiment A) CLI runner.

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

bool parse_cli( const int argc, const char* const* argv, speech_00a::SieveRunConfig& cfg )
{
    speech_00a::SieveRunConfig parsed = cfg;
    for ( int i = 1; i < argc; ++i )
    {
        const std::string_view arg( argv[i] );
        if ( ( arg == "--train-trials" ) && ( ( i + 1 ) < argc ) )
        {
            ++i;
            if ( !parse_u32_arg( argv[i], parsed.train_trials ) )
            {
                return false;
            }
            continue;
        }
        if ( ( arg == "--eval-per-word" ) && ( ( i + 1 ) < argc ) )
        {
            ++i;
            if ( !parse_u32_arg( argv[i], parsed.eval_per_word ) )
            {
                return false;
            }
            continue;
        }
        if ( ( arg == "--step-windows" ) && ( ( i + 1 ) < argc ) )
        {
            ++i;
            if ( !parse_u32_arg( argv[i], parsed.step_windows ) )
            {
                return false;
            }
            continue;
        }
        if ( ( arg == "--noise-flips" ) && ( ( i + 1 ) < argc ) )
        {
            ++i;
            if ( !parse_u32_arg( argv[i], parsed.noise_flips ) || ( parsed.noise_flips > 16u ) )
            {
                return false;
            }
            continue;
        }
        if ( ( arg == "--json-out" ) && ( ( i + 1 ) < argc ) )
        {
            ++i;
            const std::string_view path( argv[i] );
            if ( path.empty() )
            {
                return false;
            }
            parsed.json_out_path = std::string( path );
            continue;
        }
        return false;
    }
    cfg = parsed;
    return true;
}

}  // namespace

// NOLINTNEXTLINE(misc-const-correctness): the standard fixes the type of main's argv as char**
int main( const int argc, char** argv )
{
    speech_00a::SieveRunConfig cfg {};
    if ( !parse_cli( argc, argv, cfg ) )
    {
        std::cerr << "Usage: speech_00a_probe [--train-trials N] [--eval-per-word N] "
                     "[--step-windows N] [--noise-flips N] [--json-out PATH]\n";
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
        return 0;
    }
    speech_00a::write_report_json( std::cout, rep );
    std::cout.flush();
    return std::cout.good() ? 0 : 1;
}
