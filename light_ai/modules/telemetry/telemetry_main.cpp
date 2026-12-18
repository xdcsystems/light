// SPDX-License-Identifier: MIT
// modules/telemetry/telemetry_main.cpp
// Standalone read-only SHM -> HTTP/SSE telemetry daemon (< 10 MiB RSS, 0 AI/SSL deps).

#include <unistd.h>

#include <cstddef>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/log.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "http_server.hpp"
#include "shm_reader.hpp"
#include "sys/process_env.hpp"
#include "sys/rpath_verify.hpp"
#include "sys/signal_waiter.hpp"
#include "telemetry_config.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitFatal = 1;
    constexpr int kExitBadCli = 2;
    constexpr int kExitStartup = 3;

    void print_usage() { std::cerr << "Usage: light-ai-telemetry [--config <path>]\n"; }

    bool parse_cli( const std::vector<std::string_view>& args, std::string& out_config_path, bool& out_help )
    {
        out_config_path = "/etc/light_ai/telemetry.conf";
        out_help = false;
        for ( size_t i = 1u; i < args.size(); ++i )
        {
            const std::string_view arg = args[i];
            if ( arg == "--help" || arg == "-h" )
            {
                out_help = true;
                return true;
            }
            if ( arg == "--config" && i + 1u < args.size() )
            {
                ++i;
                out_config_path.assign( args[i] );
                continue;
            }
            return false;
        }
        return true;
    }
}  // namespace

int main( int argc, char** argv )
{
    const Log log( std::cout, std::cerr, Log::Level::Info );
    std::string token;
    try
    {
        std::string config_path;
        bool help_only = false;
        if ( !parse_cli( std::vector<std::string_view>( argv, argv + argc ), config_path, help_only ) )
        {
            print_usage();
            return kExitBadCli;
        }
        if ( help_only )
        {
            print_usage();
            return kExitOk;
        }

        telemetry::TelemetryConfig cfg;
        const Status cfg_st = telemetry::load_telemetry_config( config_path, cfg, token );
        if ( !cfg_st.ok() )
        {
            telemetry::scrub_string( token );
            log.error() << "Telemetry config error (" << config_path << "): " << cfg_st << "\n";
            return kExitStartup;
        }

        const ProcessEnv env;
#ifdef LIGHT_AI_DEPS_LIB_PREFIX
        constexpr std::string_view deps_prefix = LIGHT_AI_DEPS_LIB_PREFIX;
#else
        constexpr std::string_view deps_prefix = light_ai::sys::kDefaultDepsLibPrefix;
#endif
        const Status rpath_st = light_ai::sys::verify_ffmpeg_rpath( deps_prefix, log );
        if ( !rpath_st.ok() )
        {
            telemetry::scrub_string( token );
            log.error() << "RPATH verification failed: " << rpath_st << "\n";
            return kExitStartup;
        }
        StopFlag stop;
        SignalWaiter waiter( env, stop );
        telemetry::TelemetryShmReader shm_reader( cfg.shm_name );
        telemetry::TelemetryHttpServer server( cfg, std::move( token ), shm_reader, log );
        telemetry::scrub_string( token );
        const Status st = server.start();
        if ( !st.ok() )
        {
            log.error() << "Telemetry HTTP server start failed: " << st << "\n";
            return kExitStartup;
        }
        log.info() << "light-ai-telemetry listening on " << cfg.bind_host << ":" << server.bound_port() << " shm=" << cfg.shm_name << "\n";
        {
            const SignalWaiter::Armed armed( waiter );
            server.run( stop );
        }
        return kExitOk;
    }
    catch ( const std::exception& ex )
    {
        // Log may allocate and throw again here; report through raw write(2) so the handler itself cannot throw.
        telemetry::scrub_string( token );
        constexpr std::string_view prefix = "Fatal telemetry error: ";
        const std::string_view what = ex.what();
        static_cast<void>( ::write( STDERR_FILENO, prefix.data(), prefix.size() ) );
        static_cast<void>( ::write( STDERR_FILENO, what.data(), what.size() ) );
        static_cast<void>( ::write( STDERR_FILENO, "\n", 1u ) );
        return kExitFatal;
    }
}
