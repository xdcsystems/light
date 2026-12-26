// SPDX-License-Identifier: MIT
// modules/guard/guard_main.cpp
// Standalone fail-closed on-board safety supervisor (PR-GUARD-01b, < 16 MiB RSS, 0 AI/media/DB deps).

#include <unistd.h>

#include <exception>
#include <iostream>
#include <string_view>
#include <vector>

#include "core/log.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "guard_daemon.hpp"
#include "sys/process_env.hpp"
#include "sys/sd_watchdog.hpp"
#include "sys/signal_waiter.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitFatal = 1;
    constexpr int kExitBadCli = 2;
    constexpr int kExitStartup = 3;

    void print_usage()
    {
        std::cerr << "Usage: aurora-guard [--config <path>] [--shm-name <name>] [--guard-shm-name <name>]\n"
                     "                    [--socket-path <path>] [--incident-dir <dir>]\n"
                     "                    [--sysfs-root <dir>] [--proc-root <dir>] [--meminfo-path <path>]\n"
                     "                    [--cgroup-dir <dir>] [--extra-cgroup-dir <dir>]\n"
                     "                    [--state-dir <dir>] [--slot-file <path>] [--thermal-temp-path <path>]\n"
                     "                    [--core-pid <pid>] [--core-pid-file <path>] [--core-comm <name>]\n"
                     "                    [--allowed-uid <uid>] [--no-host-hb] [--post-300k] [--no-cma-required]\n";
    }
}  // namespace

int main( int argc, char** argv )
{
    const Log log( std::cout, std::cerr, Log::Level::Info );
    try
    {
        light_ai::guard::GuardDaemonConfig cfg {};
        bool help_only = false;
        const Status cli_st =
            light_ai::guard::parse_guard_cli( std::vector<std::string_view>( argv, argv + argc ), cfg, help_only );
        if ( !cli_st.ok() )
        {
            // The Status printer binds to an lvalue Line, so the text goes first.
            log.error() << "aurora-guard: bad command line: " << cli_st << "\n";
            print_usage();
            return kExitBadCli;
        }
        if ( help_only )
        {
            print_usage();
            return kExitOk;
        }

        const ProcessEnv env;
        StopFlag stop;
        SignalWaiter waiter( env, stop );
        SdWatchdog watchdog;

        light_ai::guard::GuardDaemon daemon {};
        const Status init_st = daemon.init( cfg, log );
        if ( !init_st.ok() )
        {
            return kExitStartup;
        }

        {
            const SignalWaiter::Armed armed( waiter );
            return daemon.run( stop, watchdog, log );
        }
    }
    catch ( const std::exception& ex )
    {
        constexpr std::string_view prefix = "Fatal aurora-guard error: ";
        const std::string_view what = ex.what();
        static_cast<void>( ::write( STDERR_FILENO, prefix.data(), prefix.size() ) );
        static_cast<void>( ::write( STDERR_FILENO, what.data(), what.size() ) );
        static_cast<void>( ::write( STDERR_FILENO, "\n", 1u ) );
        return kExitFatal;
    }
}
