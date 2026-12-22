// SPDX-License-Identifier: MIT
// modules/curiosity/curiosity_main.cpp
// Standalone A55 sandboxed web-foraging daemon (zero biocore/sqlite3/GPU/NPU/libssl1.1 deps).

#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <charconv>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "allowlist_config.hpp"
#include "core/log.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"
#include "curiosity_https_fetch.hpp"
#include "curiosity_ipc.hpp"
#include "sys/process_env.hpp"
#include "sys/signal_waiter.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitFatal = 1;
    constexpr int kExitBadCli = 2;
    constexpr int kExitStartup = 3;

    struct CliOptions
    {
        std::string allowlist_path = "/etc/light_ai/allowlist_curiosity.json";
        std::string socket_path = "/run/light_ai_curiosity/curiosity.sock";
        std::string ca_bundle_path;
        light_ai::curiosity::PeerAuthPolicy peer_auth;
        bool help_only = false;
    };

    void print_usage()
    {
        std::cerr << "Usage: light-ai-curiosity [--allowlist <path>] [--socket <path>] "
                     "[--ca-bundle <path>] [--allowed-uid <uid>] [--allowed-gid <gid>]\n";
    }

    bool parse_u32_arg( const std::string_view text, uint32_t& out ) noexcept
    {
        uint32_t val = 0u;
        const auto [ptr, ec] = std::from_chars( text.data(), text.data() + text.size(), val );
        if ( ec != std::errc{} || ptr != text.data() + text.size() )
        {
            return false;
        }
        out = val;
        return true;
    }

    bool apply_cli_flag(
        const std::string_view arg,
        const std::string_view val,
        CliOptions& out ) noexcept
    {
        if ( arg == "--allowlist" )
        {
            out.allowlist_path.assign( val );
            return true;
        }
        if ( arg == "--socket" )
        {
            out.socket_path.assign( val );
            return true;
        }
        if ( arg == "--ca-bundle" )
        {
            out.ca_bundle_path.assign( val );
            return true;
        }
        uint32_t num_val = 0u;
        if ( !parse_u32_arg( val, num_val ) )
        {
            return false;
        }
        if ( arg == "--allowed-uid" )
        {
            out.peer_auth.check_uid = true;
            out.peer_auth.expected_uid = static_cast<uid_t>( num_val );
            return true;
        }
        if ( arg == "--allowed-gid" )
        {
            out.peer_auth.check_gid = true;
            out.peer_auth.expected_gid = static_cast<gid_t>( num_val );
            return true;
        }
        return false;
    }

    bool parse_cli( const std::vector<std::string_view>& args, CliOptions& out ) noexcept
    {
        std::size_t i = 1u;
        while ( i < args.size() )
        {
            const std::string_view arg = args[i];
            if ( arg == "--help" || arg == "-h" )
            {
                out.help_only = true;
                return true;
            }
            if ( i + 1u >= args.size() || !apply_cli_flag( arg, args[i + 1u], out ) )
            {
                return false;
            }
            i += 2u;
        }
        return true;
    }

    int detect_systemd_listen_fd() noexcept
    {
        const char* const listen_pid_env = std::getenv( "LISTEN_PID" );
        const char* const listen_fds_env = std::getenv( "LISTEN_FDS" );
        if ( listen_pid_env == nullptr || listen_fds_env == nullptr )
        {
            return -1;
        }
        uint32_t env_pid = 0u;
        uint32_t count = 0u;
        const bool ok_env = parse_u32_arg( listen_pid_env, env_pid ) && parse_u32_arg( listen_fds_env, count ) &&
                            env_pid == static_cast<uint32_t>( ::getpid() ) && count == 1u;
        (void)::unsetenv( "LISTEN_PID" );
        (void)::unsetenv( "LISTEN_FDS" );
        if ( !ok_env )
        {
            return -1;
        }
        constexpr int sd_listen_fd_start = 3;
        int sock_domain = 0;
        int sock_type = 0;
        socklen_t opt_len = sizeof( sock_domain );
        if ( ::getsockopt( sd_listen_fd_start, SOL_SOCKET, SO_DOMAIN, &sock_domain, &opt_len ) != 0 ||
             sock_domain != AF_UNIX )
        {
            return -1;
        }
        opt_len = sizeof( sock_type );
        if ( ::getsockopt( sd_listen_fd_start, SOL_SOCKET, SO_TYPE, &sock_type, &opt_len ) != 0 ||
             sock_type != SOCK_SEQPACKET )
        {
            return -1;
        }
        const int fd_flags = ::fcntl( sd_listen_fd_start, F_GETFD, 0 );
        const int fl_flags = ::fcntl( sd_listen_fd_start, F_GETFL, 0 );
        if ( fd_flags < 0 || fl_flags < 0 ||
             ::fcntl( sd_listen_fd_start, F_SETFD, fd_flags | FD_CLOEXEC ) != 0 ||
             ::fcntl( sd_listen_fd_start, F_SETFL, fl_flags | O_NONBLOCK ) != 0 )
        {
            return -1;
        }
        return sd_listen_fd_start;
    }

    int run_curiosity_daemon( const CliOptions& cli, const Log& log )
    {
        light_ai::curiosity::CuriosityWorkerConfig cfg{};
        cfg.socket_path = cli.socket_path;
        cfg.peer_auth = cli.peer_auth;
        const Status cfg_st = light_ai::curiosity::load_allowlist_file( cli.allowlist_path, cfg.allowlist );
        if ( !cfg_st.ok() )
        {
            log.error() << "curiosity: failed to load allowlist: " << cfg_st;
            return kExitStartup;
        }

        light_ai::curiosity::PinnedHttpsConfig https_cfg{};
        https_cfg.ca_bundle_path = cli.ca_bundle_path;
        https_cfg.allow_loopback_for_test = false;
        light_ai::curiosity::PinnedHttpsFetcher https_fetcher;
        const Status https_st = https_fetcher.init( https_cfg );
        if ( !https_st.ok() )
        {
            log.error() << "curiosity: failed to initialize OpenSSL 3.x HTTPS transport: " << https_st;
            return kExitStartup;
        }
        cfg.fetch_fn = &light_ai::curiosity::pinned_https_fetch_callback;
        cfg.fetch_ctx = &https_fetcher;

        const ProcessEnv env;
        StopFlag stop;
        SignalWaiter sigs( env, stop );
        const SignalWaiter::Armed armed( sigs );
        (void)armed;

        light_ai::curiosity::CuriosityServer server( std::move( cfg ), log );
        const int inherited_fd = detect_systemd_listen_fd();
        const Status start_st = server.start( inherited_fd );
        if ( !start_st.ok() )
        {
            log.error() << "curiosity: failed to start socket server: " << start_st;
            return kExitStartup;
        }
        log.info() << "curiosity: listening on " << cli.socket_path;
        const Status run_st = server.run( stop );
        if ( !run_st.ok() )
        {
            log.error() << "curiosity: server loop error: " << run_st;
            return kExitFatal;
        }
        return kExitOk;
    }
}  // namespace

int main( int argc, char** argv )
{
    const Log log( std::cout, std::cerr, Log::Level::Info );
    try
    {
        CliOptions cli{};
        if ( !parse_cli( std::vector<std::string_view>( argv, argv + argc ), cli ) )
        {
            print_usage();
            return kExitBadCli;
        }
        if ( cli.help_only )
        {
            print_usage();
            return kExitOk;
        }
        return run_curiosity_daemon( cli, log );
    }
    catch ( const std::exception& ex )
    {
        log.error() << "curiosity: unhandled exception: " << ex.what();
        return kExitFatal;
    }
}
