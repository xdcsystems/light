// SPDX-License-Identifier: MIT
// Security and functional unit tests for modules/telemetry (Master Plan v3.0 s1684, s4.5.5).

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "check.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "fixed_buf.hpp"
#include "http_server.hpp"
#include "shm_reader.hpp"
#include "suites.hpp"
#include "telemetry_config.hpp"
#include "telemetry_json.hpp"

namespace
{
    struct ScopedShm
    {
        std::string name;
        int fd = -1;
        void* map = nullptr;

        ~ScopedShm()
        {
            if ( map != nullptr )
            {
                ::munmap( map, sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> ) );
            }
            if ( fd >= 0 )
            {
                ::close( fd );
            }
            if ( !name.empty() )
            {
                ::shm_unlink( name.c_str() );
            }
        }
    };

    struct ScopedTempDir
    {
        std::filesystem::path dir;
        ~ScopedTempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all( dir, ec );
        }
    };

    bool write_file_mode( const std::filesystem::path& p, const std::string& content, const mode_t mode )
    {
        std::ofstream ofs( p, std::ios::binary | std::ios::trunc );
        if ( !ofs.is_open() )
        {
            return false;
        }
        ofs.write( content.data(), static_cast<std::streamsize>( content.size() ) );
        ofs.close();
        return ::chmod( p.c_str(), mode ) == 0;
    }

    int connect_loopback( const uint16_t port )
    {
        const int fd = ::socket( AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0 );
        if ( fd < 0 )
        {
            return -1;
        }
        sockaddr_in sa {};
        sa.sin_family = AF_INET;
        sa.sin_port = htons( port );
        ::inet_pton( AF_INET, "127.0.0.1", &sa.sin_addr );
        if ( ::connect( fd, reinterpret_cast<const sockaddr*>( &sa ), sizeof( sa ) ) != 0 )
        {
            ::close( fd );
            return -1;
        }
        return fd;
    }

    void pump_server_ms( telemetry::TelemetryHttpServer& srv, const uint64_t duration_ms )
    {
        const auto start = std::chrono::steady_clock::now();
        bool done = false;
        while ( !done )
        {
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>( std::chrono::steady_clock::now() - start ).count();
            const uint64_t now_ms = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>( std::chrono::steady_clock::now().time_since_epoch() ).count() );
            (void)srv.step( now_ms, 5, -1 );
            if ( elapsed >= static_cast<long long>( duration_ms ) )
            {
                done = true;
            }
        }
    }

    std::string send_http_and_pump( telemetry::TelemetryHttpServer& srv, const uint16_t port, const std::string& raw_req )
    {
        const int cfd = connect_loopback( port );
        if ( cfd < 0 )
        {
            return {};
        }
        size_t sent = 0u;
        while ( sent < raw_req.size() )
        {
            const ssize_t n = ::send( cfd, raw_req.data() + sent, raw_req.size() - sent, MSG_NOSIGNAL );
            if ( n <= 0 )
            {
                ::close( cfd );
                return {};
            }
            sent += static_cast<size_t>( n );
        }

        const int flags = ::fcntl( cfd, F_GETFL, 0 );
        (void)::fcntl( cfd, F_SETFL, flags | O_NONBLOCK );

        std::string resp;
        char buf[1024] {};
        for ( int round = 0; round < 60; ++round )
        {
            pump_server_ms( srv, 5u );
            bool eof = false;
            for ( int r = 0; r < 8; ++r )
            {
                const ssize_t nr = ::recv( cfd, buf, sizeof( buf ), 0 );
                if ( nr > 0 )
                {
                    resp.append( buf, static_cast<size_t>( nr ) );
                    continue;
                }
                if ( nr == 0 )
                {
                    eof = true;
                }
                break;
            }
            if ( eof )
            {
                break;
            }
        }
        ::close( cfd );
        return resp;
    }

    void test_config_and_auth( TestRun& t )
    {
        CHECK( t, telemetry::is_loopback_address( "127.0.0.1" ) );
        CHECK( t, telemetry::is_loopback_address( "::1" ) );
        CHECK( t, telemetry::is_loopback_address( "localhost" ) );
        CHECK( t, !telemetry::is_loopback_address( "0.0.0.0" ) );
        CHECK( t, !telemetry::is_loopback_address( "::" ) );
        CHECK( t, !telemetry::is_loopback_address( "10.0.0.5" ) );

        CHECK( t, telemetry::constant_time_equals( "secret-token-42", "secret-token-42" ) );
        CHECK( t, !telemetry::constant_time_equals( "secret-token-42", "secret-token-43" ) );
        CHECK( t, !telemetry::constant_time_equals( "secret-token-42", "xecret-token-42" ) );
        CHECK( t, !telemetry::constant_time_equals( "secret-token-42", "secret-token-4" ) );
        CHECK( t, !telemetry::constant_time_equals( "", "" ) );

        ScopedTempDir tmp;
        tmp.dir = std::filesystem::current_path() / ( "telemetry_cfg_test_" + std::to_string( ::getpid() ) );
        std::filesystem::create_directories( tmp.dir );

        const std::filesystem::path bad_perm_tok = tmp.dir / "bad_perm.tok";
        const std::filesystem::path empty_tok = tmp.dir / "empty.tok";
        const std::filesystem::path ok_tok = tmp.dir / "ok.tok";
        CHECK( t, write_file_mode( bad_perm_tok, "abc123\n", 0644 ) );
        CHECK( t, write_file_mode( empty_tok, "  \n", 0600 ) );
        CHECK( t, write_file_mode( ok_tok, "tok_0600_secret\n", 0600 ) );

        std::string loaded;
        CHECK( t, telemetry::load_bearer_token( bad_perm_tok.string(), loaded ).code() == Errc::Invalid );
        CHECK( t, telemetry::load_bearer_token( empty_tok.string(), loaded ).code() == Errc::Invalid );
        CHECK( t, telemetry::load_bearer_token( ok_tok.string(), loaded ).ok() );
        CHECK_EQ( t, loaded, std::string( "tok_0600_secret" ) );

        const std::filesystem::path lan_no_tok = tmp.dir / "lan_no_tok.conf";
        CHECK( t, write_file_mode( lan_no_tok, "[telemetry]\nbind_host = 0.0.0.0\nport = 8088\n", 0600 ) );
        telemetry::TelemetryConfig cfg;
        CHECK( t, telemetry::load_telemetry_config( lan_no_tok.string(), cfg, loaded ).code() == Errc::Invalid );

        const std::filesystem::path bad_sse_ini = tmp.dir / "bad_sse.conf";
        CHECK( t, write_file_mode( bad_sse_ini, "[telemetry]\nmax_sse_clients = 8\n", 0600 ) );
        CHECK( t, telemetry::load_telemetry_config( bad_sse_ini.string(), cfg, loaded ).code() == Errc::Invalid );

        const std::filesystem::path loop_ini = tmp.dir / "loop.conf";
        CHECK( t, write_file_mode( loop_ini, "[telemetry]\nbind_host = 127.0.0.1\nport = 8088\n", 0600 ) );
        CHECK( t, telemetry::load_telemetry_config( loop_ini.string(), cfg, loaded ).ok() );
        CHECK_EQ( t, cfg.max_sse_clients, 4u );
        CHECK_EQ( t, cfg.write_timeout_ms, 5000u );
    }

    void test_token_and_config_hardening( TestRun& t )
    {
        ScopedTempDir tmp;
        tmp.dir = std::filesystem::current_path() / ( "telemetry_tok_harden_" + std::to_string( ::getpid() ) );
        std::filesystem::create_directories( tmp.dir );

        const std::filesystem::path crlf_tok = tmp.dir / "crlf.tok";
        const std::filesystem::path huge_tok = tmp.dir / "huge.tok";
        const std::filesystem::path lf_tok = tmp.dir / "embedded_lf.tok";
        const std::filesystem::path nul_tok = tmp.dir / "embedded_nul.tok";
        CHECK( t, write_file_mode( crlf_tok, "  tok_trailing_crlf\r\n", 0600 ) );
        CHECK( t, write_file_mode( huge_tok, std::string( 4097u, 'x' ), 0600 ) );
        CHECK( t, write_file_mode( lf_tok, "tok_line1\ntok_line2\n", 0600 ) );
        CHECK( t, write_file_mode( nul_tok, std::string( "tok_a\0tok_b\n", 12u ), 0600 ) );

        std::string loaded;
        CHECK( t, telemetry::load_bearer_token( crlf_tok.string(), loaded ).ok() );
        CHECK_EQ( t, loaded, std::string( "tok_trailing_crlf" ) );
        CHECK( t, telemetry::load_bearer_token( huge_tok.string(), loaded ).code() == Errc::Invalid );
        CHECK( t, telemetry::load_bearer_token( lf_tok.string(), loaded ).code() == Errc::Invalid );
        CHECK( t, telemetry::load_bearer_token( nul_tok.string(), loaded ).code() == Errc::Invalid );

        const std::filesystem::path huge_cfg = tmp.dir / "huge.conf";
        CHECK( t, write_file_mode( huge_cfg, std::string( 65537u, ' ' ), 0600 ) );
        telemetry::TelemetryConfig cfg;
        cfg.port = 9191u;
        CHECK( t, telemetry::load_telemetry_config( huge_cfg.string(), cfg, loaded ).code() == Errc::Invalid );
        CHECK_EQ( t, cfg.port, static_cast<uint16_t>( 9191u ) );
    }

    void init_test_shm( ScopedShm& shm, const std::string& name )
    {
        shm.name = name;
        ::shm_unlink( shm.name.c_str() );
        shm.fd = ::shm_open( shm.name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600 );
        if ( shm.fd >= 0 && ::ftruncate( shm.fd, sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> ) ) == 0 )
        {
            shm.map =
                    ::mmap( nullptr, sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> ), PROT_READ | PROT_WRITE, MAP_SHARED, shm.fd, 0 );
            if ( shm.map == reinterpret_cast<void*>( -1 ) )
            {
                shm.map = nullptr;
            }
        }
    }

    void test_shm_reader_prot_read( TestRun& t )
    {
        const std::string shm_name = "/light_ai_telem_test_" + std::to_string( ::getpid() );
        telemetry::TelemetryShmReader reader( shm_name );
        ipc::TelemetrySnapshotShm out {};
        bool attached = false;

        CHECK( t, !reader.read_snapshot( 1000000ULL, out, attached ).ok() );
        CHECK( t, !attached );

        ScopedShm shm;
        init_test_shm( shm, shm_name );
        CHECK( t, shm.map != nullptr );
        if ( shm.map == nullptr )
        {
            return;
        }

        ipc::TelemetrySnapshotShm src {};
        src.abi_magic = ipc::kTelemetryMagic;
        src.abi_version = ipc::kTelemetryAbiVersion;
        src.ts_mono_ns = 987654321ULL;
        src.da_level = 0.42f;
        src.active_neurons = 256u;
        src.biocore_time_scale = 1.0f;
        src.cluster_spike_hz[0] = 12.5f;
        auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm.map );
        ipc::seqlock_write( *box, src );

        CHECK( t, reader.read_snapshot( 300000000ULL, out, attached ).ok() );
        CHECK( t, attached );
        CHECK_EQ( t, out.ts_mono_ns, 987654321ULL );
        CHECK_EQ( t, out.active_neurons, 256u );
        CHECK( t, out.da_level > 0.41f && out.da_level < 0.43f );
    }

    void test_shm_enoent_detach_and_size( TestRun& t )
    {
        const std::string bad_size_name = "/light_ai_telem_sz_" + std::to_string( ::getpid() );
        ::shm_unlink( bad_size_name.c_str() );
        const int bad_fd = ::shm_open( bad_size_name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600 );
        CHECK( t, bad_fd >= 0 );
        if ( bad_fd >= 0 )
        {
            CHECK_EQ( t, ::ftruncate( bad_fd, sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> ) * 2u ), 0 );
            ::close( bad_fd );
            telemetry::TelemetryShmReader sz_reader( bad_size_name );
            ipc::TelemetrySnapshotShm out {};
            bool attached = true;
            CHECK( t, sz_reader.read_snapshot( 1000000ULL, out, attached ).code() == Errc::Absent );
            CHECK( t, !attached );
            ::shm_unlink( bad_size_name.c_str() );
        }

        const std::string shm_name = "/light_ai_telem_enoent_" + std::to_string( ::getpid() );
        ScopedShm shm;
        init_test_shm( shm, shm_name );
        CHECK( t, shm.map != nullptr );
        if ( shm.map == nullptr )
        {
            return;
        }
        auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm.map );
        ipc::TelemetrySnapshotShm src {};
        src.abi_magic = ipc::kTelemetryMagic;
        src.abi_version = ipc::kTelemetryAbiVersion;
        src.ts_mono_ns = 111222333ULL;
        ipc::seqlock_write( *box, src );

        telemetry::TelemetryShmReader reader( shm_name );
        ipc::TelemetrySnapshotShm out {};
        bool attached = false;
        CHECK( t, reader.read_snapshot( 100000000ULL, out, attached ).ok() );
        CHECK( t, attached );
        CHECK_EQ( t, out.ts_mono_ns, 111222333ULL );

        src.abi_magic = 0xDEADBEEFu;
        src.ts_mono_ns = 999999999ULL;
        ipc::seqlock_write( *box, src );
        CHECK( t, reader.read_snapshot( 200000000ULL, out, attached ).code() == Errc::Invalid );
        CHECK_EQ( t, out.ts_mono_ns, 111222333ULL );

        ::shm_unlink( shm_name.c_str() );
        CHECK( t, reader.read_snapshot( 2500000000ULL, out, attached ).code() == Errc::Absent );
        CHECK( t, !attached );
        CHECK( t, !reader.is_attached() );
        CHECK_EQ( t, out.ts_mono_ns, 111222333ULL );
    }

    uint64_t test_now_mono_ns() noexcept
    {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        return static_cast<uint64_t>( std::chrono::duration_cast<std::chrono::nanoseconds>( now ).count() );
    }

    void test_http_security_and_sse( TestRun& t )
    {
        const std::string shm_name = "/light_ai_telem_http_" + std::to_string( ::getpid() );
        ScopedShm shm;
        init_test_shm( shm, shm_name );
        CHECK( t, shm.map != nullptr );
        if ( shm.map == nullptr )
        {
            return;
        }

        ipc::TelemetrySnapshotShm src {};
        src.abi_magic = ipc::kTelemetryMagic;
        src.abi_version = ipc::kTelemetryAbiVersion;
        src.ts_mono_ns = test_now_mono_ns();
        src.active_neurons = 256u;
        src.biocore_time_scale = 1.0f;
        auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm.map );
        ipc::seqlock_write( *box, src );

        telemetry::TelemetryConfig cfg;
        cfg.bind_host = "127.0.0.1";
        cfg.port = 0u;
        cfg.allow_ephemeral_port = true;
        cfg.shm_name = shm_name;
        cfg.sse_interval_ms = 50u;
        cfg.write_timeout_ms = 180u;
        cfg.max_sse_clients = 4u;

        std::ostringstream null_out;
        const Log log( null_out, null_out, Log::Level::Warn );
        telemetry::TelemetryShmReader reader( shm_name );
        telemetry::TelemetryHttpServer srv( cfg, "tok_secret_123", reader, log );
        CHECK( t, srv.start().ok() );
        const uint16_t port = srv.bound_port();
        CHECK( t, port > 0u );

        // 1. Disallowed HTTP methods -> 405 + Allow: GET + Cache-Control: no-store + 0 wildcard CORS.
        const std::string post_resp = send_http_and_pump( srv, port, "POST /api/v1/snapshot HTTP/1.1\r\nHost: localhost\r\n\r\n" );
        CHECK( t, post_resp.find( "405 Method Not Allowed" ) != std::string::npos );
        CHECK( t, post_resp.find( "Allow: GET\r\n" ) != std::string::npos );
        CHECK( t, post_resp.find( "Cache-Control: no-store\r\n" ) != std::string::npos );
        CHECK( t, post_resp.find( "X-Content-Type-Options: nosniff\r\n" ) != std::string::npos );
        CHECK( t, post_resp.find( "Access-Control-Allow-Origin" ) == std::string::npos );

        // 2. Missing / wrong Bearer token -> 401.
        const std::string noauth_resp = send_http_and_pump( srv, port, "GET /api/v1/snapshot HTTP/1.1\r\nHost: localhost\r\n\r\n" );
        CHECK( t, noauth_resp.find( "401 Unauthorized" ) != std::string::npos );
        const std::string badauth_resp = send_http_and_pump( srv,
                port,
                "GET /api/v1/snapshot HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong_tok\r\n\r\n" );
        CHECK( t, badauth_resp.find( "401 Unauthorized" ) != std::string::npos );

        // 3. Valid Bearer token on /api/v1/snapshot -> 200 OK with expected JSON fields and 0 PII.
        const std::string ok_resp = send_http_and_pump( srv,
                port,
                "GET /api/v1/snapshot HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n" );
        CHECK( t, ok_resp.find( "200 OK" ) != std::string::npos );
        CHECK( t, ok_resp.find( "\"active_neurons\":256" ) != std::string::npos );
        CHECK( t, ok_resp.find( "Cache-Control: no-store\r\n" ) != std::string::npos );

        // 4. Unknown path -> 404.
        const std::string nf_resp =
                send_http_and_pump( srv, port, "GET /unknown HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n" );
        CHECK( t, nf_resp.find( "404 Not Found" ) != std::string::npos );

        // 5. MAX_SSE_CLIENTS = 4; 5th SSE client gets 503 Service Unavailable.
        std::vector<int> sse_fds;
        const std::string sse_req = "GET /api/v1/stream HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n";
        for ( int i = 0; i < 4; ++i )
        {
            const int fd = connect_loopback( port );
            CHECK( t, fd >= 0 );
            (void)::send( fd, sse_req.data(), sse_req.size(), MSG_NOSIGNAL );
            const int fl = ::fcntl( fd, F_GETFL, 0 );
            (void)::fcntl( fd, F_SETFL, fl | O_NONBLOCK );
            sse_fds.push_back( fd );
        }
        pump_server_ms( srv, 90u );
        CHECK_EQ( t, srv.active_sse_count(), 4u );

        const std::string fifth_resp = send_http_and_pump( srv, port, sse_req );
        CHECK( t, fifth_resp.find( "503 Service Unavailable" ) != std::string::npos );

        std::string sse_text;
        char sse_buf[4096] {};
        for ( int round = 0; round < 20 && sse_text.find( "]}\n\n" ) == std::string::npos; ++round )
        {
            const ssize_t sse_bytes = ::recv( sse_fds[0], sse_buf, sizeof( sse_buf ), MSG_DONTWAIT );
            if ( sse_bytes > 0 )
            {
                sse_text.append( sse_buf, static_cast<size_t>( sse_bytes ) );
                continue;
            }
            pump_server_ms( srv, 20u );
        }
        CHECK( t, sse_text.find( "text/event-stream" ) != std::string::npos );
        CHECK( t, sse_text.find( "event: telemetry\n" ) != std::string::npos );
        // SSE event delimiter: the JSON body ends with "]}\n" and emit_sse_tick() adds exactly one '\n'.
        CHECK( t, sse_text.find( "]}\n\n" ) != std::string::npos );
        CHECK( t, sse_text.find( "]}\n\n\n" ) == std::string::npos );

        for ( const int fd : sse_fds )
        {
            ::close( fd );
        }
        pump_server_ms( srv, 30u );

        // 6. Slow / stalled header client evicted after write_timeout_ms (180 ms).
        const int slow_fd = connect_loopback( port );
        CHECK( t, slow_fd >= 0 );
        const std::string partial = "GET /health";
        (void)::send( slow_fd, partial.data(), partial.size(), MSG_NOSIGNAL );
        pump_server_ms( srv, 240u );
        char peek_buf = 0;
        const ssize_t pr = ::recv( slow_fd, &peek_buf, 1u, MSG_DONTWAIT );
        CHECK_EQ( t, pr, static_cast<ssize_t>( 0 ) );
        ::close( slow_fd );
    }

    void test_http_smuggling_and_tx_guard( TestRun& t )
    {
        const std::string shm_name = "/light_ai_telem_smug_" + std::to_string( ::getpid() );
        ScopedShm shm;
        init_test_shm( shm, shm_name );
        CHECK( t, shm.map != nullptr );
        if ( shm.map == nullptr )
        {
            return;
        }
        ipc::TelemetrySnapshotShm src {};
        src.abi_magic = ipc::kTelemetryMagic;
        src.abi_version = ipc::kTelemetryAbiVersion;
        src.ts_mono_ns = test_now_mono_ns();
        src.active_neurons = 256u;
        src.biocore_time_scale = 1.0f;
        ipc::seqlock_write( *static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm.map ), src );

        telemetry::TelemetryConfig cfg;
        cfg.bind_host = "127.0.0.1";
        cfg.port = 0u;
        cfg.allow_ephemeral_port = true;
        cfg.shm_name = shm_name;
        cfg.write_timeout_ms = 180u;

        std::ostringstream null_out;
        const Log log( null_out, null_out, Log::Level::Warn );
        telemetry::TelemetryShmReader reader( shm_name );
        telemetry::TelemetryHttpServer srv( cfg, "tok_secret_123", reader, log );
        CHECK( t, srv.start().ok() );
        const uint16_t port = srv.bound_port();

        const std::vector<std::string> bad_reqs = {
                "GET /health HTTP/1.1\r\n: value\r\n\r\n",
                "GET /health HTTP/1.1\r\nMissingColon\r\n\r\n",
                "GET /health HTTP/1.1\r\nBad Header: x\r\n\r\n",
                "GET /health HTTP/1.1\r\nHost: localhost\r\n obs-fold\r\n\r\n",
                "GET /health HTTP/1.1\r\nHost: localhost\r\n\tobs-fold\r\n\r\n",
                "GET /health HTTP/1.1\r\nHost: localhost\r\ntRaNsFeR-eNcOdInG: chunked\r\n\r\n",
                "GET /health HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 0\r\n\r\n",
                "GET /health HTTP/1.1\r\nContent-Length: 5\r\n\r\n",
                "GET /health HTTP/1.1\r\nAuthorization: Bearer tok_secret_123\r\nAuthorization: Bearer tok_secret_123\r\n\r\n",
                "GET /health HTTP/2.0\r\nHost: localhost\r\n\r\n",
                "GET http://localhost/health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                "GET /health HTTP/1.1\r\nHost: localhost\nX-Bare-LF: 1\r\n\r\n",
        };
        for ( const std::string& req : bad_reqs )
        {
            const std::string resp = send_http_and_pump( srv, port, req );
            CHECK( t, resp.find( "400 Bad Request" ) != std::string::npos );
        }

        const std::string cl0_resp = send_http_and_pump( srv,
                port,
                "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nAuthorization: Bearer tok_secret_123\r\n\r\n" );
        CHECK( t, cl0_resp.find( "200 OK" ) != std::string::npos );

        // Pipelined follow-up must not clobber the first response.
        const std::string pipe_req =
                "GET /api/v1/snapshot HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n"
                "GET /unknown HTTP/1.1\r\nHost: localhost\r\n\r\n";
        const std::string pipe_resp = send_http_and_pump( srv, port, pipe_req );
        CHECK( t, pipe_resp.find( "HTTP/1.1 200 OK" ) == 0u );
        CHECK( t, pipe_resp.find( "\"active_neurons\":256" ) != std::string::npos );
        CHECK( t, pipe_resp.find( "404 Not Found" ) == std::string::npos );
    }

    void test_slowloris_deadline( TestRun& t )
    {
        const std::string shm_name = "/light_ai_telem_loris_" + std::to_string( ::getpid() );
        telemetry::TelemetryConfig cfg;
        cfg.bind_host = "127.0.0.1";
        cfg.port = 0u;
        cfg.allow_ephemeral_port = true;
        cfg.shm_name = shm_name;
        cfg.write_timeout_ms = 180u;

        std::ostringstream null_out;
        const Log log( null_out, null_out, Log::Level::Warn );
        telemetry::TelemetryShmReader reader( shm_name );
        telemetry::TelemetryHttpServer srv( cfg, "tok_secret_123", reader, log );
        CHECK( t, srv.start().ok() );
        const uint16_t port = srv.bound_port();

        const int fd = connect_loopback( port );
        CHECK( t, fd >= 0 );
        if ( fd < 0 )
        {
            return;
        }
        const std::string drip = "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Drip: aaaaaaaaaa";
        for ( size_t i = 0u; i < 10u; ++i )
        {
            const char ch = drip[i];
            (void)::send( fd, &ch, 1u, MSG_NOSIGNAL );
            pump_server_ms( srv, 30u );
        }
        char peek_buf = 0;
        const ssize_t pr = ::recv( fd, &peek_buf, 1u, MSG_DONTWAIT );
        CHECK( t, pr == 0 || ( pr < 0 && errno == ECONNRESET ) );
        ::close( fd );
    }
    // Byte-exact JSON layout + fixed-4 rounding (round-half-even on the exact float*1e4 product, as glibc "%.4f").
    // Intentional deltas vs the old ostringstream path: -0.0f / tiny negatives print "0.0000"; |v| >= 1e12 prints "0.0000".
    void test_format_telemetry_json( TestRun& t )
    {
        ipc::TelemetrySnapshotShm snap {};
        snap.ts_mono_ns = std::numeric_limits<uint64_t>::max();
        snap.seq = 7u;
        snap.da_level = 0.5f;
        snap.temp_soc_c = -12.25f;
        snap.rss_core_kib = 4096u;
        snap.curiosity_enabled = 1u;
        snap.inv_flags = 3u;
        snap.inv_fault_count = 1u;
        snap.inv_max_abs_vm = 62.5f;
        snap.inv_min_ion_conc = 1.25f;
        snap.t1_active_neurons = 4096u;
        snap.t1_spike_count = 128u;
        snap.t1_ticks_bridged = 10u;
        snap.t1_firing_rate_pct = 3.125f;
        snap.t1_mode = 2u;
        snap.t1_stepped = 1u;
        snap.bg_action = 6u;
        snap.bg_conflict_brake = 1u;
        snap.bg_rpe = -0.125f;
        snap.bg_theta_go = 0.55f;
        snap.curator_directive = 2u;
        snap.curator_tone_tag = 1u;
        snap.curator_backoff_stage = 1u;
        snap.curator_voice_energy = 0.75f;
        snap.sr_popped = 5u;
        snap.sr_accepted = 4u;
        snap.sr_clamped = 1u;
        snap.da_stdp_gate_active = 1u;
        snap.voice_state = 2u;
        snap.voice_models_loaded = 5u;
        snap.voice_running = 1u;
        snap.voice_mem_avail_kib = 1536000u;
        snap.voice_barge_in_aborts = 2u;
        snap.voice_barge_in_max_us = 18500u;
        snap.bion_active_slot = 1u;
        snap.ext_flags = ipc::kTelemExtInvariants | ipc::kTelemExtTier1 | ipc::kTelemExtBg | ipc::kTelemExtCurator |
                         ipc::kTelemExtSocialReward | ipc::kTelemExtVoice | ipc::kTelemExtBionSlot;
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        const float cases[16] = { 0.0f,      -0.0f,    -0.00001f, 1.23456f, -42.5f, 0.99996f, 0.03125f, 0.09375f,
                                  -0.03125f, -0.09375f, nan_v,    inf_v,    -inf_v, 1.0e12f,  -1.0e12f, 1234.5678f };
        for ( size_t i = 0u; i < 16u; ++i )
        {
            snap.cluster_spike_hz[i] = cases[i];
        }
        std::string out( 64u, '#' );  // stale garbage must be cleared by the callee
        telemetry::format_telemetry_json( snap, out );
        const std::string expected =
            R"({"ts_mono_ns":18446744073709551615,"seq":7,"abi_version":0,)"
            R"("neuromodulators":{"da":0.5000,"sht":0.0000,"ne":0.0000,"ach":0.0000,"adenosine":0.0000,"melatonin":0.0000},)"
            R"("phases":{"bio_phase":0,"circadian_phase":0,"dialog_fsm":0,"thermal_level":0},)"
            R"("topology":{"active_neurons":0,"active_compartments":0,"active_synapses":0,"w_hot_bytes":0},)"
            R"("perf":{"vision_fps":0.0000,"gpu_wall_ms":0.0000,"rt_p99_jitter_ms":0.0000,"biocore_time_scale":0.0000},)"
            R"("temps_c":{"soc":-12.2500,"gpu":0.0000,"nvme":0.0000},)"
            R"("rss_kib":{"core":4096,"voice":0,"telemetry":0,"curiosity":0},"bion_generation_id":0,)"
            R"("curiosity":{"enabled":1,"facts_today":0},)"
            R"("invariants":{"flags":3,"fault_count":1,"first_fault_comp":0,)"
            R"("max_abs_vm":62.5000,"max_abs_dv_dt":0.0000,"min_ion_conc":1.2500},)"
            R"("tier1":{"active_neurons":4096,"spike_count":128,"sat_flag":0,)"
            R"("ticks_bridged":10,"firing_rate_pct":3.1250,"mode":2,"stepped":1},)"
            R"("bg":{"action":6,"conflict_brake":1,"rpe":-0.1250,"theta_go":0.5500,"stn_global":0.0000,"mean_go":0.0000},)"
            R"("curator":{"directive":2,"tone_tag":1,"backoff_stage":1,"proactive_allowed":0,)"
            R"("hourly_count":0,"daily_curiosity_count":0,"voice_energy":0.7500,"cooldown_rem_ms":0},)"
            R"("social_reward":{"popped":5,"accepted":4,"clamped":1,"rejected":0,"da_stdp_gate":1},)"
            R"("voice":{"state":2,"models_loaded":5,"speech_active":0,"running":1,"mem_avail_kib":1536000,)"
            R"("kws_runs":0,"asr_runs":0,"tts_chunks":0,"barge_in_aborts":2,"lazy_load_denials":0,)"
            R"("barge_in_last_us":0,"barge_in_max_us":18500,"alsa_frames_dropped":0,"alsa_xruns":0,)"
            R"("vad_wake_triggers":0,"vad_silence_ms":0},)"
            R"("bion_slot":{"active_slot":1,"horizon_reason":0,"gov_state":0,"ext_flags":127},)"
            R"("vision":{"dropped_frames":0,"stale_frames":0,"vision_to_brain_p99_ms":0.0000,)"
            R"("foa_clamp_events":0,"t_capture_ns":0,"t_brain_inject_ns":0},)"
            R"("training":{"session_id":0,"lesson_seq":0,"w_curr_fnv1a":"0000000000000000","state":0,"trial_idx":0,)"
            R"("slow_stdp_passes":0,"rewards_applied":0,"rewards_rejected":0,"nonfinite_mask":8,)"
            R"("ion_drift_max":0.0000e+00,"w_min":0.0000,"w_p50":0.0000,"w_max":0.0000,"w_sat_frac":0.0000,)"
            R"("dw_mean_rel":0.0000e+00,"dw_max_abs":0.0000e+00,"rate_hz_win":0.0000,"silence_bio_sec":0.0000,)"
            R"("high_hz_bio_sec":0.0000,"last_da_applied":0.0000,"cma_free_kib":0,"mem_available_kib":0,)"
            R"("cgroup_mem_kib":0,"safe_hold_reason":0},)"
            R"("cluster_spike_hz":[0.0000,0.0000,0.0000,1.2346,-42.5000,1.0000,0.0312,0.0938,)"
            R"(-0.0312,-0.0938,0.0000,0.0000,0.0000,0.0000,0.0000,1234.5677]})"
            "\n";
        CHECK_STR_EQ( t, out, expected );
    }
    // FixedBuf: sticky overflow (no partial write), consume_prefix() advancement, clear/scrub reset.
    void test_fixed_buf( TestRun& t )
    {
        telemetry::FixedBuf<8u> b;
        CHECK( t, b.append( "abcd" ) );
        CHECK( t, !b.append( "efghi" ) );
        CHECK( t, b.overflow );
        CHECK_STR_EQ( t, std::string( b.view() ), std::string( "abcd" ) );
        CHECK( t, !b.append( "e" ) );  // sticky until clear()
        b.consume_prefix( 2u );
        CHECK_STR_EQ( t, std::string( b.view() ), std::string( "cd" ) );
        b.consume_prefix( 99u );
        CHECK( t, b.empty() );
        CHECK( t, !b.overflow );
        CHECK( t, b.append_uint( 12345678u ) );
        CHECK( t, !b.append_char( 'x' ) );
        b.scrub_and_clear();
        CHECK( t, b.empty() && !b.overflow );
        CHECK( t, b.append_int( -1234567 ) );
        CHECK_STR_EQ( t, std::string( b.view() ), std::string( "-1234567" ) );
        b.clear();
        CHECK( t, b.append_fixed4( -0.03125f ) );
        CHECK_STR_EQ( t, std::string( b.view() ), std::string( "-0.0312" ) );

        telemetry::FixedString<4u> s;
        CHECK( t, s.assign( "abcd" ) );
        CHECK_STR_EQ( t, std::string( s.c_str() ), std::string( "abcd" ) );
        CHECK( t, !s.assign( "abcde" ) );
    }

    // Zero-alloc JSON path must be byte-identical to the std::string wrapper, and must fail closed on a tiny buffer.
    void test_json_buf_parity( TestRun& t )
    {
        ipc::TelemetrySnapshotShm snap {};
        snap.seq = 42u;
        snap.da_level = 0.25f;
        snap.active_neurons = 1024u;
        for ( size_t i = 0u; i < 16u; ++i )
        {
            snap.cluster_spike_hz[i] = static_cast<float>( i ) * 1.5f - 3.0f;
        }
        std::string via_string;
        telemetry::format_telemetry_json( snap, via_string );
        telemetry::JsonBuf jb;
        CHECK( t, telemetry::append_telemetry_json_buf( snap, jb ) );
        CHECK( t, !jb.overflow );
        CHECK_STR_EQ( t, std::string( jb.view() ), via_string );
        CHECK( t, via_string.size() >= 3u && via_string.compare( via_string.size() - 3u, 3u, "]}\n" ) == 0 );
        std::string health;
        telemetry::format_health_json( true, health );
        CHECK_STR_EQ( t, std::string( telemetry::format_health_json_sv( true ) ), health );
        telemetry::format_health_json( false, health );
        CHECK_STR_EQ( t, std::string( telemetry::format_health_json_sv( false ) ), health );
    }

    // rx buffer overflow (> kRxBufBytes without CRLFCRLF) -> 431; Bearer token > kMaxTokenBytes -> start() fails closed.
    void test_rx_overflow_and_token_limit( TestRun& t )
    {
        const std::string shm_name = "/light_ai_telem_rxov_" + std::to_string( ::getpid() );
        telemetry::TelemetryConfig cfg;
        cfg.bind_host = "127.0.0.1";
        cfg.port = 0u;
        cfg.allow_ephemeral_port = true;
        cfg.shm_name = shm_name;
        cfg.write_timeout_ms = 500u;

        std::ostringstream null_out;
        const Log log( null_out, null_out, Log::Level::Warn );
        telemetry::TelemetryShmReader reader( shm_name );
        {
            telemetry::TelemetryHttpServer srv( cfg, "tok_secret_123", reader, log );
            CHECK( t, srv.start().ok() );
            std::string big = "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Pad: ";
            big.append( 9000u - big.size(), 'a' );
            const std::string resp = send_http_and_pump( srv, srv.bound_port(), big );
            CHECK( t, resp.find( "431 Request Header Fields Too Large" ) != std::string::npos );
            CHECK( t, resp.find( "headers_too_large" ) != std::string::npos );
        }
        {
            telemetry::TelemetryHttpServer srv( cfg, std::string( 4097u, 'k' ), reader, log );
            CHECK( t, srv.start().code() == Errc::Invalid );
        }
        {
            telemetry::TelemetryHttpServer srv( cfg, std::string( 4096u, 'k' ), reader, log );
            CHECK( t, srv.start().ok() );
        }
    }

    void fill_worst_case_base( ipc::TelemetrySnapshotShm& snap )
    {
        constexpr uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
        constexpr float big_neg = -999999930368.0f;
        snap.ts_mono_ns = std::numeric_limits<uint64_t>::max();
        snap.seq = max_u32;
        snap.abi_version = ipc::kTelemetryAbiVersion;
        snap.da_level = big_neg;
        snap.sht_level = big_neg;
        snap.ne_level = big_neg;
        snap.ach_level = big_neg;
        snap.adenosine_level = big_neg;
        snap.melatonin_level = big_neg;
        snap.bio_phase = 255u;
        snap.circadian_phase = 255u;
        snap.dialog_fsm = 255u;
        snap.thermal_level = 255u;
        snap.active_neurons = 65535u;
        snap.active_compartments = 65535u;
        snap.active_synapses = max_u32;
        snap.w_hot_bytes = max_u32;
        snap.vision_fps = big_neg;
        snap.gpu_wall_ms = big_neg;
        snap.rt_p99_jitter_ms = big_neg;
        snap.biocore_time_scale = big_neg;
        snap.temp_soc_c = big_neg;
        snap.temp_gpu_c = big_neg;
        snap.temp_nvme_c = big_neg;
        snap.rss_core_kib = max_u32;
        snap.rss_voice_kib = max_u32;
        snap.rss_telemetry_kib = max_u32;
        snap.rss_curiosity_kib = max_u32;
        snap.bion_generation_id = std::numeric_limits<uint64_t>::max();
        snap.curiosity_enabled = max_u32;
        snap.curiosity_facts_today = max_u32;
        for ( float& hz : snap.cluster_spike_hz )
        {
            hz = big_neg;
        }
    }

    void fill_worst_case_ext( ipc::TelemetrySnapshotShm& snap )
    {
        constexpr uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
        constexpr float big_neg = -999999930368.0f;
        snap.inv_flags = max_u32;
        snap.inv_fault_count = max_u32;
        snap.inv_first_fault_comp = max_u32;
        snap.inv_max_abs_vm = big_neg;
        snap.inv_max_abs_dv_dt = big_neg;
        snap.inv_min_ion_conc = big_neg;
        snap.t1_active_neurons = max_u32;
        snap.t1_spike_count = max_u32;
        snap.t1_sat_flag = max_u32;
        snap.t1_ticks_bridged = max_u32;
        snap.t1_firing_rate_pct = big_neg;
        snap.t1_mode = 255u;
        snap.t1_stepped = 255u;
        snap.bg_action = 255u;
        snap.bg_conflict_brake = 255u;
        snap.bg_rpe = big_neg;
        snap.bg_theta_go = big_neg;
        snap.bg_stn_global = big_neg;
        snap.bg_mean_go = big_neg;
        snap.curator_directive = 255u;
        snap.curator_tone_tag = 255u;
        snap.curator_backoff_stage = 255u;
        snap.curator_proactive_allowed = 255u;
        snap.curator_hourly_count = max_u32;
        snap.curator_daily_curiosity_count = max_u32;
        snap.curator_voice_energy = big_neg;
        snap.curator_cooldown_rem_ms = max_u32;
        snap.sr_popped = max_u32;
        snap.sr_accepted = max_u32;
        snap.sr_clamped = max_u32;
        snap.sr_rejected = max_u32;
        snap.da_stdp_gate_active = max_u32;
        snap.voice_state = 255u;
        snap.voice_models_loaded = 255u;
        snap.voice_speech_active = 255u;
        snap.voice_running = 255u;
        snap.voice_mem_avail_kib = max_u32;
        snap.voice_kws_runs = max_u32;
        snap.voice_asr_runs = max_u32;
        snap.voice_tts_chunks = max_u32;
        snap.voice_barge_in_aborts = max_u32;
        snap.voice_lazy_load_denials = max_u32;
        snap.voice_barge_in_last_us = max_u32;
        snap.voice_barge_in_max_us = max_u32;
        snap.voice_alsa_frames_dropped = max_u32;
        snap.voice_alsa_xruns = max_u32;
        snap.voice_vad_wake_triggers = max_u32;
        snap.voice_vad_silence_ms = max_u32;
        snap.bion_active_slot = 255u;
        snap.bion_horizon_reason = 255u;
        snap.gov_state = 255u;
        snap.ext_flags = max_u32;
        snap.vision_dropped_frames = max_u32;
        snap.vision_stale_frames = max_u32;
        snap.vision_to_brain_p99_ms = big_neg;
        snap.foa_clamp_events = max_u32;
        snap.vision_capture_mono_ns = std::numeric_limits<uint64_t>::max();
        snap.vision_brain_inject_mono_ns = std::numeric_limits<uint64_t>::max();
    }

    void fill_worst_case_training( ipc::TelemetrySnapshotShm& snap )
    {
        constexpr uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        constexpr uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
        constexpr float big_neg = -999999930368.0f;
        snap.train_session_id = max_u64;
        snap.train_lesson_seq = max_u64;
        snap.w_curr_fnv1a = max_u64;
        snap.train_state = max_u32;
        snap.train_trial_idx = max_u32;
        snap.slow_stdp_passes = max_u32;
        snap.rewards_applied = max_u32;
        snap.rewards_rejected = max_u32;
        snap.nonfinite_mask = max_u32;
        snap.ion_drift_max = big_neg;
        snap.w_min = big_neg;
        snap.w_p50 = big_neg;
        snap.w_max = big_neg;
        snap.w_sat_frac = big_neg;
        snap.dw_mean_rel = big_neg;
        snap.dw_max_abs = big_neg;
        snap.rate_hz_win = big_neg;
        snap.silence_bio_sec = big_neg;
        snap.high_hz_bio_sec = big_neg;
        snap.last_da_applied = big_neg;
        snap.cma_free_kib = max_u32;
        snap.mem_available_kib = max_u32;
        snap.cgroup_mem_kib = max_u32;
        snap.safe_hold_reason = max_u32;
        snap.train_pad = 0u;
    }

    // Worst-case ABI v3 JSON (including all 25 training fields and age_ms) must stay well under kTxBufBytes - 64 B.
    void test_ext_json_worst_case_and_abi_v2_reject( TestRun& t )
    {
        CHECK_EQ( t, telemetry::kJsonBufBytes, 6144u );
        CHECK_EQ( t, telemetry::kTxBufBytes, 6144u );
        ipc::TelemetrySnapshotShm snap {};
        fill_worst_case_base( snap );
        fill_worst_case_ext( snap );
        fill_worst_case_training( snap );
        telemetry::JsonBuf jb;
        CHECK( t, telemetry::append_telemetry_json_buf( snap, jb ) );
        CHECK( t, !jb.overflow );
        CHECK( t, jb.view().size() < ( telemetry::kTxBufBytes - 64u ) );
        const std::string_view sv = jb.view();
        CHECK( t, sv.size() >= 3u && sv.substr( sv.size() - 3u ) == "]}\n" );
        telemetry::JsonBuf jb_age;
        CHECK( t, telemetry::append_telemetry_json_buf( snap, std::numeric_limits<uint64_t>::max(), jb_age ) );
        CHECK( t, !jb_age.overflow );
        CHECK( t, jb_age.view().size() < ( telemetry::kTxBufBytes - 64u ) );

        const std::string shm_name = "/light_ai_telem_abiv2_" + std::to_string( ::getpid() );
        ScopedShm shm;
        init_test_shm( shm, shm_name );
        CHECK( t, shm.map != nullptr );
        if ( shm.map != nullptr )
        {
            auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm.map );
            ipc::TelemetrySnapshotShm v2_snap {};
            v2_snap.abi_magic = ipc::kTelemetryMagic;
            v2_snap.abi_version = 2u;
            ipc::seqlock_write( *box, v2_snap );
            telemetry::TelemetryShmReader reader( shm_name );
            ipc::TelemetrySnapshotShm read_out {};
            read_out.seq = 777u;
            bool attached = false;
            CHECK_EQ( t, reader.read_snapshot( 1000uLL, read_out, attached ).code(), Errc::Invalid );
            CHECK_EQ( t, read_out.seq, 777u );
        }
    }

    // PR-GUARD-01a G9: non-finite values still output as 0.0000 and set their bit in nonfinite_mask.
    void test_training_json_and_nonfinite_mask_g9( TestRun& t )
    {
        CHECK_EQ( t, ipc::kTelemExtTraining, ( 1u << 9u ) );
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();

        ipc::TelemetrySnapshotShm clean {};
        clean.abi_magic = ipc::kTelemetryMagic;
        clean.abi_version = ipc::kTelemetryAbiVersion;
        clean.train_session_id = 42uLL;
        clean.train_lesson_seq = 7uLL;
        clean.w_curr_fnv1a = 0x123456789ABCDEF0uLL;
        clean.train_state = 1u;
        clean.train_trial_idx = 19u;
        clean.slow_stdp_passes = 5u;
        clean.rewards_applied = 4u;
        clean.rewards_rejected = 1u;
        clean.ion_drift_max = 0.0012f;
        clean.w_min = 0.02f;
        clean.w_p50 = 0.45f;
        clean.w_max = 3.80f;
        clean.w_sat_frac = 0.05f;
        clean.dw_mean_rel = 0.01f;
        clean.dw_max_abs = 0.03f;
        clean.rate_hz_win = 12.5f;
        clean.silence_bio_sec = 0.1f;
        clean.high_hz_bio_sec = 0.2f;
        clean.last_da_applied = 0.25f;
        clean.cma_free_kib = 120000u;
        clean.mem_available_kib = 900000u;
        clean.cgroup_mem_kib = 450000u;
        clean.safe_hold_reason = static_cast<uint32_t>( ipc::GuardStopReason::OverExcitation );
        CHECK_EQ( t, telemetry::compute_nonfinite_mask( clean ), 0u );

        std::string json;
        telemetry::format_telemetry_json( clean, json );
        CHECK( t, json.find( R"("session_id":42,"lesson_seq":7,"w_curr_fnv1a":"123456789abcdef0")" ) != std::string::npos );
        CHECK( t, json.find( R"("nonfinite_mask":0,"ion_drift_max":1.2000e-03)" ) != std::string::npos );
        CHECK( t, json.find( R"("cma_free_kib":120000,"mem_available_kib":900000,"cgroup_mem_kib":450000,"safe_hold_reason":4})" ) !=
                          std::string::npos );

        ipc::TelemetrySnapshotShm big_fin {};
        big_fin.da_level = 1.0e12f;
        CHECK_EQ( t, telemetry::compute_nonfinite_mask( big_fin ), 0u );

        ipc::TelemetrySnapshotShm nf {};
        nf.da_level = nan_v;
        CHECK_EQ( t, telemetry::compute_nonfinite_mask( nf ), ipc::kNonFiniteNeuromod );
        nf.da_level = 0.0f;
        nf.ion_drift_max = inf_v;
        nf.last_da_applied = -inf_v;
        nf.nonfinite_mask = ipc::kNonFiniteTemps;
        const uint32_t expect_mask = ipc::kNonFiniteTemps | ipc::kNonFiniteIonDriftMax | ipc::kNonFiniteLastDaApplied;
        CHECK_EQ( t, telemetry::compute_nonfinite_mask( nf ), expect_mask );
        telemetry::format_telemetry_json( nf, json );
        CHECK( t, json.find( std::string( R"("nonfinite_mask":)" ) + std::to_string( expect_mask ) ) != std::string::npos );
        CHECK( t, json.find( R"("ion_drift_max":0.0000e+00)" ) != std::string::npos );
        CHECK( t, json.find( R"("last_da_applied":0.0000)" ) != std::string::npos );
        CHECK( t, json.find( "nan" ) == std::string::npos && json.find( "inf" ) == std::string::npos );
    }

    // PR-GUARD-01a G8: /health and /api/v1/snapshot return age_ms and HTTP 503 "stale" when > 1000 ms (incl. kill -9 core).
    void test_health_and_snapshot_staleness_g8( TestRun& t )
    {
        bool stale = false;
        CHECK_EQ( t, telemetry::compute_snapshot_age_ms( 2000000000ULL, 1000000000ULL, stale ), 1000uLL );
        CHECK( t, !stale );
        CHECK_EQ( t, telemetry::compute_snapshot_age_ms( 2001000000ULL, 1000000000ULL, stale ), 1001uLL );
        CHECK( t, stale );
        CHECK_EQ( t, telemetry::compute_snapshot_age_ms( 1000000000ULL, 1005000000ULL, stale ), 0uLL );
        CHECK( t, !stale );
        CHECK_EQ( t, telemetry::compute_snapshot_age_ms( 500000000ULL, 0ULL, stale ), 500uLL );
        CHECK( t, stale );

        const std::string shm_name = "/light_ai_telem_g8_" + std::to_string( ::getpid() );
        ScopedShm shm;
        init_test_shm( shm, shm_name );
        CHECK( t, shm.map != nullptr );
        if ( shm.map == nullptr )
        {
            return;
        }
        auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm.map );
        telemetry::TelemetryConfig cfg;
        cfg.bind_host = "127.0.0.1";
        cfg.port = 0u;
        cfg.allow_ephemeral_port = true;
        cfg.shm_name = shm_name;
        cfg.write_timeout_ms = 500u;
        std::ostringstream null_out;
        const Log log( null_out, null_out, Log::Level::Warn );
        telemetry::TelemetryShmReader reader( shm_name );
        telemetry::TelemetryHttpServer srv( cfg, "tok_secret_123", reader, log );
        CHECK( t, srv.start().ok() );
        const uint16_t port = srv.bound_port();

        ipc::TelemetrySnapshotShm snap {};
        snap.abi_magic = ipc::kTelemetryMagic;
        snap.abi_version = ipc::kTelemetryAbiVersion;
        const uint64_t now_ns = test_now_mono_ns();
        snap.ts_mono_ns = ( now_ns > 50000000ULL ) ? ( now_ns - 50000000ULL ) : 1ULL;
        ipc::seqlock_write( *box, snap );
        const std::string health_req =
                "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n";
        const std::string h_ok = send_http_and_pump( srv, port, health_req );
        const std::string s_ok = send_http_and_pump( srv,
                port,
                "GET /api/v1/snapshot HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n" );
        CHECK( t, h_ok.find( "200 OK" ) != std::string::npos && h_ok.find( "\"age_ms\":" ) != std::string::npos );
        CHECK( t, s_ok.find( "200 OK" ) != std::string::npos && s_ok.find( "\"age_ms\":" ) != std::string::npos );

        snap.ts_mono_ns = ( now_ns > 1500000000ULL ) ? ( now_ns - 1500000000ULL ) : 1ULL;
        ipc::seqlock_write( *box, snap );
        const std::string h_st = send_http_and_pump( srv, port, health_req );
        const std::string s_st = send_http_and_pump( srv,
                port,
                "GET /api/v1/snapshot HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n" );
        CHECK( t, h_st.find( "503 Service Unavailable" ) != std::string::npos );
        CHECK( t, h_st.find( "\"reason\":\"stale\"" ) != std::string::npos && h_st.find( "\"age_ms\":" ) != std::string::npos );
        CHECK( t, s_st.find( "503 Service Unavailable" ) != std::string::npos );
        CHECK( t, s_st.find( "\"reason\":\"stale\"" ) != std::string::npos && s_st.find( "\"age_ms\":" ) != std::string::npos );

        snap.ts_mono_ns = 0uLL;
        ipc::seqlock_write( *box, snap );
        const std::string h_z = send_http_and_pump( srv, port, health_req );
        const std::string s_z = send_http_and_pump( srv,
                port,
                "GET /api/v1/snapshot HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n" );
        CHECK( t, h_z.find( "503 Service Unavailable" ) != std::string::npos && h_z.find( "\"reason\":\"stale\"" ) != std::string::npos );
        CHECK( t, s_z.find( "503 Service Unavailable" ) != std::string::npos && s_z.find( "\"reason\":\"stale\"" ) != std::string::npos );
    }

    // GuardControlShm seqlock round-trip and GuardStopReason 1..17 contract.
    void test_guard_control_shm_contract( TestRun& t )
    {
        ipc::SeqlockBox<ipc::GuardControlShm> box {};
        ipc::GuardControlShm src {};
        src.magic = ipc::kGuardMagic;
        src.version = ipc::kGuardAbiVersion;
        src.state = static_cast<uint32_t>( ipc::GuardState::Stop );
        src.guard_beat_mono_ns = 123456789uLL;
        src.host_beat_mono_ns = 123400000uLL;
        src.session_id = 99uLL;
        src.limits_crc32c = 0xAABBCCDDu;
        src.latch = 1u;
        src.reason = static_cast<uint32_t>( ipc::GuardStopReason::CorridorOther );
        src.observed_value = 2.0e-9;
        src.limit_value = 1.0e-9;
        src.stop_mono_ns = 123456999uLL;
        ipc::seqlock_write( box, src );

        ipc::GuardControlShm dst {};
        CHECK( t, ipc::seqlock_read( box, dst, 5 ) );
        CHECK_EQ( t, dst.magic, ipc::kGuardMagic );
        CHECK_EQ( t, dst.version, 1u );
        CHECK_EQ( t, dst.state, 2u );
        CHECK_EQ( t, dst.latch, 1u );
        CHECK_EQ( t, dst.reason, 17u );
        CHECK_EQ( t, dst.session_id, 99uLL );
        CHECK_EQ( t, dst.limits_crc32c, 0xAABBCCDDu );
        CHECK( t, dst.observed_value > dst.limit_value );
        CHECK_EQ( t, static_cast<uint32_t>( ipc::GuardStopReason::NonFiniteOrInvariant ), 1u );
        CHECK_EQ( t, static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost ), 9u );
        CHECK_EQ( t, static_cast<uint32_t>( ipc::GuardStopReason::CorridorOther ), 17u );
    }

    uint32_t expected_fuzzer_nf_mask( const ipc::TelemetrySnapshotShm& snap, const size_t cluster_idx ) noexcept
    {
        uint32_t mask = snap.nonfinite_mask;
        if ( !std::isfinite( snap.da_level ) )
            mask |= ipc::kNonFiniteNeuromod;
        if ( !std::isfinite( snap.ion_drift_max ) )
            mask |= ipc::kNonFiniteIonDriftMax;
        if ( !std::isfinite( snap.w_p50 ) )
            mask |= ipc::kNonFiniteWP50;
        if ( !std::isfinite( snap.rate_hz_win ) )
            mask |= ipc::kNonFiniteRateHzWin;
        if ( !std::isfinite( snap.cluster_spike_hz[cluster_idx] ) )
            mask |= ipc::kNonFiniteClusterHz;
        return mask;
    }

    uint64_t expected_fuzzer_age_ms( const uint64_t now_ns, const uint64_t ts_mono_ns ) noexcept
    {
        if ( ts_mono_ns == 0uLL )
        {
            return now_ns / 1000000ULL;
        }
        if ( now_ns <= ts_mono_ns )
        {
            return 0uLL;
        }
        return ( now_ns - ts_mono_ns ) / 1000000ULL;
    }

    // Tier-2 50,000-iteration deterministic fuzzer for JSON formatting, G9 nonfinite_mask, and G8 staleness.
    void test_telemetry_json_staleness_fuzzer_50k( TestRun& t )
    {
        uint64_t rng = 0x5EED1234ABCD5678uLL;
        const auto next_u64 = [&rng]() noexcept -> uint64_t {
            rng ^= rng >> 12u;
            rng ^= rng << 25u;
            rng ^= rng >> 27u;
            return rng * 2685821657736338717uLL;
        };
        const float special[6] = {
                0.0f, -123.45f, 1.0e12f, std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity() };
        telemetry::JsonBuf jb;
        bool all_ok = true;
        for ( uint32_t iter = 0u; iter < 50000u; ++iter )
        {
            ipc::TelemetrySnapshotShm snap {};
            snap.abi_magic = ipc::kTelemetryMagic;
            snap.abi_version = ipc::kTelemetryAbiVersion;
            const uint64_t r0 = next_u64();
            const uint64_t r1 = next_u64();
            const size_t cidx = static_cast<size_t>( iter & 15u );
            snap.ts_mono_ns = ( ( r0 & 7uLL ) == 0uLL ) ? 0uLL : ( r0 & 0xFFFFFFFFFFFFULL );
            snap.train_session_id = r1;
            snap.nonfinite_mask = ( ( r0 & 16uLL ) != 0uLL ) ? ipc::kNonFiniteVision : 0u;
            snap.da_level = special[r0 % 6u];
            snap.ion_drift_max = special[( r0 >> 4u ) % 6u];
            snap.w_p50 = special[( r0 >> 8u ) % 6u];
            snap.rate_hz_win = special[( r0 >> 12u ) % 6u];
            snap.cluster_spike_hz[cidx] = special[( r0 >> 16u ) % 6u];
            const uint32_t expect_mask = expected_fuzzer_nf_mask( snap, cidx );
            const uint32_t got_mask = telemetry::compute_nonfinite_mask( snap );
            bool stale = false;
            const uint64_t now_ns = r1 & 0xFFFFFFFFFFFFULL;
            const uint64_t age_ms = telemetry::compute_snapshot_age_ms( now_ns, snap.ts_mono_ns, stale );
            const uint64_t expect_age = expected_fuzzer_age_ms( now_ns, snap.ts_mono_ns );
            const bool expect_stale = ( snap.ts_mono_ns == 0uLL ) || ( expect_age > telemetry::kStaleThresholdMs );
            jb.clear();
            const bool ok = telemetry::append_telemetry_json_buf( snap, age_ms, jb );
            const std::string_view sv = jb.view();
            const bool clean_tok = ( sv.find( "nan" ) == std::string_view::npos ) &&
                                   ( sv.find( "inf" ) == std::string_view::npos );
            if ( !ok || jb.overflow || ( got_mask != expect_mask ) || ( age_ms != expect_age ) ||
                 ( stale != expect_stale ) || !clean_tok )
            {
                all_ok = false;
                break;
            }
        }
        CHECK( t, all_ok );
    }

    // Entry 035 + N5: scientific notation for ion_drift_max/dw_mean_rel/dw_max_abs, 16-hex string for w_curr_fnv1a,
    // and age_ms growing inside /api/v1/stream SSE events when seq is frozen.
    void test_entry035_sci_hex_and_sse_age( TestRun& t )
    {
        ipc::TelemetrySnapshotShm snap {};
        snap.abi_magic = ipc::kTelemetryMagic;
        snap.abi_version = ipc::kTelemetryAbiVersion;
        snap.w_curr_fnv1a = 0xCAFEBABE12345678uLL;
        snap.ion_drift_max = 2.0e-9f;
        snap.dw_mean_rel = 1.5e-6f;
        snap.dw_max_abs = 3.25e-5f;

        std::string json;
        telemetry::format_telemetry_json( snap, json );
        CHECK( t, json.find( R"("w_curr_fnv1a":"cafebabe12345678")" ) != std::string::npos );
        CHECK( t, json.find( R"("ion_drift_max":0.0000,)" ) == std::string::npos );

        const auto check_sci_field = [&]( const char* key, const float expected )
        {
            const std::size_t pos = json.find( key );
            CHECK( t, pos != std::string::npos );
            if ( pos == std::string::npos )
                return;
            const char* const val_start = json.c_str() + pos + std::strlen( key );
            char* end_ptr = nullptr;
            const float parsed = std::strtof( val_start, &end_ptr );
            CHECK( t, end_ptr != val_start );
            const float rel_err = std::fabs( parsed - expected ) / std::fabs( expected );
            CHECK( t, parsed != 0.0f && rel_err <= 1.0e-3f );
        };
        check_sci_field( R"("ion_drift_max":)", 2.0e-9f );
        check_sci_field( R"("dw_mean_rel":)", 1.5e-6f );
        check_sci_field( R"("dw_max_abs":)", 3.25e-5f );

        // SSE stream must include growing age_ms when seq is frozen (simulating kill -9 core).
        const std::string shm_name = "/light_ai_telem_e35_" + std::to_string( ::getpid() );
        ScopedShm shm;
        init_test_shm( shm, shm_name );
        CHECK( t, shm.map != nullptr );
        if ( shm.map == nullptr )
            return;
        auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm.map );

        const uint64_t base_ms = ( test_now_mono_ns() / 1000000uLL ) + 10000uLL;
        ipc::TelemetrySnapshotShm frozen {};
        frozen.abi_magic = ipc::kTelemetryMagic;
        frozen.abi_version = ipc::kTelemetryAbiVersion;
        frozen.ts_mono_ns = base_ms * 1000000uLL;
        frozen.da_level = 0.5f;
        ipc::seqlock_write( *box, frozen );

        telemetry::TelemetryConfig cfg;
        cfg.bind_host = "127.0.0.1";
        cfg.port = 0u;
        cfg.allow_ephemeral_port = true;
        cfg.shm_name = shm_name;
        cfg.sse_interval_ms = 200u;
        cfg.write_timeout_ms = 500u;
        std::ostringstream null_out;
        const Log log( null_out, null_out, Log::Level::Warn );
        telemetry::TelemetryShmReader reader( shm_name );
        telemetry::TelemetryHttpServer srv( cfg, "tok_secret_123", reader, log );
        CHECK( t, srv.start().ok() );
        const uint16_t port = srv.bound_port();
        CHECK( t, port != 0u );

        std::string resp;
        const int fd = connect_loopback( port );
        CHECK( t, fd >= 0 );
        if ( fd >= 0 )
        {
            const std::string req =
                "GET /api/v1/stream HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n";
            static_cast<void>( ::send( fd, req.data(), req.size(), 0 ) );
            std::array<char, 4096u> buf {};
            for ( uint64_t off = 100uLL; off <= 1500uLL; off += 100uLL )
            {
                static_cast<void>( srv.step( base_ms + off, 5, -1 ) );
                const ssize_t n = ::recv( fd, buf.data(), buf.size(), MSG_DONTWAIT );
                if ( n > 0 )
                {
                    resp.append( buf.data(), static_cast<std::size_t>( n ) );
                }
            }
            ::close( fd );
        }

        const std::size_t p1 = resp.find( R"("age_ms":)" );
        const std::size_t p2 = ( p1 != std::string::npos ) ? resp.find( R"("age_ms":)", p1 + 9u ) : std::string::npos;
        CHECK( t, p1 != std::string::npos );
        CHECK( t, p2 != std::string::npos );
        if ( p1 != std::string::npos && p2 != std::string::npos )
        {
            CHECK( t, resp.find( "event: telemetry\ndata: " ) != std::string::npos );
            uint64_t a1 = 0uLL;
            uint64_t a2 = 0uLL;
            const auto r1 = std::from_chars( resp.data() + p1 + 9u, resp.data() + resp.size(), a1 );
            const auto r2 = std::from_chars( resp.data() + p2 + 9u, resp.data() + resp.size(), a2 );
            CHECK( t, r1.ec == std::errc{} );
            CHECK( t, r2.ec == std::errc{} );
            CHECK( t, a2 > a1 );
        }
    }

    // Entry 039 B1 + N3: odd seqlock (Busy) and wrong ABI version (Invalid) must yield 503 + "reason":"stale"
    // on BOTH /health and /api/v1/snapshot, and omit "age_ms" whenever age is unknown (Busy, Invalid, Absent, ts==0).
    void test_g8_unreadable_shm_busy_invalid_and_unknown_age_b1_n3( TestRun& t )
    {
        const std::string health_req =
            "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n";
        const std::string snap_req =
            "GET /api/v1/snapshot HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok_secret_123\r\n\r\n";

        // 1. Absent SHM: /health -> 200 ok without age_ms; /api/v1/snapshot -> 503 shm_unavailable without age_ms.
        {
            const std::string absent_name = "/light_ai_telem_b1abs_" + std::to_string( ::getpid() );
            telemetry::TelemetryConfig cfg;
            cfg.bind_host = "127.0.0.1";
            cfg.port = 0u;
            cfg.allow_ephemeral_port = true;
            cfg.shm_name = absent_name;
            cfg.write_timeout_ms = 500u;
            std::ostringstream null_out;
            const Log log( null_out, null_out, Log::Level::Warn );
            telemetry::TelemetryShmReader reader( absent_name );
            telemetry::TelemetryHttpServer srv( cfg, "tok_secret_123", reader, log );
            CHECK( t, srv.start().ok() );
            const uint16_t port = srv.bound_port();

            const std::string h_abs = send_http_and_pump( srv, port, health_req );
            CHECK( t, h_abs.find( "200 OK" ) != std::string::npos );
            CHECK( t, h_abs.find( R"("shm_attached":false)" ) != std::string::npos );
            CHECK( t, h_abs.find( R"("age_ms":)" ) == std::string::npos );

            const std::string s_abs = send_http_and_pump( srv, port, snap_req );
            CHECK( t, s_abs.find( "503 Service Unavailable" ) != std::string::npos );
            CHECK( t, s_abs.find( R"("error":"shm_unavailable")" ) != std::string::npos );
            CHECK( t, s_abs.find( R"("age_ms":)" ) == std::string::npos );
        }

        // 2. Shared SHM for Busy (odd seqlock), Invalid (wrong ABI version), and ts_mono_ns == 0.
        const std::string shm_name = "/light_ai_telem_b1unr_" + std::to_string( ::getpid() );
        ScopedShm shm;
        init_test_shm( shm, shm_name );
        CHECK( t, shm.map != nullptr );
        if ( shm.map == nullptr )
            return;
        auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm.map );

        telemetry::TelemetryConfig cfg;
        cfg.bind_host = "127.0.0.1";
        cfg.port = 0u;
        cfg.allow_ephemeral_port = true;
        cfg.shm_name = shm_name;
        cfg.write_timeout_ms = 500u;
        std::ostringstream null_out;
        const Log log( null_out, null_out, Log::Level::Warn );
        telemetry::TelemetryShmReader reader( shm_name );
        telemetry::TelemetryHttpServer srv( cfg, "tok_secret_123", reader, log );
        CHECK( t, srv.start().ok() );
        const uint16_t port = srv.bound_port();

        // 2a. Odd seqlock (Busy — core killed mid-write).
        ipc::atomic_store_release( box->words[0], 7u );
        const std::string h_busy = send_http_and_pump( srv, port, health_req );
        CHECK( t, h_busy.find( "503 Service Unavailable" ) != std::string::npos );
        CHECK( t, h_busy.find( R"("reason":"stale")" ) != std::string::npos );
        CHECK( t, h_busy.find( R"("age_ms":)" ) == std::string::npos );

        const std::string s_busy = send_http_and_pump( srv, port, snap_req );
        CHECK( t, s_busy.find( "503 Service Unavailable" ) != std::string::npos );
        CHECK( t, s_busy.find( R"("reason":"stale")" ) != std::string::npos );
        CHECK( t, s_busy.find( R"("age_ms":)" ) == std::string::npos );

        // 2b. Wrong ABI version (Invalid).
        ipc::TelemetrySnapshotShm bad_abi {};
        bad_abi.abi_magic = ipc::kTelemetryMagic;
        bad_abi.abi_version = 99u;
        bad_abi.ts_mono_ns = test_now_mono_ns();
        ipc::seqlock_write( *box, bad_abi );

        const std::string h_inv = send_http_and_pump( srv, port, health_req );
        CHECK( t, h_inv.find( "503 Service Unavailable" ) != std::string::npos );
        CHECK( t, h_inv.find( R"("reason":"stale")" ) != std::string::npos );
        CHECK( t, h_inv.find( R"("age_ms":)" ) == std::string::npos );

        const std::string s_inv = send_http_and_pump( srv, port, snap_req );
        CHECK( t, s_inv.find( "503 Service Unavailable" ) != std::string::npos );
        CHECK( t, s_inv.find( R"("reason":"stale")" ) != std::string::npos );
        CHECK( t, s_inv.find( R"("age_ms":)" ) == std::string::npos );

        // 2c. Valid ABI but ts_mono_ns == 0 (unknown age -> stale without age_ms).
        ipc::TelemetrySnapshotShm zero_ts {};
        zero_ts.abi_magic = ipc::kTelemetryMagic;
        zero_ts.abi_version = ipc::kTelemetryAbiVersion;
        zero_ts.ts_mono_ns = 0uLL;
        ipc::seqlock_write( *box, zero_ts );

        const std::string h_zts = send_http_and_pump( srv, port, health_req );
        CHECK( t, h_zts.find( "503 Service Unavailable" ) != std::string::npos );
        CHECK( t, h_zts.find( R"("reason":"stale")" ) != std::string::npos );
        CHECK( t, h_zts.find( R"("age_ms":)" ) == std::string::npos );

        const std::string s_zts = send_http_and_pump( srv, port, snap_req );
        CHECK( t, s_zts.find( "503 Service Unavailable" ) != std::string::npos );
        CHECK( t, s_zts.find( R"("reason":"stale")" ) != std::string::npos );
        CHECK( t, s_zts.find( R"("age_ms":)" ) == std::string::npos );
    }

    // Entry 039 N6: table-driven field -> bit verification across every float field of TelemetrySnapshotShm.
    void test_g9_nonfinite_table_all_floats_n6( TestRun& t )
    {
        struct FloatFieldRule
        {
            float ipc::TelemetrySnapshotShm::* member;
            uint32_t expected_bit;
        };
        const std::array<FloatFieldRule, 34u> rules = { {
            { &ipc::TelemetrySnapshotShm::da_level, ipc::kNonFiniteNeuromod },
            { &ipc::TelemetrySnapshotShm::sht_level, ipc::kNonFiniteNeuromod },
            { &ipc::TelemetrySnapshotShm::ne_level, ipc::kNonFiniteNeuromod },
            { &ipc::TelemetrySnapshotShm::ach_level, ipc::kNonFiniteNeuromod },
            { &ipc::TelemetrySnapshotShm::adenosine_level, ipc::kNonFiniteNeuromod },
            { &ipc::TelemetrySnapshotShm::melatonin_level, ipc::kNonFiniteNeuromod },
            { &ipc::TelemetrySnapshotShm::vision_fps, ipc::kNonFinitePerf },
            { &ipc::TelemetrySnapshotShm::gpu_wall_ms, ipc::kNonFinitePerf },
            { &ipc::TelemetrySnapshotShm::rt_p99_jitter_ms, ipc::kNonFinitePerf },
            { &ipc::TelemetrySnapshotShm::biocore_time_scale, ipc::kNonFinitePerf },
            { &ipc::TelemetrySnapshotShm::temp_soc_c, ipc::kNonFiniteTemps },
            { &ipc::TelemetrySnapshotShm::temp_gpu_c, ipc::kNonFiniteTemps },
            { &ipc::TelemetrySnapshotShm::temp_nvme_c, ipc::kNonFiniteTemps },
            { &ipc::TelemetrySnapshotShm::inv_max_abs_vm, ipc::kNonFiniteInvariants },
            { &ipc::TelemetrySnapshotShm::inv_max_abs_dv_dt, ipc::kNonFiniteInvariants },
            { &ipc::TelemetrySnapshotShm::inv_min_ion_conc, ipc::kNonFiniteInvariants },
            { &ipc::TelemetrySnapshotShm::t1_firing_rate_pct, ipc::kNonFiniteTier1 },
            { &ipc::TelemetrySnapshotShm::bg_rpe, ipc::kNonFiniteBg },
            { &ipc::TelemetrySnapshotShm::bg_theta_go, ipc::kNonFiniteBg },
            { &ipc::TelemetrySnapshotShm::bg_stn_global, ipc::kNonFiniteBg },
            { &ipc::TelemetrySnapshotShm::bg_mean_go, ipc::kNonFiniteBg },
            { &ipc::TelemetrySnapshotShm::curator_voice_energy, ipc::kNonFiniteCurator },
            { &ipc::TelemetrySnapshotShm::vision_to_brain_p99_ms, ipc::kNonFiniteVision },
            { &ipc::TelemetrySnapshotShm::ion_drift_max, ipc::kNonFiniteIonDriftMax },
            { &ipc::TelemetrySnapshotShm::w_min, ipc::kNonFiniteWMin },
            { &ipc::TelemetrySnapshotShm::w_p50, ipc::kNonFiniteWP50 },
            { &ipc::TelemetrySnapshotShm::w_max, ipc::kNonFiniteWMax },
            { &ipc::TelemetrySnapshotShm::w_sat_frac, ipc::kNonFiniteWSatFrac },
            { &ipc::TelemetrySnapshotShm::dw_mean_rel, ipc::kNonFiniteDwMeanRel },
            { &ipc::TelemetrySnapshotShm::dw_max_abs, ipc::kNonFiniteDwMaxAbs },
            { &ipc::TelemetrySnapshotShm::rate_hz_win, ipc::kNonFiniteRateHzWin },
            { &ipc::TelemetrySnapshotShm::silence_bio_sec, ipc::kNonFiniteSilenceBioSec },
            { &ipc::TelemetrySnapshotShm::high_hz_bio_sec, ipc::kNonFiniteHighHzBioSec },
            { &ipc::TelemetrySnapshotShm::last_da_applied, ipc::kNonFiniteLastDaApplied },
        } };
        const std::array<float, 2u> bad_vals = {
            std::numeric_limits<float>::quiet_NaN(),
            -std::numeric_limits<float>::infinity(),
        };
        for ( const float bad : bad_vals )
        {
            for ( const FloatFieldRule& rule : rules )
            {
                ipc::TelemetrySnapshotShm snap {};
                snap.*( rule.member ) = bad;
                CHECK_EQ( t, telemetry::compute_nonfinite_mask( snap ), rule.expected_bit );
            }
            for ( std::size_t c = 0u; c < 16u; ++c )
            {
                ipc::TelemetrySnapshotShm snap {};
                snap.cluster_spike_hz[c] = bad;
                CHECK_EQ( t, telemetry::compute_nonfinite_mask( snap ), ipc::kNonFiniteClusterHz );
            }
        }
    }
}  // namespace

void test_telemetry( TestRun& t )
{
    test_config_and_auth( t );
    test_token_and_config_hardening( t );
    test_shm_reader_prot_read( t );
    test_shm_enoent_detach_and_size( t );
    test_http_security_and_sse( t );
    test_http_smuggling_and_tx_guard( t );
    test_slowloris_deadline( t );
    test_format_telemetry_json( t );
    test_fixed_buf( t );
    test_json_buf_parity( t );
    test_rx_overflow_and_token_limit( t );
    test_ext_json_worst_case_and_abi_v2_reject( t );
    test_training_json_and_nonfinite_mask_g9( t );
    test_health_and_snapshot_staleness_g8( t );
    test_guard_control_shm_contract( t );
    test_telemetry_json_staleness_fuzzer_50k( t );
    test_entry035_sci_hex_and_sse_age( t );
    test_g8_unreadable_shm_busy_invalid_and_unknown_age_b1_n3( t );
    test_g9_nonfinite_table_all_floats_n6( t );
}
