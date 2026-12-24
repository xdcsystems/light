// SPDX-License-Identifier: MIT
// tests/test_curiosity.cpp
// Unit tests for PR-W4-03: SSRF IPv4/IPv6 guard, allowlist, HTML sanitizer, policy, SOCK_SEQPACKET IPC.

#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "allowlist_config.hpp"
#include "check.hpp"
#include "core/ipc_contracts.hpp"
#include "core/log.hpp"
#include "core/ssrf_ip_check.hpp"
#include "core/stop_flag.hpp"
#include "curiosity_https_fetch.hpp"
#include "curiosity_ipc.hpp"
#include "curiosity_policy.hpp"
#include "html_sanitizer.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"

namespace
{
    void run_ssrf_ipv4_ipv6_tests( TestRun& t )
    {
        using light_ai::core::is_public_ip_string;

        const std::vector<std::string_view> blocked_v4 = {
            "0.0.0.0",       "0.1.2.3",         "10.0.0.1",        "10.255.255.254",
            "100.64.0.1",    "100.127.255.254", "127.0.0.1",       "127.0.0.2",
            "169.254.0.1",   "169.254.169.254", "172.16.0.1",      "172.31.255.254",
            "192.0.0.1",     "192.0.2.1",       "192.88.99.1",     "192.168.0.1",
            "192.168.1.100", "198.18.0.1",      "198.19.255.254",  "198.51.100.1",
            "203.0.113.1",   "224.0.0.1",       "239.255.255.255", "240.0.0.1",
            "255.255.255.255"
        };
        for ( const std::string_view ip : blocked_v4 )
        {
            CHECK( t, !is_public_ip_string( ip ) );
        }
        CHECK( t, is_public_ip_string( "93.184.216.34" ) );
        CHECK( t, is_public_ip_string( "1.1.1.1" ) );
        CHECK( t, is_public_ip_string( "8.8.8.8" ) );
        CHECK( t, is_public_ip_string( "172.15.255.255" ) );
        CHECK( t, is_public_ip_string( "172.32.0.1" ) );

        const std::vector<std::string_view> blocked_v6 = {
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "::ffff:8.8.8.8",
            "64:ff9b::10.0.0.1",
            "64:ff9b:1::1",
            "100::1",
            "2001::1",
            "2001:2::1",
            "2001:db8::1",
            "2002:0a00:0001::1",
            "3fff::1",
            "5f00::1",
            "fc00::1",
            "fd12:3456:789a::1",
            "fe80::1",
            "fe80::1%eth0",
            "fec0::1",
            "ff02::1"
        };
        for ( const std::string_view ip : blocked_v6 )
        {
            CHECK( t, !is_public_ip_string( ip ) );
        }
        CHECK( t, is_public_ip_string( "2606:2800:220:1:248:1893:25c8:1946" ) );
        CHECK( t, !is_public_ip_string( "" ) );
        CHECK( t, !is_public_ip_string( "0x7f000001" ) );
        CHECK( t, !is_public_ip_string( "2130706433" ) );
    }

    void run_url_and_allowlist_tests( TestRun& t )
    {
        using light_ai::core::ParsedCuriosityUrl;
        using light_ai::core::parse_curiosity_https_url;
        using light_ai::curiosity::CuriosityAllowlistConfig;
        using light_ai::curiosity::is_host_allowlisted;
        using light_ai::curiosity::parse_allowlist_json;

        ParsedCuriosityUrl u{};
        CHECK( t, parse_curiosity_https_url( "https://En.Wikipedia.Org/wiki/Neuron#History", u ).ok() );
        CHECK_STR_EQ( t, u.host, "en.wikipedia.org" );
        CHECK_STR_EQ( t, u.path_query, "/wiki/Neuron" );
        CHECK_EQ( t, u.port, 443u );

        ParsedCuriosityUrl bad{};
        bad.host = "keep.me";
        CHECK( t, !parse_curiosity_https_url( "http://en.wikipedia.org/", bad ).ok() );
        CHECK_STR_EQ( t, bad.host, "keep.me" );
        CHECK( t, !parse_curiosity_https_url( "https://user:pass@en.wikipedia.org/", bad ).ok() );
        CHECK( t, !parse_curiosity_https_url( "https://en.wikipedia.org:8443/", bad ).ok() );
        CHECK( t, !parse_curiosity_https_url( "https://127.0.0.1/", bad ).ok() );
        CHECK( t, !parse_curiosity_https_url( "https://[::1]/", bad ).ok() );
        CHECK( t, !parse_curiosity_https_url( R"(https://en.wikipedia.org/a\b)", bad ).ok() );

        CuriosityAllowlistConfig cfg{};
        const std::string_view valid_json = R"({
            "allowed_domains": ["en.wikipedia.org", ".arxiv.org"],
            "max_redirect_hops": 3,
            "max_raw_bytes": 131072,
            "max_clean_chars": 1536,
            "request_timeout_ms": 5000,
            "max_facts_per_day": 12
        })";
        CHECK( t, parse_allowlist_json( valid_json, cfg ).ok() );
        CHECK( t, is_host_allowlisted( "en.wikipedia.org", cfg ) );
        CHECK( t, is_host_allowlisted( "export.arxiv.org", cfg ) );
        CHECK( t, !is_host_allowlisted( "evilen.wikipedia.org", cfg ) );
        CHECK( t, !is_host_allowlisted( "arxiv.org", cfg ) );
        CHECK( t, !is_host_allowlisted( "evil.com", cfg ) );

        CuriosityAllowlistConfig bad_cfg{};
        CHECK( t, !parse_allowlist_json( R"({"allowed_domains": []})", bad_cfg ).ok() );
        CHECK( t, !parse_allowlist_json( R"({"allowed_domains": ["en.wikipedia.org"], "max_redirect_hops": 5})", bad_cfg ).ok() );
    }

    void run_html_sanitizer_tests( TestRun& t )
    {
        using light_ai::curiosity::SanitizedTextResult;
        using light_ai::curiosity::sanitize_html_to_clean_text;

        const std::string_view dirty =
            "<html><head><script>alert(1);</script><style>body{color:red}</style></head>"
            "<body><!-- secret comment --><p>Hello &amp;lt;script&amp;gt; world &nbsp; \xE2\x80\x8B"
            "&#x41; &quot;ok&quot;</p><svg><text>hidden</text></svg></body></html>";
        SanitizedTextResult res{};
        CHECK( t, sanitize_html_to_clean_text( dirty, 1536u, res ).ok() );
        CHECK( t, !res.truncated );
        CHECK( t, res.clean_text.find( "alert" ) == std::string::npos );
        CHECK( t, res.clean_text.find( "color:red" ) == std::string::npos );
        CHECK( t, res.clean_text.find( "secret comment" ) == std::string::npos );
        CHECK( t, res.clean_text.find( "hidden" ) == std::string::npos );
        CHECK( t, res.clean_text.find( "&lt;script&gt;" ) != std::string::npos );
        CHECK( t, res.clean_text.find( "\xE2\x80\x8B" ) == std::string::npos );
        CHECK( t, res.clean_text.find( R"(A "ok")" ) != std::string::npos );

        std::string utf8_long;
        for ( int i = 0; i < 2000; ++i )
        {
            utf8_long.append( "\xC3\xA9" );
        }
        SanitizedTextResult trunc_res{};
        CHECK( t, sanitize_html_to_clean_text( utf8_long, 2000u, trunc_res ).ok() );
        CHECK( t, trunc_res.truncated );
        CHECK_EQ( t, trunc_res.codepoint_count, 1536u );
        CHECK_EQ( t, trunc_res.clean_text.size(), 1536u * 2u );
    }

    void run_policy_tests( TestRun& t )
    {
        using light_ai::curiosity::CuriosityTriggerConfig;
        using light_ai::curiosity::CuriosityTriggerInput;
        using light_ai::curiosity::TriggerRejectReason;
        using light_ai::curiosity::build_curiosity_novelty_event;
        using light_ai::curiosity::clamp_curiosity_da;
        using light_ai::curiosity::evaluate_curiosity_trigger;

        CuriosityTriggerConfig cfg{};
        CuriosityTriggerInput in{};
        in.boredom_score = 0.80f;
        in.novelty_ema = 0.10f;
        in.now_mono_ns = 1000000000000ull;
        in.last_fetch_mono_ns = 500000000000ull;
        CHECK( t, evaluate_curiosity_trigger( cfg, in ) == TriggerRejectReason::Allowed );

        in.pause_curiosity = 1u;
        CHECK( t, evaluate_curiosity_trigger( cfg, in ) == TriggerRejectReason::ThermalPaused );
        in.pause_curiosity = 0u;

        in.is_sleeping = true;
        CHECK( t, evaluate_curiosity_trigger( cfg, in ) == TriggerRejectReason::Sleeping );
        in.is_sleeping = false;

        in.vad_speech_active = true;
        CHECK( t, evaluate_curiosity_trigger( cfg, in ) == TriggerRejectReason::VadActive );
        in.vad_speech_active = false;

        in.facts_today = 24u;
        CHECK( t, evaluate_curiosity_trigger( cfg, in ) == TriggerRejectReason::DailyCapReached );
        in.facts_today = 0u;

        CHECK( t, clamp_curiosity_da( 1.0f, 0.8f ) <= 0.2001f );
        CHECK( t, clamp_curiosity_da( 0.1f, 0.8f ) == 0.1f );
        CHECK( t, clamp_curiosity_da( 0.5f, 0.0f ) == 0.0f );

        const auto ev0 = build_curiosity_novelty_event( 42u, 0xABCDu, 0.5f, 0u );
        CHECK_EQ( t, ev0.flags, 1u );
        CHECK( t, ev0.novelty_q16 > 32000u && ev0.novelty_q16 < 33500u );
        const auto ev1 = build_curiosity_novelty_event( 43u, 0xABCDu, 0.5f, 1u );
        CHECK_EQ( t, ev1.flags, 0u );
    }

    struct MockFetchState
    {
        int calls = 0;
        bool redirect_once = false;
        bool redirect_loop = false;
        bool redirect_evil = false;
    };

    Status mock_fetch_fn(
        void* const ctx,
        const std::string_view /*host*/,
        const std::string_view pinned_ip,
        const uint16_t /*port*/,
        const std::string_view /*path_query*/,
        const uint32_t /*max_raw_bytes*/,
        const uint32_t /*timeout_ms*/,
        const std::atomic<bool>& abort_flag,
        light_ai::curiosity::HttpFetchReply& out_reply ) noexcept
    {
        auto* const st = static_cast<MockFetchState*>( ctx );
            if ( pinned_ip.empty() )
            {
                return make_status( Errc::Invalid, "missing_pinned_ip" );
            }
        ++st->calls;
        if ( abort_flag.load( std::memory_order_acquire ) )
        {
            out_reply.aborted = true;
            return make_status( Errc::Failed, "aborted" );
        }
        if ( st->redirect_evil && st->calls == 1 )
        {
            out_reply.http_status = 302u;
            out_reply.location_header = "https://evil.example/steal";
            return Status{};
        }
        if ( st->redirect_loop )
        {
            out_reply.http_status = 302u;
            out_reply.location_header = "https://en.wikipedia.org/wiki/Loop";
            return Status{};
        }
        if ( st->redirect_once && st->calls == 1 )
        {
            out_reply.http_status = 301u;
            out_reply.location_header = "https://en.wikipedia.org/wiki/Target";
            return Status{};
        }
        out_reply.http_status = 200u;
        out_reply.body = "<html><body><script>bad()</script><p>Aurora Bio-AI</p></body></html>";
        return Status{};
    }

    void run_ipc_end_to_end_tests( TestRun& t )
    {
        using light_ai::curiosity::CuriosityServer;
        using light_ai::curiosity::CuriosityWorkerConfig;
        using light_ai::curiosity::decode_curio_frame;
        using light_ai::curiosity::encode_curio_frame;
        using light_ai::curiosity::handle_fetch_query_request;
        using light_ai::curiosity::kCurioMaxFrameBytes;
        using light_ai::curiosity::kRejectAborted;

        ipc::CurioPingPong ping{ 123u, 0u, 0u };
        std::vector<uint8_t> frame;
        CHECK( t, encode_curio_frame( ipc::CurioMsgType::CmdPing, 7u, 0u, &ping, sizeof( ping ), frame ).ok() );
        ipc::CurioHeader dec_hdr{};
        const uint8_t* dec_payload = nullptr;
        CHECK( t, decode_curio_frame( frame.data(), frame.size(), dec_hdr, dec_payload ).ok() );
        frame[sizeof( ipc::CurioHeader )] ^= 0xFFu;
        CHECK( t, !decode_curio_frame( frame.data(), frame.size(), dec_hdr, dec_payload ).ok() );

        const std::string sock_path = "/tmp/test_curiosity_" + std::to_string( ::getpid() ) + ".sock";
        MockFetchState mock_st{};
        mock_st.redirect_once = true;

        CuriosityWorkerConfig wcfg{};
        wcfg.socket_path = sock_path;
        wcfg.allowlist.allowed_domains = { "en.wikipedia.org" };
        wcfg.peer_auth.check_uid = true;
        wcfg.peer_auth.expected_uid = ::geteuid();
        wcfg.fetch_fn = &mock_fetch_fn;
        wcfg.fetch_ctx = &mock_st;
        wcfg.skip_dns_for_test = true;

        const Log log( std::cout, std::cerr, Log::Level::Error );
        CuriosityServer server( wcfg, log );
        CHECK( t, server.start().ok() );

        StopFlag stop;
        std::thread srv_thread( [&server, &stop]() { (void)server.run( stop ); } );

        light_ai::platform::UniqueFd cli( ::socket( AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0 ) );
        CHECK( t, cli.valid() );
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::memcpy( addr.sun_path, sock_path.data(), sock_path.size() );
        CHECK( t, ::connect( cli.get(), reinterpret_cast<const sockaddr*>( &addr ), sizeof( addr ) ) == 0 );

        std::vector<uint8_t> ping_frame;
        CHECK( t, encode_curio_frame( ipc::CurioMsgType::CmdPing, 11u, 0u, &ping, sizeof( ping ), ping_frame ).ok() );
        CHECK( t, ::send( cli.get(), ping_frame.data(), ping_frame.size(), MSG_NOSIGNAL ) == static_cast<ssize_t>( ping_frame.size() ) );
        std::vector<uint8_t> rbuf( kCurioMaxFrameBytes );
        const ssize_t rn = ::recv( cli.get(), rbuf.data(), rbuf.size(), 0 );
        CHECK( t, rn > 0 );
        CHECK( t, decode_curio_frame( rbuf.data(), static_cast<std::size_t>( rn ), dec_hdr, dec_payload ).ok() );
        CHECK_EQ( t, dec_hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::RespPong ) );

        const std::string url = "https://en.wikipedia.org/wiki/Start";
        ipc::CurioCmdFetchQuery q{};
        q.topic_hash = 0x12345678u;
        q.max_clean_chars = 1536u;
        q.url_bytes = static_cast<uint16_t>( url.size() );
        q.query_bytes = 0u;
        std::vector<uint8_t> qpayload( sizeof( q ) + url.size() );
        std::memcpy( qpayload.data(), &q, sizeof( q ) );
        std::memcpy( qpayload.data() + sizeof( q ), url.data(), url.size() );
        std::vector<uint8_t> qframe;
        CHECK( t, encode_curio_frame( ipc::CurioMsgType::CmdFetchQuery, 12u, 0u, qpayload.data(), qpayload.size(), qframe ).ok() );
        CHECK( t, ::send( cli.get(), qframe.data(), qframe.size(), MSG_NOSIGNAL ) == static_cast<ssize_t>( qframe.size() ) );
        const ssize_t fn = ::recv( cli.get(), rbuf.data(), rbuf.size(), 0 );
        CHECK( t, fn > 0 );
        CHECK( t, decode_curio_frame( rbuf.data(), static_cast<std::size_t>( fn ), dec_hdr, dec_payload ).ok() );
        CHECK_EQ( t, dec_hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::RespCleanText ) );
        ipc::CurioRespCleanTextHeader rhdr{};
        std::memcpy( &rhdr, dec_payload, sizeof( rhdr ) );
        CHECK_EQ( t, rhdr.redirect_hops, 1u );
        const std::string_view clean_txt(
            reinterpret_cast<const char*>( dec_payload + sizeof( rhdr ) + rhdr.final_url_bytes ),
            rhdr.clean_text_bytes );
        CHECK_STR_EQ( t, clean_txt, "Aurora Bio-AI" );

        mock_st = MockFetchState{};
        mock_st.redirect_evil = true;
        const std::atomic<bool> no_abort{ false };
        std::vector<uint8_t> evil_resp;
        CHECK( t, handle_fetch_query_request( wcfg, 13u, q, url, no_abort, evil_resp ).ok() );
        CHECK( t, decode_curio_frame( evil_resp.data(), evil_resp.size(), dec_hdr, dec_payload ).ok() );
        CHECK_EQ( t, dec_hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::RespRejected ) );

        mock_st = MockFetchState{};
        mock_st.redirect_loop = true;
        std::vector<uint8_t> loop_resp;
        CHECK( t, handle_fetch_query_request( wcfg, 14u, q, url, no_abort, loop_resp ).ok() );
        CHECK( t, decode_curio_frame( loop_resp.data(), loop_resp.size(), dec_hdr, dec_payload ).ok() );
        CHECK_EQ( t, dec_hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::RespRejected ) );

        const std::atomic<bool> do_abort{ true };
        std::vector<uint8_t> abort_resp;
        CHECK( t, handle_fetch_query_request( wcfg, 15u, q, url, do_abort, abort_resp ).ok() );
        CHECK( t, decode_curio_frame( abort_resp.data(), abort_resp.size(), dec_hdr, dec_payload ).ok() );
        ipc::CurioRespRejected rej{};
        std::memcpy( &rej, dec_payload, sizeof( rej ) );
        CHECK_EQ( t, rej.reject_code, kRejectAborted );

        stop.request();
        cli.reset();
        srv_thread.join();
        server.close_socket();
    }

    struct BlockingFetchState
    {
        std::atomic<bool> entered{ false };
    };

    Status blocking_fetch_fn(
        void* const ctx,
        const std::string_view /*host*/,
        const std::string_view pinned_ip,
        const uint16_t /*port*/,
        const std::string_view /*path_query*/,
        const uint32_t /*max_bytes*/,
        const uint32_t /*timeout_ms*/,
        const std::atomic<bool>& abort_flag,
        light_ai::curiosity::HttpFetchReply& out_reply ) noexcept
    {
        auto* const st = static_cast<BlockingFetchState*>( ctx );
        if ( pinned_ip.empty() )
        {
            return make_status( Errc::Invalid, "missing_pinned_ip" );
        }
        st->entered.store( true, std::memory_order_release );
        for ( uint32_t i = 0u; i < 200u; ++i )
        {
            if ( abort_flag.load( std::memory_order_acquire ) )
            {
                out_reply.aborted = true;
                return make_status( Errc::Failed, "aborted_by_cmd" );
            }
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
        }
        out_reply.http_status = 200u;
        out_reply.body = "<p>Too late</p>";
        return Status{};
    }

    void run_adversarial_security_and_abort_tests( TestRun& t )
    {
        using light_ai::core::ParsedCuriosityUrl;
        using light_ai::core::parse_curiosity_https_url;
        using light_ai::curiosity::CuriosityServer;
        using light_ai::curiosity::CuriosityWorkerConfig;
        using light_ai::curiosity::SanitizedTextResult;
        using light_ai::curiosity::decode_curio_frame;
        using light_ai::curiosity::encode_curio_frame;
        using light_ai::curiosity::handle_fetch_query_request;
        using light_ai::curiosity::kCurioMaxFrameBytes;
        using light_ai::curiosity::kRejectAborted;
        using light_ai::curiosity::sanitize_html_to_clean_text;
        using light_ai::curiosity::verify_peer_credentials;

        // Non-canonical IPv4 literals, leading-zero port, trailing dot
        ParsedCuriosityUrl u{};
        CHECK( t, !parse_curiosity_https_url( "https://0177.0.0.1/", u ).ok() );
        CHECK( t, !parse_curiosity_https_url( "https://0x7f000001/", u ).ok() );
        CHECK( t, !parse_curiosity_https_url( "https://2130706433/", u ).ok() );
        CHECK( t, !parse_curiosity_https_url( "https://127.1/", u ).ok() );
        CHECK( t, !parse_curiosity_https_url( "https://en.wikipedia.org:0443/", u ).ok() );
        CHECK( t, !parse_curiosity_https_url( "https://en.wikipedia.org./", u ).ok() );

        // HTML sanitizer adversarial cases: self-closing container bypass, quoted >, CDATA, bidi, invalid UTF-8
        SanitizedTextResult san{};
        CHECK( t, sanitize_html_to_clean_text( "<script/>alert(1)</script>Safe", 1536u, san ).ok() );
        CHECK_STR_EQ( t, san.clean_text, "Safe" );
        CHECK( t, sanitize_html_to_clean_text( R"(<img alt="x>LEAK" src="y">Clean)", 1536u, san ).ok() );
        CHECK_STR_EQ( t, san.clean_text, "Clean" );
        CHECK( t, sanitize_html_to_clean_text( "<![CDATA[hidden > text]]>Visible", 1536u, san ).ok() );
        CHECK_STR_EQ( t, san.clean_text, "Visible" );
        CHECK( t, sanitize_html_to_clean_text( "A\xE2\x80\xAE" "B\xC0\xAF" "C\xED\xA0\x80" "D", 1536u, san ).ok() );
        CHECK_STR_EQ( t, san.clean_text, "ABCD" );

        // Fail-closed when fetch_fn == nullptr
        CuriosityWorkerConfig null_cfg{};
        null_cfg.allowlist.allowed_domains = { "en.wikipedia.org" };
        null_cfg.skip_dns_for_test = true;
        null_cfg.fetch_fn = nullptr;
        ipc::CurioCmdFetchQuery q{};
        q.topic_hash = 77u;
        q.max_clean_chars = 512u;
        const std::atomic<bool> no_abort{ false };
        std::vector<uint8_t> null_resp;
        CHECK( t, handle_fetch_query_request( null_cfg, 20u, q, "https://en.wikipedia.org/wiki/A", no_abort, null_resp ).ok() );
        ipc::CurioHeader dec_hdr{};
        const uint8_t* dec_payload = nullptr;
        CHECK( t, decode_curio_frame( null_resp.data(), null_resp.size(), dec_hdr, dec_payload ).ok() );
        CHECK_EQ( t, dec_hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::RespRejected ) );

        // Live multi-threaded CmdAbortAll preemption over AF_UNIX SOCK_SEQPACKET + SO_PEERCRED denial
        const std::string sock_path = "/tmp/light_ai_curiosity_abort_" + std::to_string( ::getpid() ) + ".sock";
        BlockingFetchState blk{};
        CuriosityWorkerConfig wcfg{};
        wcfg.socket_path = sock_path;
        wcfg.allowlist.allowed_domains = { "en.wikipedia.org" };
        wcfg.peer_auth.check_uid = true;
        wcfg.peer_auth.expected_uid = ::geteuid();
        wcfg.skip_dns_for_test = true;
        wcfg.fetch_fn = &blocking_fetch_fn;
        wcfg.fetch_ctx = &blk;

        const Log log( std::cout, std::cerr, Log::Level::Error );
        CuriosityServer server( wcfg, log );
        CHECK( t, server.start().ok() );
        StopFlag stop;
        std::thread srv_thread( [&server, &stop]() { (void)server.run( stop ); } );

        light_ai::platform::UniqueFd cli( ::socket( AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0 ) );
        CHECK( t, cli.valid() );
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::memcpy( addr.sun_path, sock_path.data(), sock_path.size() );
        CHECK( t, ::connect( cli.get(), reinterpret_cast<const sockaddr*>( &addr ), sizeof( addr ) ) == 0 );

        light_ai::curiosity::PeerAuthPolicy bad_policy{};
        bad_policy.check_uid = true;
        bad_policy.expected_uid = ::geteuid() + 1u;
        CHECK( t, !verify_peer_credentials( cli.get(), bad_policy ).ok() );

        const std::string_view url = "https://en.wikipedia.org/wiki/Slow";
        q.url_bytes = static_cast<uint16_t>( url.size() );
        q.query_bytes = 0u;
        std::vector<uint8_t> qpayload( sizeof( q ) + url.size() );
        std::memcpy( qpayload.data(), &q, sizeof( q ) );
        std::memcpy( qpayload.data() + sizeof( q ), url.data(), url.size() );
        std::vector<uint8_t> qframe;
        CHECK( t, encode_curio_frame( ipc::CurioMsgType::CmdFetchQuery, 99u, 0u, qpayload.data(), qpayload.size(), qframe ).ok() );
        CHECK( t, ::send( cli.get(), qframe.data(), qframe.size(), MSG_NOSIGNAL ) == static_cast<ssize_t>( qframe.size() ) );

        for ( uint32_t wait = 0u; wait < 100u && !blk.entered.load( std::memory_order_acquire ); ++wait )
        {
            std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
        }
        CHECK( t, blk.entered.load( std::memory_order_acquire ) );

        ipc::CurioCmdAbortAll abort_cmd{};
        abort_cmd.reason_code = 1u;
        std::vector<uint8_t> aframe;
        CHECK( t, encode_curio_frame( ipc::CurioMsgType::CmdAbortAll, 100u, 0u, &abort_cmd, sizeof( abort_cmd ), aframe ).ok() );
        CHECK( t, ::send( cli.get(), aframe.data(), aframe.size(), MSG_NOSIGNAL ) == static_cast<ssize_t>( aframe.size() ) );

        std::vector<uint8_t> rbuf( kCurioMaxFrameBytes );
        const ssize_t rn = ::recv( cli.get(), rbuf.data(), rbuf.size(), 0 );
        CHECK( t, rn > 0 );
        CHECK( t, decode_curio_frame( rbuf.data(), static_cast<std::size_t>( rn ), dec_hdr, dec_payload ).ok() );
        CHECK_EQ( t, dec_hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::RespRejected ) );
        ipc::CurioRespRejected rej{};
        std::memcpy( &rej, dec_payload, sizeof( rej ) );
        CHECK_EQ( t, rej.reject_code, kRejectAborted );

        stop.request();
        cli.reset();
        srv_thread.join();
        server.close_socket();
    }
    void run_https_request_and_head_tests( TestRun& t )
    {
        using namespace light_ai::curiosity;

        std::string req;
        CHECK( t, build_http11_get_request( "en.wikipedia.org", 443u, "/wiki/Neuron?x=1", req ).ok() );
        CHECK( t, req.find( "GET /wiki/Neuron?x=1 HTTP/1.1\r\n" ) == 0u );
        CHECK( t, req.find( "Host: en.wikipedia.org\r\n" ) != std::string::npos );
        CHECK( t, req.find( "Accept-Encoding: identity\r\n" ) != std::string::npos );
        CHECK( t, req.find( "Connection: close\r\n" ) != std::string::npos );

        std::string req_port;
        CHECK( t, build_http11_get_request( "en.wikipedia.org", 8443u, "/ok", req_port ).ok() );
        CHECK( t, req_port.find( "Host: en.wikipedia.org:8443\r\n" ) != std::string::npos );

        const std::string sentinel = "UNCHANGED_SENTINEL";
        std::string err_req = sentinel;
        CHECK( t, !build_http11_get_request( "en.wikipedia.org\r\nEvil: 1", 443u, "/", err_req ).ok() );
        CHECK( t, !build_http11_get_request( "en.wikipedia.org", 443u, "/a\r\nB: 1", err_req ).ok() );
        CHECK( t, !build_http11_get_request( "en.wikipedia.org", 443u, "no_slash", err_req ).ok() );
        CHECK( t, !build_http11_get_request( "en.wikipedia.org", 0u, "/", err_req ).ok() );
        CHECK_EQ( t, err_req, sentinel );

        ParsedHttpHead head{};
        CHECK( t,
               parse_http11_response_head(
                   "HTTP/1.1 200 OK\r\nContent-Length: 42\r\nContent-Encoding: identity", head )
                   .ok() );
        CHECK_EQ( t, head.status_code, 200u );
        CHECK( t, head.has_content_length );
        CHECK_EQ( t, head.content_length, 42u );
        CHECK( t, !head.is_chunked );

        ParsedHttpHead chunk_head{};
        CHECK( t, parse_http11_response_head( "HTTP/1.1 200 OK\r\nTransfer-Encoding: CHUNKED", chunk_head ).ok() );
        CHECK( t, chunk_head.is_chunked );
        CHECK( t, !chunk_head.has_content_length );

        ParsedHttpHead redir_head{};
        CHECK( t,
               parse_http11_response_head(
                   "HTTP/1.1 302 Found\r\nLocation: https://en.wikipedia.org/wiki/Target", redir_head )
                   .ok() );
        CHECK_EQ( t, redir_head.status_code, 302u );
        CHECK_EQ( t, redir_head.location, std::string( "https://en.wikipedia.org/wiki/Target" ) );
    }

    void run_https_smuggling_and_chunked_tests( TestRun& t )
    {
        using namespace light_ai::curiosity;

        ParsedHttpHead bad{};
        bad.status_code = 204u;
        CHECK( t, !parse_http11_response_head( "HTTP/1.1 100 Continue\r\nX-A: 1", bad ).ok() );
        CHECK( t, !parse_http11_response_head(
                       "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nTransfer-Encoding: chunked", bad )
                       .ok() );
        CHECK( t, !parse_http11_response_head(
                       "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 9", bad )
                       .ok() );
        CHECK( t, !parse_http11_response_head( "HTTP/1.1 200 OK\r\nContent-Encoding: gzip", bad ).ok() );
        CHECK( t, !parse_http11_response_head( "HTTP/1.1 200 OK\r\n obs-fold: bad", bad ).ok() );
        CHECK( t, !parse_http11_response_head( "HTTP/1.1 200 OK\r\nNoColonHeader", bad ).ok() );
        CHECK( t, !parse_http11_response_head(
                       "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked", bad )
                       .ok() );
        CHECK( t, !parse_http11_response_head( "HTTP/1.1 200 OK\r\nContent-Length: +5", bad ).ok() );
        CHECK( t, !parse_http11_response_head( "HTTP/1.1 200 OK\r\nContent-Length : 5", bad ).ok() );
        CHECK_EQ( t, bad.status_code, 204u );

        ParsedHttpHead zero_head{};
        CHECK( t, parse_http11_response_head( "HTTP/1.1 200 OK\r\nContent-Length: 0", zero_head ).ok() );
        CHECK( t, zero_head.has_content_length );
        CHECK_EQ( t, zero_head.content_length, 0u );

        ChunkedBodyDecoder dec( 64u );
        const std::string_view wire = "5;ext=1\r\nHello\r\n7\r\n, World\r\n0\r\nX-Trailer: ok\r\n\r\n";
        std::string body;
        bool exceeded = false;
        for ( const char ch : wire )
        {
            CHECK( t, dec.feed( std::string_view( &ch, 1u ), body, exceeded ).ok() );
        }
        CHECK( t, dec.done() );
        CHECK( t, !exceeded );
        CHECK_EQ( t, body, std::string( "Hello, World" ) );

        ChunkedBodyDecoder cap_dec( 4u );
        std::string cap_body;
        bool cap_exceeded = false;
        CHECK( t, !cap_dec.feed( "5\r\nHello\r\n0\r\n\r\n", cap_body, cap_exceeded ).ok() );
        CHECK( t, cap_exceeded );

        ChunkedBodyDecoder bad_dec( 64u );
        std::string bad_body;
        bool bad_exceeded = false;
        CHECK( t, !bad_dec.feed( "ZZ\r\n", bad_body, bad_exceeded ).ok() );

        const std::atomic<bool> no_abort{ false };
        HttpFetchReply null_reply{};
        CHECK( t,
               !pinned_https_fetch_callback(
                    nullptr, "en.wikipedia.org", "93.184.216.34", 443u, "/", 1024u, 500u, no_abort, null_reply )
                    .ok() );
    }

    struct TestOsslServerApi
    {
        const void* ( *tls_server_method )() = nullptr;
        void* ( *ssl_ctx_new )( const void* ) = nullptr;
        void ( *ssl_ctx_free )( void* ) = nullptr;
        int ( *ssl_ctx_use_cert )( void*, const char* ) = nullptr;
        int ( *ssl_ctx_use_key )( void*, const char*, int ) = nullptr;
        void* ( *ssl_new )( void* ) = nullptr;
        void ( *ssl_free )( void* ) = nullptr;
        int ( *ssl_set_fd )( void*, int ) = nullptr;
        int ( *ssl_accept )( void* ) = nullptr;
        int ( *ssl_read )( void*, void*, int ) = nullptr;
        int ( *ssl_write )( void*, const void*, int ) = nullptr;
        int ( *ssl_shutdown )( void* ) = nullptr;
    };

    template <typename FnPtr>
    bool load_test_sym( void* const lib, const char* const name, FnPtr& out ) noexcept
    {
        const void* const sym = ::dlsym( lib, name );
        if ( sym == nullptr )
        {
            return false;
        }
        std::memcpy( &out, &sym, sizeof( out ) );
        return true;
    }

    bool load_test_server_api( void* const lib, TestOsslServerApi& api ) noexcept
    {
        return load_test_sym( lib, "TLS_server_method", api.tls_server_method ) &&
               load_test_sym( lib, "SSL_CTX_new", api.ssl_ctx_new ) &&
               load_test_sym( lib, "SSL_CTX_free", api.ssl_ctx_free ) &&
               load_test_sym( lib, "SSL_CTX_use_certificate_chain_file", api.ssl_ctx_use_cert ) &&
               load_test_sym( lib, "SSL_CTX_use_PrivateKey_file", api.ssl_ctx_use_key ) &&
               load_test_sym( lib, "SSL_new", api.ssl_new ) &&
               load_test_sym( lib, "SSL_free", api.ssl_free ) &&
               load_test_sym( lib, "SSL_set_fd", api.ssl_set_fd ) &&
               load_test_sym( lib, "SSL_accept", api.ssl_accept ) &&
               load_test_sym( lib, "SSL_read", api.ssl_read ) &&
               load_test_sym( lib, "SSL_write", api.ssl_write ) &&
               load_test_sym( lib, "SSL_shutdown", api.ssl_shutdown );
    }

    bool generate_ephemeral_test_cert( const std::string& cert_path, const std::string& key_path ) noexcept
    {
        const pid_t pid = ::fork();
        if ( pid < 0 )
        {
            return false;
        }
        if ( pid == 0 )
        {
            const int devnull = ::open( "/dev/null", O_WRONLY | O_CLOEXEC );
            if ( devnull >= 0 )
            {
                (void)::dup2( devnull, STDOUT_FILENO );
                (void)::dup2( devnull, STDERR_FILENO );
                (void)::close( devnull );
            }
            ::execlp(
                "openssl", "openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                "-nodes", "-keyout", key_path.c_str(), "-out", cert_path.c_str(), "-days", "1", "-subj",
                "/CN=en.wikipedia.org", "-addext", "subjectAltName=DNS:en.wikipedia.org", static_cast<char*>( nullptr ) );
            ::_exit( 127 );
        }
        int status = 0;
        return ::waitpid( pid, &status, 0 ) == pid && WIFEXITED( status ) && WEXITSTATUS( status ) == 0;
    }

    std::string build_mock_tls_response( const std::string_view req, bool& out_slow )
    {
        out_slow = false;
        if ( req.find( "GET /chunked " ) == 0u )
        {
            return "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                   "6\r\n<html>\r\n7\r\nchunked\r\n7\r\n</html>\r\n0\r\nX-End: 1\r\n\r\n";
        }
        if ( req.find( "GET /redirect " ) == 0u )
        {
            return "HTTP/1.1 302 Found\r\nLocation: https://en.wikipedia.org/wiki/Target\r\n"
                   "Content-Length: 0\r\nConnection: close\r\n\r\n";
        }
        if ( req.find( "GET /oversize " ) == 0u )
        {
            return "HTTP/1.1 200 OK\r\nContent-Length: 2048\r\nConnection: close\r\n\r\n" + std::string( 128u, 'A' );
        }
        if ( req.find( "GET /nocontent " ) == 0u )
        {
            return "HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n";
        }
        if ( req.find( "GET /notmod " ) == 0u )
        {
            return "HTTP/1.1 304 Not Modified\r\nContent-Length: 512\r\nConnection: close\r\n\r\n";
        }
        if ( req.find( "GET /slow " ) == 0u )
        {
            out_slow = true;
            return "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
        }
        return "HTTP/1.1 200 OK\r\nContent-Length: 26\r\nConnection: close\r\n\r\n<html>Hello Aurora!</html>";
    }

    void serve_single_tls_client(
        const TestOsslServerApi& api,
        void* const ctx,
        const int cfd,
        const std::atomic<bool>& stop ) noexcept
    {
        void* const ssl = api.ssl_new( ctx );
        if ( ssl == nullptr )
        {
            return;
        }
        if ( api.ssl_set_fd( ssl, cfd ) == 1 && api.ssl_accept( ssl ) == 1 )
        {
            std::array<char, 1024u> req_buf{};
            const int n = api.ssl_read( ssl, req_buf.data(), static_cast<int>( req_buf.size() ) );
            if ( n > 0 )
            {
                bool slow = false;
                const std::string resp = build_mock_tls_response( std::string_view( req_buf.data(), static_cast<std::size_t>( n ) ), slow );
                for ( int step = 0; slow && step < 40 && !stop.load( std::memory_order_acquire ); ++step )
                {
                    std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
                }
                if ( !stop.load( std::memory_order_acquire ) )
                {
                    (void)api.ssl_write( ssl, resp.data(), static_cast<int>( resp.size() ) );
                    (void)api.ssl_shutdown( ssl );
                }
            }
        }
        api.ssl_free( ssl );
    }

    void run_tls_server_loop(
        const TestOsslServerApi& api,
        void* const ctx,
        const int listen_fd,
        const std::atomic<bool>& stop ) noexcept
    {
        while ( !stop.load( std::memory_order_acquire ) )
        {
            pollfd pfd{};
            pfd.fd = listen_fd;
            pfd.events = POLLIN;
            if ( ::poll( &pfd, 1u, 20 ) <= 0 )
            {
                continue;
            }
            const light_ai::platform::UniqueFd cfd( ::accept4( listen_fd, nullptr, nullptr, SOCK_CLOEXEC ) );
            if ( cfd.valid() )
            {
                serve_single_tls_client( api, ctx, cfd.get(), stop );
            }
        }
    }

    void run_live_tls_assertions( TestRun& t, const std::string& cert_path, const uint16_t port )
    {
        using namespace light_ai::curiosity;
        const std::atomic<bool> no_abort{ false };

        PinnedHttpsFetcher prod_fetcher;
        PinnedHttpsConfig prod_cfg{};
        prod_cfg.ca_bundle_path = cert_path;
        prod_cfg.allow_loopback_for_test = false;
        CHECK( t, prod_fetcher.init( prod_cfg ).ok() );
        HttpFetchReply ssrf_reply{};
        CHECK( t, !prod_fetcher.fetch( "en.wikipedia.org", "127.0.0.1", port, "/ok", 4096u, 1000u, no_abort, ssrf_reply ).ok() );
        CHECK( t, !prod_fetcher.fetch( "en.wikipedia.org", "::1", port, "/ok", 4096u, 1000u, no_abort, ssrf_reply ).ok() );

        PinnedHttpsFetcher fetcher;
        PinnedHttpsConfig cfg{};
        cfg.ca_bundle_path = cert_path;
        cfg.allow_loopback_for_test = true;
        CHECK( t, fetcher.init( cfg ).ok() );

        HttpFetchReply ok_reply{};
        CHECK( t, fetcher.fetch( "en.wikipedia.org", "127.0.0.1", port, "/ok", 4096u, 2000u, no_abort, ok_reply ).ok() );
        CHECK_EQ( t, ok_reply.http_status, 200u );
        CHECK_EQ( t, ok_reply.body, std::string( "<html>Hello Aurora!</html>" ) );

        HttpFetchReply chunk_reply{};
        CHECK( t, fetcher.fetch( "en.wikipedia.org", "127.0.0.1", port, "/chunked", 4096u, 2000u, no_abort, chunk_reply ).ok() );
        CHECK_EQ( t, chunk_reply.body, std::string( "<html>chunked</html>" ) );

        HttpFetchReply redir_reply{};
        CHECK( t, fetcher.fetch( "en.wikipedia.org", "127.0.0.1", port, "/redirect", 4096u, 2000u, no_abort, redir_reply ).ok() );
        CHECK_EQ( t, redir_reply.http_status, 302u );
        CHECK_EQ( t, redir_reply.location_header, std::string( "https://en.wikipedia.org/wiki/Target" ) );
        CHECK( t, redir_reply.body.empty() );

        HttpFetchReply nc_reply{};
        CHECK( t, fetcher.fetch( "en.wikipedia.org", "127.0.0.1", port, "/nocontent", 4096u, 2000u, no_abort, nc_reply ).ok() );
        CHECK_EQ( t, nc_reply.http_status, 204u );
        CHECK( t, nc_reply.body.empty() );

        HttpFetchReply nm_reply{};
        CHECK( t, fetcher.fetch( "en.wikipedia.org", "127.0.0.1", port, "/notmod", 4096u, 2000u, no_abort, nm_reply ).ok() );
        CHECK_EQ( t, nm_reply.http_status, 304u );
        CHECK( t, nm_reply.body.empty() );

        HttpFetchReply wrong_host{};
        CHECK( t, !fetcher.fetch( "example.com", "127.0.0.1", port, "/ok", 4096u, 2000u, no_abort, wrong_host ).ok() );
        CHECK( t, wrong_host.body.empty() );

        PinnedHttpsFetcher untrusted;
        PinnedHttpsConfig untrusted_cfg{};
        untrusted_cfg.allow_loopback_for_test = true;
        CHECK( t, untrusted.init( untrusted_cfg ).ok() );
        HttpFetchReply bad_ca{};
        CHECK( t, !untrusted.fetch( "en.wikipedia.org", "127.0.0.1", port, "/ok", 4096u, 2000u, no_abort, bad_ca ).ok() );

        HttpFetchReply over_reply{};
        CHECK( t, !fetcher.fetch( "en.wikipedia.org", "127.0.0.1", port, "/oversize", 64u, 2000u, no_abort, over_reply ).ok() );
        CHECK( t, over_reply.size_exceeded );

        HttpFetchReply slow_reply{};
        CHECK( t, !fetcher.fetch( "en.wikipedia.org", "127.0.0.1", port, "/slow", 4096u, 100u, no_abort, slow_reply ).ok() );
        CHECK( t, slow_reply.timed_out );

        std::atomic<bool> abort_flag{ false };
        std::thread aborter( [&]() {
            std::this_thread::sleep_for( std::chrono::milliseconds( 30 ) );
            abort_flag.store( true, std::memory_order_release );
        } );
        HttpFetchReply abort_reply{};
        CHECK( t, !fetcher.fetch( "en.wikipedia.org", "127.0.0.1", port, "/slow", 4096u, 3000u, abort_flag, abort_reply ).ok() );
        aborter.join();
        CHECK( t, abort_reply.aborted );
    }

    void ignore_sigpipe_signal( const int /*sig*/ ) noexcept {}

    void run_https_live_loopback_tls_tests( TestRun& t )
    {
        void* lib = ::dlopen( "/opt/light_ai/deps/lib/libssl.so.3", RTLD_NOW | RTLD_LOCAL );
        if ( lib == nullptr )
        {
            lib = ::dlopen( "libssl.so.3", RTLD_NOW | RTLD_LOCAL );
        }
        if ( lib == nullptr )
        {
            return;
        }
        TestOsslServerApi api{};
        const auto base_dir = std::filesystem::temp_directory_path() / ( "light_ai_tls_test_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::create_directories( base_dir, ec );
        const std::string cert_path = ( base_dir / "cert.pem" ).string();
        const std::string key_path = ( base_dir / "key.pem" ).string();

        const bool api_ok = load_test_server_api( lib, api );
        const bool cert_ok = api_ok && generate_ephemeral_test_cert( cert_path, key_path );
        CHECK( t, api_ok );
        CHECK( t, cert_ok );
        if ( cert_ok )
        {
            void* const ctx = api.ssl_ctx_new( api.tls_server_method() );
            constexpr int ssl_filetype_pem = 1;
            const bool loaded = ctx != nullptr && api.ssl_ctx_use_cert( ctx, cert_path.c_str() ) == 1 &&
                                api.ssl_ctx_use_key( ctx, key_path.c_str(), ssl_filetype_pem ) == 1;
            const light_ai::platform::UniqueFd lfd( ::socket( AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0 ) );
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl( INADDR_LOOPBACK );
            addr.sin_port = 0u;
            socklen_t alen = sizeof( addr );
            const bool listen_ok =
                loaded && lfd.valid() &&
                ::bind( lfd.get(), reinterpret_cast<const sockaddr*>( &addr ), sizeof( addr ) ) == 0 &&
                ::listen( lfd.get(), 8 ) == 0 &&
                ::getsockname( lfd.get(), reinterpret_cast<sockaddr*>( &addr ), &alen ) == 0;
            CHECK( t, loaded );
            CHECK( t, listen_ok );
            if ( listen_ok )
            {
                const auto prev_pipe = std::signal( SIGPIPE, &ignore_sigpipe_signal );
                std::atomic<bool> stop{ false };
                std::thread srv( run_tls_server_loop, std::cref( api ), ctx, lfd.get(), std::cref( stop ) );
                run_live_tls_assertions( t, cert_path, ntohs( addr.sin_port ) );
                stop.store( true, std::memory_order_release );
                srv.join();
                (void)std::signal( SIGPIPE, prev_pipe );
            }
            if ( ctx != nullptr )
            {
                api.ssl_ctx_free( ctx );
            }
        }
        std::filesystem::remove_all( base_dir, ec );
        (void)::dlclose( lib );
    }

    void run_html_sanitizer_fix05a_tests( TestRun& t )
    {
        using light_ai::curiosity::SanitizedTextResult;
        using light_ai::curiosity::sanitize_html_to_clean_text;

        SanitizedTextResult res{};
        const std::string_view js_quotes =
            "<script>if (a < b) { // don't break\n const s = \"</script-foo>\"; }</script><p>Real Article</p>";
        CHECK( t, sanitize_html_to_clean_text( js_quotes, 1536u, res ).ok() );
        CHECK_STR_EQ( t, res.clean_text, "Real Article" );

        const std::string_view comment_and_style =
            "<script><!-- var x = 1; // </script><style>/* ' */ .a{content:\"<\"}</style><p>After</p>";
        CHECK( t, sanitize_html_to_clean_text( comment_and_style, 1536u, res ).ok() );
        CHECK_STR_EQ( t, res.clean_text, "After" );

        const std::string_view ci_ws_close =
            "<SCRIPT type=\"module\">const x = \"it's < 1\";</ScRiPt \t\n><p>OK</p>";
        CHECK( t, sanitize_html_to_clean_text( ci_ws_close, 1536u, res ).ok() );
        CHECK_STR_EQ( t, res.clean_text, "OK" );

        const std::string_view prefix_mismatch =
            "<script>a</script-bar>b</script><template>c</template-x>d</template>Done";
        CHECK( t, sanitize_html_to_clean_text( prefix_mismatch, 1536u, res ).ok() );
        CHECK_STR_EQ( t, res.clean_text, "Done" );

        const std::string_view nested_suppressed =
            "<template>outer<template>inner</template>still-hidden</template>"
            "<svg><svg/>hidden-svg</svg><svg/>"
            "<object><object>inner-obj</object>outer-obj</object>"
            "<noscript>ns</noscript><iframe>fr</iframe><a title=\"x>y\">Visible</a>";
        CHECK( t, sanitize_html_to_clean_text( nested_suppressed, 1536u, res ).ok() );
        CHECK_STR_EQ( t, res.clean_text, "Visible" );

        const std::string_view nested_svg_attr =
            "<svg><svg foo=\"a>b\"/><svg>hidden</svg></svg><p>Visible</p>";
        CHECK( t, sanitize_html_to_clean_text( nested_svg_attr, 1536u, res ).ok() );
        CHECK_STR_EQ( t, res.clean_text, "Visible" );

        CHECK( t, sanitize_html_to_clean_text( "<script>unclosed secret", 1536u, res ).ok() );
        CHECK_STR_EQ( t, res.clean_text, "" );
        CHECK( t, sanitize_html_to_clean_text( "<script>a</script </script ", 1536u, res ).ok() );
        CHECK_STR_EQ( t, res.clean_text, "" );
    }

    void run_redirect_resolution_tests( TestRun& t )
    {
        using light_ai::core::ParsedCuriosityUrl;
        using light_ai::core::parse_curiosity_https_url;
        using light_ai::core::resolve_curiosity_redirect_url;

        ParsedCuriosityUrl base{};
        CHECK( t, parse_curiosity_https_url( "https://en.wikipedia.org/wiki/dir/Start?old=1", base ).ok() );

        ParsedCuriosityUrl out{};
        CHECK( t, resolve_curiosity_redirect_url( base, "/wiki/Target?a=1#sec", out ).ok() );
        CHECK_STR_EQ( t, out.host, "en.wikipedia.org" );
        CHECK_STR_EQ( t, out.path_query, "/wiki/Target?a=1" );

        CHECK( t, resolve_curiosity_redirect_url( base, "Sub/Page", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/wiki/dir/Sub/Page" );

        CHECK( t, resolve_curiosity_redirect_url( base, "./Next", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/wiki/dir/Next" );

        CHECK( t, resolve_curiosity_redirect_url( base, "../Sibling?q=2", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/wiki/Sibling?q=2" );

        CHECK( t, resolve_curiosity_redirect_url( base, "/../../root", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/root" );

        CHECK( t, resolve_curiosity_redirect_url( base, "/a/b/..", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/a/" );

        CHECK( t, resolve_curiosity_redirect_url( base, "/a/b/.", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/a/b/" );

        CHECK( t, resolve_curiosity_redirect_url( base, "?page=2#top", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/wiki/dir/Start?page=2" );

        CHECK( t, resolve_curiosity_redirect_url( base, "#section", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/wiki/dir/Start?old=1" );

        CHECK( t, resolve_curiosity_redirect_url( base, "//En.Wikipedia.Org/wiki/Proto#frag", out ).ok() );
        CHECK_STR_EQ( t, out.host, "en.wikipedia.org" );
        CHECK_STR_EQ( t, out.path_query, "/wiki/Proto" );

        CHECK( t, resolve_curiosity_redirect_url( base, "//export.arxiv.org:443/abs/1234/../5678", out ).ok() );
        CHECK_STR_EQ( t, out.host, "export.arxiv.org" );
        CHECK_STR_EQ( t, out.path_query, "/abs/5678" );

        CHECK( t, resolve_curiosity_redirect_url( base, "//en.wikipedia.org?q=1", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/?q=1" );
        CHECK( t, resolve_curiosity_redirect_url( base, "/a/b/../", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/a/" );
        CHECK( t, resolve_curiosity_redirect_url( base, ".", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/wiki/dir/" );
        CHECK( t, resolve_curiosity_redirect_url( base, "..", out ).ok() );
        CHECK_STR_EQ( t, out.path_query, "/wiki/" );

        ParsedCuriosityUrl aliased = base;
        CHECK( t, resolve_curiosity_redirect_url( aliased, "../Aliased", aliased ).ok() );
        CHECK_STR_EQ( t, aliased.path_query, "/wiki/Aliased" );
        CHECK( t, parse_curiosity_https_url( "https://en.wikipedia.org/", aliased ).ok() );
        CHECK( t, resolve_curiosity_redirect_url( aliased, "../root", aliased ).ok() );
        CHECK_STR_EQ( t, aliased.path_query, "/root" );
    }

    void run_redirect_rejection_tests( TestRun& t )
    {
        using light_ai::core::ParsedCuriosityUrl;
        using light_ai::core::parse_curiosity_https_url;
        using light_ai::core::resolve_curiosity_redirect_url;

        ParsedCuriosityUrl base{};
        CHECK( t, parse_curiosity_https_url( "https://en.wikipedia.org/wiki/Start", base ).ok() );

        ParsedCuriosityUrl guard{};
        guard.host = "sentinel.host";
        guard.path_query = "/sentinel";
        guard.port = 443u;

        const std::vector<std::string_view> bad_locs = {
            "",
            "http://en.wikipedia.org/wiki/Plain",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "//",
            "///path",
            "//:443/path",
            "//user@en.wikipedia.org/wiki/A",
            "//en.wikipedia.org:8443/wiki/A",
            "//127.0.0.1/wiki/A",
            "//[::1]/wiki/A",
            "/wiki/has space",
            "/wiki/cr\r\nlf",
            R"(/wiki/back\slash)"
        };
        for ( const std::string_view loc : bad_locs )
        {
            CHECK( t, !resolve_curiosity_redirect_url( base, loc, guard ).ok() );
        }
        const std::string too_long = "/" + std::string( 2050u, 'a' );
        CHECK( t, !resolve_curiosity_redirect_url( base, too_long, guard ).ok() );

        ParsedCuriosityUrl bad_base{};
        bad_base.host = "";
        bad_base.path_query = "/";
        CHECK( t, !resolve_curiosity_redirect_url( bad_base, "/ok", guard ).ok() );

        CHECK_STR_EQ( t, guard.host, "sentinel.host" );
        CHECK_STR_EQ( t, guard.path_query, "/sentinel" );
        CHECK_EQ( t, guard.port, 443u );
    }

    struct RedirectChainState
    {
        std::vector<std::string> visited_hosts;
        std::vector<std::string> visited_paths;
        int mode = 0;  // 0: relative+proto-rel ok, 1: proto-rel evil, 2: http downgrade
    };

    Status redirect_chain_fetch_fn(
        void* const ctx,
        const std::string_view host,
        const std::string_view pinned_ip,
        const uint16_t /*port*/,
        const std::string_view path_query,
        const uint32_t /*max_raw_bytes*/,
        const uint32_t /*timeout_ms*/,
        const std::atomic<bool>& /*abort_flag*/,
        light_ai::curiosity::HttpFetchReply& out_reply ) noexcept
    {
        auto* const st = static_cast<RedirectChainState*>( ctx );
        if ( pinned_ip.empty() )
        {
            return make_status( Errc::Invalid, "missing_pinned_ip" );
        }
        st->visited_hosts.emplace_back( host );
        st->visited_paths.emplace_back( path_query );
        if ( st->mode == 1 )
        {
            out_reply.http_status = 302u;
            out_reply.location_header = "//evil.example/steal";
            return Status{};
        }
        if ( st->mode == 2 )
        {
            out_reply.http_status = 302u;
            out_reply.location_header = "http://en.wikipedia.org/wiki/Plain";
            return Status{};
        }
        if ( st->visited_hosts.size() == 1u )
        {
            out_reply.http_status = 301u;
            out_reply.location_header = "../Target?v=1#frag";
            return Status{};
        }
        if ( st->visited_hosts.size() == 2u )
        {
            out_reply.http_status = 302u;
            out_reply.location_header = "//export.arxiv.org/abs/123";
            return Status{};
        }
        out_reply.http_status = 200u;
        out_reply.body = "<script>if (a < b) { /* ' */ }</script><p>BioAI OK</p>";
        return Status{};
    }

    void run_ipc_relative_redirect_tests( TestRun& t )
    {
        using light_ai::curiosity::CuriosityWorkerConfig;
        using light_ai::curiosity::decode_curio_frame;
        using light_ai::curiosity::handle_fetch_query_request;
        using light_ai::curiosity::kRejectAllowlistDenied;

        RedirectChainState st{};
        CuriosityWorkerConfig wcfg{};
        wcfg.allowlist.allowed_domains = { "en.wikipedia.org", ".arxiv.org" };
        wcfg.allowlist.max_redirect_hops = 3u;
        wcfg.skip_dns_for_test = true;
        wcfg.fetch_fn = &redirect_chain_fetch_fn;
        wcfg.fetch_ctx = &st;

        ipc::CurioCmdFetchQuery q{};
        q.topic_hash = 0x55AAu;
        q.max_clean_chars = 1536u;
        const std::atomic<bool> no_abort{ false };

        std::vector<uint8_t> resp;
        CHECK( t, handle_fetch_query_request( wcfg, 50u, q, "https://en.wikipedia.org/wiki/dir/Start", no_abort, resp ).ok() );
        ipc::CurioHeader hdr{};
        const uint8_t* payload = nullptr;
        CHECK( t, decode_curio_frame( resp.data(), resp.size(), hdr, payload ).ok() );
        CHECK_EQ( t, hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::RespCleanText ) );
        ipc::CurioRespCleanTextHeader rhdr{};
        std::memcpy( &rhdr, payload, sizeof( rhdr ) );
        CHECK_EQ( t, rhdr.redirect_hops, 2u );
        const std::string_view final_url( reinterpret_cast<const char*>( payload + sizeof( rhdr ) ), rhdr.final_url_bytes );
        const std::string_view clean_txt(
            reinterpret_cast<const char*>( payload + sizeof( rhdr ) + rhdr.final_url_bytes ), rhdr.clean_text_bytes );
        CHECK_STR_EQ( t, final_url, "https://export.arxiv.org/abs/123" );
        CHECK_STR_EQ( t, clean_txt, "BioAI OK" );
        CHECK_EQ( t, st.visited_hosts.size(), 3u );
        CHECK_STR_EQ( t, st.visited_paths[1], "/wiki/Target?v=1" );

        st = RedirectChainState{};
        st.mode = 1;
        CHECK( t, handle_fetch_query_request( wcfg, 51u, q, "https://en.wikipedia.org/wiki/Start", no_abort, resp ).ok() );
        CHECK( t, decode_curio_frame( resp.data(), resp.size(), hdr, payload ).ok() );
        CHECK_EQ( t, hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::RespRejected ) );
        ipc::CurioRespRejected rej1{};
        std::memcpy( &rej1, payload, sizeof( rej1 ) );
        CHECK_EQ( t, rej1.reject_code, kRejectAllowlistDenied );
        CHECK_EQ( t, st.visited_hosts.size(), 1u );

        st = RedirectChainState{};
        st.mode = 2;
        CHECK( t, handle_fetch_query_request( wcfg, 52u, q, "https://en.wikipedia.org/wiki/Start", no_abort, resp ).ok() );
        CHECK( t, decode_curio_frame( resp.data(), resp.size(), hdr, payload ).ok() );
        CHECK_EQ( t, hdr.msg_type, static_cast<uint16_t>( ipc::CurioMsgType::RespRejected ) );
        ipc::CurioRespRejected rej{};
        std::memcpy( &rej, payload, sizeof( rej ) );
        CHECK_EQ( t, rej.reject_code, kRejectAllowlistDenied );
        CHECK_EQ( t, st.visited_hosts.size(), 1u );
    }

}  // namespace

void test_curiosity( TestRun& t )
{
    run_ssrf_ipv4_ipv6_tests( t );
    run_url_and_allowlist_tests( t );
    run_html_sanitizer_tests( t );
    run_html_sanitizer_fix05a_tests( t );
    run_redirect_resolution_tests( t );
    run_redirect_rejection_tests( t );
    run_ipc_relative_redirect_tests( t );
    run_policy_tests( t );
    run_ipc_end_to_end_tests( t );
    run_adversarial_security_and_abort_tests( t );
    run_https_request_and_head_tests( t );
    run_https_smuggling_and_chunked_tests( t );
    run_https_live_loopback_tls_tests( t );
}
