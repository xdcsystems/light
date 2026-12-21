// SPDX-License-Identifier: MIT
// tests/test_curiosity.cpp
// Unit tests for PR-W4-03: SSRF IPv4/IPv6 guard, allowlist, HTML sanitizer, policy, SOCK_SEQPACKET IPC.

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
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
}  // namespace

void test_curiosity( TestRun& t )
{
    run_ssrf_ipv4_ipv6_tests( t );
    run_url_and_allowlist_tests( t );
    run_html_sanitizer_tests( t );
    run_policy_tests( t );
    run_ipc_end_to_end_tests( t );
    run_adversarial_security_and_abort_tests( t );
}
