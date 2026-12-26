// SPDX-License-Identifier: MIT

#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

#include "check.hpp"
#include "core/bit_cast.hpp"
#include "guard_limits.hpp"
#include "guard_protocol.hpp"
#include "guard_rules.hpp"
#include "suites.hpp"

namespace
{
    using light_ai::guard::GuardDecision;
    using light_ai::guard::GuardEvalState;
    using light_ai::guard::GuardLimits;
    using light_ai::guard::GuardTickInput;
    using light_ai::guard::HostWireSession;
    using light_ai::guard::WireAcceptOutcome;
    using light_ai::guard::WireAcceptResult;
    using light_ai::guard::WireMessage;
    using light_ai::guard::WireMsgKind;
    using ipc::GuardState;
    using ipc::GuardStopReason;

    constexpr uint64_t kMs = 1000000ULL;

    GuardTickInput make_healthy_tick( const uint64_t now_ns, const uint32_t seq ) noexcept
    {
        GuardTickInput in {};
        in.now_mono_ns = now_ns;
        in.core_alive = true;
        in.telem_attached = true;
        in.telem_read_ok = true;
        in.snap.seq = seq;
        in.snap.abi_magic = ipc::kTelemetryMagic;
        in.snap.abi_version = ipc::kTelemetryAbiVersion;
        in.snap.ts_mono_ns = now_ns;
        in.snap.ext_flags = ipc::kTelemExtInvariants | ipc::kTelemExtTraining;
        in.snap.rt_p99_jitter_ms = 0.4f;
        in.snap.ion_drift_max = 1.0e-12f;
        in.snap.w_hot_bytes = 262144u;
        in.snap.w_curr_fnv1a = 0x123456789ABCDEF0ULL;
        in.snap.w_min = 0.25f;
        in.snap.w_p50 = 0.85f;
        in.snap.w_max = 1.75f;
        in.snap.w_sat_frac = 0.01f;
        in.snap.dw_max_abs = 0.002f;
        in.snap.biocore_time_scale = 1.0f;
        in.snap.rate_hz_win = 12.0f;
        in.snap.silence_bio_sec = 0.0f;
        in.snap.high_hz_bio_sec = 0.0f;
        in.snap.last_da_applied = 0.05f;
        in.sensors.sample_seq = static_cast<uint64_t>( seq );
        in.sensors.thermal_ok = true;
        in.sensors.max_temp_c = 52.0f;
        in.sensors.meminfo_ok = true;
        in.sensors.mem_available_kib = 1500000u;
        in.sensors.cma_free_kib = 300000u;
        in.sensors.cgroup_ok = true;
        in.sensors.cgroup_mem_kib = 400000u;
        in.sensors.slot_check_ok = true;
        in.sensors.slot_tampered = false;
        return in;
    }

    uint64_t xorshift64( uint64_t& state ) noexcept
    {
        uint64_t x = state;
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        state = x;
        return x;
    }

    void test_limits_and_b3( TestRun& t )
    {
        const GuardLimits def {};
        CHECK( t, light_ai::guard::validate_guard_limits( def ).ok() );
        const uint32_t crc_a = light_ai::guard::compute_guard_limits_crc32c( def );
        const uint32_t crc_b = light_ai::guard::compute_guard_limits_crc32c( def );
        CHECK_EQ( t, crc_a, crc_b );
        CHECK( t, crc_a != 0u );

        // Stricter INI values accepted and change CRC32C.
        GuardLimits parsed {};
        const char* const strict_ini =
            "[timers]\narming_timeout_ms = 30000\ntelemetry_stale_ms = 800\nhost_heartbeat_timeout_ms = 3000\n"
            "[biocore]\nion_drift_max = 5.0e-10\nw_min_floor = 0.05\nw_max_ceil = 3.5\n"
            "[system]\ntemp_max_c = 75.0\nmem_available_min_kib = 700000\ncma_free_min_kib = 200000\n"
            "cgroup_mem_max_kib = 900000\n";
        CHECK( t, light_ai::guard::parse_guard_limits_ini_text( strict_ini, parsed ).ok() );
        CHECK_EQ( t, parsed.arming_timeout_ms, 30000ULL );
        CHECK_EQ( t, parsed.mem_available_min_kib, 700000u );
        CHECK( t, light_ai::guard::compute_guard_limits_crc32c( parsed ) != crc_a );

        // B3: softer values rejected without mutating output.
        const GuardLimits sentinel = parsed;
        const std::array<const char*, 8> softer_cases = {
            "[timers]\narming_timeout_ms = 60001\n",
            "[timers]\ntelemetry_stale_ms = 1001\n",
            "[biocore]\nion_drift_max = 1.1e-9\n",
            "[biocore]\nw_max_ceil = 3.9\n",
            "[biocore]\nw_min_floor = 0.01\n",
            "[system]\ntemp_max_c = 80.5\n",
            "[system]\nmem_available_min_kib = 614399\n",
            "[confirm]\ntemp_confirm_samples = 2\n",
        };
        for ( const char* const bad : softer_cases )
        {
            const Status st = light_ai::guard::parse_guard_limits_ini_text( bad, parsed );
            CHECK( t, !st.ok() );
            CHECK_EQ( t, parsed.arming_timeout_ms, sentinel.arming_timeout_ms );
        }

        // Unknown section/key, NUL byte, malformed number rejected.
        CHECK( t, !light_ai::guard::parse_guard_limits_ini_text( "[bogus]\nx = 1\n", parsed ).ok() );
        CHECK( t, !light_ai::guard::parse_guard_limits_ini_text( "[system]\nbogus = 1\n", parsed ).ok() );
        CHECK( t, !light_ai::guard::parse_guard_limits_ini_text( "[system]\ntemp_max_c = NaN\n", parsed ).ok() );
        const std::string with_nul( "[system]\ntemp_max_c = 75.0\0\n", 28u );
        CHECK( t, !light_ai::guard::parse_guard_limits_ini_text( with_nul, parsed ).ok() );

        // Load shipped config/guard_limits.ini.example from repo (never silently skip).
        GuardLimits from_example {};
        const std::string ex_path = std::string( LIGHT_AI_TEST_DATA_DIR ) + "/../../config/guard_limits.ini.example";
        const Status ex_st = light_ai::guard::load_guard_limits_ini_file( ex_path.c_str(), from_example );
        CHECK( t, ex_st.ok() );
        CHECK_EQ( t, light_ai::guard::compute_guard_limits_crc32c( from_example ), crc_a );
        CHECK_EQ( t, light_ai::guard::load_guard_limits_ini_file( "/nonexistent/guard.ini", parsed ).code(),
                  Errc::Absent );
    }

    void test_ini_duplicates_and_numbers( TestRun& t )
    {
        GuardLimits parsed {};
        parsed.temp_max_c = 71.0f;
        parsed.arming_timeout_ms = 12345ULL;
        const uint32_t crc_before = light_ai::guard::compute_guard_limits_crc32c( parsed );
        const std::array<const char*, 12> rejected = {
            "[system]\ntemp_max_c = 60\ntemp_max_c = 80\n",                    // stricter value must not be lost
            "[system]\ntemp_max_c = 999\ntemp_max_c = 80\n",                   // invalid value must not be masked
            "[system]\ntemp_max_c = 60\n  80\n",                              // inih continuation line
            "[system]\ntemp_max_c = 60\n[biocore]\nrate_hz_max = 50\n[system]\ntemp_max_c = 80\n",
            "[confirm]\ntemp_confirm_samples = 1\ntemp_confirm_samples = 1\n",  // identical repeat
            "[bogus]\n",                                                      // empty unknown section
            "[timers]\ntemp_max_c = 60\n",                                    // known key, wrong section
            "[system]\ntemp_max_c = 0x50\n",
            "[system]\ntemp_max_c = -60\n",
            "[system]\ntemp_max_c = 1e300\n",
            "[system]\ntemp_max_c = inf\n",
            "[system]\ntemp_max_c = 60e\n",
        };
        for ( const char* const text : rejected )
        {
            CHECK_EQ( t, light_ai::guard::parse_guard_limits_ini_text( text, parsed ).code(), Errc::Invalid );
            CHECK_EQ( t, light_ai::guard::compute_guard_limits_crc32c( parsed ), crc_before );
        }
        CHECK( t, light_ai::guard::parse_guard_limits_ini_text( "[system]\ntemp_max_c = 6.0e+1\n", parsed ).ok() );
        CHECK_EQ( t, parsed.temp_max_c, 60.0f );
    }

    void test_limits_file_open_errors( TestRun& t )
    {
        GuardLimits parsed {};
        std::string dir( "/tmp/aurora_guard_XXXXXX" );
        const bool made = ::mkdtemp( dir.data() ) != nullptr;
        CHECK( t, made );
        if ( !made )
        {
            return;
        }
        // A symlink (ELOOP) must not look like "no file, use defaults"; a FIFO must be refused without blocking.
        const std::string link = dir + "/link.ini";
        const std::string fifo = dir + "/fifo.ini";
        CHECK_EQ( t, ::symlink( "/dev/null", link.c_str() ), 0 );
        CHECK_EQ( t, ::mkfifo( fifo.c_str(), 0600 ), 0 );
        CHECK_EQ( t, light_ai::guard::load_guard_limits_ini_file( link.c_str(), parsed ).code(), Errc::Failed );
        CHECK_EQ( t, light_ai::guard::load_guard_limits_ini_file( fifo.c_str(), parsed ).code(), Errc::Invalid );
        (void) ::unlink( link.c_str() );
        (void) ::unlink( fifo.c_str() );
        (void) ::rmdir( dir.c_str() );
    }

    void test_protocol_and_session( TestRun& t )
    {
        WireMessage msg {};
        CHECK( t, light_ai::guard::parse_wire_line( "HB,1,sess_A-01,1,123456\n", msg ).ok() );
        CHECK( t, msg.kind == WireMsgKind::Heartbeat );
        CHECK( t, msg.session_id_view() == "sess_A-01" );
        CHECK_EQ( t, msg.seq, 1ULL );
        CHECK_EQ( t, msg.host_mono_ms, 123456ULL );

        CHECK( t, light_ai::guard::parse_wire_line( "STOP,1,sess_A-01,16\n", msg ).ok() );
        CHECK( t, msg.kind == WireMsgKind::Stop );
        CHECK( t, msg.stop_reason == GuardStopReason::OperatorCommand );

        // Invalid lines must fail and leave msg untouched.
        const WireMessage snap_msg = msg;
        const std::array<const char*, 10> bad_lines = {
            "HB,1,sess_A-01,1,123",
            "HB,1,sess_A-01,1,123\r\n",
            "HB,2,sess_A-01,1,123\n",
            "HB,1,sess_A-01,0,123\n",
            "HB,1,bad space,1,123\n",
            "HB,1,,1,123\n",
            "STOP,1,sess_A-01,0\n",
            "STOP,1,sess_A-01,18\n",
            "PING,1,sess_A-01,1\n",
            "HB,1,sess_A-01,1,123,extra\n",
        };
        for ( const char* const line : bad_lines )
        {
            CHECK( t, !light_ai::guard::parse_wire_line( line, msg ).ok() );
            CHECK( t, msg.kind == snap_msg.kind );
            CHECK( t, msg.stop_reason == snap_msg.stop_reason );
        }

        // HostWireSession locks session_id on first HB; rejects mismatch or non-increasing seq.
        HostWireSession sess {};
        const WireAcceptResult r1 = sess.ingest_line( "HB,1,run_42,1,999999999\n" );
        CHECK( t, r1.outcome == WireAcceptOutcome::AcceptedHeartbeat );
        CHECK( t, sess.session_locked() );
        CHECK( t, sess.locked_session_id() == "run_42" );

        // PC mono_ms going backwards is ignored; only seq strictly increasing matters.
        const WireAcceptResult r2 = sess.ingest_line( "HB,1,run_42,2,10\n" );
        CHECK( t, r2.outcome == WireAcceptOutcome::AcceptedHeartbeat );
        CHECK_EQ( t, sess.last_seq(), 2ULL );

        const WireAcceptResult r_dup = sess.ingest_line( "HB,1,run_42,2,20\n" );
        CHECK( t, r_dup.outcome == WireAcceptOutcome::ProtocolViolationStop );

        const WireAcceptResult r_dec = sess.ingest_line( "HB,1,run_42,1,30\n" );
        CHECK( t, r_dec.outcome == WireAcceptOutcome::ProtocolViolationStop );

        const WireAcceptResult r_sid = sess.ingest_line( "HB,1,other_session,3,40\n" );
        CHECK( t, r_sid.outcome == WireAcceptOutcome::ProtocolViolationStop );

        const WireAcceptResult r_stop = sess.ingest_line( "STOP,1,run_42,10\n" );
        CHECK( t, r_stop.outcome == WireAcceptOutcome::StopRequested );
        CHECK( t, r_stop.reason == GuardStopReason::Temperature );
    }

    void test_arming_and_freshness( TestRun& t )
    {
        const GuardLimits lim {};
        GuardEvalState st {};

        // B4: waiting during arming stays in Arming, then stops at 60 s.
        GuardTickInput no_shm = make_healthy_tick( 1000ULL * kMs, 0u );
        no_shm.telem_attached = false;
        const GuardDecision d0 = light_ai::guard::evaluate_guard_tick( lim, no_shm, st );
        CHECK( t, d0.state == GuardState::Arming && !d0.latched );

        no_shm.now_mono_ns = 60999ULL * kMs;
        const GuardDecision d1 = light_ai::guard::evaluate_guard_tick( lim, no_shm, st );
        CHECK( t, d1.state == GuardState::Arming && !d1.latched );

        // Wrong SHM magic (kIpcMagic instead of kTelemetryMagic) must be rejected and stay Arming.
        GuardTickInput bad_magic = make_healthy_tick( 2000ULL * kMs, 2u );
        bad_magic.snap.abi_magic = ipc::kIpcMagic;
        const GuardDecision d_bad = light_ai::guard::evaluate_guard_tick( lim, bad_magic, st );
        CHECK( t, d_bad.state == GuardState::Arming && !d_bad.latched );

        no_shm.now_mono_ns = 61000ULL * kMs;
        const GuardDecision d2 = light_ai::guard::evaluate_guard_tick( lim, no_shm, st );
        CHECK( t, d2.state == GuardState::Stop && d2.latched );
        CHECK( t, d2.reason == GuardStopReason::TelemetryStale );

        // B5: BOTH seq and ts_mono_ns must advance; seq-only freeze trips TelemetryStale after 1 s.
        GuardEvalState st2 {};
        const GuardTickInput t0 = make_healthy_tick( 5000ULL * kMs, 0xFFFFFFFEu );
        const GuardDecision r0 = light_ai::guard::evaluate_guard_tick( lim, t0, st2 );
        CHECK( t, r0.state == GuardState::Run && !r0.latched );

        // Wraparound seq 0xFFFFFFFE -> 0x00000000 with advancing ts_mono_ns is valid.
        const GuardTickInput t1 = make_healthy_tick( 5500ULL * kMs, 0u );
        const GuardDecision r1 = light_ai::guard::evaluate_guard_tick( lim, t1, st2 );
        CHECK( t, r1.state == GuardState::Run && !r1.latched );

        // seq frozen while ts_mono_ns advances -> stale after > 1000 ms.
        const GuardTickInput t_frozen = make_healthy_tick( 6600ULL * kMs, 0u );
        const GuardDecision r2 = light_ai::guard::evaluate_guard_tick( lim, t_frozen, st2 );
        CHECK( t, r2.state == GuardState::Stop && r2.reason == GuardStopReason::TelemetryStale );

        // B6: host heartbeat timeout > 5 s -> HostHeartbeatLost.
        GuardEvalState st3 {};
        GuardTickInput hb = make_healthy_tick( 10000ULL * kMs, 2u );
        hb.host_hb_required = true;
        hb.host_hb_seen = true;
        hb.last_host_rx_mono_ns = 10000ULL * kMs;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, hb, st3 ).state == GuardState::Run );

        hb.now_mono_ns = 15001ULL * kMs;
        hb.snap.seq = 4u;
        hb.snap.ts_mono_ns = hb.now_mono_ns;
        const GuardDecision rh = light_ai::guard::evaluate_guard_tick( lim, hb, st3 );
        CHECK( t, rh.state == GuardState::Stop && rh.reason == GuardStopReason::HostHeartbeatLost );
    }

    void check_single_reason_trigger( TestRun& t,
                                      const GuardLimits& lim,
                                      const GuardTickInput& fault_tick,
                                      const GuardStopReason expected )
    {
        GuardEvalState st {};
        const GuardTickInput warm = make_healthy_tick( 1000ULL * kMs, 2u );
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, warm, st ).state == GuardState::Run );

        const GuardDecision dec = light_ai::guard::evaluate_guard_tick( lim, fault_tick, st );
        CHECK( t, dec.state == GuardState::Stop && dec.latched );
        CHECK( t, dec.reason == expected );

        // B9 sticky latch: subsequent healthy tick must NOT clear Stop.
        const GuardTickInput recover = make_healthy_tick( fault_tick.now_mono_ns + 50ULL * kMs, 100u );
        const GuardDecision after = light_ai::guard::evaluate_guard_tick( lim, recover, st );
        CHECK( t, after.state == GuardState::Stop && after.latched && after.reason == expected );
    }

    void test_all_17_reasons_and_confirm( TestRun& t )
    {
        const GuardLimits lim {};
        const uint64_t t1 = 1050ULL * kMs;

        // 1: NonFiniteOrInvariant
        GuardTickInput in = make_healthy_tick( t1, 4u );
        in.snap.nonfinite_mask = 1u;
        check_single_reason_trigger( t, lim, in, GuardStopReason::NonFiniteOrInvariant );

        // 2: IonDrift (2e-9 injection)
        in = make_healthy_tick( t1, 4u );
        in.snap.ion_drift_max = 2.0e-9f;
        check_single_reason_trigger( t, lim, in, GuardStopReason::IonDrift );

        // 3: Silence
        in = make_healthy_tick( t1, 4u );
        in.snap.silence_bio_sec = 0.6f;
        check_single_reason_trigger( t, lim, in, GuardStopReason::Silence );

        // 4: OverExcitation
        in = make_healthy_tick( t1, 4u );
        in.snap.high_hz_bio_sec = 0.6f;
        check_single_reason_trigger( t, lim, in, GuardStopReason::OverExcitation );

        // 5: Weights (3.9 injection)
        in = make_healthy_tick( t1, 4u );
        in.snap.w_max = 3.9f;
        check_single_reason_trigger( t, lim, in, GuardStopReason::Weights );

        // 6: TelemetryStale
        in = make_healthy_tick( 2100ULL * kMs, 2u );
        in.snap.ts_mono_ns = 1000ULL * kMs;
        check_single_reason_trigger( t, lim, in, GuardStopReason::TelemetryStale );

        // 7: ProcessExited
        in = make_healthy_tick( t1, 4u );
        in.core_alive = false;
        check_single_reason_trigger( t, lim, in, GuardStopReason::ProcessExited );

        // 8: HostHeartbeatLost
        in = make_healthy_tick( 7000ULL * kMs, 4u );
        in.host_hb_required = true;
        in.host_hb_seen = true;
        in.last_host_rx_mono_ns = 1000ULL * kMs;
        check_single_reason_trigger( t, lim, in, GuardStopReason::HostHeartbeatLost );

        // 9: GuardHeartbeatLost (via external/wire stop)
        in = make_healthy_tick( t1, 4u );
        in.external_stop = true;
        in.external_reason = GuardStopReason::GuardHeartbeatLost;
        check_single_reason_trigger( t, lim, in, GuardStopReason::GuardHeartbeatLost );
    }

    void test_reasons_10_to_17_and_weights_zero( TestRun& t )
    {
        const GuardLimits lim {};
        const uint64_t t1 = 1050ULL * kMs;

        // 10: Temperature (81 C injection)
        GuardTickInput in = make_healthy_tick( t1, 4u );
        in.sensors.max_temp_c = 81.0f;
        check_single_reason_trigger( t, lim, in, GuardStopReason::Temperature );

        // 11: MemoryOrOom (OOM kill delta > 0)
        in = make_healthy_tick( t1, 4u );
        in.sensors.cgroup_oom_kill_delta = 1ULL;
        check_single_reason_trigger( t, lim, in, GuardStopReason::MemoryOrOom );

        // 12: DiskWriteOrHash (B10 slot tampered)
        in = make_healthy_tick( t1, 4u );
        in.sensors.slot_tampered = true;
        check_single_reason_trigger( t, lim, in, GuardStopReason::DiskWriteOrHash );

        // 13: DoseMismatch
        in = make_healthy_tick( t1, 4u );
        in.snap.last_da_applied = 0.30f;
        check_single_reason_trigger( t, lim, in, GuardStopReason::DoseMismatch );

        // 14: SensorUnavailable
        in = make_healthy_tick( t1, 4u );
        in.sensors.thermal_ok = false;
        check_single_reason_trigger( t, lim, in, GuardStopReason::SensorUnavailable );

        // 15: Jitter
        in = make_healthy_tick( t1, 4u );
        in.snap.rt_p99_jitter_ms = 2.5f;
        check_single_reason_trigger( t, lim, in, GuardStopReason::Jitter );

        // 16: OperatorCommand
        in = make_healthy_tick( t1, 4u );
        in.external_stop = true;
        in.external_reason = GuardStopReason::OperatorCommand;
        check_single_reason_trigger( t, lim, in, GuardStopReason::OperatorCommand );

        // 17: CorridorOther
        in = make_healthy_tick( t1, 4u );
        in.corridor_other_fault = true;
        check_single_reason_trigger( t, lim, in, GuardStopReason::CorridorOther );

        // Entry 045 #5: zero-initialized / unpublished weights must hold in Arming (not enter Run).
        GuardEvalState st0 {};
        GuardTickInput z = make_healthy_tick( 1000ULL * kMs, 2u );
        z.snap.w_curr_fnv1a = 0ULL;
        z.snap.w_min = 0.0f;
        z.snap.w_p50 = 0.0f;
        z.snap.w_max = 0.0f;
        z.snap.w_sat_frac = 0.0f;
        z.snap.dw_max_abs = 0.0f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, z, st0 ).state == GuardState::Arming );

        // Confirmation counter test: temp_confirm_samples = 2 resets on healthy tick and latches on 2nd fault.
        GuardLimits lim2 {};
        lim2.temp_confirm_samples = 2u;
        GuardEvalState st_c {};
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim2, make_healthy_tick( 1000ULL * kMs, 2u ), st_c ).state ==
                      GuardState::Run );
        GuardTickInput hot1 = make_healthy_tick( 1050ULL * kMs, 4u );
        hot1.sensors.max_temp_c = 81.0f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim2, hot1, st_c ).state == GuardState::Run );
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim2, make_healthy_tick( 1100ULL * kMs, 6u ), st_c ).state ==
                      GuardState::Run );
        GuardTickInput hot2 = make_healthy_tick( 1150ULL * kMs, 8u );
        hot2.sensors.max_temp_c = 81.0f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim2, hot2, st_c ).state == GuardState::Run );
        GuardTickInput hot3 = make_healthy_tick( 1200ULL * kMs, 10u );
        hot3.sensors.max_temp_c = 81.0f;
        const GuardDecision d_hot = light_ai::guard::evaluate_guard_tick( lim2, hot3, st_c );
        CHECK( t, d_hot.state == GuardState::Stop && d_hot.reason == GuardStopReason::Temperature );
    }

    // Well-formed HB/STOP lines must all decode to the values written; one-byte mutations must stay atomic.
    void fuzz_wire_mutations( TestRun& t, uint64_t& rng )
    {
        uint32_t valid_ok = 0u;
        uint32_t mutated_rejected = 0u;
        uint32_t atomic_violations = 0u;
        for ( uint32_t i = 0u; i < 20000u; ++i )
        {
            const uint64_t r = xorshift64( rng );
            const bool is_hb = ( r & 1u ) != 0u;
            const std::string sid = "s_" + std::to_string( ( r >> 1u ) & 0xFFFFu ) + "-A";
            const uint64_t seq = 1ULL + ( xorshift64( rng ) >> 1u );
            const uint64_t mono = xorshift64( rng );
            const uint32_t code = 1u + static_cast<uint32_t>( ( r >> 17u ) % 17u );
            std::string line = is_hb ? ( "HB,1," + sid + "," + std::to_string( seq ) + "," + std::to_string( mono ) + "\n" )
                                     : ( "STOP,1," + sid + "," + std::to_string( code ) + "\n" );
            WireMessage msg {};
            const bool parsed = light_ai::guard::parse_wire_line( line, msg ).ok() && msg.session_id_view() == sid;
            const bool hb_ok = msg.kind == WireMsgKind::Heartbeat && msg.seq == seq && msg.host_mono_ms == mono;
            const bool stop_ok = msg.kind == WireMsgKind::Stop && static_cast<uint32_t>( msg.stop_reason ) == code;
            if ( parsed && ( is_hb ? hb_ok : stop_ok ) )
            {
                ++valid_ok;
            }
            const size_t pos = static_cast<size_t>( ( r >> 32u ) % line.size() );
            line[pos] = static_cast<char>( static_cast<uint8_t>( line[pos] ) ^ static_cast<uint8_t>( 1u + ( ( r >> 24u ) % 255u ) ) );
            WireMessage out {};
            out.seq = 777ULL;
            out.host_mono_ms = 888ULL;
            if ( !light_ai::guard::parse_wire_line( line, out ).ok() )
            {
                ++mutated_rejected;
                if ( out.seq != 777ULL || out.host_mono_ms != 888ULL || out.kind != WireMsgKind::None )
                {
                    ++atomic_violations;
                }
            }
        }
        CHECK_EQ( t, valid_ok, 20000u );
        CHECK( t, mutated_rejected > 0u );
        CHECK_EQ( t, atomic_violations, 0u );
    }

    // Monotonic now/seq sequences: healthy ticks must stay in Run, and one injected fault must latch its own reason.
    void fuzz_rules_in_run( TestRun& t, uint64_t& rng )
    {
        const GuardLimits lim {};
        uint32_t false_stops = 0u;
        uint32_t wrong_reason = 0u;
        for ( uint32_t s = 0u; s < 500u; ++s )
        {
            GuardEvalState st {};
            uint64_t now_ms = 1000ULL + ( xorshift64( rng ) % 100000ULL );
            uint32_t seq = static_cast<uint32_t>( xorshift64( rng ) ) & ~1u;
            for ( uint32_t i = 0u; i < 100u; ++i )
            {
                GuardTickInput in = make_healthy_tick( now_ms * kMs, seq );
                in.snap.rate_hz_win = static_cast<float>( xorshift64( rng ) % 80u );
                in.snap.biocore_time_scale = ( ( s & 1u ) != 0u ) ? 0.025f : 1.0f;
                in.sensors.max_temp_c = 40.0f + static_cast<float>( xorshift64( rng ) % 39u );
                if ( light_ai::guard::evaluate_guard_tick( lim, in, st ).state != GuardState::Run )
                {
                    ++false_stops;
                }
                now_ms += 20ULL + ( xorshift64( rng ) % 900ULL );
                seq += 2u;
            }
            GuardTickInput bad = make_healthy_tick( now_ms * kMs, seq );
            GuardStopReason expected = GuardStopReason::IonDrift;
            switch ( s % 4u )
            {
                case 0u:
                    bad.snap.ion_drift_max = 2.0e-9f;
                    break;
                case 1u:
                    bad.snap.w_max = 3.9f;
                    expected = GuardStopReason::Weights;
                    break;
                case 2u:
                    bad.sensors.max_temp_c = 81.0f;
                    expected = GuardStopReason::Temperature;
                    break;
                default:
                    bad.snap.silence_bio_sec = 0.6f;
                    expected = GuardStopReason::Silence;
                    break;
            }
            const GuardDecision d = light_ai::guard::evaluate_guard_tick( lim, bad, st );
            if ( d.state != GuardState::Stop || d.reason != expected )
            {
                ++wrong_reason;
            }
        }
        CHECK_EQ( t, false_stops, 0u );
        CHECK_EQ( t, wrong_reason, 0u );
    }

    void test_guard_fuzzer_60k( TestRun& t )
    {
        const GuardLimits lim {};
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        const std::array<float, 8> weird_floats = {
            0.0f,
            -0.0f,
            0.5f,
            3.85f,
            81.0f,
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
        };

        // 60,000 iterations of wire protocol parser fuzzing (never crashes, atomic on error).
        uint32_t valid_wire = 0u;
        for ( uint32_t i = 0u; i < 60000u; ++i )
        {
            const uint64_t r = xorshift64( rng );
            std::array<char, 96> buf {};
            const size_t len = static_cast<size_t>( r % 64u );
            for ( size_t j = 0u; j < len; ++j )
            {
                buf[j] = static_cast<char>( xorshift64( rng ) & 0xFFu );
            }
            if ( ( r & 3u ) == 0u && len > 0u )
            {
                buf[len - 1u] = '\n';
            }
            WireMessage out {};
            out.seq = 777ULL;
            const Status st = light_ai::guard::parse_wire_line( std::string_view( buf.data(), len ), out );
            if ( st.ok() )
            {
                ++valid_wire;
                CHECK( t, out.session_id_len >= 1u && out.session_id_len <= 64u );
            }
            else
            {
                CHECK_EQ( t, out.seq, 777ULL );
            }
        }
        CHECK( t, valid_wire < 60000u );
        fuzz_wire_mutations( t, rng );

        // 60,000 iterations of pure rules engine fuzzing (sticky latch, valid reason codes, no UB).
        GuardEvalState st {};
        bool saw_stop = false;
        GuardStopReason latched_reason = GuardStopReason::None;
        for ( uint32_t i = 0u; i < 60000u; ++i )
        {
            if ( ( i % 256u ) == 0u )
            {
                st = GuardEvalState {};
                saw_stop = false;
                latched_reason = GuardStopReason::None;
            }
            const uint64_t r = xorshift64( rng );
            GuardTickInput in = make_healthy_tick( ( 1000ULL + ( r & 0xFFFFULL ) ) * kMs, static_cast<uint32_t>( r ) );
            in.snap.ion_drift_max = weird_floats[r & 7u];
            in.snap.w_max = weird_floats[( r >> 3u ) & 7u];
            in.sensors.max_temp_c = weird_floats[( r >> 6u ) & 7u];
            in.sensors.thermal_ok = ( ( r >> 9u ) & 7u ) != 0u;
            in.sensors.slot_tampered = ( ( r >> 12u ) & 31u ) == 0u;
            const GuardDecision d = light_ai::guard::evaluate_guard_tick( lim, in, st );
            CHECK( t, static_cast<uint32_t>( d.reason ) <= 17u );
            CHECK( t, ( d.state == GuardState::Stop ) == d.latched );
            if ( saw_stop )
            {
                CHECK( t, d.latched && d.reason == latched_reason );
            }
            if ( d.latched && !saw_stop )
            {
                saw_stop = true;
                latched_reason = d.reason;
            }
        }
        fuzz_rules_in_run( t, rng );
    }

    void test_entry045_ext_flags_and_core_hold( TestRun& t )
    {
        const GuardLimits lim {};

        // Entry 045 #1: missing kTelemExtTraining or kTelemExtInvariants holds in Arming; loss in Run -> STOP 17.
        GuardEvalState st_ext {};
        GuardTickInput no_ext = make_healthy_tick( 1000ULL * kMs, 2u );
        no_ext.snap.ext_flags = 0u;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, no_ext, st_ext ).state == GuardState::Arming );
        no_ext.snap.ext_flags = ipc::kTelemExtInvariants;
        no_ext.now_mono_ns = 1500ULL * kMs;
        no_ext.snap.ts_mono_ns = no_ext.now_mono_ns;
        no_ext.snap.seq = 4u;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, no_ext, st_ext ).state == GuardState::Arming );

        const GuardTickInput ok_run = make_healthy_tick( 2000ULL * kMs, 6u );
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, ok_run, st_ext ).state == GuardState::Run );
        GuardTickInput drop_ext = make_healthy_tick( 2100ULL * kMs, 8u );
        drop_ext.snap.ext_flags = ipc::kTelemExtInvariants;
        const GuardDecision d_drop = light_ai::guard::evaluate_guard_tick( lim, drop_ext, st_ext );
        CHECK( t, d_drop.state == GuardState::Stop && d_drop.reason == GuardStopReason::CorridorOther );

        // Entry 045 #2: core self-hold (safe_hold_reason != 0 or train_state == 2) -> STOP with reason or 17.
        GuardTickInput hold3 = make_healthy_tick( 1050ULL * kMs, 4u );
        hold3.snap.safe_hold_reason = 3u;
        hold3.snap.train_state = 2u;
        check_single_reason_trigger( t, lim, hold3, GuardStopReason::Silence );

        GuardTickInput hold_oor = make_healthy_tick( 1050ULL * kMs, 4u );
        hold_oor.snap.safe_hold_reason = 99u;
        hold_oor.snap.train_state = 2u;
        check_single_reason_trigger( t, lim, hold_oor, GuardStopReason::CorridorOther );

        GuardTickInput hold_state_only = make_healthy_tick( 1050ULL * kMs, 4u );
        hold_state_only.snap.safe_hold_reason = 0u;
        hold_state_only.snap.train_state = 2u;
        check_single_reason_trigger( t, lim, hold_state_only, GuardStopReason::CorridorOther );

        // Core self-hold during Arming (even before weights published) must latch immediately.
        GuardEvalState st_arm_hold {};
        GuardTickInput arm_hold = make_healthy_tick( 1000ULL * kMs, 2u );
        arm_hold.snap.w_curr_fnv1a = 0ULL;
        arm_hold.snap.safe_hold_reason = 4u;
        arm_hold.snap.train_state = 2u;
        const GuardDecision d_ah = light_ai::guard::evaluate_guard_tick( lim, arm_hold, st_arm_hold );
        CHECK( t, d_ah.state == GuardState::Stop && d_ah.reason == GuardStopReason::OverExcitation );
    }

    void test_entry045_hb_rate_and_weights( TestRun& t )
    {
        // Entry 045 #3: startup HB grace uses arming 60s, no false STOP 8 at 5.1s; 5s timeout starts after 1st HB.
        const GuardLimits lim {};
        GuardEvalState st_hb {};
        GuardTickInput boot = make_healthy_tick( 1000ULL * kMs, 0u );
        boot.telem_attached = false;
        boot.host_hb_required = true;
        boot.host_hb_seen = false;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, boot, st_hb ).state == GuardState::Arming );

        boot.now_mono_ns = 6100ULL * kMs;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, boot, st_hb ).state == GuardState::Arming );

        GuardTickInput core_up = make_healthy_tick( 9000ULL * kMs, 2u );
        core_up.host_hb_required = true;
        core_up.host_hb_seen = false;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, core_up, st_hb ).state == GuardState::Arming );

        GuardTickInput first_hb = make_healthy_tick( 10000ULL * kMs, 4u );
        first_hb.host_hb_required = true;
        first_hb.host_hb_seen = true;
        first_hb.last_host_rx_mono_ns = 10000ULL * kMs;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, first_hb, st_hb ).state == GuardState::Run );

        GuardTickInput hb_lost = make_healthy_tick( 15100ULL * kMs, 6u );
        hb_lost.host_hb_required = true;
        hb_lost.host_hb_seen = true;
        hb_lost.last_host_rx_mono_ns = 10000ULL * kMs;
        const GuardDecision d_hb = light_ai::guard::evaluate_guard_tick( lim, hb_lost, st_hb );
        CHECK( t, d_hb.state == GuardState::Stop && d_hb.reason == GuardStopReason::HostHeartbeatLost );

        // Future host HB timestamp (backward clock jump) must fail closed with HostHeartbeatLost.
        GuardEvalState st_hb_fut {};
        GuardTickInput hb_fut = make_healthy_tick( 10000ULL * kMs, 2u );
        hb_fut.host_hb_required = true;
        hb_fut.host_hb_seen = true;
        hb_fut.last_host_rx_mono_ns = 10001ULL * kMs;
        const GuardDecision d_fut = light_ai::guard::evaluate_guard_tick( lim, hb_fut, st_hb_fut );
        CHECK( t, d_fut.state == GuardState::Stop && d_fut.reason == GuardStopReason::HostHeartbeatLost );

        // Entry 045 #4: stricter rate_hz_max = 20 Hz trips OverExcitation after high_hz_bio_sec_max (0.5 s).
        GuardLimits tight {};
        tight.rate_hz_max = 20.0f;
        tight.high_hz_bio_sec_max = 0.5f;
        GuardEvalState st_rate {};
        CHECK( t, light_ai::guard::evaluate_guard_tick( tight, make_healthy_tick( 1000ULL * kMs, 2u ), st_rate ).state ==
                      GuardState::Run );
        GuardTickInput hi1 = make_healthy_tick( 1100ULL * kMs, 4u );
        hi1.snap.rate_hz_win = 60.0f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( tight, hi1, st_rate ).state == GuardState::Run );
        GuardTickInput hi2 = make_healthy_tick( 1500ULL * kMs, 6u );
        hi2.snap.rate_hz_win = 60.0f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( tight, hi2, st_rate ).state == GuardState::Run );
        GuardTickInput hi3 = make_healthy_tick( 1650ULL * kMs, 8u );
        hi3.snap.rate_hz_win = 60.0f;
        const GuardDecision d_rate = light_ai::guard::evaluate_guard_tick( tight, hi3, st_rate );
        CHECK( t, d_rate.state == GuardState::Stop && d_rate.reason == GuardStopReason::OverExcitation );

        // Entry 045 #5: unpublished weights (w_curr_fnv1a == 0 or w_max == 0) cannot enter Run.
        GuardEvalState st_w {};
        GuardTickInput no_hash = make_healthy_tick( 1000ULL * kMs, 2u );
        no_hash.snap.w_curr_fnv1a = 0ULL;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, no_hash, st_w ).state == GuardState::Arming );
        GuardTickInput no_wmax = make_healthy_tick( 1100ULL * kMs, 4u );
        no_wmax.snap.w_max = 0.0f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, no_wmax, st_w ).state == GuardState::Arming );
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, make_healthy_tick( 1200ULL * kMs, 6u ), st_w ).state ==
                      GuardState::Run );
    }

    void test_entry053_rate_hz_bio_time( TestRun& t )
    {
        // Scale 0.025: one 100 ms bio-time window (~4 s wall time) at 85 Hz followed by 10 Hz must NOT stop.
        const GuardLimits def {};
        GuardEvalState st_one {};
        uint64_t t_ms = 1000ULL;
        uint32_t seq = 2u;
        GuardTickInput warm = make_healthy_tick( t_ms * kMs, seq );
        warm.snap.biocore_time_scale = 0.025f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( def, warm, st_one ).state == GuardState::Run );
        for ( uint32_t i = 0u; i < 8u; ++i )
        {
            t_ms += 500ULL;
            seq += 2u;
            GuardTickInput hi = make_healthy_tick( t_ms * kMs, seq );
            hi.snap.biocore_time_scale = 0.025f;
            hi.snap.rate_hz_win = 85.0f;
            CHECK( t, light_ai::guard::evaluate_guard_tick( def, hi, st_one ).state == GuardState::Run );
        }
        // Drop to 10 Hz resets accumulated bio-time.
        t_ms += 500ULL;
        seq += 2u;
        GuardTickInput low = make_healthy_tick( t_ms * kMs, seq );
        low.snap.biocore_time_scale = 0.025f;
        low.snap.rate_hz_win = 10.0f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( def, low, st_one ).state == GuardState::Run );
        CHECK( t, !st_one.rate_high_active && st_one.rate_high_bio_sec == 0.0 );

        // Scale 0.025 with rate_hz_max = 20 Hz: 60 Hz trips OverExcitation after 0.5 s bio-time (~20 s wall).
        GuardLimits tight {};
        tight.rate_hz_max = 20.0f;
        tight.high_hz_bio_sec_max = 0.5f;
        GuardEvalState st_slow {};
        t_ms = 1000ULL;
        seq = 2u;
        GuardTickInput w2 = make_healthy_tick( t_ms * kMs, seq );
        w2.snap.biocore_time_scale = 0.025f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( tight, w2, st_slow ).state == GuardState::Run );

        // Repeated snapshot with same ts_mono_ns adds 0 bio-time; 38 steps * 500 ms = 19 s wall = 0.475 s bio -> Run.
        for ( uint32_t i = 0u; i < 39u; ++i )
        {
            t_ms += 500ULL;
            seq += 2u;
            GuardTickInput hi = make_healthy_tick( t_ms * kMs, seq );
            hi.snap.biocore_time_scale = 0.025f;
            hi.snap.rate_hz_win = 60.0f;
            CHECK( t, light_ai::guard::evaluate_guard_tick( tight, hi, st_slow ).state == GuardState::Run );
        }
        // Duplicate ts_mono_ns (advance now_mono_ns by 100 ms only) must not add bio-time.
        GuardTickInput dup = make_healthy_tick( ( t_ms + 100ULL ) * kMs, seq );
        dup.snap.ts_mono_ns = t_ms * kMs;
        dup.snap.biocore_time_scale = 0.025f;
        dup.snap.rate_hz_win = 60.0f;
        const double bio_before_dup = st_slow.rate_high_bio_sec;
        CHECK( t, light_ai::guard::evaluate_guard_tick( tight, dup, st_slow ).state == GuardState::Run );
        CHECK_EQ( t, st_slow.rate_high_bio_sec, bio_before_dup );

        // 39th interval = 19.5 s wall (0.4875 s bio) -> Run; next step >= 20.0 s wall (> 0.5 s bio) -> STOP 4.
        t_ms += 500ULL;
        seq += 2u;
        GuardTickInput hi_pre = make_healthy_tick( t_ms * kMs, seq );
        hi_pre.snap.biocore_time_scale = 0.025f;
        hi_pre.snap.rate_hz_win = 60.0f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( tight, hi_pre, st_slow ).state == GuardState::Run );

        t_ms += 600ULL;
        seq += 2u;
        GuardTickInput hi_over = make_healthy_tick( t_ms * kMs, seq );
        hi_over.snap.biocore_time_scale = 0.025f;
        hi_over.snap.rate_hz_win = 60.0f;
        const GuardDecision d_over = light_ai::guard::evaluate_guard_tick( tight, hi_over, st_slow );
        CHECK( t, d_over.state == GuardState::Stop && d_over.reason == GuardStopReason::OverExcitation );
    }

    void test_time_scale_zero_and_negative( TestRun& t )
    {
        // Frozen biological time (scale 0): 60 s of wall time above rate_hz_max accrues nothing; resuming at scale 1
        // counts from there and trips after 0.5 s.
        const GuardLimits lim {};
        GuardEvalState st {};
        uint64_t t_ms = 1000ULL;
        uint32_t seq = 2u;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, make_healthy_tick( t_ms * kMs, seq ), st ).state ==
                      GuardState::Run );
        for ( uint32_t i = 0u; i < 120u; ++i )
        {
            t_ms += 500ULL;
            seq += 2u;
            GuardTickInput frozen = make_healthy_tick( t_ms * kMs, seq );
            frozen.snap.biocore_time_scale = 0.0f;
            frozen.snap.rate_hz_win = 85.0f;
            CHECK( t, light_ai::guard::evaluate_guard_tick( lim, frozen, st ).state == GuardState::Run );
        }
        CHECK_EQ( t, st.rate_high_bio_sec, 0.0 );
        GuardTickInput resumed = make_healthy_tick( ( t_ms + 600ULL ) * kMs, seq + 2u );
        resumed.snap.rate_hz_win = 85.0f;
        const GuardDecision d_res = light_ai::guard::evaluate_guard_tick( lim, resumed, st );
        CHECK( t, d_res.state == GuardState::Stop && d_res.reason == GuardStopReason::OverExcitation );

        GuardTickInput negative = make_healthy_tick( 1050ULL * kMs, 4u );
        negative.snap.biocore_time_scale = -0.025f;
        check_single_reason_trigger( t, lim, negative, GuardStopReason::NonFiniteOrInvariant );
    }

    void test_corrupted_negative_and_vanished_weights( TestRun& t )
    {
        const GuardLimits lim {};
        using SnapField = float ipc::TelemetrySnapshotShm::*;
        const std::array<SnapField, 7> fields = {
            &ipc::TelemetrySnapshotShm::ion_drift_max,   &ipc::TelemetrySnapshotShm::rt_p99_jitter_ms,
            &ipc::TelemetrySnapshotShm::w_sat_frac,      &ipc::TelemetrySnapshotShm::dw_max_abs,
            &ipc::TelemetrySnapshotShm::rate_hz_win,     &ipc::TelemetrySnapshotShm::silence_bio_sec,
            &ipc::TelemetrySnapshotShm::high_hz_bio_sec,
        };
        for ( const SnapField field : fields )
        {
            GuardTickInput in = make_healthy_tick( 1050ULL * kMs, 4u );
            in.snap.*field = -1.0f;
            check_single_reason_trigger( t, lim, in, GuardStopReason::NonFiniteOrInvariant );
        }
        // Weights published at Run entry and gone later.
        GuardTickInput no_hash = make_healthy_tick( 1050ULL * kMs, 4u );
        no_hash.snap.w_curr_fnv1a = 0ULL;
        check_single_reason_trigger( t, lim, no_hash, GuardStopReason::Weights );
        // Reason outside 1..17 from the caller.
        GuardTickInput odd = make_healthy_tick( 1050ULL * kMs, 4u );
        odd.external_stop = true;
        odd.external_reason = core::bit_cast<GuardStopReason>( 99u );
        check_single_reason_trigger( t, lim, odd, GuardStopReason::CorridorOther );
    }

    void test_arming_faults_deadline_and_defaults( TestRun& t )
    {
        const GuardLimits lim {};
        // A non-finite flag stops at once in Arming, even before weights are published.
        GuardEvalState st_nf {};
        GuardTickInput nf = make_healthy_tick( 1000ULL * kMs, 2u );
        nf.snap.w_curr_fnv1a = 0ULL;
        nf.snap.nonfinite_mask = 1u;
        const GuardDecision d_nf = light_ai::guard::evaluate_guard_tick( lim, nf, st_nf );
        CHECK( t, d_nf.state == GuardState::Stop && d_nf.reason == GuardStopReason::NonFiniteOrInvariant );

        // Ready one tick after the arming deadline: Stop, never Run.
        GuardEvalState st_late {};
        GuardTickInput wait = make_healthy_tick( 1000ULL * kMs, 2u );
        wait.telem_attached = false;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, wait, st_late ).state == GuardState::Arming );
        const GuardDecision d_late =
            light_ai::guard::evaluate_guard_tick( lim, make_healthy_tick( 61050ULL * kMs, 4u ), st_late );
        CHECK( t, d_late.state == GuardState::Stop && d_late.reason == GuardStopReason::TelemetryStale );

        // A caller that forgets to fill the input gets a Stop, not a silent pass.
        GuardEvalState st_def {};
        GuardTickInput forgotten {};
        forgotten.now_mono_ns = 1000ULL * kMs;
        const GuardDecision d_def = light_ai::guard::evaluate_guard_tick( lim, forgotten, st_def );
        CHECK( t, d_def.state == GuardState::Stop && d_def.reason == GuardStopReason::ProcessExited );
        CHECK( t, !light_ai::guard::GuardSensorSample {}.slot_check_ok );
    }

    void test_reported_faults_without_telemetry( TestRun& t )
    {
        const GuardLimits lim {};
        // Pulse while still Arming (telemetry not attached yet).
        GuardEvalState st_arm {};
        GuardTickInput arm = make_healthy_tick( 1000ULL * kMs, 2u );
        arm.telem_attached = false;
        arm.dose_mismatch = true;
        const GuardDecision d_arm = light_ai::guard::evaluate_guard_tick( lim, arm, st_arm );
        CHECK( t, d_arm.state == GuardState::Stop && d_arm.reason == GuardStopReason::DoseMismatch );

        // Pulse on a tick whose telemetry read failed in Run.
        GuardTickInput missed = make_healthy_tick( 1050ULL * kMs, 4u );
        missed.telem_read_ok = false;
        missed.corridor_other_fault = true;
        check_single_reason_trigger( t, lim, missed, GuardStopReason::CorridorOther );
    }

    void test_confirm_temp_counts_new_samples( TestRun& t )
    {
        // confirm == 3: 1 bad sensor sample repeated over many ticks must NOT stop.
        GuardLimits lim {};
        lim.temp_confirm_samples = 3u;
        GuardEvalState st {};
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, make_healthy_tick( 1000ULL * kMs, 2u ), st ).state ==
                      GuardState::Run );

        uint32_t seq = 4u;
        uint64_t now_ms = 1010ULL;
        bool stopped_early = false;
        for ( uint32_t i = 0u; i < 10u; ++i )
        {
            GuardTickInput in = make_healthy_tick( now_ms * kMs, seq );
            in.sensors.sample_seq = 100ULL;
            in.sensors.max_temp_c = 82.0f;
            if ( light_ai::guard::evaluate_guard_tick( lim, in, st ).state != GuardState::Run )
            {
                stopped_early = true;
            }
            now_ms += 10ULL;
            seq += 2u;
        }
        CHECK( t, !stopped_early );

        // Reset on normal reading, then 3 consecutive distinct bad samples DO stop.
        GuardTickInput cool = make_healthy_tick( now_ms * kMs, seq );
        cool.sensors.sample_seq = 101ULL;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, cool, st ).state == GuardState::Run );
        now_ms += 10ULL;
        seq += 2u;

        GuardDecision d {};
        for ( uint32_t s = 0u; s < 3u; ++s )
        {
            GuardTickInput hot = make_healthy_tick( now_ms * kMs, seq );
            hot.sensors.sample_seq = 102ULL + s;
            hot.sensors.max_temp_c = 82.0f;
            d = light_ai::guard::evaluate_guard_tick( lim, hot, st );
            if ( s < 2u )
            {
                CHECK( t, d.state == GuardState::Run );
            }
            now_ms += 10ULL;
            seq += 2u;
        }
        CHECK( t, d.state == GuardState::Stop && d.reason == GuardStopReason::Temperature );

        // confirm == 1: stops on the very first bad tick (even with sample_seq == 0).
        const GuardLimits lim1 {};
        GuardEvalState st1 {};
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim1, make_healthy_tick( 1000ULL * kMs, 2u ), st1 ).state ==
                      GuardState::Run );
        GuardTickInput first_bad = make_healthy_tick( 1010ULL * kMs, 4u );
        first_bad.sensors.sample_seq = 0ULL;
        first_bad.sensors.max_temp_c = 82.0f;
        const GuardDecision d1 = light_ai::guard::evaluate_guard_tick( lim1, first_bad, st1 );
        CHECK( t, d1.state == GuardState::Stop && d1.reason == GuardStopReason::Temperature );
    }

    void test_confirm_mem_counts_new_samples( TestRun& t )
    {
        // confirm == 3: 1 bad memory sample repeated over many ticks must NOT stop.
        GuardLimits lim {};
        lim.mem_confirm_samples = 3u;
        GuardEvalState st {};
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, make_healthy_tick( 1000ULL * kMs, 2u ), st ).state ==
                      GuardState::Run );

        uint32_t seq = 4u;
        uint64_t now_ms = 1010ULL;
        bool stopped_early = false;
        for ( uint32_t i = 0u; i < 10u; ++i )
        {
            GuardTickInput in = make_healthy_tick( now_ms * kMs, seq );
            in.sensors.sample_seq = 200ULL;
            in.sensors.mem_available_kib = 100000u;
            if ( light_ai::guard::evaluate_guard_tick( lim, in, st ).state != GuardState::Run )
            {
                stopped_early = true;
            }
            now_ms += 10ULL;
            seq += 2u;
        }
        CHECK( t, !stopped_early );

        // Reset on normal reading, then 3 consecutive distinct bad samples DO stop.
        GuardTickInput ok = make_healthy_tick( now_ms * kMs, seq );
        ok.sensors.sample_seq = 201ULL;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, ok, st ).state == GuardState::Run );
        now_ms += 10ULL;
        seq += 2u;

        GuardDecision d {};
        for ( uint32_t s = 0u; s < 3u; ++s )
        {
            GuardTickInput low = make_healthy_tick( now_ms * kMs, seq );
            low.sensors.sample_seq = 202ULL + s;
            low.sensors.mem_available_kib = 100000u;
            d = light_ai::guard::evaluate_guard_tick( lim, low, st );
            if ( s < 2u )
            {
                CHECK( t, d.state == GuardState::Run );
            }
            now_ms += 10ULL;
            seq += 2u;
        }
        CHECK( t, d.state == GuardState::Stop && d.reason == GuardStopReason::MemoryOrOom );

        // confirm == 1: stops on the very first bad tick.
        const GuardLimits lim1 {};
        GuardEvalState st1 {};
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim1, make_healthy_tick( 1000ULL * kMs, 2u ), st1 ).state ==
                      GuardState::Run );
        GuardTickInput first_bad = make_healthy_tick( 1010ULL * kMs, 4u );
        first_bad.sensors.sample_seq = 0ULL;
        first_bad.sensors.mem_available_kib = 100000u;
        const GuardDecision d1 = light_ai::guard::evaluate_guard_tick( lim1, first_bad, st1 );
        CHECK( t, d1.state == GuardState::Stop && d1.reason == GuardStopReason::MemoryOrOom );
    }

    void test_confirm_jitter_counts_new_samples_and_stale( TestRun& t )
    {
        // confirm == 3: 1 bad snapshot seq repeated over many ticks must NOT stop from Jitter,
        // and once telemetry_stale_ms elapses without a new seq, TelemetryStale still fires.
        GuardLimits lim {};
        lim.jitter_confirm_samples = 3u;
        GuardEvalState st {};
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, make_healthy_tick( 1000ULL * kMs, 2u ), st ).state ==
                      GuardState::Run );

        bool stopped_early = false;
        for ( uint32_t i = 0u; i < 10u; ++i )
        {
            const uint64_t t_ms = 1010ULL + ( static_cast<uint64_t>( i ) * 10ULL );
            GuardTickInput in = make_healthy_tick( t_ms * kMs, 4u );
            in.snap.ts_mono_ns = 1010ULL * kMs;
            in.snap.rt_p99_jitter_ms = 9.0f;
            if ( light_ai::guard::evaluate_guard_tick( lim, in, st ).state != GuardState::Run )
            {
                stopped_early = true;
            }
        }
        CHECK( t, !stopped_early );

        // Same frozen snapshot past telemetry_stale_ms -> TelemetryStale (staleness not weakened).
        GuardTickInput stale = make_healthy_tick( 2600ULL * kMs, 4u );
        stale.snap.ts_mono_ns = 1010ULL * kMs;
        stale.snap.rt_p99_jitter_ms = 9.0f;
        const GuardDecision d_stale = light_ai::guard::evaluate_guard_tick( lim, stale, st );
        CHECK( t, d_stale.state == GuardState::Stop && d_stale.reason == GuardStopReason::TelemetryStale );

        // Reset on normal snapshot, then 3 consecutive distinct bad snapshot seqs DO stop from Jitter.
        GuardEvalState st3 {};
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, make_healthy_tick( 1000ULL * kMs, 2u ), st3 ).state ==
                      GuardState::Run );
        GuardTickInput bad_pre = make_healthy_tick( 1010ULL * kMs, 4u );
        bad_pre.snap.rt_p99_jitter_ms = 9.0f;
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, bad_pre, st3 ).state == GuardState::Run );
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim, make_healthy_tick( 1020ULL * kMs, 6u ), st3 ).state ==
                      GuardState::Run );
        GuardDecision d3 {};
        for ( uint32_t s = 0u; s < 3u; ++s )
        {
            GuardTickInput bad = make_healthy_tick( ( 1030ULL + ( s * 10ULL ) ) * kMs, 8u + ( s * 2u ) );
            bad.snap.rt_p99_jitter_ms = 9.0f;
            d3 = light_ai::guard::evaluate_guard_tick( lim, bad, st3 );
            if ( s < 2u )
            {
                CHECK( t, d3.state == GuardState::Run );
            }
        }
        CHECK( t, d3.state == GuardState::Stop && d3.reason == GuardStopReason::Jitter );

        const GuardLimits lim1 {};
        GuardEvalState st1 {};
        CHECK( t, light_ai::guard::evaluate_guard_tick( lim1, make_healthy_tick( 1000ULL * kMs, 2u ), st1 ).state ==
                      GuardState::Run );
        GuardTickInput first_bad = make_healthy_tick( 1010ULL * kMs, 4u );
        first_bad.snap.rt_p99_jitter_ms = 9.0f;
        const GuardDecision d1 = light_ai::guard::evaluate_guard_tick( lim1, first_bad, st1 );
        CHECK( t, d1.state == GuardState::Stop && d1.reason == GuardStopReason::Jitter );
    }
}  // namespace

void test_aurora_guard( TestRun& t )
{
    test_limits_and_b3( t );
    test_ini_duplicates_and_numbers( t );
    test_limits_file_open_errors( t );
    test_time_scale_zero_and_negative( t );
    test_corrupted_negative_and_vanished_weights( t );
    test_arming_faults_deadline_and_defaults( t );
    test_reported_faults_without_telemetry( t );
    test_protocol_and_session( t );
    test_arming_and_freshness( t );
    test_all_17_reasons_and_confirm( t );
    test_reasons_10_to_17_and_weights_zero( t );
    test_entry045_ext_flags_and_core_hold( t );
    test_entry045_hb_rate_and_weights( t );
    test_entry053_rate_hz_bio_time( t );
    test_confirm_temp_counts_new_samples( t );
    test_confirm_mem_counts_new_samples( t );
    test_confirm_jitter_counts_new_samples_and_stale( t );
    test_guard_fuzzer_60k( t );
}
