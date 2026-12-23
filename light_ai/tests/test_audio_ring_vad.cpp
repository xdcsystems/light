// SPDX-License-Identifier: MIT
// tests/test_audio_ring_vad.cpp
// Unit and TSan thread tests for AudioRing, VadTrigger, USB webcam mic detection, and AlsaCapture.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <poll.h>
#include <string>
#include <thread>

#include "audio/alsa_capture.hpp"
#include "audio/vad_trigger.hpp"
#include "check.hpp"
#include "core/audio_ring.hpp"
#include "core/perf_clock.hpp"
#include "mock_alsa.hpp"
#include "platform/event_fd.hpp"
#include "suites.hpp"

namespace
{

void fill_voiced_frame( std::array<int16_t, light_ai::audio::kAudioFrameSamples>& pcm, int16_t amp ) noexcept
{
    for ( std::size_t i = 0; i < pcm.size(); ++i )
    {
        const int16_t sign = ( ( i / 16u ) % 2u == 0u ) ? static_cast<int16_t>( 1 ) : static_cast<int16_t>( -1 );
        pcm[i] = static_cast<int16_t>( sign * amp );
    }
}

void test_audio_ring_basics( TestRun& t )
{
    light_ai::audio::AudioRing ring;
    CHECK( t, ring.empty() );
    CHECK( t, !ring.full() );
    CHECK_EQ( t, ring.capacity(), light_ai::audio::kAudioRingCapacity );

    light_ai::audio::AudioFrame out {};
    out.seq = 999u;
    CHECK( t, !ring.pop( out ) );
    CHECK_EQ( t, out.seq, 999u );

    for ( uint64_t i = 1u; i <= static_cast<uint64_t>( light_ai::audio::kAudioRingCapacity ); ++i )
    {
        light_ai::audio::AudioFrame f {};
        f.seq = i;
        f.sample_count = light_ai::audio::kAudioFrameSamples;
        CHECK( t, ring.push_overwrite( f ) );
    }
    CHECK( t, ring.full() );
    CHECK_EQ( t, ring.dropped_count(), 0u );

    light_ai::audio::AudioFrame extra {};
    extra.seq = 9999u;
    CHECK( t, !ring.push_drop_new( extra ) );
    CHECK_EQ( t, ring.dropped_count(), 1u );
    CHECK( t, !ring.push_overwrite( extra ) );
    CHECK_EQ( t, ring.dropped_count(), 2u );
    CHECK_EQ( t, ring.size(), light_ai::audio::kAudioRingCapacity );

    CHECK( t, ring.pop( out ) );
    CHECK_EQ( t, out.seq, 2u );

    ring.clear();
    CHECK( t, ring.empty() );
    CHECK_EQ( t, ring.pushed_count(), 0u );
}

void test_vad_trigger_integer_and_edges( TestRun& t )
{
    light_ai::audio::VadTrigger vad;
    light_ai::audio::VadConfig bad {};
    bad.onset_frames = 0u;
    CHECK( t, !vad.configure( bad ).ok() );

    light_ai::audio::VadConfig cfg {};
    cfg.onset_frames = 3u;
    cfg.hangover_frames = 2u;
    cfg.energy_threshold = 100000u;
    CHECK( t, vad.configure( cfg ).ok() );

    light_ai::audio::VadDecision dec {};
    dec.energy_mean_sq = 777u;
    CHECK( t, !vad.process_frame( nullptr, 160u, dec ).ok() );
    CHECK_EQ( t, dec.energy_mean_sq, 777u );

    const std::array<int16_t, light_ai::audio::kAudioFrameSamples> silent {};
    for ( int i = 0; i < 4; ++i )
    {
        CHECK( t, vad.process_frame( silent.data(), silent.size(), dec ).ok() );
        CHECK( t, !dec.speech_active );
        CHECK( t, !dec.wake_edge );
    }
    CHECK_EQ( t, dec.silence_ns, 4u * static_cast<uint64_t>( light_ai::audio::kAudioFrameDurationNs ) );

    std::array<int16_t, light_ai::audio::kAudioFrameSamples> voiced {};
    fill_voiced_frame( voiced, 4000 );
    CHECK( t, vad.process_frame( voiced.data(), voiced.size(), dec ).ok() );
    CHECK( t, !dec.speech_active );
    CHECK( t, vad.process_frame( voiced.data(), voiced.size(), dec ).ok() );
    CHECK( t, !dec.speech_active );
    CHECK( t, vad.process_frame( voiced.data(), voiced.size(), dec ).ok() );
    CHECK( t, dec.speech_active );
    CHECK( t, dec.wake_edge );
    CHECK_EQ( t, dec.silence_ns, 0u );

    // Hangover == 2 holds speech active for 2 silent frames, drops on 3rd.
    CHECK( t, vad.process_frame( silent.data(), silent.size(), dec ).ok() );
    CHECK( t, dec.speech_active );
    CHECK( t, vad.process_frame( silent.data(), silent.size(), dec ).ok() );
    CHECK( t, dec.speech_active );
    CHECK( t, vad.process_frame( silent.data(), silent.size(), dec ).ok() );
    CHECK( t, !dec.speech_active );

    // Constant rail-clipping (INT16_MIN) must be flagged as clipped and must NOT poison noise_floor.
    std::array<int16_t, light_ai::audio::kAudioFrameSamples> rail {};
    rail.fill( std::numeric_limits<int16_t>::min() );
    for ( int i = 0; i < 10; ++i )
    {
        CHECK( t, vad.process_frame( rail.data(), rail.size(), dec ).ok() );
        CHECK( t, dec.clipped );
        CHECK_EQ( t, dec.energy_mean_sq, 0u );
    }
    CHECK_EQ( t, vad.noise_floor(), 0u );

    // Speech still wakes immediately after rail-clipping (not deafened).
    for ( int i = 0; i < 3; ++i )
        CHECK( t, vad.process_frame( voiced.data(), voiced.size(), dec ).ok() );
    CHECK( t, dec.speech_active );
    CHECK( t, dec.wake_edge );

    // Hangover == 0 drops immediately on 1st silent frame.
    cfg.hangover_frames = 0u;
    CHECK( t, vad.configure( cfg ).ok() );
    for ( int i = 0; i < 3; ++i )
        CHECK( t, vad.process_frame( voiced.data(), voiced.size(), dec ).ok() );
    CHECK( t, dec.speech_active );
    CHECK( t, vad.process_frame( silent.data(), silent.size(), dec ).ok() );
    CHECK( t, !dec.speech_active );
}

void test_usb_card_detection_coolpi_fixture( TestRun& t )
{
    const std::string coolpi_cards =
            " 0 [rockchiphdmi0  ]: rockchip-hdmi0 - rockchip-hdmi0\r\n"
            "                      fake [NotACard]: USB-Audio description line\r\n"
            " 1 [rockchiphdmi1  ]: rockchip-hdmi1 - rockchip-hdmi1\n"
            "                      rockchip-hdmi1\n"
            " 2 [rockchipes8389 ]: rockchip-es8389 - rockchip-es8389\n"
            "                      rockchip-es8389\n"
            " 3 [Webcam         ]: USB-Audio - Canyon CNS CWC5 Webcam\r\n"
            "                      AONI ELECTRONIC CO.LTD Canyon CNS CWC5 Webcam at usb-xhci-hcd.9.auto-1.4, high\n";

    std::string dev = "sentinel";
    const Status st = light_ai::audio::select_usb_card_from_text( coolpi_cards, dev );
    CHECK( t, st.ok() );
    CHECK_EQ( t, dev, std::string( "plughw:CARD=Webcam,DEV=0" ) );

    const std::string no_usb_cards =
            " 0 [rockchiphdmi0  ]: rockchip-hdmi0 - rockchip-hdmi0\n"
            " 2 [rockchipes8389 ]: rockchip-es8389 - rockchip-es8389\n";
    std::string unchanged = "keep_me";
    const Status miss = light_ai::audio::select_usb_card_from_text( no_usb_cards, unchanged );
    CHECK_EQ( t, miss.code(), Errc::Absent );
    CHECK_EQ( t, unchanged, std::string( "keep_me" ) );
}

void test_downmix_and_config_validation( TestRun& t )
{
    const std::array<int16_t, 4u> stereo = { std::numeric_limits<int16_t>::min(), std::numeric_limits<int16_t>::min(),
                                             10000, -2000 };
    std::array<int16_t, 2u> mono {};
    light_ai::audio::downmix_stereo_to_mono( stereo.data(), mono.data(), 2u );
    CHECK_EQ( t, mono[0], std::numeric_limits<int16_t>::min() );
    CHECK_EQ( t, mono[1], 4000 );

    light_ai::audio::AlsaCaptureConfig bad {};
    bad.periods = 2u;
    CHECK_EQ( t, light_ai::audio::validate_alsa_capture_config( bad ).code(), Errc::Invalid );
    bad.periods = 4u;
    bad.sample_rate_hz = 48000u;
    CHECK_EQ( t, light_ai::audio::validate_alsa_capture_config( bad ).code(), Errc::Unsupported );
}

void test_alsa_capture_mock_xrun_suspend_partial_restart( TestRun& t )
{
    const MockAlsaState st;
    st.reject_mono.store( 1, std::memory_order_release );
    st.inject_xrun_at.store( 2, std::memory_order_release );
    st.inject_suspend_at.store( 5, std::memory_order_release );
    st.inject_disconnect_at.store( 24, std::memory_order_release );
    st.fail_open_remaining.store( 100, std::memory_order_release );
    st.speech_start_frame.store( 6, std::memory_order_release );
    st.max_read_chunk.store( 80, std::memory_order_release );
    st.frame_delay_ms.store( 1, std::memory_order_release );

    const light_ai::audio::PcmOps ops = make_mock_pcm_ops( st );
    light_ai::platform::EventFd ext_wake;
    CHECK( t, ext_wake.open() );

    light_ai::audio::AlsaCaptureConfig cfg {};
    cfg.device_name = "plughw:CARD=Webcam,DEV=0";
    cfg.channels = 1u;
    cfg.allow_stereo_fallback = true;
    cfg.vad.onset_frames = 3u;
    cfg.reconnect.budget_ms = 100;
    cfg.reconnect.initial_backoff_ms = 20;
    cfg.reconnect.max_backoff_ms = 40;
    cfg.reconnect.slice_ms = 10;

    light_ai::audio::AlsaCapture cap;
    const PerfClock::time_point t0 = PerfClock::now();
    CHECK( t, cap.start( cfg, nullptr, &ext_wake, &ops ).ok() );
    CHECK_EQ( t, cap.start( cfg, nullptr, &ext_wake, &ops ).code(), Errc::Busy );
    CHECK_EQ( t, st.opened_device, std::string( "plughw:CARD=Webcam,DEV=0" ) );
    CHECK_EQ( t, st.last_open_mode.load( std::memory_order_acquire ), light_ai::audio::kSndPcmNonblock );
    CHECK_EQ( t, st.configured_channels.load( std::memory_order_acquire ), 2u );

    pollfd pfd {};
    pfd.fd = ext_wake.fd();
    pfd.events = POLLIN;
    const int ready = ::poll( &pfd, 1, 200 );
    const double wake_ms = ms_since( t0 );
    CHECK( t, ready > 0 );
    CHECK( t, wake_ms < 200.0 );
    ext_wake.drain();

    for ( int i = 0; i < 150 && cap.stats().running; ++i )
        std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );

    const light_ai::audio::AlsaCaptureStats stats = cap.stats();
    CHECK( t, !stats.running );
    CHECK_EQ( t, stats.last_error, Errc::Lost );
    CHECK( t, stats.xrun_recoveries >= 2u );
    CHECK( t, st.resume_calls.load( std::memory_order_acquire ) >= 1 );
    CHECK( t, stats.wake_triggers >= 1u );
    CHECK_EQ( t, stats.active_channels, 2u );

    bool saw_downmix = false;
    bool saw_xrun = false;
    light_ai::audio::AudioFrame f {};
    while ( cap.pop_frame( f ) )
    {
        CHECK_EQ( t, f.sample_count, static_cast<uint16_t>( light_ai::audio::kAudioFrameSamples ) );
        if ( ( f.flags & light_ai::audio::kAudioFlagDownmixed ) != 0u )
            saw_downmix = true;
        if ( ( f.flags & light_ai::audio::kAudioFlagRecoveredXrun ) != 0u )
            saw_xrun = true;
    }
    CHECK( t, saw_downmix );
    CHECK( t, saw_xrun );

    cap.stop();
    CHECK_EQ( t, st.close_calls.load( std::memory_order_acquire ), 1 );

    CHECK( t, stats.reconnect_attempts >= 1u );
    CHECK( t, !stats.reconnecting );

    // Restartability check: start() -> capture -> stop() after prior -ENODEV + stop().
    st.inject_xrun_at.store( -1, std::memory_order_release );
    st.inject_suspend_at.store( -1, std::memory_order_release );
    st.inject_disconnect_at.store( -1, std::memory_order_release );
    st.fail_open_remaining.store( 0, std::memory_order_release );
    st.max_read_chunk.store( 160, std::memory_order_release );
    CHECK( t, cap.start( cfg, nullptr, &ext_wake, &ops ).ok() );
    for ( int i = 0; i < 50 && cap.stats().frames_captured < 2u; ++i )
        std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
    CHECK( t, cap.stats().frames_captured >= 2u );
    cap.stop();
    CHECK_EQ( t, st.open_calls.load( std::memory_order_acquire ), 2 );
    CHECK_EQ( t, st.close_calls.load( std::memory_order_acquire ), 2 );
}

void test_alsa_reconnect_policy_and_hotplug( TestRun& t )
{
    const light_ai::audio::AlsaReconnectPolicy pol {};
    CHECK( t, light_ai::audio::validate_reconnect_policy( pol ).ok() );

    light_ai::audio::AlsaReconnectPolicy bad = pol;
    bad.budget_ms = 2500;
    CHECK_EQ( t, light_ai::audio::validate_reconnect_policy( bad ).code(), Errc::Invalid );
    bad = pol;
    bad.budget_ms = 0;
    CHECK_EQ( t, light_ai::audio::validate_reconnect_policy( bad ).code(), Errc::Invalid );
    bad = pol;
    bad.max_attempts = 0u;
    CHECK_EQ( t, light_ai::audio::validate_reconnect_policy( bad ).code(), Errc::Invalid );
    bad = pol;
    bad.initial_backoff_ms = pol.budget_ms + 1;
    bad.max_backoff_ms = pol.budget_ms + 1;
    CHECK_EQ( t, light_ai::audio::validate_reconnect_policy( bad ).code(), Errc::Invalid );
    bad = pol;
    bad.max_backoff_ms = pol.budget_ms + 1;
    CHECK_EQ( t, light_ai::audio::validate_reconnect_policy( bad ).code(), Errc::Invalid );

    // Pure deterministic backoff progression and <= 2 s deadline clamp.
    light_ai::audio::AlsaReconnectState rs {};
    light_ai::audio::reset_reconnect_state( rs, pol );
    uint64_t now_ns = 1000000000uLL;
    int sleep_ms = 777;
    CHECK_EQ( t, static_cast<int>( light_ai::audio::plan_reconnect_step( rs, pol, now_ns, true, sleep_ms ) ),
              static_cast<int>( light_ai::audio::ReconnectAction::StopRequested ) );
    CHECK_EQ( t, sleep_ms, 777 );

    int total_ms = 0;
    const int expected_first[4] = { 50, 100, 200, 400 };
    for ( const int expected_ms : expected_first )
    {
        const auto act = light_ai::audio::plan_reconnect_step( rs, pol, now_ns, false, sleep_ms );
        CHECK_EQ( t, static_cast<int>( act ), static_cast<int>( light_ai::audio::ReconnectAction::Retry ) );
        CHECK_EQ( t, sleep_ms, expected_ms );
        total_ms += sleep_ms;
        now_ns += static_cast<uint64_t>( sleep_ms ) * 1000000uLL;
    }
    CHECK( t, total_ms <= 2000 );
    now_ns = rs.deadline_ns;
    const int sentinel = sleep_ms;
    CHECK_EQ( t, static_cast<int>( light_ai::audio::plan_reconnect_step( rs, pol, now_ns, false, sleep_ms ) ),
              static_cast<int>( light_ai::audio::ReconnectAction::Exhausted ) );
    CHECK_EQ( t, sleep_ms, sentinel );

    // Transient -ENODEV + -EIO hotplug recovery with 2 failed opens before USB mic returns (zero leak).
    {
        const MockAlsaState st;
        st.inject_disconnect_at.store( 2, std::memory_order_release );
        st.inject_disconnect_once.store( 1, std::memory_order_release );
        st.inject_eio_at.store( 5, std::memory_order_release );
        st.fail_open_remaining.store( 2, std::memory_order_release );
        st.frame_delay_ms.store( 1, std::memory_order_release );

        const light_ai::audio::PcmOps ops = make_mock_pcm_ops( st );
        light_ai::audio::AlsaCaptureConfig cfg {};
        cfg.device_name = "plughw:CARD=Webcam,DEV=0";
        cfg.reconnect.budget_ms = 1000;
        cfg.reconnect.initial_backoff_ms = 10;
        cfg.reconnect.max_backoff_ms = 40;
        cfg.reconnect.slice_ms = 5;

        const StopFlag stop;
        light_ai::audio::AlsaCapture cap;
        CHECK( t, cap.start( cfg, nullptr, nullptr, &ops, &stop ).ok() );

        for ( int i = 0; i < 150 && cap.stats().reconnect_successes < 2u; ++i )
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );

        const light_ai::audio::AlsaCaptureStats stats = cap.stats();
        CHECK( t, stats.running );
        CHECK( t, !stats.reconnecting );
        CHECK( t, stats.reconnect_successes >= 2u );
        CHECK( t, stats.reconnect_attempts >= 4u );
        CHECK_EQ( t, stats.last_error, Errc::Ok );
        CHECK( t, stats.frames_captured >= 4u );

        cap.stop();
        CHECK_EQ( t, st.open_calls.load( std::memory_order_acquire ),
                  st.close_calls.load( std::memory_order_acquire ) );
    }

    // StopFlag preempts active reconnect backoff promptly with zero fd/pcm leak.
    {
        const MockAlsaState st;
        st.inject_disconnect_at.store( 1, std::memory_order_release );
        st.fail_open_remaining.store( 100, std::memory_order_release );
        st.frame_delay_ms.store( 1, std::memory_order_release );

        const light_ai::audio::PcmOps ops = make_mock_pcm_ops( st );
        light_ai::audio::AlsaCaptureConfig cfg {};
        cfg.device_name = "plughw:CARD=Webcam,DEV=0";
        cfg.reconnect.budget_ms = 2000;
        cfg.reconnect.initial_backoff_ms = 200;
        cfg.reconnect.max_backoff_ms = 400;
        cfg.reconnect.slice_ms = 10;

        StopFlag stop;
        light_ai::audio::AlsaCapture cap;
        CHECK( t, cap.start( cfg, nullptr, nullptr, &ops, &stop ).ok() );
        for ( int i = 0; i < 60 && !cap.stats().reconnecting; ++i )
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
        const PerfClock::time_point t_stop = PerfClock::now();
        stop.request();
        for ( int i = 0; i < 60 && cap.stats().reconnecting; ++i )
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
        CHECK( t, !cap.stats().reconnecting );
        cap.stop();
        CHECK( t, ms_since( t_stop ) < 300.0 );
        CHECK_EQ( t, st.open_calls.load( std::memory_order_acquire ),
                  st.close_calls.load( std::memory_order_acquire ) );
    }

    // Mono-to-stereo fallback on USB hotplug reconnect stays within raw_pcm_ capacity with zero leak.
    {
        const MockAlsaState st;
        st.inject_disconnect_at.store( 2, std::memory_order_release );
        st.inject_disconnect_once.store( 1, std::memory_order_release );
        st.frame_delay_ms.store( 1, std::memory_order_release );

        const light_ai::audio::PcmOps ops = make_mock_pcm_ops( st );
        light_ai::audio::AlsaCaptureConfig cfg {};
        cfg.device_name = "plughw:CARD=Webcam,DEV=0";
        cfg.channels = 1u;
        cfg.allow_stereo_fallback = true;
        cfg.reconnect.budget_ms = 1000;
        cfg.reconnect.initial_backoff_ms = 10;
        cfg.reconnect.max_backoff_ms = 20;
        cfg.reconnect.slice_ms = 5;

        const StopFlag stop;
        light_ai::audio::AlsaCapture cap;
        CHECK( t, cap.start( cfg, nullptr, nullptr, &ops, &stop ).ok() );
        CHECK_EQ( t, cap.stats().active_channels, 1u );
        st.reject_mono.store( 1, std::memory_order_release );

        for ( int i = 0; i < 150 && cap.stats().reconnect_successes < 1u; ++i )
            std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );

        const light_ai::audio::AlsaCaptureStats stats = cap.stats();
        CHECK( t, stats.reconnect_successes >= 1u );
        CHECK_EQ( t, stats.active_channels, 2u );
        CHECK( t, stats.frames_captured >= 2u );
        cap.stop();
        CHECK_EQ( t, st.open_calls.load( std::memory_order_acquire ),
                  st.close_calls.load( std::memory_order_acquire ) );
    }
}

}  // namespace

void test_audio_ring_vad( TestRun& t )
{
    test_audio_ring_basics( t );
    test_vad_trigger_integer_and_edges( t );
    test_usb_card_detection_coolpi_fixture( t );
    test_downmix_and_config_validation( t );
    test_alsa_capture_mock_xrun_suspend_partial_restart( t );
    test_alsa_reconnect_policy_and_hotplug( t );
}

void test_audio_ring_threads( TestRun& t )
{
    const MockAlsaState st;
    st.speech_start_frame.store( 5, std::memory_order_release );
    st.frame_delay_ms.store( 1, std::memory_order_release );
    const light_ai::audio::PcmOps ops = make_mock_pcm_ops( st );

    light_ai::platform::EventFd ext_wake;
    CHECK( t, ext_wake.open() );

    light_ai::audio::AlsaCaptureConfig cfg {};
    cfg.device_name = "plughw:CARD=Webcam,DEV=0";
    cfg.wait_timeout_ms = 10;
    cfg.vad.onset_frames = 3u;

    light_ai::audio::AlsaCapture cap;
    CHECK( t, cap.start( cfg, nullptr, &ext_wake, &ops ).ok() );

    uint64_t popped = 0;
    uint64_t last_seq = 0;
    const PerfClock::time_point deadline = PerfClock::now() + std::chrono::milliseconds( 150 );
    while ( PerfClock::now() < deadline && popped < 20u )
    {
        light_ai::audio::AudioFrame f {};
        if ( cap.pop_frame( f ) )
        {
            CHECK( t, f.seq > last_seq );
            last_seq = f.seq;
            ++popped;
        }
        std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
    }

    const light_ai::audio::AlsaCaptureStats stats = cap.stats();
    CHECK( t, popped >= 10u );
    CHECK( t, stats.frames_captured >= popped );
    CHECK( t, stats.wake_triggers >= 1u );

    cap.stop();
    CHECK( t, !cap.stats().running );
}
