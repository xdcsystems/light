// SPDX-License-Identifier: MIT
// tests/test_training_cross_route_eval.cpp
// Unit tests, golden stream and 24k-batch fuzzer for the cross-route recall evaluation (PR-HARNESS-FC-CROSSROUTE).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "audio/fast_predictor_head.hpp"
#include "biocore/area_registry.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "check.hpp"
#include "core/crc32c.hpp"
#include "training/av_sdr_bridge.hpp"
#include "training/cross_route_eval.hpp"
#include "training/lesson_format.hpp"
#include "training/lesson_v2_map.hpp"
#include "training/readout_fc.hpp"

namespace
{
    namespace fc = light_ai::training;
    using biocore::IntentReadoutHotState;
    using fc::AvSdrBridgeConfig;
    using fc::AvSdrBuildStats;
    using fc::AvSdrClip;
    using fc::AvSdrRouteMode;
    using fc::CrossRouteLessonBundle;
    using fc::CrossRouteSummary;
    using fc::IntentPoolRecallTrial;
    using fc::Lesson;
    using fc::LessonV2SlotMap;
    using fc::ReadoutFcConfig;
    using fc::ReadoutFcTelemetry;
    using fc::RouteRecallMetrics;
    using fc::Tier0RecallTrial;
    using fc::TwoClocksReport;

    // The evaluation must not grow any frozen ABI.
    static_assert( sizeof( IntentReadoutHotState ) == 768u );
    static_assert( sizeof( biocore::BgState ) == 208u );
    static_assert( sizeof( light_ai::audio::PairManifest ) == 40u );
    static_assert( sizeof( biocore::EcRouteFields ) == 8u );
    static_assert( biocore::kAreaRegistryT0CorticalCount == 208u );

    static_assert( noexcept( fc::compute_two_clocks( 0.0, 0.0, std::declval<TwoClocksReport&>() ) ) );
    static_assert( noexcept( fc::evaluate_route_recall_from_t0( AvSdrRouteMode::FullAv,
                                                                std::declval<const ReadoutFcConfig&>(),
                                                                nullptr,
                                                                0u,
                                                                std::declval<RouteRecallMetrics&>() ) ) );
    static_assert( noexcept( fc::evaluate_route_recall_from_intent_state( AvSdrRouteMode::FullAv,
                                                                          std::declval<const ReadoutFcConfig&>(),
                                                                          nullptr,
                                                                          0u,
                                                                          std::declval<RouteRecallMetrics&>() ) ) );
    static_assert( noexcept( fc::summarize_cross_route_recall( std::declval<const RouteRecallMetrics&>(),
                                                               std::declval<const RouteRecallMetrics&>(),
                                                               std::declval<const RouteRecallMetrics&>(),
                                                               std::declval<const RouteRecallMetrics&>(),
                                                               std::declval<CrossRouteSummary&>() ) ) );
    // build_cross_route_bundle() assigns its output after the last route; the assignment must not fail half-way.
    static_assert( std::is_nothrow_move_assignable_v<CrossRouteLessonBundle> );

    inline constexpr float kNaNf = std::numeric_limits<float>::quiet_NaN();
    inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    inline constexpr double kInf = std::numeric_limits<double>::infinity();
    inline constexpr double kDoubleMax = std::numeric_limits<double>::max();
    inline constexpr double kTiny = std::numeric_limits<double>::denorm_min();
    inline constexpr uint32_t kU32Max = std::numeric_limits<uint32_t>::max();
    inline constexpr std::array<AvSdrRouteMode, 4u> kRoutes = { AvSdrRouteMode::FullAv, AvSdrRouteMode::AudioOnlyProbe,
                                                                AvSdrRouteMode::VisionOnlyProbe, AvSdrRouteMode::SpatialOnlyProbe };

    // Production Tier-0 activity: 208 cortical values, then 48 BG values that must never be read.
    using Activity = std::array<float, biocore::kBgMotorSliceEnd>;

    template <typename T>
    bool same_bytes( const T& a, const T& b ) noexcept
    {
        static_assert( std::is_trivially_copyable_v<T> );
        return std::memcmp( &a, &b, sizeof( T ) ) == 0;
    }

    void add_word( uint32_t& crc, uint32_t word ) noexcept
    {
        crc = core::crc32c_update( crc, &word, sizeof( word ) );
    }

    // Float and double by their bits.
    template <typename T>
    void add_bits( uint32_t& crc, T value ) noexcept
    {
        static_assert( std::is_floating_point_v<T> );
        crc = core::crc32c_update( crc, &value, sizeof( value ) );
    }

    void add_clocks( uint32_t& crc, const TwoClocksReport& clocks ) noexcept
    {
        add_bits( crc, clocks.sim_time_ms );
        add_bits( crc, clocks.wall_time_ms );
        add_bits( crc, clocks.time_scale );
        add_word( crc, clocks.valid ? 1u : 0u );
    }

    // route_mode, total, answered, correct, incorrect, abstain, tie, self voice.
    using Counters = std::array<uint32_t, 8u>;

    Counters counters_of( const RouteRecallMetrics& m ) noexcept
    {
        return { static_cast<uint32_t>( m.route_mode ), m.total_trials,       m.answered_trials,    m.correct_trials,
                 m.incorrect_trials,                    m.abstain_trials,     m.tie_abstain_trials, m.self_voice_suppressed_trials };
    }

    bool has_counters( const RouteRecallMetrics& metrics, const Counters& want ) noexcept
    {
        return counters_of( metrics ) == want;
    }

    void add_metrics( uint32_t& crc, const RouteRecallMetrics& metrics ) noexcept
    {
        for ( const uint32_t counter : counters_of( metrics ) )
        {
            add_word( crc, counter );
        }
        add_bits( crc, metrics.accuracy_on_answered );
        add_bits( crc, metrics.coverage );
        crc = core::crc32c_update( crc, &metrics.telemetry, sizeof( metrics.telemetry ) );
        add_clocks( crc, metrics.clocks );
    }

    bool clocks_equal( const TwoClocksReport& a, const TwoClocksReport& b ) noexcept
    {
        return same_bytes( a.sim_time_ms, b.sim_time_ms ) && same_bytes( a.wall_time_ms, b.wall_time_ms ) &&
               same_bytes( a.time_scale, b.time_scale ) && a.valid == b.valid;
    }

    // Field by field: the padding of a report is not compared, every float is, bit for bit.
    bool metrics_equal( const RouteRecallMetrics& a, const RouteRecallMetrics& b ) noexcept
    {
        return counters_of( a ) == counters_of( b ) && same_bytes( a.accuracy_on_answered, b.accuracy_on_answered ) &&
               same_bytes( a.coverage, b.coverage ) && same_bytes( a.telemetry, b.telemetry ) && clocks_equal( a.clocks, b.clocks );
    }

    bool summaries_equal( const CrossRouteSummary& a, const CrossRouteSummary& b ) noexcept
    {
        return metrics_equal( a.full_av, b.full_av ) && metrics_equal( a.audio_probe, b.audio_probe ) &&
               metrics_equal( a.vision_probe, b.vision_probe ) && metrics_equal( a.spatial_probe, b.spatial_probe ) &&
               clocks_equal( a.total_clocks, b.total_clocks ) && same_bytes( a.min_probe_accuracy, b.min_probe_accuracy ) &&
               same_bytes( a.min_probe_coverage, b.min_probe_coverage );
    }

    // Recognizable values that no success path produces.
    TwoClocksReport sentinel_clocks() noexcept { return { -1.0, -2.0, -3.0, true }; }

    RouteRecallMetrics sentinel_metrics() noexcept
    {
        RouteRecallMetrics metrics {};
        metrics.route_mode = AvSdrRouteMode::SpatialOnlyProbe;
        metrics.total_trials = 77u;
        metrics.answered_trials = 78u;
        metrics.correct_trials = 79u;
        metrics.incorrect_trials = 80u;
        metrics.abstain_trials = 81u;
        metrics.tie_abstain_trials = 82u;
        metrics.self_voice_suppressed_trials = 83u;
        metrics.accuracy_on_answered = -1.5f;
        metrics.coverage = -2.5f;
        metrics.telemetry.wins.fill( 84u );
        metrics.telemetry.last_class = 85u;
        metrics.clocks = sentinel_clocks();
        return metrics;
    }

    CrossRouteSummary sentinel_summary() noexcept
    {
        const RouteRecallMetrics metrics = sentinel_metrics();
        return { metrics, metrics, metrics, metrics, sentinel_clocks(), -3.5f, -4.5f };
    }

    void expect_named( TestRun& t, bool ok, const char* name )
    {
        CHECK_STR_EQ( t, ok ? std::string() : std::string( name ), "" );
    }

    // Class 0: 2 neurons, class 1: 4 neurons, class 2: 1 neuron.
    ReadoutFcConfig make_config()
    {
        ReadoutFcConfig cfg {};
        cfg.num_classes = 3u;
        cfg.groups[0u] = { 200u, 201u };
        cfg.groups[1u] = { 202u, 203u, 0u, 207u };
        cfg.groups[2u] = { 60u };
        return cfg;
    }

    // levels: one per class; the BG slice is NaN.
    Activity make_activity( const ReadoutFcConfig& cfg, const std::vector<float>& levels )
    {
        Activity activity {};
        std::fill( activity.begin() + biocore::kAreaRegistryT0CorticalCount, activity.end(), kNaNf );
        for ( std::size_t c = 0u; c < levels.size(); ++c )
        {
            for ( const uint32_t neuron : cfg.groups[c] )
            {
                activity[neuron] = levels[c];
            }
        }
        return activity;
    }

    IntentReadoutHotState make_intent_state( const std::vector<float>& levels ) noexcept
    {
        IntentReadoutHotState state {};
        biocore::intent_readout_reset( state );
        std::copy( levels.begin(), levels.end(), state.activity.begin() );
        return state;
    }

    Tier0RecallTrial make_trial( uint32_t expected_class, const Activity& activity ) noexcept
    {
        Tier0RecallTrial trial {};
        trial.expected_class = expected_class;
        trial.t0_activity = activity.data();
        trial.t0_count = activity.size();
        trial.sim_time_ms = 10.0;
        trial.wall_time_ms = 40.0;
        return trial;
    }

    IntentPoolRecallTrial make_trial( uint32_t expected_class, const IntentReadoutHotState& state ) noexcept
    {
        IntentPoolRecallTrial trial {};
        trial.expected_class = expected_class;
        trial.intent_state = &state;
        trial.bg_speech_disinhibited = true;
        trial.sim_time_ms = 10.0;
        trial.wall_time_ms = 40.0;
        return trial;
    }

    Status evaluate( AvSdrRouteMode mode,
                     const ReadoutFcConfig& cfg,
                     const std::vector<Tier0RecallTrial>& trials,
                     RouteRecallMetrics& out ) noexcept
    {
        return fc::evaluate_route_recall_from_t0( mode, cfg, trials.data(), trials.size(), out );
    }

    Status evaluate( AvSdrRouteMode mode,
                     const ReadoutFcConfig& cfg,
                     const std::vector<IntentPoolRecallTrial>& trials,
                     RouteRecallMetrics& out ) noexcept
    {
        return fc::evaluate_route_recall_from_intent_state( mode, cfg, trials.data(), trials.size(), out );
    }

    template <typename Trial>
    bool is_rejected( AvSdrRouteMode mode, const ReadoutFcConfig& cfg, const std::vector<Trial>& trials ) noexcept
    {
        RouteRecallMetrics out = sentinel_metrics();
        return evaluate( mode, cfg, trials, out ).code() == Errc::Invalid && metrics_equal( out, sentinel_metrics() );
    }

    bool is_conserved( const RouteRecallMetrics& m ) noexcept
    {
        return m.answered_trials + m.abstain_trials + m.self_voice_suppressed_trials == m.total_trials &&
               m.correct_trials + m.incorrect_trials == m.answered_trials && m.tie_abstain_trials <= m.abstain_trials;
    }

    void test_two_clocks( TestRun& t )
    {
        TwoClocksReport out = sentinel_clocks();
        CHECK( t, fc::compute_two_clocks( 500.0, 20000.0, out ).ok() );
        CHECK( t, clocks_equal( out, { 500.0, 20000.0, 0.025, true } ) );
        CHECK( t, fc::compute_two_clocks( 3.0, 1.5, out ).ok() );
        CHECK( t, clocks_equal( out, { 3.0, 1.5, 2.0, true } ) );
        // A clock that did not advance gives no scale, and that is no error.
        for ( const auto& [sim, wall] : { std::pair { 0.0, 0.0 }, { 5.0, 0.0 }, { 0.0, 5.0 }, { kDoubleMax, 0.0 } } )
        {
            out = sentinel_clocks();
            CHECK( t, fc::compute_two_clocks( sim, wall, out ).ok() );
            CHECK( t, clocks_equal( out, { sim, wall, 0.0, true } ) );
        }
        // The widest ratios that still fit, and a quotient that underflows to 0.
        CHECK( t, fc::compute_two_clocks( kDoubleMax, 1.0, out ).ok() );
        CHECK_EQ( t, out.time_scale, kDoubleMax );
        CHECK( t, fc::compute_two_clocks( kTiny, kDoubleMax, out ).ok() );
        CHECK_EQ( t, out.time_scale, 0.0 );

        // -1e-300 would become -0.0f in a float check; 1e300 / 1e-300 overflows.
        for ( const double bad : { -1.0, -1e-300, -kTiny, kNaN, -kNaN, kInf, -kInf, -kDoubleMax } )
        {
            out = sentinel_clocks();
            CHECK( t, fc::compute_two_clocks( bad, 1.0, out ).code() == Errc::Invalid );
            CHECK( t, fc::compute_two_clocks( 1.0, bad, out ).code() == Errc::Invalid );
            CHECK( t, fc::compute_two_clocks( bad, 0.0, out ).code() == Errc::Invalid );
            CHECK( t, fc::compute_two_clocks( 0.0, bad, out ).code() == Errc::Invalid );
            CHECK( t, clocks_equal( out, sentinel_clocks() ) );
        }
        CHECK( t, fc::compute_two_clocks( 1e300, 1e-300, out ).code() == Errc::Invalid );
        CHECK( t, clocks_equal( out, sentinel_clocks() ) );
    }

    template <std::size_t N>
    void set_hex( std::array<char, N>& out, char digit ) noexcept
    {
        out.fill( digit );
        out.back() = '\0';
    }

    AvSdrBridgeConfig make_bridge_config()
    {
        AvSdrBridgeConfig cfg {};
        cfg.header.format = 1u;
        cfg.header.lesson_seq = 1u;
        cfg.header.phase = 1u;
        set_hex( cfg.header.base_sha256, 'a' );
        set_hex( cfg.header.base_crc32c_hex, '0' );
        cfg.header.da_abs_q16 = 16384u;
        cfg.header.margin_spikes = 2u;
        cfg.header.stim_ticks = 100u;
        cfg.header.resp_begin = 100u;
        cfg.header.resp_end = 200u;
        cfg.header.trial_ticks = 300u;
        cfg.num_classes = 3u;
        cfg.readout_groups[0u] = { 200u, 201u };
        cfg.readout_groups[1u] = { 202u, 203u };
        cfg.readout_groups[2u] = { 196u, 197u, 198u, 199u };
        cfg.biases = { { 200u, 1.5 } };
        cfg.vision_current_na = 9.0;
        cfg.audio_current_na = 7.5;
        cfg.spatial_current_na = 5.25;
        return cfg;
    }

    light_ai::audio::SdrCode make_code( uint64_t word, uint16_t active ) noexcept
    {
        light_ai::audio::SdrCode code {};
        code.bits[0u] = word;
        code.active_count = active;
        return code;
    }

    // Six clips over three classes; vision has 3 active slots, audio 2 and spatial 1 (and bit 63, which has no slot).
    std::vector<AvSdrClip> make_clips()
    {
        std::vector<AvSdrClip> clips( 6u );
        for ( uint32_t i = 0u; i < clips.size(); ++i )
        {
            AvSdrClip& clip = clips[i];
            clip.clip_id = i;
            clip.class_id = 2u - ( i % 3u );
            clip.trial_kind = i == 4u ? ::training::AvSdrTrialKind::ContrastiveNegative : ::training::AvSdrTrialKind::Positive;
            clip.has_vision = true;
            clip.has_audio = true;
            clip.has_spatial = true;
            clip.vision_sdr = make_code( uint64_t { 7u } << i, 3u );
            clip.audio_sdr = make_code( uint64_t { 3u } << i, 2u );
            clip.spatial_sdr = make_code( ( uint64_t { 1u } << i ) | ( uint64_t { 1u } << 63u ), 2u );
        }
        return clips;
    }

    LessonV2SlotMap make_map( TestRun& t )
    {
        LessonV2SlotMap map {};
        CHECK( t, ::training::build_lesson_v2_slot_map( 20270101u, 20u, 16u, 16u, map ).ok() );
        return map;
    }

    // Every byte of the four lessons and their counters.
    std::string bundle_text( const CrossRouteLessonBundle& bundle )
    {
        std::string all;
        for ( const Lesson* const lesson : { &bundle.full_av, &bundle.audio_probe, &bundle.vision_probe, &bundle.spatial_probe } )
        {
            std::string text = "invalid\n";
            if ( ::training::format_lesson_v1( *lesson, text ).ok() )
            {
                text += std::to_string( lesson->record_count ) + "," + lesson->crc32c_hex.data() + "\n";
            }
            all += text;
        }
        for ( const AvSdrBuildStats* const s : { &bundle.full_stats, &bundle.audio_stats, &bundle.vision_stats, &bundle.spatial_stats } )
        {
            for ( const uint32_t value : { s->total_trials, s->positive_trials, s->contrastive_trials, s->unique_patterns,
                                           s->bound_slot_hits, s->unbound_slot_skips, s->resolved_vision_neurons,
                                           s->resolved_audio_neurons, s->resolved_spatial_neurons } )
            {
                all += std::to_string( value ) + ",";
            }
        }
        return all;
    }

    bool bridge_configs_equal( const AvSdrBridgeConfig& a, const AvSdrBridgeConfig& b )
    {
        const auto same_bias = []( const ::training::LessonBias& x, const ::training::LessonBias& y ) {
            return x.neuron == y.neuron && same_bytes( x.bias_na, y.bias_na );
        };
        return a.route_mode == b.route_mode && a.num_classes == b.num_classes && a.readout_groups == b.readout_groups &&
               std::equal( a.biases.begin(), a.biases.end(), b.biases.begin(), b.biases.end(), same_bias ) &&
               same_bytes( a.vision_current_na, b.vision_current_na ) && same_bytes( a.audio_current_na, b.audio_current_na ) &&
               same_bytes( a.spatial_current_na, b.spatial_current_na ) && a.header.seed == b.header.seed &&
               a.header.trial_ticks == b.header.trial_ticks && a.require_all_active_bits_bound == b.require_all_active_bits_bound &&
               a.enforce_predict_then_reveal == b.enforce_predict_then_reveal;
    }

    void test_bundle( TestRun& t )
    {
        const LessonV2SlotMap map = make_map( t );
        const AvSdrBridgeConfig base = make_bridge_config();
        const std::vector<AvSdrClip> clips = make_clips();
        CrossRouteLessonBundle bundle {};
        CHECK( t, fc::build_cross_route_bundle( base, map, clips.data(), clips.size(), bundle ).ok() );
        CHECK( t, bridge_configs_equal( base, make_bridge_config() ) );

        // Each route is the lesson that the bridge builds for it alone.
        CrossRouteLessonBundle want {};
        const std::array<std::pair<Lesson*, AvSdrBuildStats*>, 4u> slots = { {
            { &want.full_av, &want.full_stats },
            { &want.audio_probe, &want.audio_stats },
            { &want.vision_probe, &want.vision_stats },
            { &want.spatial_probe, &want.spatial_stats },
        } };
        for ( std::size_t i = 0u; i < slots.size(); ++i )
        {
            AvSdrBridgeConfig cfg = base;
            cfg.route_mode = kRoutes[i];
            CHECK( t, ::training::build_av_sdr_lesson( cfg, map, clips, *slots[i].first, slots[i].second ).ok() );
        }
        CHECK_STR_EQ( t, bundle_text( bundle ), bundle_text( want ) );

        // The probes partition the stimulus of the full route: 3 + 2 + 1 neurons per clip.
        CHECK_EQ( t, bundle.full_stats.bound_slot_hits, 36u );
        CHECK_EQ( t, bundle.audio_stats.bound_slot_hits, 12u );
        CHECK_EQ( t, bundle.vision_stats.bound_slot_hits, 18u );
        CHECK_EQ( t, bundle.spatial_stats.bound_slot_hits, 6u );
        CHECK_EQ( t, bundle.audio_stats.resolved_vision_neurons + bundle.audio_stats.resolved_spatial_neurons, 0u );
        CHECK_EQ( t, bundle.audio_probe.patterns[0u].currents[0u].current_na, 7.5 );
        CHECK_EQ( t, bundle.vision_probe.patterns[0u].currents[0u].current_na, 9.0 );
        CHECK_EQ( t, bundle.spatial_probe.patterns[0u].currents[0u].current_na, 5.25 );
        CHECK_EQ( t, bundle.full_stats.contrastive_trials, 1u );

        // The route of the base config changes nothing.
        for ( const AvSdrRouteMode mode : kRoutes )
        {
            AvSdrBridgeConfig cfg = base;
            cfg.route_mode = mode;
            CrossRouteLessonBundle again {};
            CHECK( t, fc::build_cross_route_bundle( cfg, map, clips.data(), clips.size(), again ).ok() );
            CHECK_STR_EQ( t, bundle_text( again ), bundle_text( bundle ) );
            CHECK( t, cfg.route_mode == mode );
        }
    }

    // out holds a valid bundle before the call and must hold the same one after it.
    bool is_bundle_rejected( const AvSdrBridgeConfig& cfg,
                             const LessonV2SlotMap& map,
                             const AvSdrClip* clips,
                             std::size_t clip_count,
                             const CrossRouteLessonBundle& before )
    {
        CrossRouteLessonBundle out = before;
        return fc::build_cross_route_bundle( cfg, map, clips, clip_count, out ).code() == Errc::Invalid &&
               bundle_text( out ) == bundle_text( before );
    }

    void test_bundle_rollback( TestRun& t )
    {
        const LessonV2SlotMap map = make_map( t );
        const AvSdrBridgeConfig base = make_bridge_config();
        const std::vector<AvSdrClip> clips = make_clips();
        CrossRouteLessonBundle before {};
        CHECK( t, fc::build_cross_route_bundle( base, map, clips.data(), 3u, before ).ok() );

        // One clip without one modality: the full route still builds, its probe does not. Spatial fails last of all.
        const std::array<bool AvSdrClip::*, 3u> modalities = { &AvSdrClip::has_audio, &AvSdrClip::has_vision, &AvSdrClip::has_spatial };
        for ( const auto modality : modalities )
        {
            for ( std::size_t i = 0u; i < clips.size(); ++i )
            {
                std::vector<AvSdrClip> damaged = clips;
                damaged[i].*modality = false;
                Lesson full {};
                CHECK( t, ::training::build_av_sdr_lesson( base, map, damaged, full ).ok() );
                CHECK( t, is_bundle_rejected( base, map, damaged.data(), damaged.size(), before ) );
            }
        }
        // A modality that is present but has no bound slot leaves its probe without a stimulus.
        std::vector<AvSdrClip> unbound = clips;
        unbound[5u].spatial_sdr = make_code( uint64_t { 1u } << 63u, 1u );
        CHECK( t, is_bundle_rejected( base, map, unbound.data(), unbound.size(), before ) );

        CHECK( t, is_bundle_rejected( base, map, nullptr, clips.size(), before ) );
        CHECK( t, is_bundle_rejected( base, map, clips.data(), 0u, before ) );
        CHECK( t, is_bundle_rejected( base, map, clips.data(), 2u, before ) );
        CHECK( t, is_bundle_rejected( base, LessonV2SlotMap {}, clips.data(), clips.size(), before ) );
        AvSdrBridgeConfig bad = base;
        bad.route_mode = static_cast<AvSdrRouteMode>( 4u );
        CHECK( t, is_bundle_rejected( bad, map, clips.data(), clips.size(), before ) );
        bad = base;
        bad.audio_current_na = kNaN;
        CHECK( t, is_bundle_rejected( bad, map, clips.data(), clips.size(), before ) );
        bad = base;
        bad.readout_groups[2u].clear();
        CHECK( t, is_bundle_rejected( bad, map, clips.data(), clips.size(), before ) );
    }

    void test_t0_perfect_recall( TestRun& t )
    {
        const ReadoutFcConfig cfg = make_config();
        const std::array<Activity, 3u> activities = { make_activity( cfg, { 0.9f, 0.1f, 0.2f } ),
                                                      make_activity( cfg, { 0.1f, 0.9f, 0.2f } ),
                                                      make_activity( cfg, { 0.1f, 0.2f, 0.9f } ) };
        std::vector<Tier0RecallTrial> trials;
        trials.reserve( 6u );
        for ( uint32_t i = 0u; i < 6u; ++i )
        {
            trials.push_back( make_trial( i % 3u, activities[i % 3u] ) );
        }
        for ( const AvSdrRouteMode mode : kRoutes )
        {
            RouteRecallMetrics out = sentinel_metrics();
            CHECK( t, evaluate( mode, cfg, trials, out ).ok() );
            CHECK( t, has_counters( out, { static_cast<uint32_t>( mode ), 6u, 6u, 6u, 0u, 0u, 0u, 0u } ) );
            CHECK_EQ( t, out.accuracy_on_answered, 1.0f );
            CHECK_EQ( t, out.coverage, 1.0f );
            CHECK( t, clocks_equal( out.clocks, { 60.0, 240.0, 0.25, true } ) );
            CHECK_EQ( t, out.telemetry.wins[1u], 2u );
            CHECK_EQ( t, out.telemetry.last_class, 2u );
            CHECK_EQ( t, out.telemetry.max_consecutive_same_seen, 1u );
        }
    }

    // Every outcome. The abstentions expect class 0, the value of chosen_class without an answer, and must not count.
    void test_t0_mixed_outcomes( TestRun& t )
    {
        ReadoutFcConfig cfg = make_config();
        cfg.min_confidence = 0.5f;
        const Activity zero = make_activity( cfg, { 0.9f, 0.1f, 0.1f } );
        const Activity two = make_activity( cfg, { 0.1f, 0.1f, 0.9f } );
        const Activity tie = make_activity( cfg, { 0.5f, 0.5f, 0.0f } );
        const Activity unsure = make_activity( cfg, { 0.4f, 0.3f, 0.3f } );
        const Activity silent = make_activity( cfg, {} );
        std::vector<Tier0RecallTrial> trials = {
            make_trial( 0u, zero ),    // correct
            make_trial( 2u, two ),     // correct
            make_trial( 1u, zero ),    // incorrect
            make_trial( 0u, tie ),     // tie
            make_trial( 0u, silent ),  // silence, a tie as well
            make_trial( 0u, unsure ),  // low confidence
            make_trial( 0u, zero ),    // brake
            make_trial( 0u, zero ),    // self voice
            make_trial( 2u, two ),     // self voice under the brake
        };
        trials[6u].stn_brake_fired = true;
        trials[7u].self_voice_active = true;
        trials[8u].self_voice_active = true;
        trials[8u].stn_brake_fired = true;
        RouteRecallMetrics out {};
        CHECK( t, evaluate( AvSdrRouteMode::AudioOnlyProbe, cfg, trials, out ).ok() );
        CHECK( t, has_counters( out, { 1u, 9u, 3u, 2u, 1u, 4u, 2u, 2u } ) );
        CHECK( t, is_conserved( out ) );
        CHECK_EQ( t, out.accuracy_on_answered, static_cast<float>( 2.0 / 3.0 ) );
        CHECK_EQ( t, out.coverage, static_cast<float>( 3.0 / 9.0 ) );
        CHECK_EQ( t, out.telemetry.wins[0u], 2u );
        CHECK_EQ( t, out.telemetry.wins[2u], 1u );

        // The metrics belong to one call: a second one starts from zero.
        RouteRecallMetrics again = out;
        CHECK( t, evaluate( AvSdrRouteMode::AudioOnlyProbe, cfg, trials, again ).ok() );
        CHECK( t, metrics_equal( again, out ) );

        // Without the self-voice gate these two trials are an answer and a brake.
        cfg.reject_on_self_voice = false;
        CHECK( t, evaluate( AvSdrRouteMode::AudioOnlyProbe, cfg, trials, out ).ok() );
        CHECK( t, has_counters( out, { 1u, 9u, 4u, 3u, 1u, 5u, 2u, 0u } ) );

        // No answer at all: class 0 was expected every time and still nothing is correct.
        const std::vector<Tier0RecallTrial> unanswered( trials.begin() + 3, trials.begin() + 7 );
        CHECK( t, evaluate( AvSdrRouteMode::VisionOnlyProbe, cfg, unanswered, out ).ok() );
        CHECK( t, has_counters( out, { 2u, 4u, 0u, 0u, 0u, 4u, 2u, 0u } ) );
        CHECK_EQ( t, out.accuracy_on_answered, 0.0f );
        CHECK_EQ( t, out.coverage, 0.0f );
        CHECK( t, out.clocks.valid );
    }

    // Exactly 208 values on the heap, where ASan sees a read past them, give the same metrics as 256 with NaN in BG.
    void test_bg_is_not_read( TestRun& t )
    {
        const ReadoutFcConfig cfg = make_config();
        const Activity activity = make_activity( cfg, { 0.1f, 0.7f, 0.3f } );
        const std::vector<float> cortical( activity.begin(), activity.begin() + 208 );
        const std::vector<Tier0RecallTrial> full = { make_trial( 1u, activity ) };
        std::vector<Tier0RecallTrial> exact = full;
        exact[0u].t0_activity = cortical.data();
        exact[0u].t0_count = cortical.size();
        RouteRecallMetrics a {};
        RouteRecallMetrics b {};
        CHECK( t, evaluate( AvSdrRouteMode::FullAv, cfg, full, a ).ok() );
        CHECK( t, evaluate( AvSdrRouteMode::FullAv, cfg, exact, b ).ok() );
        CHECK( t, metrics_equal( a, b ) );
        CHECK_EQ( t, a.correct_trials, 1u );
        exact[0u].t0_count = 207u;
        CHECK( t, is_rejected( AvSdrRouteMode::FullAv, cfg, exact ) );
    }

    template <typename Trial>
    struct TrialDefect
    {
        const char* name;
        void ( *apply )( Trial& trial );
    };

    // Defects that both kinds of trial share.
    template <typename Trial>
    constexpr std::array<TrialDefect<Trial>, 11u> make_common_defects() noexcept
    {
        return { {
            { "class num_classes", []( Trial& x ) { x.expected_class = 3u; } },
            { "class 2^32-1", []( Trial& x ) { x.expected_class = kU32Max; } },
            { "sim NaN", []( Trial& x ) { x.sim_time_ms = kNaN; } },
            { "sim inf", []( Trial& x ) { x.sim_time_ms = kInf; } },
            { "sim negative", []( Trial& x ) { x.sim_time_ms = -1.0; } },
            { "sim tiny negative", []( Trial& x ) { x.sim_time_ms = -1e-300; } },
            { "wall NaN", []( Trial& x ) { x.wall_time_ms = kNaN; } },
            { "wall -inf", []( Trial& x ) { x.wall_time_ms = -kInf; } },
            { "wall negative", []( Trial& x ) { x.wall_time_ms = -40.0; } },
            { "wall tiny negative", []( Trial& x ) { x.wall_time_ms = -1e-300; } },
            // Overflows together with the other kDoubleMax of the batch, although each time is finite.
            { "sim sum overflows", []( Trial& x ) { x.sim_time_ms = kDoubleMax; } },
        } };
    }

    template <typename Trial>
    void check_batch_defects( TestRun& t, const ReadoutFcConfig& cfg, const std::vector<Trial>& good )
    {
        const AvSdrRouteMode mode = AvSdrRouteMode::VisionOnlyProbe;
        CHECK( t, !is_rejected( mode, cfg, good ) );
        // In the last trial, after every other one has been counted, and in the first.
        for ( const TrialDefect<Trial>& defect : make_common_defects<Trial>() )
        {
            std::vector<Trial> trials = good;
            trials.front().sim_time_ms = kDoubleMax;
            defect.apply( trials.back() );
            expect_named( t, is_rejected( mode, cfg, trials ), defect.name );
            trials = good;
            trials.back().sim_time_ms = kDoubleMax;
            defect.apply( trials.front() );
            expect_named( t, is_rejected( mode, cfg, trials ), defect.name );
        }
        // Self voice and the brake do not hide a bad trial.
        std::vector<Trial> muted = good;
        muted.back().self_voice_active = true;
        muted.back().stn_brake_fired = true;
        muted.back().expected_class = 3u;
        CHECK( t, is_rejected( mode, cfg, muted ) );

        CHECK( t, is_rejected( static_cast<AvSdrRouteMode>( 4u ), cfg, good ) );
        CHECK( t, is_rejected( static_cast<AvSdrRouteMode>( 255u ), cfg, good ) );
        CHECK( t, is_rejected( mode, cfg, std::vector<Trial> {} ) );
        ReadoutFcConfig bad = cfg;
        bad.min_margin = kNaNf;
        CHECK( t, is_rejected( mode, bad, good ) );
        bad = cfg;
        bad.groups[0u].push_back( 208u );
        CHECK( t, is_rejected( mode, bad, good ) );
        CHECK( t, is_rejected( mode, ReadoutFcConfig {}, good ) );
    }

    void test_t0_defects( TestRun& t )
    {
        const ReadoutFcConfig cfg = make_config();
        const Activity activity = make_activity( cfg, { 0.9f, 0.1f, 0.2f } );
        const std::vector<Tier0RecallTrial> good( 4u, make_trial( 0u, activity ) );
        check_batch_defects( t, cfg, good );

        Activity damaged = activity;
        damaged[150u] = kNaNf;
        const AvSdrRouteMode mode = AvSdrRouteMode::FullAv;
        std::vector<Tier0RecallTrial> trials = good;
        trials.back().t0_activity = damaged.data();
        CHECK( t, is_rejected( mode, cfg, trials ) );
        trials.back().t0_activity = nullptr;
        CHECK( t, is_rejected( mode, cfg, trials ) );
        trials = good;
        trials.back().t0_count = 0u;
        CHECK( t, is_rejected( mode, cfg, trials ) );

        // No batch, and batches whose counters would not fit. The reason shows that no trial past the real ones was read.
        RouteRecallMetrics out = sentinel_metrics();
        const Status no_batch = fc::evaluate_route_recall_from_t0( mode, cfg, nullptr, 4u, out );
        CHECK( t, no_batch.code() == Errc::Invalid );
        for ( const std::size_t count : { std::size_t { kU32Max } + 1u, std::numeric_limits<std::size_t>::max() } )
        {
            const Status st = fc::evaluate_route_recall_from_t0( mode, cfg, good.data(), count, out );
            CHECK( t, st.code() == Errc::Invalid );
            CHECK_STR_EQ( t, st.what(), no_batch.what() );
        }
        CHECK( t, metrics_equal( out, sentinel_metrics() ) );
    }

    void test_intent_recall( TestRun& t )
    {
        const ReadoutFcConfig cfg = make_config();
        // Spikes of VLPFC_E through the real pool step: three on node 1, one on node 2.
        IntentReadoutHotState state {};
        biocore::intent_readout_reset( state );
        const std::array<uint32_t, 4u> spikes = { 1u, 65u, 129u, 2u };
        const std::array<float, biocore::kIntentReadoutT0SliceLen> slice {};
        biocore::IntentReadoutOutput pool {};
        CHECK( t, biocore::intent_readout_step( state, spikes.data(), spikes.size(), 16384u, slice, true, false, 0.5f, pool ).ok() );
        const IntentReadoutHotState before = state;

        // A closed speech gate holds every answer back, and it is closed by default.
        std::vector<IntentPoolRecallTrial> trials( 3u, make_trial( 1u, state ) );
        CHECK( t, !IntentPoolRecallTrial {}.bg_speech_disinhibited );
        for ( IntentPoolRecallTrial& trial : trials )
        {
            trial.bg_speech_disinhibited = false;
        }
        RouteRecallMetrics out {};
        CHECK( t, evaluate( AvSdrRouteMode::SpatialOnlyProbe, cfg, trials, out ).ok() );
        CHECK( t, has_counters( out, { 3u, 3u, 0u, 0u, 0u, 3u, 0u, 0u } ) );

        // The open gate releases the same state as class 1: once expected, once not, once under self voice.
        for ( IntentPoolRecallTrial& trial : trials )
        {
            trial.bg_speech_disinhibited = true;
        }
        trials[1u].expected_class = 0u;
        trials[2u].self_voice_active = true;
        CHECK( t, evaluate( AvSdrRouteMode::SpatialOnlyProbe, cfg, trials, out ).ok() );
        CHECK( t, has_counters( out, { 3u, 3u, 2u, 1u, 1u, 0u, 0u, 1u } ) );
        CHECK_EQ( t, out.accuracy_on_answered, 0.5f );
        CHECK_EQ( t, out.telemetry.wins[1u], 2u );
        trials[0u].stn_brake_fired = true;
        CHECK( t, evaluate( AvSdrRouteMode::SpatialOnlyProbe, cfg, trials, out ).ok() );
        CHECK( t, has_counters( out, { 3u, 3u, 1u, 0u, 1u, 1u, 0u, 1u } ) );
        CHECK( t, same_bytes( state, before ) );
    }

    void test_intent_defects( TestRun& t )
    {
        const ReadoutFcConfig cfg = make_config();
        const IntentReadoutHotState state = make_intent_state( { 0.9f, 0.1f, 0.2f } );
        const std::vector<IntentPoolRecallTrial> good( 4u, make_trial( 0u, state ) );
        check_batch_defects( t, cfg, good );

        const AvSdrRouteMode mode = AvSdrRouteMode::FullAv;
        std::vector<IntentPoolRecallTrial> trials = good;
        trials.back().intent_state = nullptr;
        CHECK( t, is_rejected( mode, cfg, trials ) );
        IntentReadoutHotState damaged = state;
        damaged.trace[63u] = kNaNf;
        trials.back().intent_state = &damaged;
        CHECK( t, is_rejected( mode, cfg, trials ) );
        damaged = state;
        damaged.intent_class[2u] = 3u;
        CHECK( t, is_rejected( mode, cfg, trials ) );

        RouteRecallMetrics out = sentinel_metrics();
        CHECK( t, fc::evaluate_route_recall_from_intent_state( mode, cfg, nullptr, 1u, out ).code() == Errc::Invalid );
        CHECK( t, metrics_equal( out, sentinel_metrics() ) );
    }

    using RouteMetrics = std::array<RouteRecallMetrics, 4u>;

    // Metrics as an evaluation would return them; the wins go to classes 0 and 1.
    RouteRecallMetrics make_metrics( AvSdrRouteMode mode, uint32_t correct, uint32_t incorrect, uint32_t ties, uint32_t muted )
    {
        RouteRecallMetrics m {};
        m.route_mode = mode;
        m.correct_trials = correct;
        m.incorrect_trials = incorrect;
        m.answered_trials = correct + incorrect;
        m.abstain_trials = ties + 1u;
        m.tie_abstain_trials = ties;
        m.self_voice_suppressed_trials = muted;
        m.total_trials = m.answered_trials + m.abstain_trials + muted;
        m.accuracy_on_answered =
            m.answered_trials == 0u ? 0.0f : static_cast<float>( static_cast<double>( correct ) / m.answered_trials );
        m.coverage = static_cast<float>( static_cast<double>( m.answered_trials ) / m.total_trials );
        m.telemetry.wins[0u] = correct;
        m.telemetry.wins[1u] = incorrect;
        m.telemetry.abstains = m.abstain_trials;
        m.telemetry.tie_abstains = ties;
        m.telemetry.self_voice_suppressed = muted;
        m.clocks = { 100.0, 400.0, 0.25, true };
        return m;
    }

    RouteMetrics make_route_metrics()
    {
        // accuracy 1, 3/4, 1/2, 9/10; coverage 8/9, 4/8, 6/9, 10/20
        return { make_metrics( kRoutes[0u], 8u, 0u, 0u, 0u ), make_metrics( kRoutes[1u], 3u, 1u, 2u, 1u ),
                 make_metrics( kRoutes[2u], 3u, 3u, 1u, 1u ), make_metrics( kRoutes[3u], 9u, 1u, 9u, 0u ) };
    }

    Status summarize( const RouteMetrics& m, CrossRouteSummary& out ) noexcept
    {
        return fc::summarize_cross_route_recall( m[0u], m[1u], m[2u], m[3u], out );
    }

    bool is_summary_rejected( const RouteMetrics& m ) noexcept
    {
        CrossRouteSummary out = sentinel_summary();
        return summarize( m, out ).code() == Errc::Invalid && summaries_equal( out, sentinel_summary() );
    }

    // One defect each, applied to the metrics of one route.
    inline constexpr std::array<TrialDefect<RouteRecallMetrics>, 26u> kMetricsDefects = { {
        { "empty", []( RouteRecallMetrics& m ) {
             const AvSdrRouteMode mode = m.route_mode;
             m = {};
             m.route_mode = mode;
             m.clocks.valid = true;
         } },
        { "unknown route", []( RouteRecallMetrics& m ) { m.route_mode = static_cast<AvSdrRouteMode>( 4u ); } },
        { "total", []( RouteRecallMetrics& m ) { m.total_trials += 1u; } },
        { "answered", []( RouteRecallMetrics& m ) { m.answered_trials += 1u; } },
        { "correct", []( RouteRecallMetrics& m ) { m.correct_trials += 1u; } },
        { "incorrect", []( RouteRecallMetrics& m ) { m.incorrect_trials += 1u; } },
        { "abstain", []( RouteRecallMetrics& m ) { m.abstain_trials += 1u; } },
        { "tie", []( RouteRecallMetrics& m ) { m.tie_abstain_trials += 1u; } },
        { "self voice", []( RouteRecallMetrics& m ) { m.self_voice_suppressed_trials += 1u; } },
        { "correct and incorrect swap one", []( RouteRecallMetrics& m ) {
             m.correct_trials -= 1u;
             m.incorrect_trials += 1u;
         } },
        { "abstain and self voice swap one", []( RouteRecallMetrics& m ) {
             m.abstain_trials -= 1u;
             m.self_voice_suppressed_trials += 1u;
         } },
        // These two wrap to the right sum in 32 bits; the accuracy is the one that follows from the counts.
        { "answers wrap", []( RouteRecallMetrics& m ) {
             m.correct_trials += 1u << 31u;
             m.incorrect_trials += 1u << 31u;
             m.accuracy_on_answered = static_cast<float>( static_cast<double>( m.correct_trials ) / m.answered_trials );
         } },
        { "outcomes wrap", []( RouteRecallMetrics& m ) {
             m.abstain_trials += 1u << 31u;
             m.telemetry.abstains = m.abstain_trials;
             m.self_voice_suppressed_trials += 1u << 31u;
             m.telemetry.self_voice_suppressed = m.self_voice_suppressed_trials;
         } },
        { "more ties than abstentions", []( RouteRecallMetrics& m ) {
             m.tie_abstain_trials = m.abstain_trials + 1u;
             m.telemetry.tie_abstains = m.tie_abstain_trials;
         } },
        { "telemetry wins", []( RouteRecallMetrics& m ) { m.telemetry.wins[7u] += 1u; } },
        { "telemetry abstains", []( RouteRecallMetrics& m ) { m.telemetry.abstains += 1u; } },
        { "telemetry ties", []( RouteRecallMetrics& m ) { m.telemetry.tie_abstains += 1u; } },
        { "telemetry self voice", []( RouteRecallMetrics& m ) { m.telemetry.self_voice_suppressed += 1u; } },
        { "accuracy NaN", []( RouteRecallMetrics& m ) { m.accuracy_on_answered = kNaNf; } },
        { "accuracy off", []( RouteRecallMetrics& m ) { m.accuracy_on_answered = std::nextafter( m.accuracy_on_answered, 0.0f ); } },
        { "coverage NaN", []( RouteRecallMetrics& m ) { m.coverage = kNaNf; } },
        { "coverage off", []( RouteRecallMetrics& m ) { m.coverage = std::nextafter( m.coverage, 2.0f ); } },
        { "clocks not valid", []( RouteRecallMetrics& m ) { m.clocks.valid = false; } },
        { "sim NaN", []( RouteRecallMetrics& m ) { m.clocks.sim_time_ms = kNaN; } },
        { "wall negative", []( RouteRecallMetrics& m ) { m.clocks = { 0.0, -1.0, 0.0, true }; } },
        { "scale off", []( RouteRecallMetrics& m ) { m.clocks.time_scale = 0.5; } },
    } };

    void test_summary( TestRun& t )
    {
        const RouteMetrics metrics = make_route_metrics();
        CrossRouteSummary out = sentinel_summary();
        CHECK( t, summarize( metrics, out ).ok() );
        CHECK( t, metrics_equal( out.full_av, metrics[0u] ) && metrics_equal( out.audio_probe, metrics[1u] ) );
        CHECK( t, metrics_equal( out.vision_probe, metrics[2u] ) && metrics_equal( out.spatial_probe, metrics[3u] ) );
        CHECK( t, clocks_equal( out.total_clocks, { 400.0, 1600.0, 0.25, true } ) );
        // The two minima come from different probes.
        CHECK_EQ( t, out.min_probe_accuracy, 0.5f );
        CHECK_EQ( t, out.min_probe_coverage, 0.5f );

        // Each probe can set each minimum; the full route cannot.
        for ( std::size_t low = 0u; low < metrics.size(); ++low )
        {
            RouteMetrics m = { make_metrics( kRoutes[0u], 8u, 0u, 0u, 0u ), make_metrics( kRoutes[1u], 8u, 0u, 0u, 0u ),
                               make_metrics( kRoutes[2u], 8u, 0u, 0u, 0u ), make_metrics( kRoutes[3u], 8u, 0u, 0u, 0u ) };
            m[low] = make_metrics( kRoutes[low], 1u, 3u, 3u, 0u );
            CHECK( t, summarize( m, out ).ok() );
            CHECK_EQ( t, out.min_probe_accuracy, low == 0u ? 1.0f : 0.25f );
            CHECK_EQ( t, out.min_probe_coverage, low == 0u ? static_cast<float>( 8.0 / 9.0 ) : 0.5f );
        }
        // A probe that never answers pulls both to 0.
        RouteMetrics mute = metrics;
        mute[3u] = make_metrics( kRoutes[3u], 0u, 0u, 4u, 0u );
        CHECK( t, summarize( mute, out ).ok() );
        CHECK_EQ( t, out.min_probe_accuracy, 0.0f );
        CHECK_EQ( t, out.min_probe_coverage, 0.0f );

        // Inputs inside the output.
        CrossRouteSummary in_place {};
        CHECK( t, summarize( metrics, in_place ).ok() );
        const CrossRouteSummary want = in_place;
        CHECK( t, fc::summarize_cross_route_recall( in_place.full_av, in_place.audio_probe, in_place.vision_probe,
                                                    in_place.spatial_probe, in_place )
                      .ok() );
        CHECK( t, summaries_equal( in_place, want ) );
    }

    void test_summary_defects( TestRun& t )
    {
        const RouteMetrics good = make_route_metrics();
        CHECK( t, !is_summary_rejected( good ) );
        for ( std::size_t route = 0u; route < good.size(); ++route )
        {
            for ( const TrialDefect<RouteRecallMetrics>& defect : kMetricsDefects )
            {
                RouteMetrics m = good;
                defect.apply( m[route] );
                expect_named( t, is_summary_rejected( m ), defect.name );
            }
            // Two routes in each other's place, or one route twice.
            RouteMetrics m = good;
            std::swap( m[route], m[( route + 1u ) % 4u] );
            CHECK( t, is_summary_rejected( m ) );
            m = good;
            m[route] = good[( route + 1u ) % 4u];
            CHECK( t, is_summary_rejected( m ) );
        }
        // Each route's clock is finite, their sum is not.
        RouteMetrics m = good;
        m[0u].clocks = { kDoubleMax, 0.0, 0.0, true };
        m[3u].clocks = { kDoubleMax, 0.0, 0.0, true };
        CHECK( t, is_summary_rejected( m ) );
        CHECK( t, is_summary_rejected( {} ) );
    }

    // Slot map -> lessons of the four routes -> readout config -> recall per route -> summary. The network is replaced by a
    // rule: the group of the trial's class answers. Each probe route then gets one fault of its own.
    void test_full_chain( TestRun& t )
    {
        const LessonV2SlotMap map = make_map( t );
        const std::vector<AvSdrClip> clips = make_clips();
        CrossRouteLessonBundle bundle {};
        CHECK( t, fc::build_cross_route_bundle( make_bridge_config(), map, clips.data(), clips.size(), bundle ).ok() );
        const std::array<const Lesson*, 4u> lessons = { &bundle.full_av, &bundle.audio_probe, &bundle.vision_probe, &bundle.spatial_probe };
        RouteMetrics metrics {};
        for ( std::size_t r = 0u; r < lessons.size(); ++r )
        {
            const Lesson& lesson = *lessons[r];
            ReadoutFcConfig cfg {};
            CHECK( t, fc::build_readout_fc_from_lesson( lesson, {}, cfg ).ok() );
            std::vector<Activity> activities;
            for ( const ::training::LessonTrial& trial : lesson.trials )
            {
                std::vector<float> levels = { 0.1f, 0.1f, 0.1f };
                levels[trial.class_id] = 0.4f;
                activities.push_back( make_activity( cfg, levels ) );
                // Stimulus neurons are far more active and must not matter.
                for ( const ::training::LessonCurrent& current : lesson.find_pattern( trial.pattern_id )->currents )
                {
                    activities.back()[current.neuron] = 100.0f;
                }
            }
            // Audio: the last answer is wrong. Vision: silence. Spatial: the robot speaks.
            activities.back() = r == 1u ? make_activity( cfg, { 0.1f, 0.9f, 0.1f } ) : activities.back();
            activities.back() = r == 2u ? make_activity( cfg, {} ) : activities.back();
            std::vector<Tier0RecallTrial> trials;
            for ( std::size_t i = 0u; i < activities.size(); ++i )
            {
                trials.push_back( make_trial( lesson.trials[i].class_id, activities[i] ) );
            }
            trials.back().self_voice_active = r == 3u;
            CHECK( t, evaluate( kRoutes[r], cfg, trials, metrics[r] ).ok() );
        }
        CHECK( t, has_counters( metrics[0u], { 0u, 6u, 6u, 6u, 0u, 0u, 0u, 0u } ) );
        CHECK( t, has_counters( metrics[1u], { 1u, 6u, 6u, 5u, 1u, 0u, 0u, 0u } ) );
        CHECK( t, has_counters( metrics[2u], { 2u, 6u, 5u, 5u, 0u, 1u, 1u, 0u } ) );
        CHECK( t, has_counters( metrics[3u], { 3u, 6u, 5u, 5u, 0u, 0u, 0u, 1u } ) );
        CrossRouteSummary summary {};
        CHECK( t, summarize( metrics, summary ).ok() );
        CHECK_EQ( t, summary.min_probe_accuracy, static_cast<float>( 5.0 / 6.0 ) );
        CHECK_EQ( t, summary.min_probe_coverage, static_cast<float>( 5.0 / 6.0 ) );
        CHECK( t, clocks_equal( summary.total_clocks, { 240.0, 960.0, 0.25, true } ) );
    }

    uint64_t next_xorshift64( uint64_t& state ) noexcept
    {
        state ^= state << 13u;
        state ^= state >> 7u;
        state ^= state << 17u;
        return state;
    }

    uint32_t draw( uint64_t& rng, uint32_t bound ) noexcept
    {
        return static_cast<uint32_t>( next_xorshift64( rng ) % bound );
    }

    // Exact in float: 20 random bits in [0, 1), or a coarse grid that makes ties likely.
    float draw_level( uint64_t& rng, bool coarse ) noexcept
    {
        return coarse ? static_cast<float>( draw( rng, 4u ) ) / 4.0f : static_cast<float>( draw( rng, 1u << 20u ) ) / 1048576.0f;
    }

    // One batch for both paths. The trials point into activities and states, whose buffers stay in place when it moves.
    struct Batch
    {
        ReadoutFcConfig cfg {};
        std::vector<Activity> activities {};
        std::vector<IntentReadoutHotState> states {};
        std::vector<Tier0RecallTrial> tier0 {};
        std::vector<IntentPoolRecallTrial> pool {};
    };

    ReadoutFcConfig draw_config( uint64_t& rng )
    {
        ReadoutFcConfig cfg {};
        cfg.num_classes = 2u + draw( rng, 7u );
        uint32_t position = draw( rng, 156u );
        for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
        {
            const uint32_t size = 1u + draw( rng, 4u );
            for ( uint32_t i = 0u; i < size; ++i )
            {
                // The 156 neurons outside [24, 60) and [92, 108), in ascending order.
                const uint32_t shifted = position < 24u ? position : position + 36u;
                cfg.groups[c].push_back( shifted < 92u ? shifted : shifted + 16u );
                position = ( position + 1u ) % 156u;
            }
        }
        if ( draw( rng, 2u ) == 0u )
        {
            const uint32_t first = draw( rng, 64u );
            for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
            {
                cfg.class_to_intent_node[c] = ( first + ( 7u * c ) ) % 64u;
            }
        }
        cfg.min_confidence = static_cast<float>( draw( rng, 64u ) ) / 128.0f;
        cfg.min_margin = static_cast<float>( draw( rng, 32u ) ) / 256.0f;
        cfg.max_consecutive_same = draw( rng, 4u );
        cfg.reject_on_self_voice = draw( rng, 4u ) != 0u;
        return cfg;
    }

    // Always valid. The golden model replays these draws in this order.
    Batch draw_batch( uint64_t& rng )
    {
        Batch batch {};
        batch.cfg = draw_config( rng );
        const ReadoutFcConfig& cfg = batch.cfg;
        const uint32_t count = 1u + draw( rng, 12u );
        batch.activities.resize( count );
        batch.states.resize( count );
        for ( uint32_t i = 0u; i < count; ++i )
        {
            Activity& activity = batch.activities[i];
            IntentReadoutHotState& state = batch.states[i];
            const uint32_t expected = draw( rng, cfg.num_classes );
            const bool coarse = draw( rng, 4u ) == 0u;
            const float boost = draw( rng, 2u ) == 0u ? 0.5f : 0.0f;
            // Cortical neurons outside the groups are louder than any of them.
            activity.fill( 3.0f );
            std::fill( activity.begin() + biocore::kAreaRegistryT0CorticalCount, activity.end(), kNaNf );
            for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
            {
                for ( const uint32_t neuron : cfg.groups[c] )
                {
                    activity[neuron] = ( draw_level( rng, coarse ) - 0.25f ) + ( c == expected ? boost : 0.0f );
                }
            }
            for ( uint32_t node = 0u; node < biocore::kIntentReadoutNodes; ++node )
            {
                state.activity[node] = draw_level( rng, coarse );
                // One label beyond the classes: its nodes take no part.
                state.intent_class[node] = static_cast<uint16_t>( ( node + i ) % ( cfg.num_classes + 1u ) );
            }
            Tier0RecallTrial trial = make_trial( expected, activity );
            trial.self_voice_active = draw( rng, 8u ) == 0u;
            trial.stn_brake_fired = draw( rng, 8u ) == 0u;
            trial.sim_time_ms = static_cast<double>( draw( rng, 1u << 20u ) ) / 1000.0;
            trial.wall_time_ms = static_cast<double>( draw( rng, 1u << 20u ) ) / 300.0;
            batch.tier0.push_back( trial );
            batch.pool.push_back( { expected, &state, draw( rng, 8u ) != 0u, trial.self_voice_active, trial.stn_brake_fired,
                                    trial.sim_time_ms, trial.wall_time_ms } );
        }
        return batch;
    }

    // Every output bit of 4096 batches on both paths and of their 2048 summaries against an independent Python model, on
    // x86_64 and on aarch64.
    void test_golden_stream( TestRun& t )
    {
        uint64_t rng = 0x5EED0007uLL;
        uint32_t crc = 0u;
        uint32_t failures = 0u;
        for ( uint32_t round = 0u; round < 1024u; ++round )
        {
            RouteMetrics tier0 {};
            RouteMetrics pool {};
            for ( std::size_t r = 0u; r < kRoutes.size(); ++r )
            {
                const Batch batch = draw_batch( rng );
                const bool ok = evaluate( kRoutes[r], batch.cfg, batch.tier0, tier0[r] ).ok() &&
                                evaluate( kRoutes[r], batch.cfg, batch.pool, pool[r] ).ok();
                failures += ok ? 0u : 1u;
                add_metrics( crc, tier0[r] );
                add_metrics( crc, pool[r] );
            }
            for ( const RouteMetrics& metrics : { tier0, pool } )
            {
                CrossRouteSummary summary {};
                failures += summarize( metrics, summary ).ok() ? 0u : 1u;
                add_clocks( crc, summary.total_clocks );
                add_bits( crc, summary.min_probe_accuracy );
                add_bits( crc, summary.min_probe_coverage );
            }
        }
        CHECK_EQ( t, failures, 0u );
        CHECK_EQ( t, crc, 0xcb06afa1u );
    }

    enum class Verdict : uint8_t
    {
        Muted = 0u,
        Held = 1u,
        Tie = 2u,
        Unsure = 3u,
        Answer = 4u
    };

    struct ReferenceTrial
    {
        Verdict verdict { Verdict::Held };
        uint32_t winner { 0u };
        bool correct { false };
        double sim { 0.0 };
        double wall { 0.0 };
    };

    // Reference for the fuzzer: sorts the scores of a trial, and counts a list of verdicts afterwards.
    ReferenceTrial judge_reference( const ReadoutFcConfig& cfg, const std::vector<double>& means, bool held, bool self_voice )
    {
        std::vector<float> scores( means.begin(), means.end() );
        ReferenceTrial trial {};
        trial.winner = static_cast<uint32_t>( std::max_element( scores.begin(), scores.end() ) - scores.begin() );
        const double total = std::accumulate( scores.begin(), scores.end(), 0.0 );
        std::sort( scores.begin(), scores.end(), std::greater<>() );
        const float margin = scores[0u] - scores[1u];
        const float confidence = total > 0.0 ? static_cast<float>( scores[0u] / total ) : 0.0f;
        trial.verdict = confidence < cfg.min_confidence ? Verdict::Unsure : Verdict::Answer;
        trial.verdict = ( margin == 0.0f || margin < cfg.min_margin ) ? Verdict::Tie : trial.verdict;
        trial.verdict = held ? Verdict::Held : trial.verdict;
        trial.verdict = ( self_voice && cfg.reject_on_self_voice ) ? Verdict::Muted : trial.verdict;
        return trial;
    }

    std::vector<double> reference_means( const ReadoutFcConfig& cfg, const Tier0RecallTrial& trial )
    {
        std::vector<double> means;
        for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
        {
            double sum = 0.0;
            for ( const uint32_t neuron : cfg.groups[c] )
            {
                sum += std::max( 0.0, static_cast<double>( trial.t0_activity[neuron] ) );
            }
            means.push_back( sum / static_cast<double>( cfg.groups[c].size() ) );
        }
        return means;
    }

    std::vector<double> reference_means( const ReadoutFcConfig& cfg, const IntentPoolRecallTrial& trial )
    {
        std::vector<double> means;
        for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
        {
            const uint32_t node = cfg.class_to_intent_node[c];
            double sum = 0.0;
            uint32_t count = 0u;
            for ( uint32_t i = 0u; i < 64u; ++i )
            {
                const bool mine = node == fc::kIntentNodeUnbound ? trial.intent_state->intent_class[i] == c : i == node;
                sum += mine ? static_cast<double>( trial.intent_state->activity[i] ) : 0.0;
                count += mine ? 1u : 0u;
            }
            means.push_back( sum / count );
        }
        return means;
    }

    bool is_held( const Tier0RecallTrial& trial ) noexcept { return trial.stn_brake_fired; }
    bool is_held( const IntentPoolRecallTrial& trial ) noexcept { return trial.stn_brake_fired || !trial.bg_speech_disinhibited; }

    ReadoutFcTelemetry reference_telemetry( const std::vector<ReferenceTrial>& list )
    {
        ReadoutFcTelemetry tel {};
        for ( const ReferenceTrial& x : list )
        {
            tel.self_voice_suppressed += x.verdict == Verdict::Muted ? 1u : 0u;
            tel.tie_abstains += x.verdict == Verdict::Tie ? 1u : 0u;
            tel.abstains += ( x.verdict != Verdict::Muted && x.verdict != Verdict::Answer ) ? 1u : 0u;
            if ( x.verdict != Verdict::Answer )
            {
                continue;
            }
            tel.consecutive_same = ( tel.consecutive_same != 0u && tel.last_class == x.winner ) ? tel.consecutive_same + 1u : 1u;
            tel.max_consecutive_same_seen = std::max( tel.max_consecutive_same_seen, tel.consecutive_same );
            tel.last_class = x.winner;
            tel.wins[x.winner] += 1u;
        }
        return tel;
    }

    template <typename Trial>
    RouteRecallMetrics reference_metrics( AvSdrRouteMode mode, const ReadoutFcConfig& cfg, const std::vector<Trial>& trials )
    {
        std::vector<ReferenceTrial> list;
        for ( const Trial& trial : trials )
        {
            list.push_back( judge_reference( cfg, reference_means( cfg, trial ), is_held( trial ), trial.self_voice_active ) );
            list.back().correct = list.back().verdict == Verdict::Answer && list.back().winner == trial.expected_class;
            list.back().sim = trial.sim_time_ms;
            list.back().wall = trial.wall_time_ms;
        }
        const auto count = [&list]( const auto& matches ) {
            return static_cast<uint32_t>( std::count_if( list.begin(), list.end(), matches ) );
        };
        RouteRecallMetrics m {};
        m.route_mode = mode;
        m.total_trials = static_cast<uint32_t>( list.size() );
        m.answered_trials = count( []( const ReferenceTrial& x ) { return x.verdict == Verdict::Answer; } );
        m.correct_trials = count( []( const ReferenceTrial& x ) { return x.correct; } );
        m.incorrect_trials = count( []( const ReferenceTrial& x ) { return x.verdict == Verdict::Answer && !x.correct; } );
        m.tie_abstain_trials = count( []( const ReferenceTrial& x ) { return x.verdict == Verdict::Tie; } );
        m.self_voice_suppressed_trials = count( []( const ReferenceTrial& x ) { return x.verdict == Verdict::Muted; } );
        m.abstain_trials = m.total_trials - m.answered_trials - m.self_voice_suppressed_trials;
        m.telemetry = reference_telemetry( list );
        m.accuracy_on_answered =
            static_cast<float>( static_cast<double>( m.correct_trials ) / std::max( 1.0, static_cast<double>( m.answered_trials ) ) );
        m.coverage = static_cast<float>( static_cast<double>( m.answered_trials ) / static_cast<double>( m.total_trials ) );
        for ( const ReferenceTrial& x : list )
        {
            m.clocks.sim_time_ms += x.sim;
            m.clocks.wall_time_ms += x.wall;
        }
        const bool ran = m.clocks.sim_time_ms > 0.0 && m.clocks.wall_time_ms > 0.0;
        m.clocks.time_scale = ran ? m.clocks.sim_time_ms / m.clocks.wall_time_ms : 0.0;
        m.clocks.valid = true;
        return m;
    }

    struct FuzzTotals
    {
        uint32_t violations { 0u };
        uint32_t accepted { 0u };
        uint32_t refused { 0u };
        uint32_t summaries { 0u };
        std::array<uint64_t, 8u> tier0 {};
        std::array<uint64_t, 8u> pool {};
    };

    template <typename Trial>
    void check_valid_batch( AvSdrRouteMode mode,
                            const ReadoutFcConfig& cfg,
                            const std::vector<Trial>& trials,
                            RouteRecallMetrics& out,
                            std::array<uint64_t, 8u>& sums,
                            FuzzTotals& totals )
    {
        const bool ok = evaluate( mode, cfg, trials, out ).ok() && is_conserved( out ) &&
                        metrics_equal( out, reference_metrics( mode, cfg, trials ) );
        totals.violations += ok ? 0u : 1u;
        const Counters counters = counters_of( out );
        std::transform( sums.begin(), sums.end(), counters.begin(), sums.begin(), std::plus<>() );
    }

    // One defect that is invalid in every batch, in a random trial: both paths refuse it and leave no trace. Damages the
    // batch in place, because the trials of a copy would still point into the original.
    void check_damaged_batch( Batch& batch, uint64_t& rng, FuzzTotals& totals )
    {
        const std::array<double, 5u> bad_times = { kNaN, kInf, -kInf, -1.0, -1e-300 };
        const double bad_time = bad_times[draw( rng, 5u )];
        const std::size_t victim = draw( rng, static_cast<uint32_t>( batch.tier0.size() ) );
        Tier0RecallTrial& tier0 = batch.tier0[victim];
        IntentPoolRecallTrial& pool = batch.pool[victim];
        AvSdrRouteMode mode = kRoutes[draw( rng, 4u )];
        switch ( draw( rng, 8u ) )
        {
            case 0u:
                tier0.expected_class = batch.cfg.num_classes + draw( rng, 1000u );
                pool.expected_class = tier0.expected_class;
                break;
            case 1u:
                tier0.sim_time_ms = bad_time;
                pool.sim_time_ms = bad_time;
                break;
            case 2u:
                tier0.wall_time_ms = bad_time;
                pool.wall_time_ms = bad_time;
                break;
            case 3u:
                batch.activities[victim][draw( rng, 208u )] = kNaNf;
                batch.states[victim].activity[draw( rng, 64u )] = kNaNf;
                break;
            case 4u:
                tier0.t0_activity = nullptr;
                pool.intent_state = nullptr;
                break;
            case 5u:
                mode = static_cast<AvSdrRouteMode>( 4u + draw( rng, 252u ) );
                break;
            case 6u:
                batch.cfg.groups[draw( rng, batch.cfg.num_classes )].clear();
                break;
            default:
                batch.tier0.clear();
                batch.pool.clear();
                break;
        }
        const bool ok = is_rejected( mode, batch.cfg, batch.tier0 ) && is_rejected( mode, batch.cfg, batch.pool );
        totals.violations += ok ? 0u : 1u;
        totals.refused += 1u;
    }

    void check_summary( const RouteMetrics& m, FuzzTotals& totals )
    {
        CrossRouteSummary want { m[0u], m[1u], m[2u], m[3u], {}, 2.0f, 2.0f };
        for ( std::size_t r = 0u; r < m.size(); ++r )
        {
            want.total_clocks.sim_time_ms += m[r].clocks.sim_time_ms;
            want.total_clocks.wall_time_ms += m[r].clocks.wall_time_ms;
            want.min_probe_accuracy = r == 0u ? 2.0f : std::min( want.min_probe_accuracy, m[r].accuracy_on_answered );
            want.min_probe_coverage = r == 0u ? 2.0f : std::min( want.min_probe_coverage, m[r].coverage );
        }
        const bool ran = want.total_clocks.sim_time_ms > 0.0 && want.total_clocks.wall_time_ms > 0.0;
        want.total_clocks.time_scale = ran ? want.total_clocks.sim_time_ms / want.total_clocks.wall_time_ms : 0.0;
        want.total_clocks.valid = true;
        CrossRouteSummary out = sentinel_summary();
        totals.violations += ( summarize( m, out ).ok() && summaries_equal( out, want ) ) ? 0u : 1u;
        totals.summaries += 1u;
    }

    void test_fuzzer( TestRun& t )
    {
        uint64_t rng = 0x5EED0008uLL;
        FuzzTotals totals {};
        RouteMetrics tier0 {};
        RouteMetrics pool {};
        for ( uint32_t i = 0u; i < 24000u; ++i )
        {
            Batch batch = draw_batch( rng );
            if ( draw( rng, 4u ) == 0u )
            {
                check_damaged_batch( batch, rng, totals );
                continue;
            }
            const std::size_t r = totals.accepted % 4u;
            check_valid_batch( kRoutes[r], batch.cfg, batch.tier0, tier0[r], totals.tier0, totals );
            check_valid_batch( kRoutes[r], batch.cfg, batch.pool, pool[r], totals.pool, totals );
            totals.accepted += 1u;
            if ( r == 3u )
            {
                check_summary( tier0, totals );
                check_summary( pool, totals );
            }
        }
        CHECK_EQ( t, totals.violations, 0u );
        // Every side is exercised.
        CHECK( t, totals.refused > 5000u );
        CHECK( t, totals.accepted > 17000u );
        CHECK( t, totals.summaries > 8000u );
        for ( const std::array<uint64_t, 8u>& sums : { totals.tier0, totals.pool } )
        {
            CHECK( t, *std::min_element( sums.begin() + 1, sums.end() ) > 3000u );
            CHECK_EQ( t, sums[2u] + sums[5u] + sums[7u], sums[1u] );
            CHECK_EQ( t, sums[3u] + sums[4u], sums[2u] );
        }
    }

    // Random bit patterns as times: every exponent, sign, NaN and infinity.
    void test_clock_fuzzer( TestRun& t )
    {
        uint64_t rng = 0x5EED0009uLL;
        uint32_t violations = 0u;
        uint32_t accepted = 0u;
        for ( uint32_t i = 0u; i < 20000u; ++i )
        {
            std::array<double, 2u> times {};
            for ( double& time : times )
            {
                const uint64_t bits = next_xorshift64( rng );
                std::memcpy( &time, &bits, sizeof( time ) );
            }
            const auto sane = []( double x ) { return x == 0.0 || ( x > 0.0 && x <= kDoubleMax ); };
            const bool valid = sane( times[0u] ) && sane( times[1u] );
            const double ratio = ( valid && times[0u] > 0.0 && times[1u] > 0.0 ) ? times[0u] / times[1u] : 0.0;
            const bool want_ok = valid && ratio <= kDoubleMax;
            const TwoClocksReport want = want_ok ? TwoClocksReport { times[0u], times[1u], ratio, true } : sentinel_clocks();
            TwoClocksReport out = sentinel_clocks();
            const bool ok = fc::compute_two_clocks( times[0u], times[1u], out ).ok();
            violations += ( ok == want_ok && clocks_equal( out, want ) ) ? 0u : 1u;
            accepted += ok ? 1u : 0u;
        }
        CHECK_EQ( t, violations, 0u );
        CHECK( t, accepted > 3000u && accepted < 17000u );
    }
}  // namespace

void test_training_cross_route_eval( TestRun& t )
{
    test_two_clocks( t );
    test_bundle( t );
    test_bundle_rollback( t );
    test_t0_perfect_recall( t );
    test_t0_mixed_outcomes( t );
    test_bg_is_not_read( t );
    test_t0_defects( t );
    test_intent_recall( t );
    test_intent_defects( t );
    test_summary( t );
    test_summary_defects( t );
    test_full_chain( t );
    test_golden_stream( t );
    test_fuzzer( t );
    test_clock_fuzzer( t );
}
