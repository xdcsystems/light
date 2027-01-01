// SPDX-License-Identifier: MIT
// tests/test_training_cross_route_runner.cpp
// Unit and end-to-end tests of training_harness --eval-cross-route (PR-HARNESS-CROSSROUTE-RUNNER) on a wired Tier-0
// genome: route isolation, unchanged weights, command line exclusions, manifest and gate parsing, files, clocks, locale.

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <ios>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "bion_patch.hpp"
#include "check.hpp"
#include "core/crc32c.hpp"
#include "core/sha256.hpp"
#include "suites.hpp"
#include "training_cross_route_runner.hpp"

namespace
{
    namespace fs = std::filesystem;
    using training::AvSdrBridgeConfig;
    using training::AvSdrClip;
    using training::AvSdrRouteMode;
    using training::CrossRouteLessonBundle;
    using training::CrossRouteManifest;
    using training::CrossRoutePhase;
    using training::CrossRouteReport;
    using training::CrossRouteSummary;
    using training::LessonSlotModality;
    using training::LessonV2SlotMap;
    using training::ReadoutFcConfig;
    using training::RouteRecallMetrics;
    using training::TwoClocksReport;

    constexpr uint32_t kNeurons = 256u;
    constexpr uint32_t kSynapses = 256u;
    constexpr uint32_t kClasses = 3u;
    constexpr uint32_t kSlotsPerClass = 5u;
    constexpr uint32_t kFirstReadout = 150u;
    constexpr double kWeight = 4.0;
    constexpr uint64_t kGeneration = 7u;
    constexpr std::string_view kGatesIni = "[readout_fc]\n"
                                           "min_confidence = 0.5\n"
                                           "min_margin = 0.5\n"
                                           "max_consecutive_same = 0\n"
                                           "reject_on_self_voice = 1\n";

    template <typename T>
    bool same_bytes( const T& a, const T& b ) noexcept
    {
        static_assert( std::is_trivially_copyable_v<T> && std::has_unique_object_representations_v<T> );
        return std::memcmp( &a, &b, sizeof( T ) ) == 0;
    }

    std::string sha_of( std::string_view text )
    {
        return core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( text.data() ), text.size() );
    }

    std::string hex_of( uint64_t value, int digits )
    {
        std::ostringstream os;
        os.imbue( std::locale::classic() );
        os << std::hex << std::setfill( '0' ) << std::setw( digits ) << value;
        return os.str();
    }

    void replace_once( TestRun& t, std::string& text, std::string_view from, std::string_view to )
    {
        const std::size_t pos = text.find( from );
        CHECK( t, pos != std::string::npos );
        if ( pos != std::string::npos )
        {
            text.replace( pos, from.size(), to );
        }
    }

    LessonV2SlotMap make_map( TestRun& t )
    {
        LessonV2SlotMap map {};
        CHECK( t, training::build_lesson_v2_slot_map( 20270101u, 20u, 16u, 16u, map ).ok() );
        return map;
    }

    // Writes one array element of a section; the checksums are renewed by the caller.
    template <typename T>
    void poke( std::vector<uint8_t>& bytes, const bion::HeaderV15& header, bion_patch::Field field, std::size_t index, T value )
    {
        const std::size_t at = header.sections[field.section].offset_bytes + field.offset + ( index * sizeof( T ) );
        std::memcpy( bytes.data() + at, &value, sizeof( T ) );
    }

    struct GenomeSpec
    {
        bool crossed { false };                         // the spatial slots of class 2 excite the readout of class 0
        std::optional<LessonSlotModality> unwired {};  // this modality has no synapses
        uint32_t neurons { kNeurons };
    };

    // Slots 5c .. 5c + 4 of a modality excite both readout neurons of class c, two synapses each. All other weights are 0.
    std::vector<uint8_t> make_genome( TestRun& t, const GenomeSpec& spec = {} )
    {
        biocore::CpuNeonFp64Backend cpu {};
        biocore::BioBackendInitConfig init {};
        init.active_neurons = spec.neurons;
        init.active_compartments = spec.neurons;
        init.active_synapses = kSynapses;
        init.min_axonal_delay_ticks = training::kFusedK;
        std::vector<uint8_t> bytes {};
        CHECK( t, cpu.init( init ).ok() );
        CHECK( t, cpu.export_bion_v15( kGeneration, 0u, bytes ).ok() );
        const bion_patch::Layout layout( bytes );
        const bion::HeaderV15 header = bion_patch::header_of( bytes );
        const auto set_weight = [&bytes, &header, &layout]( std::size_t s, double weight ) {
            poke( bytes, header, layout.w_init(), s, weight );
            poke( bytes, header, layout.w_curr(), s, weight );
            poke( bytes, header, layout.w_late(), s, weight );
        };
        for ( std::size_t s = 0u; s < kSynapses; ++s )
        {
            set_weight( s, 0.0 );
        }
        const LessonV2SlotMap map = make_map( t );
        std::size_t s = 0u;
        for ( const LessonSlotModality modality :
              { LessonSlotModality::VisionV2It, LessonSlotModality::AudioA1, LessonSlotModality::SpatialParAtt } )
        {
            const bool crossed = spec.crossed && modality == LessonSlotModality::SpatialParAtt;
            for ( uint32_t edge = 0u; edge < kClasses * kSlotsPerClass * 4u; ++edge )
            {
                if ( modality == spec.unwired )
                {
                    continue;
                }
                const uint32_t slot = edge / 4u;
                const uint32_t slot_class = slot / kSlotsPerClass;
                const uint32_t target_class = crossed && slot_class == 2u ? 0u : slot_class;
                uint32_t pre = 0u;
                CHECK( t, map.resolve_neuron( modality, slot, pre ) );
                s += s % 5u == 4u ? 1u : 0u;  // every fifth synapse is a D2 one
                poke( bytes, header, layout.syn_pre(), s, static_cast<uint16_t>( pre ) );
                poke( bytes, header, layout.syn_post(), s,
                      static_cast<uint16_t>( kFirstReadout + ( target_class * 2u ) + ( edge % 2u ) ) );
                set_weight( s, kWeight );
                s += 1u;
            }
        }
        CHECK( t, s <= kSynapses );
        bion_patch::refinalize( bytes, header );
        return bytes;
    }

    // unbound: how many of the bits without a slot are set, from bit 255 down.
    light_ai::audio::SdrCode class_code( uint32_t class_id, uint32_t unbound ) noexcept
    {
        light_ai::audio::SdrCode code {};
        code.bits[0u] = uint64_t { ( 1u << kSlotsPerClass ) - 1u } << ( class_id * kSlotsPerClass );
        code.bits[3u] = ~( ~uint64_t { 0u } >> unbound );
        code.active_count = static_cast<uint16_t>( kSlotsPerClass + unbound );
        return code;
    }

    // Two rounds over the classes; the last clip is a contrastive one.
    std::vector<AvSdrClip> make_clips()
    {
        std::vector<AvSdrClip> clips( std::size_t { 2u } * kClasses );
        for ( uint32_t i = 0u; i < clips.size(); ++i )
        {
            AvSdrClip& clip = clips[i];
            clip.clip_id = 100u + i;
            clip.class_id = i % kClasses;
            clip.has_vision = true;
            clip.has_audio = true;
            clip.has_spatial = true;
            clip.vision_sdr = class_code( clip.class_id, 1u );
            clip.audio_sdr = class_code( clip.class_id, 2u );
            clip.spatial_sdr = class_code( clip.class_id, 3u );
        }
        clips.back().trial_kind = training::AvSdrTrialKind::ContrastiveNegative;
        return clips;
    }

    AvSdrBridgeConfig make_bridge( const std::vector<uint8_t>& genome )
    {
        AvSdrBridgeConfig cfg {};
        cfg.header.format = 1u;
        cfg.header.lesson_seq = 1u;
        cfg.header.phase = 2u;
        cfg.header.base_generation = kGeneration;
        const std::string sha = core::sha256_bytes_hex( genome.data(), genome.size() );
        std::copy( sha.begin(), sha.end(), cfg.header.base_sha256.begin() );
        cfg.header.base_crc32c = core::crc32c( genome.data(), genome.size() );
        const std::string crc = hex_of( cfg.header.base_crc32c, 8 );
        std::copy( crc.begin(), crc.end(), cfg.header.base_crc32c_hex.begin() );
        cfg.header.seed = 1u;
        cfg.header.da_abs_q16 = 16384u;  // a reward would be due; the evaluation must not give it
        cfg.header.margin_spikes = 1u;
        cfg.header.stim_ticks = 40u;
        cfg.header.resp_begin = 40u;
        cfg.header.resp_end = 120u;
        cfg.header.trial_ticks = 300u;
        cfg.num_classes = kClasses;
        for ( uint32_t c = 0u; c < kClasses; ++c )
        {
            cfg.readout_groups[c] = { kFirstReadout + ( c * 2u ), kFirstReadout + ( c * 2u ) + 1u };
        }
        cfg.biases = { { 200u, 0.5 } };
        cfg.vision_current_na = 14.0;
        cfg.audio_current_na = 14.0;
        cfg.spatial_current_na = 14.0;
        return cfg;
    }

    ReadoutFcConfig make_gates( TestRun& t )
    {
        ReadoutFcConfig gates {};
        CHECK( t, training::parse_readout_fc_ini( kGatesIni, gates ).ok() );
        return gates;
    }

    CrossRouteLessonBundle make_lessons( TestRun& t, const std::vector<uint8_t>& genome, const std::vector<AvSdrClip>& clips )
    {
        CrossRouteLessonBundle lessons {};
        CHECK( t, light_ai::training::build_cross_route_bundle( make_bridge( genome ), make_map( t ), clips.data(), clips.size(), lessons )
                      .ok() );
        return lessons;
    }

    // answered, correct, incorrect, abstained
    using Outcome = std::array<uint32_t, 4u>;

    bool has_outcome( const RouteRecallMetrics& m, const Outcome& want )
    {
        const Outcome got = { m.answered_trials, m.correct_trials, m.incorrect_trials, m.abstain_trials };
        return m.total_trials == 2u * kClasses && m.self_voice_suppressed_trials == 0u && got == want;
    }

    // By fields: the structures have padding. The wall clock belongs to one run and is left out.
    bool same_recall( const RouteRecallMetrics& a, const RouteRecallMetrics& b ) noexcept
    {
        const auto counters = []( const RouteRecallMetrics& m ) noexcept {
            return std::array<uint32_t, 8u> { static_cast<uint32_t>( m.route_mode ), m.total_trials,       m.answered_trials,
                                              m.correct_trials,                     m.incorrect_trials,   m.abstain_trials,
                                              m.tie_abstain_trials,                 m.self_voice_suppressed_trials };
        };
        return counters( a ) == counters( b ) && a.accuracy_on_answered == b.accuracy_on_answered && a.coverage == b.coverage &&
               same_bytes( a.telemetry, b.telemetry ) && a.clocks.sim_time_ms == b.clocks.sim_time_ms;
    }

    bool same_clocks( const TwoClocksReport& a, const TwoClocksReport& b ) noexcept
    {
        return a.valid == b.valid && a.sim_time_ms == b.sim_time_ms && a.wall_time_ms == b.wall_time_ms && a.time_scale == b.time_scale;
    }

    bool same_summary( const CrossRouteSummary& a, const CrossRouteSummary& b ) noexcept
    {
        return same_recall( a.full_av, b.full_av ) && same_recall( a.audio_probe, b.audio_probe ) &&
               same_recall( a.vision_probe, b.vision_probe ) && same_recall( a.spatial_probe, b.spatial_probe ) &&
               a.min_probe_accuracy == b.min_probe_accuracy && a.min_probe_coverage == b.min_probe_coverage;
    }

    enum class Damage : uint8_t
    {
        None = 0u,
        CurrentWeight = 1u,
        LateWeight = 2u,
        ZeroSign = 3u,
        Membrane = 4u
    };

    // Logs the state of the network around every route and damages it once, at the end of the route it names.
    struct Observer
    {
        Damage damage { Damage::None };
        AvSdrRouteMode mode { AvSdrRouteMode::FullAv };
        std::vector<uint64_t> loaded {};
        std::vector<uint64_t> finished {};
        double eligibility { 0.0 };  // traces of plasticity at the ends of the routes
        bool fresh_curator { true };
    };

    void observe( biocore::CpuNeonFp64Backend& backend, AvSdrRouteMode mode, CrossRoutePhase phase, void* ctx ) noexcept
    {
        auto& observer = *static_cast<Observer*>( ctx );
        const bool loaded = phase == CrossRoutePhase::Loaded;
        ( loaded ? observer.loaded : observer.finished ).push_back( backend.compute_state_digest().fnv1a_64 );
        // An import keeps the curator settings of the backend it replaces; only a reset() brings the defaults back.
        biocore::CuratorVoiceConfig curator {};
        const bool fresh = backend.curator().config().min_voice_energy == curator.min_voice_energy;
        observer.fresh_curator = observer.fresh_curator && ( !loaded || fresh );
        if ( !loaded )
        {
            const std::vector<double>& traces = backend.e_ij_view();
            observer.eligibility = std::accumulate( traces.begin(), traces.end(), observer.eligibility,
                                                    []( double sum, double trace ) { return sum + std::fabs( trace ); } );
            curator.min_voice_energy *= 2.0;
            backend.curator() = biocore::CuratorVoice( curator );
        }
        if ( loaded && observer.damage == Damage::Membrane )
        {
            backend.debug_set_vm( 0u, std::numeric_limits<double>::quiet_NaN() );
        }
        if ( loaded || mode != observer.mode )
        {
            return;
        }
        const double weight = backend.synapse_weight( 0u );
        switch ( observer.damage )
        {
            case Damage::None:
            case Damage::Membrane:
                break;
            case Damage::CurrentWeight:
                backend.debug_set_synapse_weight_raw( 0u, weight + 1.0e-12 );
                break;
            case Damage::LateWeight:
                backend.debug_set_synapse( 0u, weight + 1.0e-12, 0u );
                backend.debug_set_synapse_weight_raw( 0u, weight );
                break;
            case Damage::ZeroSign:
                backend.debug_set_synapse_weight_raw( kSynapses - 1u, -0.0 );
                break;
        }
    }

    bool all_equal( const std::vector<uint64_t>& values )
    {
        return std::adjacent_find( values.begin(), values.end(), std::not_equal_to<>() ) == values.end();
    }

    void test_end_to_end( TestRun& t )
    {
        const std::vector<uint8_t> genome = make_genome( t, { true, {}, kNeurons } );
        const CrossRouteLessonBundle lessons = make_lessons( t, genome, make_clips() );
        const ReadoutFcConfig gates = make_gates( t );
        Observer log {};
        CrossRouteReport report {};
        const Status st = training::run_cross_route_eval( lessons, gates, genome, report, { &observe, &log } );
        CHECK_STR_EQ( t, std::string( st.what() ), std::string( "ok" ) );
        const CrossRouteSummary& sum = report.summary;
        CHECK( t, has_outcome( sum.audio_probe, { 6u, 6u, 0u, 0u } ) );
        CHECK( t, has_outcome( sum.vision_probe, { 6u, 6u, 0u, 0u } ) );
        // The crossed spatial slots answer class 0 for class 2. In the full route they make it a tie.
        CHECK( t, has_outcome( sum.spatial_probe, { 6u, 4u, 2u, 0u } ) );
        CHECK( t, has_outcome( sum.full_av, { 4u, 4u, 0u, 2u } ) );
        CHECK_EQ( t, sum.full_av.tie_abstain_trials, 2u );
        CHECK_EQ( t, sum.min_probe_accuracy, static_cast<float>( 4.0 / 6.0 ) );

        // The network starts every route from the same state and leaves it.
        CHECK_EQ( t, log.loaded.size(), std::size_t { 4u } );
        CHECK_EQ( t, log.finished.size(), std::size_t { 4u } );
        CHECK( t, all_equal( log.loaded ) );
        CHECK( t, !all_equal( log.finished ) );
        CHECK( t, std::find( log.finished.begin(), log.finished.end(), log.loaded.front() ) == log.finished.end() );
        CHECK( t, log.fresh_curator );
        CHECK_EQ( t, log.eligibility, 0.0 );

        CHECK_EQ( t, report.genome_sha256, core::sha256_bytes_hex( genome.data(), genome.size() ) );
        CHECK_EQ( t, report.genome_generation, kGeneration );
        CHECK_EQ( t, report.num_classes, kClasses );
        CHECK_EQ( t, report.stats[0u].contrastive_trials, 1u );
        CHECK_EQ( t, report.stats[0u].unbound_slot_skips, 36u );
        CHECK_EQ( t, report.stats[1u].unbound_slot_skips, 12u );
        CHECK_EQ( t, report.stats[2u].unbound_slot_skips, 6u );
        CHECK_EQ( t, report.stats[3u].unbound_slot_skips, 18u );
        // Recall counts an abstention as a miss, the accuracy on the answered trials does not.
        CHECK( t, training::format_cross_route_report_json( report )
                          .find( R"("accuracy_on_answered": 1.000000, "accuracy_on_answered_ci95": [0.510109, 1.000000], )"
                                 R"("recall": 0.666667, "recall_ci95": [0.299993, 0.903229])" ) != std::string::npos );

        // The summary is what cross_route_eval.hpp makes of its own four parts.
        CrossRouteSummary again {};
        const Status again_st = light_ai::training::summarize_cross_route_recall( sum.full_av, sum.audio_probe, sum.vision_probe,
                                                                                  sum.spatial_probe, again );
        CHECK( t, again_st.ok() );
        CHECK( t, same_summary( again, sum ) );
        CHECK( t, same_clocks( again.total_clocks, sum.total_clocks ) );

        CrossRouteReport second {};
        Observer second_log {};
        CHECK( t, training::run_cross_route_eval( lessons, gates, genome, second, { &observe, &second_log } ).ok() );
        CHECK( t, second_log.finished == log.finished );
        CHECK( t, same_summary( second.summary, sum ) );
        CHECK_EQ( t, second.weights_sha256, report.weights_sha256 );
    }

    // One lesson in all four places: whatever a route left behind would show in the next one.
    void test_route_isolation( TestRun& t )
    {
        const std::vector<uint8_t> genome = make_genome( t );
        CrossRouteLessonBundle lessons = make_lessons( t, genome, make_clips() );
        lessons.audio_probe = lessons.full_av;
        lessons.vision_probe = lessons.full_av;
        lessons.spatial_probe = lessons.full_av;
        Observer log {};
        CrossRouteReport report {};
        CHECK( t, training::run_cross_route_eval( lessons, make_gates( t ), genome, report, { &observe, &log } ).ok() );
        CHECK_EQ( t, log.finished.size(), std::size_t { 4u } );
        CHECK( t, all_equal( log.loaded ) );
        CHECK( t, all_equal( log.finished ) );
        CHECK( t, has_outcome( report.summary.full_av, { 6u, 6u, 0u, 0u } ) );
        CHECK( t, has_outcome( report.summary.spatial_probe, { 6u, 6u, 0u, 0u } ) );
    }

    void test_weight_mutation( TestRun& t )
    {
        const std::vector<uint8_t> genome = make_genome( t );
        const CrossRouteLessonBundle lessons = make_lessons( t, genome, make_clips() );
        const ReadoutFcConfig gates = make_gates( t );
        const std::array<std::pair<AvSdrRouteMode, Damage>, 3u> plans = { { { AvSdrRouteMode::FullAv, Damage::CurrentWeight },
                                                                            { AvSdrRouteMode::AudioOnlyProbe, Damage::LateWeight },
                                                                            { AvSdrRouteMode::SpatialOnlyProbe, Damage::ZeroSign } } };
        for ( const auto& plan : plans )
        {
            Observer observer {};
            observer.damage = plan.second;
            observer.mode = plan.first;
            CrossRouteReport report {};
            report.genome_sha256 = "untouched";
            const Status st = training::run_cross_route_eval( lessons, gates, genome, report, { &observe, &observer } );
            CHECK_EQ( t, st.code(), Errc::Failed );
            CHECK_STR_EQ( t, std::string( st.what() ), std::string( "weights changed in a read-only evaluation" ) );
            CHECK_EQ( t, observer.finished.size(), static_cast<std::size_t>( plan.first ) + 1u );  // the later routes do not run
            CHECK_EQ( t, report.genome_sha256, std::string( "untouched" ) );
            CHECK_EQ( t, report.summary.full_av.total_trials, 0u );
        }
    }

    void test_run_refusals( TestRun& t )
    {
        const std::vector<uint8_t> genome = make_genome( t );
        const CrossRouteLessonBundle lessons = make_lessons( t, genome, make_clips() );
        const ReadoutFcConfig gates = make_gates( t );
        CrossRouteReport report {};
        report.genome_sha256 = "untouched";

        std::vector<uint8_t> damaged = genome;
        damaged[damaged.size() / 2u] ^= 1u;
        CHECK_EQ( t, training::run_cross_route_eval( lessons, gates, damaged, report ).code(), Errc::Invalid );
        // A damaged file whose own SHA-256 is in the lesson: the checksums inside the .bion are left to refuse it.
        const CrossRouteLessonBundle damaged_lessons = make_lessons( t, damaged, make_clips() );
        CHECK_EQ( t, training::run_cross_route_eval( damaged_lessons, gates, damaged, report ).code(), Errc::Invalid );
        CHECK_EQ( t, training::run_cross_route_eval( lessons, gates, {}, report ).code(), Errc::Invalid );

        ReadoutFcConfig low = gates;
        low.min_confidence = 0.333f;
        CHECK_EQ( t, training::run_cross_route_eval( lessons, low, genome, report ).code(), Errc::Invalid );

        // Every neuron of the lesson exists in it, but it is smaller than Tier-0.
        const std::vector<uint8_t> small = make_genome( t, { false, {}, 240u } );
        CHECK_EQ( t, training::run_cross_route_eval( make_lessons( t, small, make_clips() ), gates, small, report ).code(), Errc::Invalid );

        CrossRouteLessonBundle outside = lessons;
        outside.vision_probe.trials.front().pattern_id = 999u;
        CHECK_EQ( t, training::run_cross_route_eval( outside, gates, genome, report ).code(), Errc::Invalid );

        Observer observer {};
        observer.damage = Damage::Membrane;
        const Status blown = training::run_cross_route_eval( lessons, gates, genome, report, { &observe, &observer } );
        CHECK_EQ( t, blown.code(), Errc::Failed );
        CHECK_EQ( t, report.genome_sha256, std::string( "untouched" ) );
    }

    // A probe without a path to the readout is a result; a full route without one is an error.
    void test_wiring( TestRun& t )
    {
        const ReadoutFcConfig gates = make_gates( t );
        const Outcome silent = { 0u, 0u, 0u, 6u };
        const Outcome right = { 6u, 6u, 0u, 0u };
        for ( const LessonSlotModality unwired :
              { LessonSlotModality::VisionV2It, LessonSlotModality::AudioA1, LessonSlotModality::SpatialParAtt } )
        {
            const std::vector<uint8_t> genome = make_genome( t, { false, unwired, kNeurons } );
            CrossRouteLessonBundle lessons = make_lessons( t, genome, make_clips() );
            CrossRouteReport report {};
            CHECK( t, training::run_cross_route_eval( lessons, gates, genome, report ).ok() );
            const CrossRouteSummary& sum = report.summary;
            CHECK( t, has_outcome( sum.vision_probe, unwired == LessonSlotModality::VisionV2It ? silent : right ) );
            CHECK( t, has_outcome( sum.audio_probe, unwired == LessonSlotModality::AudioA1 ? silent : right ) );
            CHECK( t, has_outcome( sum.spatial_probe, unwired == LessonSlotModality::SpatialParAtt ? silent : right ) );
            CHECK_EQ( t, sum.min_probe_coverage, 0.0f );
            if ( unwired == LessonSlotModality::SpatialParAtt )
            {
                lessons.full_av = lessons.spatial_probe;
                CHECK_EQ( t, training::run_cross_route_eval( lessons, gates, genome, report ).code(), Errc::Invalid );
            }
        }
    }

    // The full route answers within ticks 40 .. 59 of a trial and a probe within 60 .. 79: each window sees its own.
    void test_response_window( TestRun& t )
    {
        const std::vector<uint8_t> genome = make_genome( t );
        const ReadoutFcConfig gates = make_gates( t );
        const Outcome silent = { 0u, 0u, 0u, 6u };
        const Outcome right = { 6u, 6u, 0u, 0u };
        for ( const bool early : { true, false } )
        {
            AvSdrBridgeConfig bridge = make_bridge( genome );
            bridge.header.resp_begin = early ? 40u : 60u;
            bridge.header.resp_end = early ? 60u : 120u;
            const std::vector<AvSdrClip> clips = make_clips();
            CrossRouteLessonBundle lessons {};
            CHECK( t, light_ai::training::build_cross_route_bundle( bridge, make_map( t ), clips.data(), clips.size(), lessons ).ok() );
            CrossRouteReport report {};
            CHECK( t, training::run_cross_route_eval( lessons, gates, genome, report ).ok() );
            CHECK( t, has_outcome( report.summary.full_av, early ? right : silent ) );
            CHECK( t, has_outcome( report.summary.audio_probe, early ? silent : right ) );
        }
    }

    bool parses( const std::vector<const char*>& args, training::TrainingCliArgs& out )
    {
        std::vector<const char*> argv = { "training_harness" };
        argv.insert( argv.end(), args.begin(), args.end() );
        return training::parse_training_cli( static_cast<int>( argv.size() ), argv.data(), out );
    }

    // main() turns a false into the usage text and exit code 2.
    void test_cli_exclusions( TestRun& t )
    {
        const std::vector<const char*> eval = { "--eval-cross-route", "m.txt", "--readout-fc-config", "r.ini" };
        training::TrainingCliArgs cli {};
        CHECK( t, parses( eval, cli ) );
        CHECK_EQ( t, cli.eval_cross_route_path, std::string( "m.txt" ) );
        CHECK_EQ( t, cli.readout_fc_config_path, std::string( "r.ini" ) );

        const std::string sha( 64u, 'a' );
        const std::vector<std::vector<const char*>> foreign = {
            { "--promote", "c.bion" },
            { "--promote", "c.bion", "--expected-sha256", sha.c_str(), "--slot-dir", "s" },
            { "--expected-sha256", sha.c_str() },
            { "--slot-dir", "s" },
            { "--quarantine-slots", "q" },
            { "--session-card", "c" },
            { "--emmc-backup-dir", "e" },
            { "--allow-fresh-slots" },
            { "--check-lesson", "l.txt" },
            { "--measure-rss-a1" },
            { "--measure-rss-b1d" },
            { "--rss-profile", "a1" },
            { "--trace-format", "none" },
            { "--trainable-synapses", "5" },
            { "--config", "c.ini" },
            { "--config", "c.ini", "--input", "g.bion" },
            { "--input", "g.bion" },
            { "--base-card", "c" },
            { "--candidate-dir", "d" },
            { "--lesson", "l.txt" },
            { "--mode", "eval" },
            { "--base-crc32c", "00000000" },
            { "--base-sha256", sha.c_str() },
            { "--audit-log", "a" },
            { "--guard-shm", "g" },
            { "--telemetry-shm", "none" },
            { "--target-ticks", "10" },
        };
        for ( const std::vector<const char*>& extra : foreign )
        {
            std::vector<const char*> before = extra;
            before.insert( before.end(), eval.begin(), eval.end() );
            std::vector<const char*> after = eval;
            after.insert( after.end(), extra.begin(), extra.end() );
            training::TrainingCliArgs first {};
            training::TrainingCliArgs last {};
            CHECK( t, !parses( before, first ) );
            CHECK( t, !parses( after, last ) );
        }

        // Each of the two needs the other, and the gates file belongs to no other mode.
        const std::vector<std::vector<const char*>> incomplete = {
            { "--eval-cross-route", "m.txt" },
            { "--readout-fc-config", "r.ini" },
            { "--eval-cross-route" },
            { "--eval-cross-route", "m.txt", "--readout-fc-config" },
            { "--eval-cross-route", "", "--readout-fc-config", "r.ini" },
            { "--eval-cross-route", "m.txt", "--readout-fc-config", "" },
            { "--readout-fc-config", "r.ini", "--check-lesson", "l.txt" },
            { "--readout-fc-config", "r.ini", "--measure-rss-a1" },
            { "--readout-fc-config", "r.ini", "--config", "c.ini", "--input", "g.bion" },
            { "--readout-fc-config", "r.ini", "--promote", "c.bion", "--expected-sha256", sha.c_str(), "--slot-dir", "s" },
        };
        for ( const std::vector<const char*>& args : incomplete )
        {
            training::TrainingCliArgs rejected {};
            CHECK( t, !parses( args, rejected ) );
        }
        // The other modes still parse without the new flags.
        for ( const std::vector<const char*>& args :
              { foreign[1u], foreign[8u], foreign[9u], foreign[10u], foreign[15u] } )
        {
            training::TrainingCliArgs accepted {};
            CHECK( t, parses( args, accepted ) );
        }
    }

    void test_gate_ini( TestRun& t )
    {
        ReadoutFcConfig gates = make_gates( t );
        CHECK_EQ( t, gates.min_confidence, 0.5f );
        CHECK_EQ( t, gates.min_margin, 0.5f );
        CHECK_EQ( t, gates.max_consecutive_same, 0u );
        CHECK( t, gates.reject_on_self_voice );
        const std::vector<std::pair<std::string, std::string>> edits = {
            { "[readout_fc]\n", "" },
            { "[readout_fc]", "[readout]" },
            { "min_margin = 0.5\n", "" },
            { "min_margin = 0.5\n", "min_margin = 0.5\nmin_margin = 0.5\n" },
            { "min_margin", "margin" },
            { "= 1\n", "= 1\nextra = 1\n" },
            { "= 1\n", "= 1\n[other]\n" },
            { "= 1\n", "= 2\n" },
            { "= 1\n", "= true\n" },
            { "= 1\n", "= 1\nbroken line\n" },
            { "min_confidence = 0.5", "min_confidence = -0.5" },
            { "min_confidence = 0.5", "min_confidence = nan" },
            { "min_confidence = 0.5", "min_confidence = 0,5" },
            { "min_confidence = 0.5", "min_confidence = 5e-1" },
            { "min_confidence = 0.5", "min_confidence =" },
            { "min_margin = 0.5", "min_margin = inf" },
            { "max_consecutive_same = 0", "max_consecutive_same = -1" },
            { "max_consecutive_same = 0", "max_consecutive_same = 4294967296" },
            { "= 1\n", "= 1\n\x01" },
            { "= 1\n", "= 1\n; \xC3\xA9\n" },
        };
        for ( const auto& edit : edits )
        {
            std::string text( kGatesIni );
            replace_once( t, text, edit.first, edit.second );
            ReadoutFcConfig out {};
            out.min_margin = 77.0f;
            CHECK_EQ( t, training::parse_readout_fc_ini( text, out ).code(), Errc::Invalid );
            CHECK_EQ( t, out.min_margin, 77.0f );
        }
        CHECK( t, !training::parse_readout_fc_ini( "", gates ).ok() );
    }

    // The nine digits nearest to 1 / n pass for every class count, the last digit less by ten units does not.
    void test_confidence_floor( TestRun& t )
    {
        constexpr std::array<double, 7u> chance = { 0.5, 0.333333333, 0.25, 0.2, 0.166666667, 0.142857143, 0.125 };
        for ( uint32_t n = 2u; n <= training::kMaxClasses; ++n )
        {
            training::Lesson lesson {};
            lesson.num_classes = n;
            for ( uint32_t c = 0u; c < n; ++c )
            {
                lesson.readout_groups[c] = { kFirstReadout + c };
            }
            ReadoutFcConfig gates {};
            ReadoutFcConfig out {};
            gates.min_confidence = static_cast<float>( chance[n - 2u] );
            CHECK( t, training::build_cross_route_readout( lesson, gates, out ).ok() );
            CHECK_EQ( t, out.num_classes, n );
            gates.min_confidence = std::nextafter( gates.min_confidence, 0.0f );
            out.num_classes = 77u;
            CHECK_EQ( t, training::build_cross_route_readout( lesson, gates, out ).code(), Errc::Invalid );
            CHECK_EQ( t, out.num_classes, 77u );
            gates.min_confidence = 1.5f;
            CHECK_EQ( t, training::build_cross_route_readout( lesson, gates, out ).code(), Errc::Invalid );
        }
    }

    std::string sdr_hex( const light_ai::audio::SdrCode& code )
    {
        std::string hex;
        for ( const uint64_t word : code.bits )
        {
            hex += hex_of( word, 16 );
        }
        return hex;
    }

    // The manifest without its E record.
    std::string manifest_body( const std::vector<uint8_t>& genome, const std::string& map_text )
    {
        const AvSdrBridgeConfig cfg = make_bridge( genome );
        const training::LessonHeader& h = cfg.header;
        std::ostringstream os;
        os.imbue( std::locale::classic() );
        os << "X,version,1\nX,genome,genome.bion\nX,slot_map,map.txt," << sha_of( map_text ) << "\n"
           << "I,v2_it,14\nI,a1_aud,14.0\nI,par_att,14\n"
           << "H,format,1\nH,lesson_seq,1\nH,phase,2\nH,base_generation,7\nH,base_sha256," << h.base_sha256.data() << "\nH,base_crc32c,"
           << h.base_crc32c_hex.data() << "\nH,seed,1\nH,da_abs_q16,16384\nH,margin_spikes,1\nH,stim_ticks," << h.stim_ticks
           << "\nH,resp_begin," << h.resp_begin << "\nH,resp_end," << h.resp_end << "\nH,trial_ticks," << h.trial_ticks << "\n";
        for ( uint32_t c = 0u; c < kClasses; ++c )
        {
            os << "R," << c << "," << cfg.readout_groups[c][0u] << "\nR," << c << "," << cfg.readout_groups[c][1u] << "\n";
        }
        os << "B,200,0.5\n";
        for ( const AvSdrClip& clip : make_clips() )
        {
            const bool positive = clip.trial_kind == training::AvSdrTrialKind::Positive;
            os << "C," << clip.clip_id << "," << clip.class_id << "," << ( positive ? "positive" : "contrastive" ) << "\n"
               << "D,v2_it," << sdr_hex( clip.vision_sdr ) << "\nD,a1_aud," << sdr_hex( clip.audio_sdr ) << "\nD,par_att,"
               << sdr_hex( clip.spatial_sdr ) << "\n";
        }
        return os.str();
    }

    std::string with_end( const std::string& body )
    {
        const auto records = std::count( body.begin(), body.end(), '\n' );
        return body + "E," + std::to_string( records ) + "," + hex_of( core::crc32c( body.data(), body.size() ), 8 ) + "\n";
    }

    void test_manifest( TestRun& t )
    {
        const std::vector<uint8_t> genome = make_genome( t );
        std::string map_text;
        CHECK( t, training::format_lesson_v2_slot_map( make_map( t ), map_text ).ok() );
        const std::string body = manifest_body( genome, map_text );

        // The manifest gives exactly the lessons of the structures it was written from.
        CrossRouteManifest manifest {};
        CHECK( t, training::parse_cross_route_manifest( with_end( body ), manifest ).ok() );
        CHECK_EQ( t, manifest.genome_path, std::string( "genome.bion" ) );
        CHECK_EQ( t, manifest.slot_map_path, std::string( "map.txt" ) );
        CHECK_EQ( t, manifest.slot_map_sha256, sha_of( map_text ) );
        CHECK_EQ( t, manifest.clips.size(), make_clips().size() );
        CHECK_EQ( t, manifest.clips.front().clip_id, 100u );
        CHECK_EQ( t, manifest.clips.front().vision_sdr.active_count, make_clips().front().vision_sdr.active_count );
        CHECK( t, manifest.clips.back().trial_kind == training::AvSdrTrialKind::ContrastiveNegative );
        const CrossRouteLessonBundle want = make_lessons( t, genome, make_clips() );
        CrossRouteLessonBundle got {};
        const Status got_st = light_ai::training::build_cross_route_bundle( manifest.bridge, make_map( t ), manifest.clips.data(),
                                                                            manifest.clips.size(), got );
        CHECK( t, got_st.ok() );
        CHECK_EQ( t, got.full_av.crc32c, want.full_av.crc32c );
        CHECK_EQ( t, got.audio_probe.crc32c, want.audio_probe.crc32c );
        CHECK_EQ( t, got.vision_probe.crc32c, want.vision_probe.crc32c );
        CHECK_EQ( t, got.spatial_probe.crc32c, want.spatial_probe.crc32c );
        CHECK_EQ( t, got.full_stats.contrastive_trials, 1u );

        // One current per modality, each in its own field.
        std::string currents = body;
        replace_once( t, currents, "I,v2_it,14\nI,a1_aud,14.0\nI,par_att,14\n", "I,v2_it,1.5\nI,a1_aud,2.5\nI,par_att,3.5\n" );
        CHECK( t, training::parse_cross_route_manifest( with_end( currents ), manifest ).ok() );
        CHECK_EQ( t, manifest.bridge.vision_current_na, 1.5 );
        CHECK_EQ( t, manifest.bridge.audio_current_na, 2.5 );
        CHECK_EQ( t, manifest.bridge.spatial_current_na, 3.5 );

        const std::string sha_field = "," + sha_of( map_text );
        const std::string hex = sdr_hex( make_clips().front().audio_sdr );
        std::string upper = hex;
        std::replace( upper.begin(), upper.end(), 'f', 'F' );
        const std::vector<std::pair<std::string, std::string>> edits = {
            { "X,version,1\n", "" },
            { "X,version,1", "X,version,2" },
            { "X,genome,genome.bion\n", "" },
            { "X,genome,genome.bion", "X,genome," },
            { "X,slot_map,map.txt", "X,slot_map," },
            { sha_field, "" },
            { sha_field, "," + std::string( 64u, 'A' ) },
            { "I,a1_aud,14.0\n", "" },
            { "I,v2_it,14\nI,a1_aud,14.0\n", "I,a1_aud,14.0\nI,v2_it,14\n" },
            { "I,par_att,14", "I,par_att,-1" },
            { "H,seed,1\n", "" },
            { "H,phase,2", "H,phase,3" },
            { "H,resp_end,120", "H,resp_end,125" },
            { "R,0,150\n", "R,7,150\n" },
            { "R,1,152\n", "R,1,150\n" },
            { "B,200,0.5\n", "B,200,0.5\nR,2,160\n" },
            { "B,200,0.5\n", "B,200,8\n" },
            { "B,200,0.5\n", "B,200,0.5\nP,0,1,1\n" },
            { "B,200,0.5\n", "B,200,0.5\nD,v2_it," + hex + "\n" },
            { "C,101,1,positive\n", "B,201,0.5\nC,101,1,positive\n" },
            { "C,101,1,positive", "C,101,1,negative" },
            { "C,101,1,positive", "C,101,1" },
            { "C,101,1,positive", "C,101,x,positive" },
            { "D,a1_aud," + hex, "D,a1_aud," + hex + "\nD,a1_aud," + hex },
            { "D,a1_aud," + hex, "D,a1_aud," + hex.substr( 1u ) },
            { "D,a1_aud," + hex, "D,a1_aud,g" + hex.substr( 1u ) },
            { "D,a1_aud," + hex, "D,a1_aud," + upper },
            { "D,a1_aud," + hex, "D,a1_aud" },
            { "D,a1_aud," + hex, "D,a2_aud," + hex },
            { "B,200,0.5\n", "B,200,0.5\n\n" },
            { "H,format,1\n", "C,1,0,positive\nH,format,1\n" },
            { "X,genome,genome.bion", "X,genome,genome bion" },
            { "B,200,0.5\n", "B,200, 0.5\n" },
            { "B,200,0.5\n", "# note\nB,200,0.5\n" },
        };
        CrossRouteManifest untouched {};
        untouched.genome_path = "untouched";
        for ( const auto& edit : edits )
        {
            std::string text = body;
            replace_once( t, text, edit.first, edit.second );
            CHECK_EQ( t, training::parse_cross_route_manifest( with_end( text ), untouched ).code(), Errc::Invalid );
        }
        const std::string whole = with_end( body );
        std::string flipped = whole;
        replace_once( t, flipped, "C,101,1,", "C,101,2," );
        const std::size_t clips_at = body.find( "C,100," );
        for ( const std::string& text : { std::string(), body, whole + "X,version,1\n", whole.substr( 0u, whole.size() - 1u ), flipped,
                                          with_end( body.substr( 0u, clips_at ) ), body + "E,1,00000000\n" } )
        {
            CHECK_EQ( t, training::parse_cross_route_manifest( text, untouched ).code(), Errc::Invalid );
        }
        CHECK_EQ( t, untouched.genome_path, std::string( "untouched" ) );
        CHECK( t, untouched.clips.empty() );
    }

    class TempDir
    {
    public:
        TempDir() : path_( fs::temp_directory_path() / ( "light_ai_cross_route_" + std::to_string( ::getpid() ) ) )
        {
            std::error_code ec;
            fs::remove_all( path_, ec );
            fs::create_directories( path_, ec );
        }
        ~TempDir()
        {
            std::error_code ec;
            fs::remove_all( path_, ec );
        }
        TempDir( const TempDir& ) = delete;
        TempDir& operator=( const TempDir& ) = delete;

        void write( const std::string& name, std::string_view bytes ) const
        {
            std::ofstream os( path_ / name, std::ios::binary | std::ios::trunc );
            os.write( bytes.data(), static_cast<std::streamsize>( bytes.size() ) );
        }
        std::string file( const std::string& name ) const { return ( path_ / name ).string(); }

        // Name -> contents of every file.
        std::map<std::string, std::string> snapshot() const
        {
            std::map<std::string, std::string> files;
            for ( const fs::directory_entry& entry : fs::directory_iterator( path_ ) )
            {
                std::ifstream is( entry.path(), std::ios::binary );
                files[entry.path().filename().string()] =
                    std::string( std::istreambuf_iterator<char>( is ), std::istreambuf_iterator<char>() );
            }
            return files;
        }

    private:
        fs::path path_;
    };

    struct CliRun
    {
        int code { -1 };
        std::string out {};
        std::string err {};
    };

    CliRun run_cli( const TempDir& dir, const std::string& manifest, const std::string& gates )
    {
        training::TrainingCliArgs cli {};
        cli.eval_cross_route_path = dir.file( manifest );
        cli.readout_fc_config_path = dir.file( gates );
        std::ostringstream os;
        std::ostringstream err;
        CliRun run {};
        run.code = training::run_eval_cross_route( cli, os, err );
        run.out = os.str();
        run.err = err.str();
        return run;
    }

    void test_files( TestRun& t )
    {
        const TempDir dir;
        const std::vector<uint8_t> genome = make_genome( t );
        std::string map_text;
        CHECK( t, training::format_lesson_v2_slot_map( make_map( t ), map_text ).ok() );
        const std::string body = manifest_body( genome, map_text );
        dir.write( "genome.bion", { reinterpret_cast<const char*>( genome.data() ), genome.size() } );
        dir.write( "map.txt", map_text );
        dir.write( "manifest.txt", with_end( body ) );
        dir.write( "readout.ini", kGatesIni );
        dir.write( "slot_A.bion", "slot A" );
        dir.write( "slot_B.bion", "slot B" );

        const auto before = dir.snapshot();
        const CliRun good = run_cli( dir, "manifest.txt", "readout.ini" );
        CHECK_EQ( t, good.code, 0 );
        CHECK_STR_EQ( t, good.err, std::string() );
        CHECK( t, good.out.find( R"("schema": "cross_route_eval_v1")" ) != std::string::npos );
        CHECK( t, good.out.find( R"("route": "spatial_probe", "trials": 6, "contrastive": 1, "answered": 6, "correct": 6)" ) !=
                      std::string::npos );
        CHECK( t, dir.snapshot() == before );  // no file written, renamed or added, slots included

        std::string other_sha = body;
        replace_once( t, other_sha, make_bridge( genome ).header.base_sha256.data(), std::string( 64u, '0' ) );
        dir.write( "other_sha.txt", with_end( other_sha ) );
        std::string other_crc = body;
        replace_once( t, other_crc, make_bridge( genome ).header.base_crc32c_hex.data(), "00000000" );
        dir.write( "other_crc.txt", with_end( other_crc ) );
        std::string other_map = body;
        replace_once( t, other_map, sha_of( map_text ), std::string( 64u, '0' ) );
        dir.write( "other_map.txt", with_end( other_map ) );
        std::string bad_map = body;
        replace_once( t, bad_map, "map.txt," + sha_of( map_text ), "broken_map.txt," + sha_of( "M,v2_it,0,24\n" ) );
        dir.write( "bad_map.txt", with_end( bad_map ) );
        dir.write( "broken_map.txt", "M,v2_it,0,24\n" );
        const AvSdrClip clip = make_clips()[1u];
        const std::array<std::pair<std::string, std::string>, 3u> sdrs = { { { "v2_it", sdr_hex( clip.vision_sdr ) },
                                                                             { "a1_aud", sdr_hex( clip.audio_sdr ) },
                                                                             { "par_att", sdr_hex( clip.spatial_sdr ) } } };
        for ( const auto& [code, hex] : sdrs )
        {
            const std::string head = "D," + code + ",";
            const std::string record = head + hex + "\n";
            std::string missing = body;
            replace_once( t, missing, record, "" );
            dir.write( "missing_" + code, with_end( missing ) );
            std::string empty = body;
            replace_once( t, empty, record, head + std::string( 64u, '0' ) + "\n" );
            dir.write( "empty_" + code, with_end( empty ) );
        }
        std::string no_file = body;
        replace_once( t, no_file, "genome.bion", "absent.bion" );
        dir.write( "no_genome.txt", with_end( no_file ) );
        std::string low( kGatesIni );
        replace_once( t, low, "min_confidence = 0.5", "min_confidence = 0.333" );
        dir.write( "low.ini", low );
        dir.write( "bad.ini", "[readout_fc]\n" );

        const auto all = dir.snapshot();
        const std::vector<std::pair<std::string, std::string>> refused = {
            { "other_sha.txt", "readout.ini" },  { "other_crc.txt", "readout.ini" },  { "other_map.txt", "readout.ini" },
            { "bad_map.txt", "readout.ini" },    { "missing_v2_it", "readout.ini" },  { "missing_a1_aud", "readout.ini" },
            { "missing_par_att", "readout.ini" }, { "empty_v2_it", "readout.ini" },   { "empty_a1_aud", "readout.ini" },
            { "empty_par_att", "readout.ini" },  { "no_genome.txt", "readout.ini" },  { "absent.txt", "readout.ini" },
            { "map.txt", "readout.ini" },        { "manifest.txt", "absent.ini" },    { "manifest.txt", "bad.ini" },
            { "manifest.txt", "low.ini" },
        };
        for ( const auto& files : refused )
        {
            const CliRun run = run_cli( dir, files.first, files.second );
            CHECK_EQ( t, run.code, 1 );
            CHECK( t, run.out.empty() );
            CHECK( t, run.err.rfind( "training_harness: cross-route ", 0u ) == 0u && run.err.back() == '\n' );
        }
        CHECK( t, dir.snapshot() == all );
        LessonV2SlotMap unused {};
        const Status map_st = training::parse_lesson_v2_slot_map( "M,v2_it,0,24\n", unused );
        CHECK_EQ( t, run_cli( dir, "bad_map.txt", "readout.ini" ).err,
                  "training_harness: cross-route input error: " + std::string( map_st.what() ) + "\n" );

        // An absolute path in the manifest does not start at its directory.
        std::string absolute = body;
        replace_once( t, absolute, "genome.bion", dir.file( "genome.bion" ) );
        fs::create_directories( dir.file( "sub" ) );
        replace_once( t, absolute, "map.txt", "../map.txt" );
        dir.write( "sub/manifest.txt", with_end( absolute ) );
        CHECK_EQ( t, run_cli( dir, "sub/manifest.txt", "readout.ini" ).code, 0 );

        // A report that cannot be written is an error.
        training::TrainingCliArgs cli {};
        cli.eval_cross_route_path = dir.file( "manifest.txt" );
        cli.readout_fc_config_path = dir.file( "readout.ini" );
        std::ostringstream closed;
        closed.setstate( std::ios::badbit );
        std::ostringstream err;
        CHECK_EQ( t, training::run_eval_cross_route( cli, closed, err ), 1 );
        CHECK( t, !err.str().empty() );
    }

    // Takes the comma locales that this machine has; the exact text is checked on every machine.
    std::vector<std::locale> comma_locales()
    {
        std::vector<std::locale> found;
        for ( const char* const name : { "de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "ru_RU.UTF-8" } )
        {
            try
            {
                found.emplace_back( name );
            }
            catch ( const std::runtime_error& )
            {
                continue;
            }
        }
        return found;
    }

    void test_clocks_and_locale( TestRun& t )
    {
        const std::vector<uint8_t> genome = make_genome( t );
        const CrossRouteLessonBundle lessons = make_lessons( t, genome, make_clips() );
        CrossRouteReport report {};
        const PerfClock::time_point start = PerfClock::now();
        CHECK( t, training::run_cross_route_eval( lessons, make_gates( t ), genome, report ).ok() );
        const double elapsed_ms = ms_since( start );
        const CrossRouteSummary& sum = report.summary;
        // 6 trials of 300 ticks of 0.05 ms on each route.
        CHECK_NEAR( t, sum.full_av.clocks.sim_time_ms, 90.0, 1e-9 );
        CHECK_NEAR( t, sum.total_clocks.sim_time_ms, 360.0, 1e-9 );
        CHECK( t, sum.total_clocks.wall_time_ms > 0.0 && sum.total_clocks.wall_time_ms < elapsed_ms );
        CHECK_EQ( t, sum.total_clocks.time_scale, sum.total_clocks.sim_time_ms / sum.total_clocks.wall_time_ms );
        for ( const training::CrossRouteLatency& latency : report.latency )
        {
            CHECK( t, latency.step_max_ms > 0.0 && latency.step_max_ms <= latency.trial_max_ms );
            CHECK( t, latency.trial_p50_ms <= latency.trial_p99_ms && latency.trial_p99_ms <= latency.trial_max_ms );
            CHECK( t, latency.trial_max_ms < sum.total_clocks.wall_time_ms );
        }
        CHECK( t, std::any_of( report.latency.begin(), report.latency.end(),
                               []( const training::CrossRouteLatency& latency ) { return latency.trial_p50_ms < latency.trial_max_ms; } ) );

        // Fixed numbers, so that the text can be compared.
        CrossRouteReport fixed = report;
        CHECK( t, training::compute_wilson_ci95( 6u, 6u ).high == 1.0 );
        CHECK( t, light_ai::training::compute_two_clocks( 1234567.5, 2.0, fixed.summary.total_clocks ).ok() );
        fixed.genome_generation = 1234567u;
        const std::string text = training::format_cross_route_report_json( fixed );
        CHECK( t, text.find( R"(  "genome_generation": 1234567,)" ) != std::string::npos );
        CHECK( t, text.find( "  \"min_probe_accuracy\": 1.000000,\n  \"min_probe_coverage\": 1.000000,\n"
                             "  \"sim_time_ms\": 1234567.500000, \"wall_time_ms\": 2.000000, \"time_scale\": 617283.750000\n}\n" ) !=
                      std::string::npos );
        CHECK( t, text.find( R"("recall": 1.000000, "recall_ci95": [0.609666, 1.000000])" ) != std::string::npos );
        const std::locale saved;
        for ( const std::locale& comma : comma_locales() )
        {
            std::locale::global( comma );
            const std::string under = training::format_cross_route_report_json( fixed );
            ReadoutFcConfig gates {};
            const bool parsed = training::parse_readout_fc_ini( kGatesIni, gates ).ok();
            std::locale::global( saved );
            CHECK_STR_EQ( t, under, text );
            CHECK( t, parsed && gates.min_confidence == 0.5f );
        }
    }
}  // namespace

void test_training_cross_route_runner( TestRun& t )
{
    test_end_to_end( t );
    test_route_isolation( t );
    test_weight_mutation( t );
    test_run_refusals( t );
    test_wiring( t );
    test_response_window( t );
    test_cli_exclusions( t );
    test_gate_ini( t );
    test_confidence_floor( t );
    test_manifest( t );
    test_files( t );
    test_clocks_and_locale( t );
}
