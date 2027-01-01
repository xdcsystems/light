// SPDX-License-Identifier: MIT
// tests/test_training_av_sdr_bridge.cpp
// Unit tests and 60k-case fuzzer for the AV -> lesson bridge and the Lesson v1 formatter (PR-AV-SDR-BRIDGE).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "audio/fast_predictor_head.hpp"
#include "audio/voice_sdr_encoder.hpp"
#include "check.hpp"
#include "training/av_sdr_bridge.hpp"
#include "training/lesson_format.hpp"
#include "training/lesson_v2_map.hpp"
#include "training_trial.hpp"

namespace
{
    using light_ai::audio::SdrCode;
    using training::AvSdrBridgeConfig;
    using training::AvSdrBuildStats;
    using training::AvSdrClip;
    using training::AvSdrRouteMode;
    using training::AvSdrTrialKind;
    using training::Lesson;
    using training::LessonHeader;
    using training::LessonPattern;
    using training::LessonV2SlotMap;

    // The bridge must not change the frozen PairManifest ABI or the limits it builds on.
    static_assert( sizeof( light_ai::audio::PairManifest ) == 40u );
    static_assert( offsetof( light_ai::audio::PairManifest, crc32c ) == 36u );
    static_assert( std::is_trivially_copyable_v<light_ai::audio::PairManifest> );
    static_assert( training::kValidNeuronLimit == 208u );
    static_assert( training::kLessonV2MaxSlots == 52u );

    static_assert( noexcept(
        training::validate_av_sdr_bridge_config( std::declval<const AvSdrBridgeConfig&>(), std::declval<const LessonV2SlotMap&>() ) ) );
    // The outputs are assigned after the last check; these assignments must not fail half-way.
    static_assert( std::is_nothrow_move_assignable_v<Lesson> );
    static_assert( std::is_nothrow_move_assignable_v<LessonPattern> );
    static_assert( std::is_trivially_copyable_v<AvSdrBuildStats> );

    inline constexpr uint64_t kGoldenSeed = 20261231u;
    inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    inline constexpr double kInf = std::numeric_limits<double>::infinity();

    // The lesson of make_config() and make_clips() over the full table of kGoldenSeed, computed by an independent
    // Python model of the slot map, the projection, the number format and CRC32C.
    inline constexpr const char* kGoldenLesson =
        "H,format,1\n"
        "H,lesson_seq,7\n"
        "H,phase,2\n"
        "H,base_generation,18446744073709551615\n"
        "H,base_sha256,0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
        "H,base_crc32c,00c0ffee\n"
        "H,seed,42\n"
        "H,da_abs_q16,16384\n"
        "H,margin_spikes,2\n"
        "H,stim_ticks,2000\n"
        "H,resp_begin,2000\n"
        "H,resp_end,3000\n"
        "H,trial_ticks,10500\n"
        "R,0,200\n"
        "R,0,201\n"
        "R,1,202\n"
        "R,1,203\n"
        "B,203,1.5\n"
        "B,0,0\n"
        "B,24,7.999999999\n"
        "P,0,26,10\n"
        "P,0,40,10\n"
        "P,0,42,10\n"
        "P,0,48,9.25\n"
        "P,0,50,9.25\n"
        "P,0,99,0.007000001\n"
        "P,1,38,10\n"
        "P,1,47,9.25\n"
        "P,1,53,9.25\n"
        "P,2,101,0.007000001\n"
        "P,2,106,0.007000001\n"
        "T,0,0,0\n"
        "T,1,1,1\n"
        "T,2,2,1\n"
        "E,34,c3ab6f98\n";

    template <size_t N>
    void set_hex( std::array<char, N>& out, std::string_view hex ) noexcept
    {
        out.fill( '\0' );
        std::copy( hex.begin(), hex.end(), out.begin() );
    }

    LessonHeader make_header() noexcept
    {
        LessonHeader hdr {};
        hdr.format = 1u;
        hdr.lesson_seq = 7u;
        hdr.phase = 2u;
        hdr.base_generation = std::numeric_limits<uint64_t>::max();
        set_hex( hdr.base_sha256, "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" );
        hdr.base_crc32c = 0x00c0ffeeu;
        set_hex( hdr.base_crc32c_hex, "00c0ffee" );
        hdr.seed = 42u;
        hdr.da_abs_q16 = 16384u;
        hdr.margin_spikes = 2u;
        hdr.stim_ticks = 2000u;
        hdr.resp_begin = 2000u;
        hdr.resp_end = 3000u;
        hdr.trial_ticks = 10500u;
        return hdr;
    }

    AvSdrBridgeConfig make_config()
    {
        AvSdrBridgeConfig cfg {};
        cfg.header = make_header();
        cfg.num_classes = 2u;
        cfg.readout_groups[0u] = { 200u, 201u };
        cfg.readout_groups[1u] = { 202u, 203u };
        cfg.biases = { { 203u, 1.5 }, { 0u, 0.0 }, { 24u, 7.999999999 } };
        cfg.vision_current_na = 10.0;
        cfg.audio_current_na = 9.25;
        cfg.spatial_current_na = 0.007000001;
        return cfg;
    }

    void set_bit( SdrCode& code, uint32_t bit ) noexcept
    {
        const uint64_t mask = uint64_t { 1u } << ( bit % 64u );
        uint64_t& word = code.bits[bit / 64u];
        code.active_count = static_cast<uint16_t>( code.active_count + ( ( word & mask ) == 0u ? 1u : 0u ) );
        word |= mask;
    }

    SdrCode make_code( std::initializer_list<uint32_t> bits ) noexcept
    {
        SdrCode code {};
        for ( const uint32_t bit : bits )
        {
            set_bit( code, bit );
        }
        return code;
    }

    SdrCode make_full_code() noexcept
    {
        SdrCode code {};
        code.bits.fill( std::numeric_limits<uint64_t>::max() );
        code.active_count = 256u;
        return code;
    }

    // Three trials over two classes, one of them contrastive; bits 200, 16 and 255 have no slot in the full table.
    std::vector<AvSdrClip> make_clips()
    {
        std::vector<AvSdrClip> clips( 3u );
        clips[0u].has_vision = true;
        clips[0u].has_audio = true;
        clips[0u].has_spatial = true;
        clips[0u].vision_sdr = make_code( { 0u, 1u, 19u, 200u } );
        clips[0u].audio_sdr = make_code( { 0u, 15u, 16u } );
        clips[0u].spatial_sdr = make_code( { 3u } );

        clips[1u].clip_id = 1u;
        clips[1u].class_id = 1u;
        clips[1u].trial_kind = AvSdrTrialKind::ContrastiveNegative;
        clips[1u].has_vision = true;
        clips[1u].has_audio = true;
        clips[1u].vision_sdr = make_code( { 5u } );
        clips[1u].audio_sdr = make_code( { 7u, 8u, 255u } );

        clips[2u].clip_id = 2u;
        clips[2u].class_id = 1u;
        clips[2u].has_spatial = true;
        clips[2u].spatial_sdr = make_code( { 0u, 15u } );
        return clips;
    }

    LessonV2SlotMap make_map( TestRun& t, uint32_t v2_it = 20u, uint32_t a1_aud = 16u, uint32_t par_att = 16u )
    {
        LessonV2SlotMap map {};
        CHECK( t, training::build_lesson_v2_slot_map( kGoldenSeed, v2_it, a1_aud, par_att, map ).ok() );
        return map;
    }

    bool same_bits( double a, double b ) noexcept
    {
        return std::memcmp( &a, &b, sizeof( a ) ) == 0;
    }

    bool headers_equal( const LessonHeader& a, const LessonHeader& b ) noexcept
    {
        return a.format == b.format && a.lesson_seq == b.lesson_seq && a.phase == b.phase &&
               a.base_generation == b.base_generation && a.base_sha256 == b.base_sha256 && a.base_crc32c == b.base_crc32c &&
               a.base_crc32c_hex == b.base_crc32c_hex && a.seed == b.seed && a.da_abs_q16 == b.da_abs_q16 &&
               a.margin_spikes == b.margin_spikes && a.stim_ticks == b.stim_ticks && a.resp_begin == b.resp_begin &&
               a.resp_end == b.resp_end && a.trial_ticks == b.trial_ticks;
    }

    bool patterns_equal( const LessonPattern& a, const LessonPattern& b ) noexcept
    {
        return a.pattern_id == b.pattern_id &&
               std::equal( a.currents.begin(), a.currents.end(), b.currents.begin(), b.currents.end(),
                           []( const training::LessonCurrent& lhs, const training::LessonCurrent& rhs ) {
                               return lhs.neuron == rhs.neuron && same_bits( lhs.current_na, rhs.current_na );
                           } );
    }

    // Every field, doubles bit for bit.
    bool lessons_equal( const Lesson& a, const Lesson& b ) noexcept
    {
        const bool biases_ok = std::equal( a.biases.begin(), a.biases.end(), b.biases.begin(), b.biases.end(),
                                           []( const training::LessonBias& lhs, const training::LessonBias& rhs ) {
                                               return lhs.neuron == rhs.neuron && same_bits( lhs.bias_na, rhs.bias_na );
                                           } );
        const bool trials_ok = std::equal( a.trials.begin(), a.trials.end(), b.trials.begin(), b.trials.end(),
                                           []( const training::LessonTrial& lhs, const training::LessonTrial& rhs ) {
                                               return lhs.idx == rhs.idx && lhs.pattern_id == rhs.pattern_id &&
                                                      lhs.class_id == rhs.class_id;
                                           } );
        return biases_ok && trials_ok && headers_equal( a.header, b.header ) && a.num_classes == b.num_classes &&
               a.readout_groups == b.readout_groups && a.record_count == b.record_count && a.crc32c == b.crc32c &&
               a.crc32c_hex == b.crc32c_hex &&
               std::equal( a.patterns.begin(), a.patterns.end(), b.patterns.begin(), b.patterns.end(), patterns_equal );
    }

    // All members are uint32_t, so there is no padding to compare.
    bool stats_equal( const AvSdrBuildStats& a, const AvSdrBuildStats& b ) noexcept
    {
        static_assert( std::has_unique_object_representations_v<AvSdrBuildStats> );
        return std::memcmp( &a, &b, sizeof( a ) ) == 0;
    }

    // Recognizable output values that no success path produces.
    LessonPattern sentinel_pattern()
    {
        return { 77u, { { 199u, 3.25 }, { 5u, 1.0 } } };
    }

    AvSdrBuildStats sentinel_stats() noexcept
    {
        return { 91u, 92u, 93u, 94u, 95u, 96u, 97u, 98u, 99u };
    }

    Lesson sentinel_lesson()
    {
        Lesson lesson {};
        lesson.header.format = 9u;
        lesson.header.base_sha256.fill( 'z' );
        lesson.num_classes = 7u;
        lesson.readout_groups[6u] = { 1u, 2u, 3u };
        lesson.biases = { { 4u, 4.5 } };
        lesson.patterns = { sentinel_pattern() };
        lesson.trials = { { 8u, 8u, 8u } };
        lesson.record_count = 123u;
        lesson.crc32c = 0x55AA55AAu;
        lesson.crc32c_hex.fill( 'q' );
        return lesson;
    }

    // Fail-closed and without a trace in the outputs.
    bool is_build_rejected( const AvSdrBridgeConfig& cfg, const LessonV2SlotMap& map, const std::vector<AvSdrClip>& clips )
    {
        Lesson lesson = sentinel_lesson();
        AvSdrBuildStats stats = sentinel_stats();
        const Status st = training::build_av_sdr_lesson( cfg, map, clips, lesson, &stats );
        return st.code() == Errc::Invalid && lessons_equal( lesson, sentinel_lesson() ) && stats_equal( stats, sentinel_stats() );
    }

    bool is_clip_rejected( const AvSdrClip& clip, const LessonV2SlotMap& map, const AvSdrBridgeConfig& cfg )
    {
        LessonPattern pattern = sentinel_pattern();
        AvSdrBuildStats delta = sentinel_stats();
        const Status st = training::project_av_sdr_clip( clip, map, cfg, 0u, pattern, &delta );
        return st.code() == Errc::Invalid && patterns_equal( pattern, sentinel_pattern() ) && stats_equal( delta, sentinel_stats() );
    }

    bool is_format_rejected( const Lesson& lesson )
    {
        std::string text = "sentinel";
        return training::format_lesson_v1( lesson, text ).code() == Errc::Invalid && text == "sentinel";
    }

    // format -> parse -> format: the parser reads back the same lesson and the same bytes come out again.
    bool round_trips( const Lesson& lesson )
    {
        std::string text;
        Lesson parsed {};
        std::string again;
        return training::format_lesson_v1( lesson, text ).ok() && training::parse_lesson_v1( text, parsed ).ok() &&
               lessons_equal( parsed, lesson ) && training::format_lesson_v1( parsed, again ).ok() && again == text;
    }

    bool is_readout( const Lesson& lesson, uint32_t neuron ) noexcept
    {
        return std::any_of( lesson.readout_groups.begin(), lesson.readout_groups.end(), [neuron]( const std::vector<uint32_t>& group ) {
            return std::find( group.begin(), group.end(), neuron ) != group.end();
        } );
    }

    // Strictly ascending cortical neurons, none of them a readout.
    bool are_stimuli_sound( const Lesson& lesson ) noexcept
    {
        return std::all_of( lesson.patterns.begin(), lesson.patterns.end(), [&lesson]( const LessonPattern& pattern ) {
            const auto& currents = pattern.currents;
            const bool ascending = std::adjacent_find( currents.begin(), currents.end(),
                                                       []( const training::LessonCurrent& a, const training::LessonCurrent& b ) {
                                                           return a.neuron >= b.neuron;
                                                       } ) == currents.end();
            return !currents.empty() && ascending &&
                   std::none_of( currents.begin(), currents.end(), [&lesson]( const training::LessonCurrent& current ) {
                       return current.neuron >= training::kValidNeuronLimit || is_readout( lesson, current.neuron );
                   } );
        } );
    }

    template <typename Target>
    struct Defect
    {
        const char* name;
        void ( *apply )( Target& target );
    };

    // One defect each; every one must be refused by the config validator and by the formatter.
    inline constexpr std::array<Defect<LessonHeader>, 29u> kHeaderDefects = { {
        { "format 0", []( LessonHeader& h ) { h.format = 0u; } },
        { "format 2", []( LessonHeader& h ) { h.format = 2u; } },
        { "lesson_seq 0", []( LessonHeader& h ) { h.lesson_seq = 0u; } },
        { "phase 0", []( LessonHeader& h ) { h.phase = 0u; } },
        { "phase 3", []( LessonHeader& h ) { h.phase = 3u; } },
        { "da over limit", []( LessonHeader& h ) { h.da_abs_q16 = 16385u; } },
        { "margin 0", []( LessonHeader& h ) { h.margin_spikes = 0u; } },
        { "margin over limit", []( LessonHeader& h ) { h.margin_spikes = 10001u; } },
        { "sha upper case", []( LessonHeader& h ) { h.base_sha256[10u] = 'A'; } },
        { "sha not hex", []( LessonHeader& h ) { h.base_sha256[0u] = 'g'; } },
        { "sha short", []( LessonHeader& h ) { h.base_sha256[63u] = '\0'; } },
        { "sha not terminated", []( LessonHeader& h ) { h.base_sha256[64u] = '0'; } },
        { "sha empty", []( LessonHeader& h ) { h.base_sha256.fill( '\0' ); } },
        { "crc upper case", []( LessonHeader& h ) { set_hex( h.base_crc32c_hex, "00C0FFEE" ); } },
        { "crc short", []( LessonHeader& h ) { set_hex( h.base_crc32c_hex, "c0ffee" ); } },
        { "crc not terminated", []( LessonHeader& h ) { h.base_crc32c_hex[8u] = '0'; } },
        { "crc differs from its text", []( LessonHeader& h ) { h.base_crc32c ^= 1u; } },
        { "stim 0", []( LessonHeader& h ) { h.stim_ticks = 0u; } },
        { "stim not aligned", []( LessonHeader& h ) { h.stim_ticks = 1995u; } },
        { "resp_begin not aligned", []( LessonHeader& h ) { h.resp_begin = 2005u; } },
        { "resp_end not aligned", []( LessonHeader& h ) { h.resp_end = 3005u; } },
        { "trial not aligned", []( LessonHeader& h ) { h.trial_ticks = 10505u; } },
        { "empty window", []( LessonHeader& h ) { h.resp_end = h.resp_begin; } },
        { "window reversed", []( LessonHeader& h ) { h.resp_begin = 3010u; } },
        { "stim past the window", []( LessonHeader& h ) { h.stim_ticks = 3010u; } },
        { "no pause after reward", []( LessonHeader& h ) { h.trial_ticks = h.resp_end; } },
        { "trial ends before reward", []( LessonHeader& h ) { h.trial_ticks = 2990u; } },
        { "trial over limit", []( LessonHeader& h ) { h.trial_ticks = 1000010u; } },
        { "all zero", []( LessonHeader& h ) { h = LessonHeader {}; } },
    } };

    inline constexpr std::array<Defect<AvSdrBridgeConfig>, 49u> kConfigDefects = { {
        { "0 classes", []( AvSdrBridgeConfig& c ) { c.num_classes = 0u; } },
        { "1 class", []( AvSdrBridgeConfig& c ) { c.num_classes = 1u; } },
        { "class without a group", []( AvSdrBridgeConfig& c ) { c.num_classes = 3u; } },
        { "9 classes", []( AvSdrBridgeConfig& c ) { c.num_classes = 9u; } },
        { "0 classes, no groups", []( AvSdrBridgeConfig& c ) {
             c.num_classes = 0u;
             c.readout_groups = {};
         } },
        { "1 class, 1 group", []( AvSdrBridgeConfig& c ) {
             c.num_classes = 1u;
             c.readout_groups[1u].clear();
         } },
        { "9 classes, all groups", []( AvSdrBridgeConfig& c ) {
             c.num_classes = 9u;
             for ( uint32_t i = 2u; i < training::kMaxClasses; ++i )
             {
                 c.readout_groups[i] = { 180u + i };
             }
         } },
        { "huge class count", []( AvSdrBridgeConfig& c ) { c.num_classes = 0xFFFFFFFFu; } },
        { "empty group", []( AvSdrBridgeConfig& c ) { c.readout_groups[0u].clear(); } },
        { "group 2 not in use", []( AvSdrBridgeConfig& c ) { c.readout_groups[2u] = { 204u }; } },
        { "group 7 not in use", []( AvSdrBridgeConfig& c ) { c.readout_groups[7u] = { 204u }; } },
        { "readout 208", []( AvSdrBridgeConfig& c ) { c.readout_groups[1u].push_back( 208u ); } },
        { "readout 2^32-1", []( AvSdrBridgeConfig& c ) { c.readout_groups[1u].push_back( 0xFFFFFFFFu ); } },
        { "readout repeated in a group", []( AvSdrBridgeConfig& c ) { c.readout_groups[1u].push_back( 202u ); } },
        { "readout in two groups", []( AvSdrBridgeConfig& c ) { c.readout_groups[1u].push_back( 200u ); } },
        { "readout in V2_IT", []( AvSdrBridgeConfig& c ) { c.readout_groups[0u].push_back( 24u ); } },
        { "readout in A1_AUD", []( AvSdrBridgeConfig& c ) { c.readout_groups[0u].push_back( 59u ); } },
        { "readout in PAR_ATT", []( AvSdrBridgeConfig& c ) { c.readout_groups[1u].push_back( 107u ); } },
        { "bias neuron 208", []( AvSdrBridgeConfig& c ) { c.biases[0u].neuron = 208u; } },
        { "bias neuron repeated", []( AvSdrBridgeConfig& c ) { c.biases[0u].neuron = 24u; } },
        { "bias 8", []( AvSdrBridgeConfig& c ) { c.biases[0u].bias_na = 8.0; } },
        { "bias rounds to 8", []( AvSdrBridgeConfig& c ) { c.biases[0u].bias_na = 7.9999999999; } },
        { "bias 20", []( AvSdrBridgeConfig& c ) { c.biases[0u].bias_na = 20.0; } },
        { "bias negative", []( AvSdrBridgeConfig& c ) { c.biases[0u].bias_na = -0.5; } },
        { "bias negative below the step", []( AvSdrBridgeConfig& c ) { c.biases[0u].bias_na = -1e-10; } },
        { "bias NaN", []( AvSdrBridgeConfig& c ) { c.biases[0u].bias_na = kNaN; } },
        { "bias inf", []( AvSdrBridgeConfig& c ) { c.biases[0u].bias_na = kInf; } },
        { "vision NaN", []( AvSdrBridgeConfig& c ) { c.vision_current_na = kNaN; } },
        { "vision inf", []( AvSdrBridgeConfig& c ) { c.vision_current_na = kInf; } },
        { "vision -inf", []( AvSdrBridgeConfig& c ) { c.vision_current_na = -kInf; } },
        { "vision 0", []( AvSdrBridgeConfig& c ) { c.vision_current_na = 0.0; } },
        { "vision negative", []( AvSdrBridgeConfig& c ) { c.vision_current_na = -1.0; } },
        { "vision rounds to 0", []( AvSdrBridgeConfig& c ) { c.vision_current_na = 1e-10; } },
        { "vision over 14 below the step", []( AvSdrBridgeConfig& c ) { c.vision_current_na = 14.0000000001; } },
        { "vision 1e300", []( AvSdrBridgeConfig& c ) { c.vision_current_na = 1e300; } },
        { "audio NaN", []( AvSdrBridgeConfig& c ) { c.audio_current_na = kNaN; } },
        { "audio inf", []( AvSdrBridgeConfig& c ) { c.audio_current_na = kInf; } },
        { "audio 0", []( AvSdrBridgeConfig& c ) { c.audio_current_na = 0.0; } },
        { "audio negative", []( AvSdrBridgeConfig& c ) { c.audio_current_na = -1.0; } },
        { "audio rounds to 0", []( AvSdrBridgeConfig& c ) { c.audio_current_na = 1e-10; } },
        { "audio over 14", []( AvSdrBridgeConfig& c ) { c.audio_current_na = 14.000000001; } },
        { "spatial NaN", []( AvSdrBridgeConfig& c ) { c.spatial_current_na = kNaN; } },
        { "spatial inf", []( AvSdrBridgeConfig& c ) { c.spatial_current_na = kInf; } },
        { "spatial 0", []( AvSdrBridgeConfig& c ) { c.spatial_current_na = 0.0; } },
        { "spatial negative", []( AvSdrBridgeConfig& c ) { c.spatial_current_na = -1.0; } },
        { "spatial rounds to 0", []( AvSdrBridgeConfig& c ) { c.spatial_current_na = 1e-10; } },
        { "spatial over 14", []( AvSdrBridgeConfig& c ) { c.spatial_current_na = 14.000000001; } },
        { "route 4", []( AvSdrBridgeConfig& c ) { c.route_mode = static_cast<AvSdrRouteMode>( 4u ); } },
        { "window opens under the stimulus", []( AvSdrBridgeConfig& c ) { c.header.resp_begin = 1990u; } },
    } };

    // Applied to the golden lesson: patterns 0, 1, 2 and trials of class 0, 1, 1.
    inline constexpr std::array<Defect<Lesson>, 28u> kLessonDefects = { {
        { "class without a group", []( Lesson& l ) { l.num_classes = 3u; } },
        { "9 classes", []( Lesson& l ) { l.num_classes = 9u; } },
        { "group not in use", []( Lesson& l ) { l.readout_groups[7u] = { 204u }; } },
        { "readout 208", []( Lesson& l ) { l.readout_groups[0u][0u] = 208u; } },
        { "readout repeated", []( Lesson& l ) { l.readout_groups[0u][0u] = 202u; } },
        { "bias neuron repeated", []( Lesson& l ) { l.biases[0u].neuron = 0u; } },
        { "bias rounds to 8", []( Lesson& l ) { l.biases[0u].bias_na = 7.9999999999; } },
        { "no patterns", []( Lesson& l ) { l.patterns.clear(); } },
        { "pattern without currents", []( Lesson& l ) { l.patterns[1u].currents.clear(); } },
        { "pattern_id repeated", []( Lesson& l ) { l.patterns[2u].pattern_id = 1u; } },
        { "neuron repeated in a pattern", []( Lesson& l ) { l.patterns[0u].currents[3u].neuron = 26u; } },
        { "pattern neuron 208", []( Lesson& l ) { l.patterns[0u].currents[0u].neuron = 208u; } },
        { "pattern neuron is a readout", []( Lesson& l ) { l.patterns[0u].currents[0u].neuron = 202u; } },
        { "current 0", []( Lesson& l ) { l.patterns[2u].currents[1u].current_na = 0.0; } },
        { "current rounds to 0", []( Lesson& l ) { l.patterns[2u].currents[1u].current_na = 1e-10; } },
        { "current over 14", []( Lesson& l ) { l.patterns[2u].currents[1u].current_na = 14.5; } },
        { "current negative", []( Lesson& l ) { l.patterns[2u].currents[1u].current_na = -1.0; } },
        { "current NaN", []( Lesson& l ) { l.patterns[2u].currents[1u].current_na = kNaN; } },
        { "current inf", []( Lesson& l ) { l.patterns[2u].currents[1u].current_na = kInf; } },
        { "no trials", []( Lesson& l ) { l.trials.clear(); } },
        { "trial idx gap", []( Lesson& l ) { l.trials[2u].idx = 3u; } },
        { "trial idx not from 0", []( Lesson& l ) { l.trials[0u].idx = 1u; } },
        { "trial of an unknown class", []( Lesson& l ) { l.trials[2u].class_id = 2u; } },
        { "trial of an unknown pattern", []( Lesson& l ) { l.trials[2u].pattern_id = 3u; } },
        { "class 0 unused", []( Lesson& l ) { l.trials[0u].class_id = 1u; } },
        { "pattern unused", []( Lesson& l ) { l.trials[2u].pattern_id = 1u; } },
        { "1001 trials", []( Lesson& l ) {
             while ( l.trials.size() <= training::kMaxTrials )
             {
                 l.trials.push_back( { static_cast<uint32_t>( l.trials.size() ), 0u, 0u } );
             }
         } },
        { "1001 patterns", []( Lesson& l ) {
             while ( l.patterns.size() <= training::kMaxPatterns )
             {
                 l.patterns.push_back( { static_cast<uint32_t>( l.patterns.size() ), { { 24u, 1.0 } } } );
             }
             l.trials[2u].pattern_id = training::kMaxPatterns;  // the one past the limit is in use
         } },
    } };

    void expect_named( TestRun& t, bool ok, const char* name )
    {
        CHECK_STR_EQ( t, ok ? std::string() : std::string( name ), "" );
    }

    void test_golden( TestRun& t, const LessonV2SlotMap& map )
    {
        const AvSdrBridgeConfig cfg = make_config();
        const std::vector<AvSdrClip> clips = make_clips();
        CHECK( t, training::validate_av_sdr_bridge_config( cfg, map ).ok() );

        Lesson lesson = sentinel_lesson();
        AvSdrBuildStats stats = sentinel_stats();
        CHECK( t, training::build_av_sdr_lesson( cfg, map, clips, lesson, &stats ).ok() );
        std::string text;
        CHECK( t, training::format_lesson_v1( lesson, text ).ok() );
        CHECK_STR_EQ( t, text, kGoldenLesson );
        CHECK_EQ( t, lesson.record_count, 34u );
        CHECK_EQ( t, lesson.crc32c, 0xc3ab6f98u );
        CHECK_STR_EQ( t, std::string( lesson.crc32c_hex.data() ), "c3ab6f98" );
        CHECK( t, headers_equal( lesson.header, cfg.header ) );

        Lesson parsed {};
        CHECK( t, training::parse_lesson_v1( kGoldenLesson, parsed ).ok() );
        CHECK( t, lessons_equal( parsed, lesson ) );
        CHECK( t, round_trips( parsed ) );
        CHECK( t, are_stimuli_sound( lesson ) );
        CHECK( t, training::validate_lesson_v2_readout_disjoint( map, parsed ).ok() );

        // total, positive, contrastive, patterns, hits, skips, vision, audio, spatial
        CHECK( t, stats_equal( stats, { 3u, 2u, 1u, 3u, 11u, 3u, 4u, 4u, 3u } ) );

        // The pointer overload, without stats, builds the same lesson.
        Lesson again {};
        CHECK( t, training::build_av_sdr_lesson( cfg, map, clips.data(), clips.size(), again ).ok() );
        CHECK( t, lessons_equal( again, lesson ) );
    }

    // The checks that run_trial_session() makes before it drives a lesson.
    void test_trial_runner_accepts( TestRun& t )
    {
        Lesson lesson {};
        CHECK( t, training::parse_lesson_v1( kGoldenLesson, lesson ).ok() );
        CHECK( t, training::detail::validate_lesson_timing( lesson, 0.1 ).ok() );
        CHECK( t, training::detail::validate_lesson_neurons( lesson, training::kValidNeuronLimit ).ok() );
        CHECK( t, training::detail::validate_lesson_pattern_neurons( lesson, training::kValidNeuronLimit ).ok() );
        CHECK( t, training::detail::validate_lesson_trials( lesson ).ok() );
    }

    // project_av_sdr_clip() gives the patterns of the built lesson, and its deltas add up to the lesson stats.
    void test_project_matches_build( TestRun& t, const LessonV2SlotMap& map )
    {
        const AvSdrBridgeConfig cfg = make_config();
        const std::vector<AvSdrClip> clips = make_clips();
        Lesson lesson {};
        CHECK( t, training::build_av_sdr_lesson( cfg, map, clips, lesson ).ok() );
        const std::array<AvSdrBuildStats, 3u> want = { {
            { 1u, 1u, 0u, 1u, 6u, 2u, 3u, 2u, 1u },
            { 1u, 0u, 1u, 1u, 3u, 1u, 1u, 2u, 0u },
            { 1u, 1u, 0u, 1u, 2u, 0u, 0u, 0u, 2u },
        } };
        for ( uint32_t i = 0u; i < clips.size(); ++i )
        {
            LessonPattern pattern = sentinel_pattern();
            AvSdrBuildStats delta = sentinel_stats();
            CHECK( t, training::project_av_sdr_clip( clips[i], map, cfg, i, pattern, &delta ).ok() );
            CHECK( t, patterns_equal( pattern, lesson.patterns[i] ) );
            CHECK( t, stats_equal( delta, want[i] ) );
        }
        LessonPattern pattern {};
        CHECK( t, training::project_av_sdr_clip( clips[0u], map, cfg, 0xFFFFFFFFu, pattern ).ok() );
        CHECK_EQ( t, pattern.pattern_id, 0xFFFFFFFFu );
    }

    void test_predict_then_reveal( TestRun& t, const LessonV2SlotMap& map )
    {
        AvSdrBridgeConfig cfg = make_config();
        cfg.header.resp_begin = cfg.header.stim_ticks + 10u;
        CHECK( t, training::validate_av_sdr_bridge_config( cfg, map ).ok() );
        cfg.header.resp_begin = cfg.header.stim_ticks;
        CHECK( t, training::validate_av_sdr_bridge_config( cfg, map ).ok() );

        for ( const uint32_t resp_begin : { 0u, 1000u, 1990u } )
        {
            cfg.header.resp_begin = resp_begin;
            cfg.enforce_predict_then_reveal = true;
            CHECK( t, training::validate_av_sdr_bridge_config( cfg, map ).code() == Errc::Invalid );
            CHECK( t, is_build_rejected( cfg, map, make_clips() ) );
            cfg.enforce_predict_then_reveal = false;
            CHECK( t, training::validate_av_sdr_bridge_config( cfg, map ).ok() );
            Lesson lesson {};
            CHECK( t, training::build_av_sdr_lesson( cfg, map, make_clips(), lesson ).ok() );
            CHECK( t, round_trips( lesson ) );
        }
    }

    struct RouteCase
    {
        AvSdrRouteMode mode;
        bool AvSdrClip::*present;
        SdrCode AvSdrClip::*code;
        uint32_t begin;
        uint32_t end;
        uint32_t AvSdrBuildStats::*resolved;
    };

    void test_probe_routes( TestRun& t, const LessonV2SlotMap& map )
    {
        const std::array<RouteCase, 3u> cases = { {
            { AvSdrRouteMode::AudioOnlyProbe, &AvSdrClip::has_audio, &AvSdrClip::audio_sdr, 44u, 60u,
              &AvSdrBuildStats::resolved_audio_neurons },
            { AvSdrRouteMode::VisionOnlyProbe, &AvSdrClip::has_vision, &AvSdrClip::vision_sdr, 24u, 44u,
              &AvSdrBuildStats::resolved_vision_neurons },
            { AvSdrRouteMode::SpatialOnlyProbe, &AvSdrClip::has_spatial, &AvSdrClip::spatial_sdr, 92u, 108u,
              &AvSdrBuildStats::resolved_spatial_neurons },
        } };
        AvSdrClip clip {};
        clip.has_vision = true;
        clip.has_audio = true;
        clip.has_spatial = true;
        clip.vision_sdr = make_full_code();
        clip.audio_sdr = make_full_code();
        clip.spatial_sdr = make_full_code();
        AvSdrBridgeConfig cfg = make_config();
        LessonPattern pattern {};
        AvSdrBuildStats delta {};
        CHECK( t, training::project_av_sdr_clip( clip, map, cfg, 0u, pattern, &delta ).ok() );
        CHECK_EQ( t, pattern.currents.size(), size_t { 52u } );
        CHECK( t, stats_equal( delta, { 1u, 1u, 0u, 1u, 52u, 716u, 20u, 16u, 16u } ) );

        for ( const RouteCase& route : cases )
        {
            cfg.route_mode = route.mode;
            CHECK( t, training::project_av_sdr_clip( clip, map, cfg, 0u, pattern, &delta ).ok() );
            // The full slice and nothing else.
            CHECK_EQ( t, pattern.currents.size(), size_t { route.end - route.begin } );
            CHECK_EQ( t, pattern.currents.front().neuron, route.begin );
            CHECK_EQ( t, pattern.currents.back().neuron, route.end - 1u );
            CHECK_EQ( t, delta.bound_slot_hits, route.end - route.begin );
            CHECK_EQ( t, delta.*route.resolved, route.end - route.begin );
            CHECK_EQ( t, delta.unbound_slot_skips, 256u - ( route.end - route.begin ) );

            AvSdrClip without = clip;
            without.*route.present = false;
            CHECK( t, is_clip_rejected( without, map, cfg ) );

            // Only the probed modality is needed.
            AvSdrClip alone {};
            alone.*route.present = true;
            alone.*route.code = make_code( { 0u } );
            CHECK( t, training::project_av_sdr_clip( alone, map, cfg, 0u, pattern ).ok() );
            CHECK_EQ( t, pattern.currents.size(), size_t { 1u } );
        }
    }

    void test_clip_rejections( TestRun& t, const LessonV2SlotMap& map )
    {
        AvSdrBridgeConfig cfg = make_config();
        const AvSdrClip good = make_clips()[0u];
        CHECK( t, is_clip_rejected( AvSdrClip {}, map, cfg ) );

        for ( SdrCode AvSdrClip::*const code : { &AvSdrClip::vision_sdr, &AvSdrClip::audio_sdr, &AvSdrClip::spatial_sdr } )
        {
            for ( const uint16_t count : { uint16_t { 0u }, uint16_t { 2u }, uint16_t { 257u }, uint16_t { 65535u } } )
            {
                AvSdrClip bad = good;
                ( bad.*code ).active_count = count;
                CHECK( t, is_clip_rejected( bad, map, cfg ) );
            }
        }
        // A damaged code counts only when the clip declares its modality, and then on every route.
        AvSdrClip damaged = good;
        damaged.audio_sdr.active_count = 1u;
        cfg.route_mode = AvSdrRouteMode::VisionOnlyProbe;
        CHECK( t, is_clip_rejected( damaged, map, cfg ) );
        damaged.has_audio = false;
        LessonPattern pattern {};
        CHECK( t, training::project_av_sdr_clip( damaged, map, cfg, 0u, pattern ).ok() );
        cfg.route_mode = AvSdrRouteMode::FullAv;
        CHECK( t, training::project_av_sdr_clip( damaged, map, cfg, 0u, pattern ).ok() );

        // Bits of a modality that the clip does not declare are not projected.
        AvSdrClip undeclared = good;
        undeclared.has_vision = false;
        AvSdrBuildStats delta {};
        CHECK( t, training::project_av_sdr_clip( undeclared, map, cfg, 0u, pattern, &delta ).ok() );
        CHECK( t, stats_equal( delta, { 1u, 1u, 0u, 1u, 3u, 1u, 0u, 2u, 1u } ) );
        CHECK_EQ( t, pattern.currents.front().neuron, 48u );

        AvSdrClip unbound {};
        unbound.has_vision = true;
        unbound.vision_sdr = make_code( { 20u, 64u, 255u } );
        CHECK( t, is_clip_rejected( unbound, map, cfg ) );
        unbound.vision_sdr = SdrCode {};
        CHECK( t, is_clip_rejected( unbound, map, cfg ) );

        AvSdrClip kind = good;
        kind.trial_kind = static_cast<AvSdrTrialKind>( 2u );
        CHECK( t, is_clip_rejected( kind, map, cfg ) );

        // All bits bound or nothing.
        cfg.require_all_active_bits_bound = true;
        CHECK( t, is_clip_rejected( good, map, cfg ) );
        CHECK( t, is_build_rejected( cfg, map, make_clips() ) );
        AvSdrClip bound = good;
        bound.vision_sdr = make_code( { 0u, 1u, 19u } );
        bound.audio_sdr = make_code( { 0u, 15u } );
        CHECK( t, training::project_av_sdr_clip( bound, map, cfg, 0u, pattern ).ok() );
        CHECK_EQ( t, pattern.currents.size(), size_t { 6u } );
    }

    void test_build_rejections( TestRun& t, const LessonV2SlotMap& map )
    {
        const AvSdrBridgeConfig cfg = make_config();
        const std::vector<AvSdrClip> good = make_clips();
        CHECK( t, is_build_rejected( cfg, map, {} ) );
        CHECK( t, is_build_rejected( cfg, map, { good[0u] } ) );                          // fewer clips than classes
        CHECK( t, is_build_rejected( cfg, map, { good[1u], good[2u] } ) );                // class 0 has no trial
        CHECK( t, is_build_rejected( cfg, map, { good[0u], good[0u], good[0u] } ) );      // class 1 has no trial
        CHECK( t, is_build_rejected( cfg, map, { good[0u], good[1u], AvSdrClip {} } ) );  // the last clip is empty

        std::vector<AvSdrClip> bad = good;
        bad[2u].class_id = 2u;
        CHECK( t, is_build_rejected( cfg, map, bad ) );
        bad[2u].class_id = 0xFFFFFFFFu;
        CHECK( t, is_build_rejected( cfg, map, bad ) );

        Lesson lesson = sentinel_lesson();
        CHECK( t, training::build_av_sdr_lesson( cfg, map, nullptr, 3u, lesson ).code() == Errc::Invalid );
        CHECK( t, lessons_equal( lesson, sentinel_lesson() ) );

        LessonV2SlotMap broken = map;
        broken.crc32c ^= 1u;
        CHECK( t, training::validate_av_sdr_bridge_config( cfg, broken ).code() == Errc::Invalid );
        CHECK( t, is_build_rejected( cfg, broken, good ) );
        CHECK( t, is_clip_rejected( good[0u], broken, cfg ) );
        CHECK( t, is_build_rejected( cfg, LessonV2SlotMap {}, good ) );

        // kMaxTrials clips pass while the text fits; one clip more, or a text too long, does not.
        std::vector<AvSdrClip> many( training::kMaxTrials, good[2u] );
        many[0u] = good[0u];
        CHECK( t, training::build_av_sdr_lesson( cfg, map, many, lesson ).ok() );
        CHECK_EQ( t, lesson.trials.size(), training::kMaxTrials );
        CHECK( t, round_trips( lesson ) );
        many.push_back( good[1u] );
        CHECK( t, is_build_rejected( cfg, map, many ) );
        many.pop_back();
        for ( AvSdrClip& clip : many )
        {
            clip.has_vision = true;
            clip.vision_sdr = make_full_code();
        }
        CHECK( t, is_build_rejected( cfg, map, many ) );
    }

    void test_config_defects( TestRun& t, const LessonV2SlotMap& map )
    {
        const std::vector<AvSdrClip> clips = make_clips();
        const auto expect_rejected = [&]( const AvSdrBridgeConfig& cfg, const char* name ) {
            expect_named( t, training::validate_av_sdr_bridge_config( cfg, map ).code() == Errc::Invalid, name );
            expect_named( t, is_build_rejected( cfg, map, clips ), name );
            expect_named( t, is_clip_rejected( clips[0u], map, cfg ), name );
        };
        for ( const Defect<LessonHeader>& defect : kHeaderDefects )
        {
            AvSdrBridgeConfig cfg = make_config();
            cfg.enforce_predict_then_reveal = false;  // the plain timing rules must do without it
            defect.apply( cfg.header );
            expect_rejected( cfg, defect.name );
        }
        for ( const Defect<AvSdrBridgeConfig>& defect : kConfigDefects )
        {
            AvSdrBridgeConfig cfg = make_config();
            defect.apply( cfg );
            expect_rejected( cfg, defect.name );
        }
        // Only bound neurons are taken, not the whole slices.
        AvSdrBridgeConfig audio_readout = make_config();
        audio_readout.readout_groups[0u] = { 44u, 59u };
        CHECK( t, training::validate_av_sdr_bridge_config( audio_readout, make_map( t, 20u, 0u, 16u ) ).ok() );
    }

    void test_config_limits( TestRun& t, const LessonV2SlotMap& map )
    {
        AvSdrBridgeConfig cfg = make_config();
        cfg.header.da_abs_q16 = 0u;
        cfg.header.lesson_seq = 1u;
        cfg.header.phase = 1u;
        cfg.header.margin_spikes = 10000u;
        cfg.header.stim_ticks = 10u;
        cfg.header.resp_begin = 999980u;
        cfg.header.resp_end = 999990u;
        cfg.header.trial_ticks = 1000000u;
        cfg.vision_current_na = 14.0;
        cfg.audio_current_na = 1e-9;
        cfg.biases = { { 207u, 0.0 } };
        cfg.num_classes = 8u;
        std::vector<AvSdrClip> clips;
        for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
        {
            cfg.readout_groups[c] = { 200u + c };
            clips.push_back( make_clips()[0u] );
            clips.back().class_id = c;
        }
        Lesson lesson {};
        CHECK( t, training::build_av_sdr_lesson( cfg, map, clips, lesson ).ok() );
        CHECK_EQ( t, lesson.header.da_abs_q16, 0u );
        CHECK( t, round_trips( lesson ) );
        cfg.biases.clear();
        CHECK( t, training::build_av_sdr_lesson( cfg, map, clips, lesson ).ok() );
        CHECK( t, round_trips( lesson ) );
    }

    void test_lesson_defects( TestRun& t )
    {
        Lesson golden {};
        CHECK( t, training::parse_lesson_v1( kGoldenLesson, golden ).ok() );
        for ( const Defect<LessonHeader>& defect : kHeaderDefects )
        {
            Lesson bad = golden;
            defect.apply( bad.header );
            expect_named( t, is_format_rejected( bad ), defect.name );
        }
        for ( const Defect<Lesson>& defect : kLessonDefects )
        {
            Lesson bad = golden;
            defect.apply( bad );
            expect_named( t, is_format_rejected( bad ), defect.name );
        }
        CHECK( t, is_format_rejected( Lesson {} ) );

        // The text defines the record count and the CRC; stale values in the lesson do not matter.
        Lesson stale = golden;
        stale.record_count = 1u;
        stale.crc32c = 2u;
        stale.crc32c_hex.fill( 'x' );
        std::string text;
        CHECK( t, training::format_lesson_v1( stale, text ).ok() );
        CHECK_STR_EQ( t, text, kGoldenLesson );

        // Two trials may share a pattern, and pattern ids need not be ordered or dense.
        Lesson shared = golden;
        shared.patterns[2u].pattern_id = 0xFFFFFFFFu;
        shared.trials[2u].pattern_id = 0xFFFFFFFFu;
        shared.trials.push_back( { 3u, 0u, 1u } );
        CHECK( t, training::format_lesson_v1( shared, text ).ok() );
        Lesson parsed {};
        CHECK( t, training::parse_lesson_v1( text, parsed ).ok() );
        CHECK( t, round_trips( parsed ) );
        CHECK_EQ( t, parsed.trials.size(), size_t { 4u } );
    }

    uint64_t ten_to( size_t power ) noexcept
    {
        uint64_t value = 1u;
        for ( size_t i = 0u; i < power; ++i )
        {
            value *= 10u;
        }
        return value;
    }

    // A text of exactly kMaxLessonBytes is written and parsed; one byte more is refused.
    void test_text_size_limit( TestRun& t )
    {
        Lesson lesson {};
        CHECK( t, training::parse_lesson_v1( kGoldenLesson, lesson ).ok() );
        lesson.header.seed = 1u;
        lesson.header.base_generation = 1u;
        std::string text;
        CHECK( t, training::format_lesson_v1( lesson, text ).ok() );
        size_t size = text.size();
        // Whole patterns up to about 40 bytes below the limit; the last digits come from two header fields.
        while ( size + 40u < training::kMaxLessonBytes )
        {
            const auto id = static_cast<uint32_t>( lesson.patterns.size() );
            const std::string id_text = std::to_string( id );
            lesson.patterns.push_back( { id, {} } );
            lesson.trials.push_back( { id, id, 0u } );
            size += 6u + ( 2u * id_text.size() );  // T,<id>,<id>,0
            for ( uint32_t n = 0u; n < 200u && size + 40u < training::kMaxLessonBytes; ++n )
            {
                lesson.patterns.back().currents.push_back( { n, 1.0 } );
                size += 6u + id_text.size() + std::to_string( n ).size();  // P,<id>,<n>,1
            }
        }
        CHECK( t, training::format_lesson_v1( lesson, text ).ok() );
        const size_t missing = training::kMaxLessonBytes - text.size();
        CHECK( t, missing <= 2u * 19u );
        const size_t seed_part = std::min<size_t>( missing, 19u );
        lesson.header.seed = ten_to( seed_part );
        lesson.header.base_generation = ten_to( missing - seed_part );
        CHECK( t, training::format_lesson_v1( lesson, text ).ok() );
        CHECK_EQ( t, text.size(), training::kMaxLessonBytes );
        Lesson parsed {};
        CHECK( t, training::parse_lesson_v1( text, parsed ).ok() );
        lesson.header.lesson_seq = 10u;
        CHECK( t, is_format_rejected( lesson ) );
    }

    uint32_t draw( uint64_t& rng, size_t bound ) noexcept
    {
        return static_cast<uint32_t>( training::splitmix64_next( rng ) % bound );
    }

    void test_number_text( TestRun& t )
    {
        const std::array<std::pair<double, const char*>, 14u> cases = { {
            { 0.0, "0" },
            { -0.0, "0" },
            { 14.0, "14" },
            { 10.0, "10" },
            { 1e-9, "0.000000001" },
            { 0.1, "0.1" },
            { 0.1 + 0.2, "0.3" },
            { 12.3, "12.3" },
            { 10.05, "10.05" },
            { 1.000000001, "1.000000001" },
            { 13.999999999, "13.999999999" },
            { 1.0 / 3.0, "0.333333333" },
            { 2.0 / 3.0, "0.666666667" },
            { 3.9999999999, "4" },
        } };
        for ( const auto& [value, want] : cases )
        {
            std::string text;
            training::detail::append_na( text, value );
            CHECK_STR_EQ( t, text, want );
        }

        // Any step survives the text, and the rounded double is the one the parser computes.
        uint64_t rng = 0x5EED0003uLL;
        uint32_t mismatches = 0u;
        for ( uint32_t i = 0u; i < 100000u; ++i )
        {
            const uint64_t steps = 1u + ( training::splitmix64_next( rng ) % ten_to( 1u + draw( rng, 10u ) ) );
            const double value = static_cast<double>( steps ) / 1e9;
            std::string text;
            training::detail::append_na( text, value );
            double parsed = -1.0;
            const bool ok = training::detail::parse_strict_decimal_nonneg( text, parsed ) &&
                            same_bits( parsed, training::detail::round_na_as_parsed( value ) ) &&
                            training::detail::na_to_nano_steps( parsed ) == steps;
            mismatches += ok ? 0u : 1u;
        }
        CHECK_EQ( t, mismatches, 0u );
    }

    // Values between the steps: the built lesson already holds what the parser will read.
    void test_rounding_in_build( TestRun& t, const LessonV2SlotMap& map )
    {
        AvSdrBridgeConfig cfg = make_config();
        cfg.vision_current_na = 1.0 / 3.0;
        cfg.audio_current_na = 0.1 + 0.2;
        cfg.spatial_current_na = 13.99999999951;
        cfg.biases = { { 1u, 2.0 / 3.0 }, { 2u, -0.0 } };
        Lesson lesson {};
        CHECK( t, training::build_av_sdr_lesson( cfg, map, make_clips(), lesson ).ok() );
        CHECK( t, round_trips( lesson ) );
        CHECK( t, same_bits( lesson.patterns[0u].currents[0u].current_na, 0.333333333 ) );
        CHECK( t, same_bits( lesson.patterns[2u].currents[0u].current_na, 14.0 ) );
        CHECK( t, same_bits( lesson.biases[1u].bias_na, 0.0 ) );
    }

    enum class Verdict : uint8_t
    {
        MustAccept,
        MustReject,
        Either
    };

    struct FuzzCase
    {
        AvSdrBridgeConfig cfg {};
        LessonV2SlotMap map {};
        std::vector<AvSdrClip> clips {};
        Verdict verdict { Verdict::MustAccept };
    };

    double random_na( uint64_t& rng, double max_na ) noexcept
    {
        const double unit = static_cast<double>( training::splitmix64_next( rng ) >> 11u ) / 9007199254740992.0;  // [0, 1)
        return 1e-6 + ( unit * ( max_na - 2e-6 ) );
    }

    SdrCode random_code( uint64_t& rng, bool with_slot_0 ) noexcept
    {
        SdrCode code {};
        const uint32_t count = draw( rng, 30u );
        const uint32_t span = draw( rng, 2u ) == 0u ? 24u : 256u;
        for ( uint32_t i = 0u; i < count; ++i )
        {
            set_bit( code, draw( rng, span ) );
        }
        if ( with_slot_0 )
        {
            set_bit( code, 0u );
        }
        return code;
    }

    // Slot 0 is bound in every modality, so a clip with bit 0 in each present code always has a stimulus.
    FuzzCase random_valid_case( uint64_t& rng )
    {
        FuzzCase fuzz {};
        const Status st = training::build_lesson_v2_slot_map( training::splitmix64_next( rng ), 1u + draw( rng, 20u ),
                                                              1u + draw( rng, 16u ), 1u + draw( rng, 16u ), fuzz.map );
        fuzz.cfg = make_config();
        fuzz.cfg.num_classes = st.ok() ? 2u + draw( rng, 3u ) : 0u;
        for ( uint32_t c = 0u; c < fuzz.cfg.num_classes; ++c )
        {
            fuzz.cfg.readout_groups[c] = { 200u + ( 2u * c ), 201u + ( 2u * c ) };
        }
        fuzz.cfg.route_mode = static_cast<AvSdrRouteMode>( draw( rng, 4u ) );
        fuzz.cfg.header.seed = training::splitmix64_next( rng );
        fuzz.cfg.header.da_abs_q16 = draw( rng, 16385u );
        fuzz.cfg.vision_current_na = random_na( rng, 14.0 );
        fuzz.cfg.audio_current_na = random_na( rng, 14.0 );
        fuzz.cfg.spatial_current_na = random_na( rng, 14.0 );
        fuzz.cfg.biases[0u].bias_na = random_na( rng, 8.0 );
        fuzz.clips.resize( fuzz.cfg.num_classes + draw( rng, 3u ) );
        for ( uint32_t i = 0u; i < fuzz.clips.size(); ++i )
        {
            AvSdrClip& clip = fuzz.clips[i];
            clip.clip_id = i;
            clip.class_id = i % fuzz.cfg.num_classes;
            clip.trial_kind = static_cast<AvSdrTrialKind>( draw( rng, 2u ) );
            clip.has_vision = true;
            clip.has_audio = true;
            clip.has_spatial = true;
            clip.vision_sdr = random_code( rng, true );
            clip.audio_sdr = random_code( rng, true );
            clip.spatial_sdr = random_code( rng, true );
        }
        return fuzz;
    }

    // Leaves the case valid, breaks it for certain, or loosens it so that either verdict is right.
    void disturb( FuzzCase& fuzz, uint64_t& rng )
    {
        AvSdrClip& clip = fuzz.clips[draw( rng, fuzz.clips.size() )];
        switch ( draw( rng, 8u ) )
        {
            case 0u:
                kHeaderDefects[draw( rng, kHeaderDefects.size() )].apply( fuzz.cfg.header );
                fuzz.verdict = Verdict::MustReject;
                break;
            case 1u:
                clip.vision_sdr.active_count = static_cast<uint16_t>( clip.vision_sdr.active_count + 1u + draw( rng, 65535u ) );
                fuzz.verdict = Verdict::MustReject;
                break;
            case 2u:
                clip.class_id = fuzz.cfg.num_classes + draw( rng, 3u );
                fuzz.verdict = Verdict::MustReject;
                break;
            case 3u:  // may hit a neuron the smaller table leaves free, or a group of a wider config
                kConfigDefects[draw( rng, kConfigDefects.size() )].apply( fuzz.cfg );
                fuzz.verdict = Verdict::Either;
                break;
            case 4u:
                clip.has_vision = draw( rng, 2u ) == 0u;
                clip.has_audio = draw( rng, 2u ) == 0u;
                clip.has_spatial = draw( rng, 2u ) == 0u;
                clip.vision_sdr = random_code( rng, false );
                clip.audio_sdr = random_code( rng, false );
                fuzz.cfg.require_all_active_bits_bound = draw( rng, 4u ) == 0u;
                fuzz.verdict = Verdict::Either;
                break;
            default:
                break;
        }
    }

    // One random field of a built lesson set to a random value.
    void disturb_lesson( Lesson& lesson, uint64_t& rng )
    {
        LessonPattern& pattern = lesson.patterns[draw( rng, lesson.patterns.size() )];
        training::LessonCurrent& current = pattern.currents[draw( rng, pattern.currents.size() )];
        training::LessonTrial& trial = lesson.trials[draw( rng, lesson.trials.size() )];
        switch ( draw( rng, 7u ) )
        {
            case 0u:
                current.neuron = draw( rng, 256u );
                break;
            case 1u:
                current.current_na = static_cast<double>( draw( rng, 20u ) ) - 2.0;
                break;
            case 2u:
                pattern.pattern_id = draw( rng, 8u );
                break;
            case 3u:
                trial.pattern_id = draw( rng, 8u );
                break;
            case 4u:
                trial.class_id = draw( rng, 6u );
                break;
            case 5u:
                lesson.readout_groups[draw( rng, 8u )].push_back( draw( rng, 256u ) );
                break;
            default:
                lesson.biases[draw( rng, lesson.biases.size() )] = { draw( rng, 256u ), static_cast<double>( draw( rng, 12u ) ) - 1.0 };
                break;
        }
    }

    bool is_build_sound( const FuzzCase& fuzz, const Lesson& lesson, const AvSdrBuildStats& stats )
    {
        return round_trips( lesson ) && are_stimuli_sound( lesson ) && stats.total_trials == fuzz.clips.size() &&
               stats.positive_trials + stats.contrastive_trials == stats.total_trials &&
               stats.resolved_vision_neurons + stats.resolved_audio_neurons + stats.resolved_spatial_neurons == stats.bound_slot_hits;
    }

    // The formatter writes what the parser accepts, or writes nothing.
    bool is_disturbed_format_sound( Lesson lesson, uint64_t& rng, uint32_t& rejected )
    {
        disturb_lesson( lesson, rng );
        std::string text = "sentinel";
        if ( !training::format_lesson_v1( lesson, text ).ok() )
        {
            rejected += 1u;
            return text == "sentinel";
        }
        Lesson parsed {};
        std::string again;
        return training::parse_lesson_v1( text, parsed ).ok() && training::format_lesson_v1( parsed, again ).ok() && again == text;
    }

    void test_fuzzer( TestRun& t )
    {
        uint64_t rng = 0x5EED0004uLL;
        uint32_t violations = 0u;
        uint32_t built = 0u;
        uint32_t refused = 0u;
        uint32_t format_refused = 0u;
        for ( uint32_t i = 0u; i < 60000u; ++i )
        {
            FuzzCase fuzz = random_valid_case( rng );
            disturb( fuzz, rng );
            Lesson lesson {};
            AvSdrBuildStats stats {};
            const bool ok = training::build_av_sdr_lesson( fuzz.cfg, fuzz.map, fuzz.clips, lesson, &stats ).ok();
            built += ok ? 1u : 0u;
            refused += ok ? 0u : 1u;
            const Verdict wrong = ok ? Verdict::MustReject : Verdict::MustAccept;
            const bool sound = ok ? is_build_sound( fuzz, lesson, stats ) && is_disturbed_format_sound( lesson, rng, format_refused )
                                  : is_build_rejected( fuzz.cfg, fuzz.map, fuzz.clips );
            violations += ( fuzz.verdict == wrong || !sound ) ? 1u : 0u;
        }
        CHECK_EQ( t, violations, 0u );
        // Every side is exercised.
        CHECK( t, built > 20000u );
        CHECK( t, refused > 20000u );
        CHECK( t, format_refused > 5000u );
        CHECK( t, built - format_refused > 5000u );
    }
}  // namespace

void test_training_av_sdr_bridge( TestRun& t )
{
    const LessonV2SlotMap map = make_map( t );
    test_golden( t, map );
    test_trial_runner_accepts( t );
    test_project_matches_build( t, map );
    test_predict_then_reveal( t, map );
    test_probe_routes( t, map );
    test_clip_rejections( t, map );
    test_build_rejections( t, map );
    test_config_defects( t, map );
    test_config_limits( t, map );
    test_lesson_defects( t );
    test_text_size_limit( t );
    test_number_text( t );
    test_rounding_in_build( t, map );
    test_fuzzer( t );
}
