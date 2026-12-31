// SPDX-License-Identifier: MIT
// tests/test_training_lesson_v2_map.cpp
// Unit tests and 60k-mutation fuzzer for the Lesson v2 slot map (PR-LESSON-V2-MAP).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "audio/fast_predictor_head.hpp"
#include "biocore/area_registry.hpp"
#include "biocore/basal_ganglia.hpp"
#include "check.hpp"
#include "core/bio_freeze_guards.hpp"
#include "core/crc32c.hpp"
#include "training/lesson_format.hpp"
#include "training/lesson_v2_map.hpp"
#include "training_trial.hpp"

namespace
{
    using training::LessonSlotModality;
    using training::LessonV2SlotMap;

    static_assert( training::kValidNeuronLimit == biocore::kBgBaseNeuron );
    static_assert( training::kValidNeuronLimit == biocore::kAreaRegistryT0CorticalCount );

    // The slot map must not change the frozen PairManifest ABI.
    static_assert( light_ai::audio::kPairManifestMagic == 0x4D525042u );
    static_assert( sizeof( light_ai::audio::PairManifest ) == 40u );
    static_assert( offsetof( light_ai::audio::PairManifest, crc32c ) == 36u );
    static_assert( std::is_trivially_copyable_v<light_ai::audio::PairManifest> );

    static_assert( std::is_trivially_copyable_v<training::LessonSlotBinding> );
    static_assert( std::is_trivially_copyable_v<LessonV2SlotMap> );
    static_assert( noexcept( training::parse_lesson_v2_slot_map( std::string_view {}, std::declval<LessonV2SlotMap&>() ) ) );

    inline constexpr uint64_t kGoldenSeed = 20261231u;

    // Golden texts computed by an independent Python implementation of SplitMix64, Fisher-Yates and CRC32C.
    inline constexpr const char* kGoldenFull =
        "H,version,2\n"
        "H,seed,20261231\n"
        "M,v2_it,0,40\n"
        "M,v2_it,1,42\n"
        "M,v2_it,2,31\n"
        "M,v2_it,3,28\n"
        "M,v2_it,4,37\n"
        "M,v2_it,5,38\n"
        "M,v2_it,6,39\n"
        "M,v2_it,7,35\n"
        "M,v2_it,8,36\n"
        "M,v2_it,9,29\n"
        "M,v2_it,10,33\n"
        "M,v2_it,11,34\n"
        "M,v2_it,12,25\n"
        "M,v2_it,13,27\n"
        "M,v2_it,14,24\n"
        "M,v2_it,15,43\n"
        "M,v2_it,16,41\n"
        "M,v2_it,17,30\n"
        "M,v2_it,18,32\n"
        "M,v2_it,19,26\n"
        "M,a1_aud,0,48\n"
        "M,a1_aud,1,58\n"
        "M,a1_aud,2,51\n"
        "M,a1_aud,3,59\n"
        "M,a1_aud,4,46\n"
        "M,a1_aud,5,49\n"
        "M,a1_aud,6,45\n"
        "M,a1_aud,7,47\n"
        "M,a1_aud,8,53\n"
        "M,a1_aud,9,56\n"
        "M,a1_aud,10,54\n"
        "M,a1_aud,11,57\n"
        "M,a1_aud,12,52\n"
        "M,a1_aud,13,55\n"
        "M,a1_aud,14,44\n"
        "M,a1_aud,15,50\n"
        "M,par_att,0,106\n"
        "M,par_att,1,94\n"
        "M,par_att,2,92\n"
        "M,par_att,3,99\n"
        "M,par_att,4,97\n"
        "M,par_att,5,105\n"
        "M,par_att,6,107\n"
        "M,par_att,7,93\n"
        "M,par_att,8,102\n"
        "M,par_att,9,96\n"
        "M,par_att,10,103\n"
        "M,par_att,11,100\n"
        "M,par_att,12,95\n"
        "M,par_att,13,98\n"
        "M,par_att,14,104\n"
        "M,par_att,15,101\n"
        "E,54,fb68a3fb\n";

    // Seed 2^64 - 1, counts 3 / 0 / 2: the empty A1_AUD slice draws nothing from the generator.
    inline constexpr const char* kGoldenPartial =
        "H,version,2\n"
        "H,seed,18446744073709551615\n"
        "M,v2_it,0,26\n"
        "M,v2_it,1,43\n"
        "M,v2_it,2,35\n"
        "M,par_att,0,92\n"
        "M,par_att,1,93\n"
        "E,7,d7a983e5\n";

    inline constexpr const char* kPartialBody =
        "H,version,2\n"
        "H,seed,7\n"
        "M,v2_it,0,24\n"
        "M,a1_aud,0,44\n"
        "M,par_att,0,92\n";

    // Two classes read out from VLPFC_E [200, 204), stimulated from DLPFC_W.
    inline constexpr const char* kLessonV1Body =
        "H,format,1\n"
        "H,lesson_seq,1\n"
        "H,phase,1\n"
        "H,base_generation,0\n"
        "H,base_sha256,aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
        "H,base_crc32c,1234abcd\n"
        "H,seed,42\n"
        "H,da_abs_q16,16384\n"
        "H,margin_spikes,2\n"
        "H,stim_ticks,2000\n"
        "H,resp_begin,1000\n"
        "H,resp_end,3000\n"
        "H,trial_ticks,10500\n"
        "R,0,200\n"
        "R,0,201\n"
        "R,1,202\n"
        "R,1,203\n"
        "P,0,192,12\n"
        "P,1,193,12\n"
        "T,0,0,0\n"
        "T,1,1,1\n";

    std::string hex8_lower( uint32_t value )
    {
        constexpr std::string_view hex_digits = "0123456789abcdef";
        std::string out( 8u, '0' );
        for ( size_t i = 0u; i < out.size(); ++i )
        {
            const uint32_t shift = static_cast<uint32_t>( ( 7u - i ) * 4u );
            out[i] = hex_digits[( value >> shift ) & 0xFu];
        }
        return out;
    }

    // Appends an E record with the right count and CRC, so that only the defect in body can be the reason to reject.
    std::string with_end( const std::string& body )
    {
        const auto lines = std::count( body.begin(), body.end(), '\n' );
        return body + "E," + std::to_string( lines ) + "," + hex8_lower( core::crc32c( body.data(), body.size() ) ) + "\n";
    }

    std::string replaced( std::string text, std::string_view from, std::string_view to )
    {
        const size_t pos = text.find( from );
        if ( pos != std::string::npos )
        {
            text.replace( pos, from.size(), to );
        }
        return text;
    }

    bool maps_equal( const LessonV2SlotMap& a, const LessonV2SlotMap& b ) noexcept
    {
        return a.version == b.version && a.seed == b.seed && a.entry_count == b.entry_count && a.crc32c == b.crc32c &&
               std::equal( a.entries.begin(), a.entries.end(), b.entries.begin(),
                           []( const training::LessonSlotBinding& lhs, const training::LessonSlotBinding& rhs ) {
                               return lhs.slot_id == rhs.slot_id && lhs.neuron_id == rhs.neuron_id && lhs.modality == rhs.modality;
                           } );
    }

    // A recognizable output value that no success path produces.
    LessonV2SlotMap make_sentinel() noexcept
    {
        LessonV2SlotMap map {};
        map.version = 77u;
        map.seed = 0xDEADBEEFu;
        map.entry_count = 3u;
        map.crc32c = 0x55AA55AAu;
        map.entries.fill( training::LessonSlotBinding { 9u, 199u, LessonSlotModality::SpatialParAtt } );
        return map;
    }

    LessonV2SlotMap build_or_fail( TestRun& t, uint64_t seed, uint32_t v2_it, uint32_t a1_aud, uint32_t par_att )
    {
        LessonV2SlotMap map {};
        CHECK( t, training::build_lesson_v2_slot_map( seed, v2_it, a1_aud, par_att, map ).ok() );
        return map;
    }

    void expect_parse_rejected( TestRun& t, std::string_view text )
    {
        LessonV2SlotMap out = make_sentinel();
        const Status st = training::parse_lesson_v2_slot_map( text, out );
        CHECK( t, st.code() == Errc::Invalid );
        CHECK( t, maps_equal( out, make_sentinel() ) );
    }

    // An invalid map: refused by the validator, by both formatters (outputs untouched) and by the disjoint check.
    void expect_map_rejected( TestRun& t, const LessonV2SlotMap& map, const training::Lesson& lesson )
    {
        CHECK( t, training::validate_lesson_v2_slot_map( map ).code() == Errc::Invalid );
        CHECK( t, training::validate_lesson_v2_readout_disjoint( map, lesson ).code() == Errc::Invalid );

        std::string text = "sentinel";
        CHECK( t, training::format_lesson_v2_slot_map( map, text ).code() == Errc::Invalid );
        CHECK_STR_EQ( t, text, "sentinel" );

        std::array<char, training::kLessonV2MaxTextBytes> buf {};
        buf.fill( '~' );
        size_t len = 12345u;
        CHECK( t, training::format_lesson_v2_slot_map_to_buf( map, buf, len ).code() == Errc::Invalid );
        CHECK_EQ( t, len, size_t { 12345u } );
        CHECK( t, std::all_of( buf.begin(), buf.end(), []( char ch ) { return ch == '~'; } ) );
    }

    void expect_miss( TestRun& t, const LessonV2SlotMap& map, LessonSlotModality modality, uint32_t slot_id )
    {
        uint32_t neuron = 4242u;
        CHECK( t, !map.resolve_neuron( modality, slot_id, neuron ) );
        CHECK_EQ( t, neuron, 4242u );
    }

    void test_area_registry_parity( TestRun& t )
    {
        const auto specs = biocore::make_profile_a1_specs();
        const std::array<biocore::CorticalAreaId, training::kLessonV2ModalityCount> areas = {
            biocore::CorticalAreaId::V2It, biocore::CorticalAreaId::A1Aud, biocore::CorticalAreaId::ParAtt
        };
        const std::array<std::string_view, training::kLessonV2ModalityCount> codes = { "V2_IT", "A1_AUD", "PAR_ATT" };
        for ( size_t m = 0u; m < areas.size(); ++m )
        {
            const biocore::AreaSpec& spec = specs[static_cast<size_t>( areas[m] )];
            CHECK( t, std::string_view( spec.code ) == codes[m] );
            CHECK( t, spec.priority == biocore::AreaPriorityClass::P3SensoryFoa );
            CHECK_EQ( t, training::kLessonModalitySlices[m].begin, uint32_t { spec.t0_slice_begin } );
            CHECK_EQ( t, training::kLessonModalitySlices[m].end, uint32_t { spec.t0_slice_end } );
        }
    }

    void test_splitmix_parity( TestRun& t )
    {
        uint64_t map_state = 0x0123456789ABCDEFuLL;
        uint64_t trial_state = map_state;
        uint32_t mismatches = 0u;
        for ( uint32_t i = 0u; i < 1000u; ++i )
        {
            const uint64_t from_map = training::detail::lesson_v2_splitmix64_next( map_state );
            const uint64_t from_trial = training::splitmix64_next( trial_state );
            mismatches += ( from_map != from_trial || map_state != trial_state ) ? 1u : 0u;
        }
        CHECK_EQ( t, mismatches, 0u );
    }

    void test_golden_round_trip( TestRun& t, const LessonV2SlotMap& built, std::string_view golden )
    {
        CHECK( t, training::validate_lesson_v2_slot_map( built ).ok() );

        std::string text;
        CHECK( t, training::format_lesson_v2_slot_map( built, text ).ok() );
        CHECK_STR_EQ( t, text, std::string( golden ) );

        std::array<char, training::kLessonV2MaxTextBytes> buf {};
        size_t len = 0u;
        CHECK( t, training::format_lesson_v2_slot_map_to_buf( built, buf, len ).ok() );
        CHECK( t, std::string_view( buf.data(), len ) == golden );

        LessonV2SlotMap parsed = make_sentinel();
        CHECK( t, training::parse_lesson_v2_slot_map( golden, parsed ).ok() );
        CHECK_EQ( t, parsed.crc32c, built.crc32c );
        CHECK( t, training::validate_lesson_v2_slot_map( parsed ).ok() );
        CHECK_EQ( t, parsed.count(), built.count() );
        for ( uint32_t i = 0u; i < built.count(); ++i )
        {
            const training::LessonSlotBinding& want = built.entries[i];
            uint32_t neuron = 0u;
            CHECK( t, parsed.resolve_neuron( want.modality, want.slot_id, neuron ) );
            CHECK_EQ( t, neuron, want.neuron_id );
        }
    }

    void test_builder( TestRun& t )
    {
        const LessonV2SlotMap full = build_or_fail( t, kGoldenSeed, 20u, 16u, 16u );
        CHECK_EQ( t, full.version, training::kLessonV2MapVersion );
        CHECK_EQ( t, full.seed, kGoldenSeed );
        CHECK_EQ( t, full.count(), training::kLessonV2MaxSlots );
        CHECK_EQ( t, full.crc32c, 0xfb68a3fbu );
        test_golden_round_trip( t, full, kGoldenFull );

        const LessonV2SlotMap partial = build_or_fail( t, std::numeric_limits<uint64_t>::max(), 3u, 0u, 2u );
        CHECK_EQ( t, partial.count(), 5u );
        CHECK_EQ( t, partial.crc32c, 0xd7a983e5u );
        test_golden_round_trip( t, partial, kGoldenPartial );
        expect_miss( t, partial, LessonSlotModality::AudioA1, 0u );
        expect_miss( t, partial, LessonSlotModality::VisionV2It, 3u );

        // A slice is shuffled whole whatever its count, so a shorter table is a prefix of the full one.
        const LessonV2SlotMap first = build_or_fail( t, kGoldenSeed, 1u, 0u, 0u );
        CHECK_EQ( t, first.entries[0u].neuron_id, full.entries[0u].neuron_id );
    }

    void test_builder_rejections( TestRun& t )
    {
        const std::array<std::array<uint32_t, 3u>, 6u> bad_counts = { {
            { 0u, 0u, 0u },
            { 21u, 0u, 0u },
            { 0u, 17u, 0u },
            { 0u, 0u, 17u },
            { std::numeric_limits<uint32_t>::max(), 1u, 0u },  // the sum wraps to 0
            { 20u, 16u, std::numeric_limits<uint32_t>::max() },
        } };
        for ( const std::array<uint32_t, 3u>& counts : bad_counts )
        {
            LessonV2SlotMap out = make_sentinel();
            const Status st = training::build_lesson_v2_slot_map( 1u, counts[0u], counts[1u], counts[2u], out );
            CHECK( t, st.code() == Errc::Invalid );
            CHECK( t, maps_equal( out, make_sentinel() ) );
        }
    }

    // Explicit bindings in any order, sparse slot ids up to the tag limit: the text is reproduced byte for byte.
    void test_parse_any_order( TestRun& t )
    {
        const std::string text = with_end(
            "H,version,2\nH,seed,0\nM,par_att,4095,107\nM,v2_it,0,43\nM,a1_aud,0,59\nM,v2_it,4095,24\n" );
        LessonV2SlotMap map {};
        CHECK( t, training::parse_lesson_v2_slot_map( text, map ).ok() );
        CHECK_EQ( t, map.count(), 4u );
        CHECK( t, training::validate_lesson_v2_slot_map( map ).ok() );
        uint32_t neuron = 0u;
        CHECK( t, map.resolve_neuron( LessonSlotModality::SpatialParAtt, 4095u, neuron ) );
        CHECK_EQ( t, neuron, 107u );
        CHECK( t, map.resolve_neuron( LessonSlotModality::VisionV2It, 4095u, neuron ) );
        CHECK_EQ( t, neuron, 24u );
        std::string again;
        CHECK( t, training::format_lesson_v2_slot_map( map, again ).ok() );
        CHECK_STR_EQ( t, again, text );
    }

    // The longest text the format allows fills kLessonV2MaxTextBytes only up to its bound.
    void test_widest_text( TestRun& t )
    {
        std::string body = "H,version,2\nH,seed,18446744073709551615\n";
        for ( size_t m = 0u; m < training::kLessonModalitySlices.size(); ++m )
        {
            const training::LessonModalitySlice& slice = training::kLessonModalitySlices[m];
            for ( uint32_t i = 0u; i < slice.size(); ++i )
            {
                body += "M," + std::string( training::kLessonModalityCodes[m] ) + "," + std::to_string( 4095u - i ) + "," +
                        std::to_string( slice.begin + i ) + "\n";
            }
        }
        const std::string text = with_end( body );
        LessonV2SlotMap map {};
        CHECK( t, training::parse_lesson_v2_slot_map( text, map ).ok() );
        CHECK_EQ( t, map.count(), training::kLessonV2MaxSlots );
        std::string again;
        CHECK( t, training::format_lesson_v2_slot_map( map, again ).ok() );
        CHECK_STR_EQ( t, again, text );
        CHECK( t, text.size() <= training::kLessonV2MaxTextBytes );

        // A 53rd binding cannot be valid; the table must not overflow on it.
        expect_parse_rejected( t, with_end( body + "M,v2_it,0,24\n" ) );
    }

    void test_parse_framing_rejections( TestRun& t )
    {
        const std::string body = kPartialBody;
        const std::string good = with_end( body );
        LessonV2SlotMap map {};
        CHECK( t, training::parse_lesson_v2_slot_map( good, map ).ok() );

        expect_parse_rejected( t, "" );
        expect_parse_rejected( t, "\n" );
        expect_parse_rejected( t, body );                                   // no E
        expect_parse_rejected( t, good.substr( 0u, good.size() - 1u ) );    // no trailing LF
        expect_parse_rejected( t, good + "\n" );                            // data after E
        expect_parse_rejected( t, good + "M,v2_it,1,25\n" );
        expect_parse_rejected( t, good + good.substr( body.size() ) );      // a second E
        expect_parse_rejected( t, with_end( replaced( body, "\n", "\r\n" ) ) );
        expect_parse_rejected( t, with_end( body + "\n" ) );                // empty record
        expect_parse_rejected( t, with_end( body + "#note\n" ) );
        expect_parse_rejected( t, with_end( body + "X,1,2\n" ) );
        expect_parse_rejected( t, with_end( replaced( body, "H,seed,7", "H,seed, 7" ) ) );
        expect_parse_rejected( t, std::string( training::kMaxLessonBytes, 'a' ) + "\n" );  // one byte too long

        const std::string crc = hex8_lower( core::crc32c( body.data(), body.size() ) );
        expect_parse_rejected( t, body + "E,5,00000000\n" );
        expect_parse_rejected( t, body + "E,4," + crc + "\n" );
        expect_parse_rejected( t, body + "E,6," + crc + "\n" );
        expect_parse_rejected( t, body + "E,05," + crc + "\n" );
        expect_parse_rejected( t, body + "E,5," + crc.substr( 1u ) + "\n" );
        expect_parse_rejected( t, body + "E,5," + crc + ",0\n" );
        expect_parse_rejected( t, body + "E,5\n" );

        // The hex digits are lower case only.
        const std::string seed_letters = "H,version,2\nH,seed,20261231\nM,v2_it,0,40\n";
        const std::string lower = with_end( seed_letters );
        std::string upper = lower;
        std::transform( upper.begin() + static_cast<std::ptrdiff_t>( seed_letters.size() ), upper.end(),
                        upper.begin() + static_cast<std::ptrdiff_t>( seed_letters.size() ),
                        []( char ch ) { return ( ch >= 'a' && ch <= 'f' ) ? static_cast<char>( ch - 'a' + 'A' ) : ch; } );
        CHECK( t, training::parse_lesson_v2_slot_map( lower, map ).ok() );
        CHECK( t, upper != lower );
        expect_parse_rejected( t, upper );
    }

    void test_parse_header_rejections( TestRun& t )
    {
        const std::string body = kPartialBody;
        const std::array<std::string_view, 6u> bad_versions = { "H,version,1\n", "H,version,3\n", "H,version,02\n",
                                                               "H,version,\n",  "H,format,2\n",  "H,version,2,0\n" };
        for ( const std::string_view line : bad_versions )
        {
            expect_parse_rejected( t, with_end( replaced( body, "H,version,2\n", line ) ) );
        }
        const std::array<std::string_view, 8u> bad_seeds = {
            "",                 // seed missing: M in its place
            "H,seed,007\n",     "H,seed,+7\n", "H,seed,-7\n", "H,seed,\n",
            "H,seed,18446744073709551616\n",  // 2^64
            "H,seed,7\nH,seed,7\n", "H,version,2\n"
        };
        for ( const std::string_view line : bad_seeds )
        {
            expect_parse_rejected( t, with_end( replaced( body, "H,seed,7\n", line ) ) );
        }
        expect_parse_rejected( t, with_end( "H,seed,7\nH,version,2\nM,v2_it,0,24\n" ) );
        expect_parse_rejected( t, with_end( "H,version,2\nH,seed,7\n" ) );  // no bindings
        expect_parse_rejected( t, with_end( "H,version,2\n" ) );
        expect_parse_rejected( t, with_end( "" ) );
    }

    void test_parse_binding_rejections( TestRun& t )
    {
        const std::array<std::string_view, 24u> bad_records = {
            "M,a1_aud,1,208\n",         "M,a1_aud,1,255\n",         // basal ganglia
            "M,par_att,1,208\n",        "M,a1_aud,1,4294967340\n",  // 2^32 + 44
            "M,a1_aud,1,24\n",          "M,a1_aud,1,43\n",          // V2_IT neurons
            "M,a1_aud,1,60\n",          "M,v2_it,1,23\n",
            "M,v2_it,1,44\n",           "M,par_att,1,91\n",
            "M,par_att,1,108\n",        "M,a1_aud,0,45\n",          // duplicate slot
            "M,a1_aud,1,44\n",                                      // duplicate neuron
            "M,a1_aud,4096,45\n",       "M,a1_aud,4294967295,45\n",
            "M,a1_aud,01,45\n",         "M,a1_aud,1,045\n",
            "M,a1_aud,-1,45\n",         "M,A1_AUD,1,45\n",
            "M,bg,1,45\n",              "M,,1,45\n",
            "M,a1_aud,1\n",             "M,a1_aud,1,45,0\n",
            "N,a1_aud,1,45\n"
        };
        for ( const std::string_view record : bad_records )
        {
            expect_parse_rejected( t, with_end( std::string( kPartialBody ) + std::string( record ) ) );
        }
        // The same slot id in another modality is a different slot.
        LessonV2SlotMap map {};
        CHECK( t, training::parse_lesson_v2_slot_map( with_end( std::string( kPartialBody ) + "M,a1_aud,1,45\n" ), map ).ok() );
    }

    void test_validator_rejections( TestRun& t, const training::Lesson& lesson )
    {
        const LessonV2SlotMap good = build_or_fail( t, kGoldenSeed, 2u, 2u, 2u );
        expect_map_rejected( t, LessonV2SlotMap {}, lesson );

        LessonV2SlotMap bad = good;
        bad.version = 1u;
        expect_map_rejected( t, bad, lesson );
        expect_miss( t, bad, LessonSlotModality::VisionV2It, 0u );

        // A consistent CRC does not make another version acceptable.
        bad = good;
        std::string text;
        CHECK( t, training::format_lesson_v2_slot_map( good, text ).ok() );
        const std::string version_3 = replaced( text.substr( 0u, text.rfind( "\nE," ) + 1u ), "H,version,2", "H,version,3" );
        bad.version = 3u;
        bad.crc32c = core::crc32c( version_3.data(), version_3.size() );
        expect_map_rejected( t, bad, lesson );

        bad = good;
        bad.entry_count = 0u;
        expect_map_rejected( t, bad, lesson );
        expect_miss( t, bad, LessonSlotModality::VisionV2It, 0u );

        bad = good;
        bad.entry_count = training::kLessonV2MaxSlots + 1u;
        expect_map_rejected( t, bad, lesson );
        expect_miss( t, bad, LessonSlotModality::VisionV2It, 999u );

        bad = good;
        bad.crc32c ^= 1u;
        expect_map_rejected( t, bad, lesson );

        bad = good;
        bad.seed += 1u;  // covered by the CRC
        expect_map_rejected( t, bad, lesson );

        const std::array<training::LessonSlotBinding, 7u> bad_bindings = { {
            { 5u, 208u, LessonSlotModality::AudioA1 },
            { 5u, 255u, LessonSlotModality::SpatialParAtt },
            { 5u, 24u, LessonSlotModality::AudioA1 },
            { core::kMaxSpeechTags, 44u, LessonSlotModality::AudioA1 },
            { 5u, 44u, static_cast<LessonSlotModality>( 3u ) },
            { 1u, 24u, LessonSlotModality::VisionV2It },                          // slot of entries[1]
            { 5u, good.entries[1u].neuron_id, LessonSlotModality::VisionV2It },  // neuron of entries[1]
        } };
        for ( const training::LessonSlotBinding& binding : bad_bindings )
        {
            bad = good;
            bad.entries[0u] = binding;
            expect_map_rejected( t, bad, lesson );
        }

        // The lookup itself never hands out a neuron outside the slice, validated or not.
        bad = good;
        bad.entries[0u].neuron_id = 208u;
        expect_miss( t, bad, LessonSlotModality::VisionV2It, 0u );
    }

    void test_readout_disjoint( TestRun& t, const training::Lesson& lesson )
    {
        const LessonV2SlotMap full = build_or_fail( t, kGoldenSeed, 20u, 16u, 16u );
        CHECK( t, training::validate_lesson_v2_readout_disjoint( full, lesson ).ok() );

        for ( const uint32_t neuron : { 24u, 43u, 44u, 59u, 92u, 107u, 208u, 0xFFFFFFFFu } )
        {
            training::Lesson bad = lesson;
            bad.readout_groups[1u].back() = neuron;
            CHECK( t, training::validate_lesson_v2_readout_disjoint( full, bad ).code() == Errc::Invalid );
        }
        // A group past num_classes counts too.
        training::Lesson hidden = lesson;
        hidden.readout_groups[training::kMaxClasses - 1u] = { 44u };
        CHECK( t, training::validate_lesson_v2_readout_disjoint( full, hidden ).code() == Errc::Invalid );
        CHECK( t, training::validate_lesson_v2_readout_disjoint( full, training::Lesson {} ).code() == Errc::Invalid );

        // Only bound neurons conflict, not the whole slice: A1_AUD is free here.
        const LessonV2SlotMap vision_only = build_or_fail( t, kGoldenSeed, 20u, 0u, 0u );
        training::Lesson audio_readout = lesson;
        audio_readout.readout_groups[1u] = { 44u, 59u };
        CHECK( t, training::validate_lesson_v2_readout_disjoint( vision_only, audio_readout ).ok() );
    }

    void test_lesson_v1_unchanged( TestRun& t, const training::Lesson& lesson )
    {
        CHECK_EQ( t, lesson.header.format, 1u );
        CHECK_EQ( t, lesson.num_classes, 2u );
        training::Lesson out = lesson;
        const std::string v2_body = replaced( kLessonV1Body, "H,format,1", "H,format,2" );
        CHECK( t, training::parse_lesson_v1( with_end( v2_body ), out ).code() == Errc::Invalid );
        CHECK_EQ( t, out.crc32c, lesson.crc32c );
        CHECK( t, training::parse_lesson_v1( kGoldenFull, out ).code() == Errc::Invalid );
        expect_parse_rejected( t, with_end( kLessonV1Body ) );
    }

    uint32_t draw( uint64_t& rng, size_t bound ) noexcept
    {
        return static_cast<uint32_t>( training::splitmix64_next( rng ) % bound );
    }

    std::string random_valid_text( uint64_t& rng )
    {
        LessonV2SlotMap map {};
        const uint64_t seed = training::splitmix64_next( rng );
        const uint32_t v2_it = 1u + draw( rng, 20u );
        const uint32_t a1_aud = draw( rng, 17u );
        const uint32_t par_att = draw( rng, 17u );
        std::string text;
        if ( training::build_lesson_v2_slot_map( seed, v2_it, a1_aud, par_att, map ).ok() &&
             training::format_lesson_v2_slot_map( map, text ).ok() )
        {
            return text;
        }
        return {};
    }

    // One mutation of a byte, a digit, a line or the framing. Half of them get a fresh E record, so that they reach
    // the checks behind the CRC.
    std::string mutate( const std::string& text, uint64_t& rng )
    {
        const size_t body_size = text.rfind( "\nE," ) + 1u;
        const bool resign = draw( rng, 2u ) == 0u;
        std::string out = resign ? text.substr( 0u, body_size ) : text;
        const size_t pos = draw( rng, out.size() );
        const size_t line_begin = ( pos == 0u ) ? 0u : out.rfind( '\n', pos - 1u ) + 1u;  // npos + 1 is 0
        const size_t line_size = out.find( '\n', pos ) + 1u - line_begin;
        switch ( draw( rng, 7u ) )
        {
            case 0u:
                out[pos] = static_cast<char>( draw( rng, 256u ) );
                break;
            case 1u:
                out[pos] = static_cast<char>( '0' + draw( rng, 10u ) );
                break;
            case 2u:
                out.erase( pos, 1u + draw( rng, 4u ) );
                break;
            case 3u:
                out.insert( pos, 1u, static_cast<char>( '0' + draw( rng, 10u ) ) );
                break;
            case 4u:
                out.erase( line_begin, line_size );
                break;
            case 5u:  // move a record to the end of the text
                out += out.substr( line_begin, line_size );
                out.erase( line_begin, line_size );
                break;
            default:  // repeat a record
                out.insert( line_begin, out.substr( line_begin, line_size ) );
                break;
        }
        return resign ? with_end( out ) : out;
    }

    // A rejected text leaves the output alone; an accepted one is valid and formats back to the same bytes.
    bool fuzz_outcome_ok( const std::string& text, bool& accepted )
    {
        LessonV2SlotMap out = make_sentinel();
        accepted = training::parse_lesson_v2_slot_map( text, out ).ok();
        if ( !accepted )
        {
            return maps_equal( out, make_sentinel() );
        }
        std::string again;
        return training::validate_lesson_v2_slot_map( out ).ok() && training::format_lesson_v2_slot_map( out, again ).ok() &&
               again == text;
    }

    void test_fuzzer( TestRun& t )
    {
        uint64_t rng = 0x5EED0002uLL;
        uint32_t violations = 0u;
        uint32_t accepted_count = 0u;
        uint32_t rejected_count = 0u;
        for ( uint32_t i = 0u; i < 60000u; ++i )
        {
            const std::string bad = mutate( random_valid_text( rng ), rng );
            bool accepted = false;
            violations += fuzz_outcome_ok( bad, accepted ) ? 0u : 1u;
            accepted_count += accepted ? 1u : 0u;
            rejected_count += accepted ? 0u : 1u;
        }
        CHECK_EQ( t, violations, 0u );
        // Both sides of the parser are exercised, not only the CRC check.
        CHECK( t, accepted_count > 1000u );
        CHECK( t, rejected_count > 30000u );
    }
}  // namespace

void test_training_lesson_v2_map( TestRun& t )
{
    training::Lesson lesson {};
    CHECK( t, training::parse_lesson_v1( with_end( kLessonV1Body ), lesson ).ok() );
    test_area_registry_parity( t );
    test_splitmix_parity( t );
    test_builder( t );
    test_builder_rejections( t );
    test_parse_any_order( t );
    test_widest_text( t );
    test_parse_framing_rejections( t );
    test_parse_header_rejections( t );
    test_parse_binding_rejections( t );
    test_validator_rejections( t, lesson );
    test_readout_disjoint( t, lesson );
    test_lesson_v1_unchanged( t, lesson );
    test_fuzzer( t );
}
