// SPDX-License-Identifier: MIT
// tests/test_training_lesson.cpp
// Unit tests and 100k-iteration fuzzer for PR-TRAIN-00 Part 1 (Lesson v1 format
// parser and T3 readout-to-stimulus connectivity check).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/basal_ganglia.hpp"
#include "biocore/gen0_seed.hpp"
#include "check.hpp"
#include "core/crc32c.hpp"
#include "suites.hpp"
#include "training/lesson_format.hpp"

namespace
{
    static_assert( training::kValidNeuronLimit == biocore::kBgBaseNeuron,
                   "lesson neuron limit must match basal ganglia slice start" );

    // Verbatim minimal canonical fixture produced by lesson_v1.serialize_lesson_v1
    // (ag_020_teach_01a_v3.patch, scripts/teacher/test_teacher.py:73-112).
    inline constexpr const char* kMinimalLessonV1 =
        "H,format,1\n"
        "H,lesson_seq,17\n"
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
        "R,0,4\n"
        "R,0,5\n"
        "R,0,6\n"
        "R,0,7\n"
        "R,1,20\n"
        "R,1,21\n"
        "R,1,22\n"
        "R,1,23\n"
        "B,4,6\n"
        "B,5,6\n"
        "B,6,6\n"
        "B,7,6\n"
        "B,20,6\n"
        "B,21,6\n"
        "B,22,6\n"
        "B,23,6\n"
        "P,0,0,12\n"
        "P,0,1,11.5\n"
        "P,0,2,11\n"
        "P,0,3,10.5\n"
        "P,1,16,12\n"
        "P,1,17,11.5\n"
        "P,1,18,11\n"
        "P,1,19,10.5\n"
        "T,0,0,0\n"
        "T,1,1,1\n"
        "E,39,7128bd9c\n";

    // Verbatim compiled fixture produced by generate.py (seed=2026, total_trials=15)
    // + compile_lesson.py from ag_020_teach_01a_v3.patch (non-contiguous pattern IDs).
    inline constexpr const char* kCompiledLessonV1 =
        "H,format,1\n"
        "H,lesson_seq,1\n"
        "H,phase,1\n"
        "H,base_generation,0\n"
        "H,base_sha256,0000000000000000000000000000000000000000000000000000000000000000\n"
        "H,base_crc32c,e3069283\n"
        "H,seed,2026\n"
        "H,da_abs_q16,16384\n"
        "H,margin_spikes,2\n"
        "H,stim_ticks,2000\n"
        "H,resp_begin,1000\n"
        "H,resp_end,3000\n"
        "H,trial_ticks,10500\n"
        "R,0,4\n"
        "R,0,5\n"
        "R,0,6\n"
        "R,0,7\n"
        "R,1,20\n"
        "R,1,21\n"
        "R,1,22\n"
        "R,1,23\n"
        "B,4,6\n"
        "B,5,6\n"
        "B,6,6\n"
        "B,7,6\n"
        "B,20,6\n"
        "B,21,6\n"
        "B,22,6\n"
        "B,23,6\n"
        "P,0,0,9.976\n"
        "P,0,1,11.51\n"
        "P,0,2,11.547\n"
        "P,0,3,12.94\n"
        "P,0,16,2.326\n"
        "P,1,0,13.079\n"
        "P,1,1,11.986\n"
        "P,1,2,11.182\n"
        "P,1,3,11.79\n"
        "P,1,16,2.127\n"
        "P,3,0,12.759\n"
        "P,3,1,12.241\n"
        "P,3,2,12.218\n"
        "P,3,3,10.341\n"
        "P,3,16,1.521\n"
        "P,4,0,2.085\n"
        "P,4,16,13.496\n"
        "P,4,17,10.927\n"
        "P,4,18,11.005\n"
        "P,4,19,12.484\n"
        "P,5,0,1.037\n"
        "P,5,16,9.859\n"
        "P,5,17,11.652\n"
        "P,5,18,10.65\n"
        "P,5,19,10.064\n"
        "P,6,0,2.301\n"
        "P,6,16,12.343\n"
        "P,6,17,10.954\n"
        "P,6,18,11.189\n"
        "P,6,19,11.095\n"
        "P,7,0,2.375\n"
        "P,7,16,11.202\n"
        "P,7,17,12.71\n"
        "P,7,18,12.967\n"
        "P,7,19,13.002\n"
        "T,0,3,0\n"
        "T,1,6,1\n"
        "T,2,0,0\n"
        "T,3,1,0\n"
        "T,4,3,0\n"
        "T,5,5,1\n"
        "T,6,7,1\n"
        "T,7,0,0\n"
        "T,8,0,0\n"
        "T,9,4,1\n"
        "T,10,7,1\n"
        "T,11,4,1\n"
        "E,76,eaf86bab\n";

    std::string hex8_lower( uint32_t value )
    {
        constexpr std::string_view hex_digits = "0123456789abcdef";
        std::string out( 8u, '0' );
        for ( size_t i = 0u; i < 8u; ++i )
        {
            const uint32_t shift = static_cast<uint32_t>( ( 7u - i ) * 4u );
            out[i] = hex_digits[( value >> shift ) & 0xFu];
        }
        return out;
    }

    std::string finalize_body_with_e( const std::string& body )
    {
        uint32_t lines = 0u;
        for ( const char ch : body )
        {
            if ( ch == '\n' )
            {
                lines += 1u;
            }
        }
        const uint32_t crc = core::crc32c( body.data(), body.size() );
        std::string out = body;
        out += "E,";
        out += std::to_string( lines );
        out += ",";
        out += hex8_lower( crc );
        out += "\n";
        return out;
    }

    std::string body_of_minimal()
    {
        const std::string full( kMinimalLessonV1 );
        const size_t e_pos = full.rfind( "\nE," );
        return full.substr( 0u, e_pos + 1u );
    }

    std::string replace_once( const std::string& src, std::string_view from, std::string_view to )
    {
        std::string out = src;
        const size_t pos = out.find( from );
        if ( pos != std::string::npos )
        {
            out.replace( pos, from.size(), to );
        }
        return out;
    }

    std::vector<training::LessonEdge> make_gen0_edges()
    {
        std::vector<training::LessonEdge> edges;
        edges.reserve( biocore::kGen0DefaultSynapses );
        for ( uint32_t pre = 0u; pre < biocore::kGen0DefaultNeurons; ++pre )
        {
            for ( uint32_t offset = 1u; offset <= 4u; ++offset )
            {
                const uint32_t post = ( pre + offset ) % biocore::kGen0DefaultNeurons;
                edges.push_back( training::LessonEdge { pre, post } );
            }
        }
        return edges;
    }

    bool header_equals( const training::LessonHeader& a, const training::LessonHeader& b ) noexcept
    {
        return a.format == b.format && a.lesson_seq == b.lesson_seq && a.phase == b.phase &&
               a.base_generation == b.base_generation && a.base_sha256 == b.base_sha256 &&
               a.base_crc32c == b.base_crc32c && a.base_crc32c_hex == b.base_crc32c_hex &&
               a.seed == b.seed && a.da_abs_q16 == b.da_abs_q16 && a.margin_spikes == b.margin_spikes &&
               a.stim_ticks == b.stim_ticks && a.resp_begin == b.resp_begin &&
               a.resp_end == b.resp_end && a.trial_ticks == b.trial_ticks;
    }

    bool biases_equal( const std::vector<training::LessonBias>& a,
                       const std::vector<training::LessonBias>& b ) noexcept
    {
        return std::equal( a.begin(), a.end(), b.begin(), b.end(),
                           []( const training::LessonBias& lhs, const training::LessonBias& rhs ) {
                               return lhs.neuron == rhs.neuron && lhs.bias_na == rhs.bias_na;
                           } );
    }

    bool patterns_equal( const std::vector<training::LessonPattern>& a,
                         const std::vector<training::LessonPattern>& b ) noexcept
    {
        return std::equal( a.begin(), a.end(), b.begin(), b.end(),
                           []( const training::LessonPattern& lhs, const training::LessonPattern& rhs ) {
                               if ( lhs.pattern_id != rhs.pattern_id )
                               {
                                   return false;
                               }
                               return std::equal( lhs.currents.begin(), lhs.currents.end(),
                                                  rhs.currents.begin(), rhs.currents.end(),
                                                  []( const training::LessonCurrent& lc,
                                                      const training::LessonCurrent& rc ) {
                                                      return lc.neuron == rc.neuron &&
                                                             lc.current_na == rc.current_na;
                                                  } );
                           } );
    }

    bool trials_equal( const std::vector<training::LessonTrial>& a,
                       const std::vector<training::LessonTrial>& b ) noexcept
    {
        return std::equal( a.begin(), a.end(), b.begin(), b.end(),
                           []( const training::LessonTrial& lhs, const training::LessonTrial& rhs ) {
                               return lhs.idx == rhs.idx && lhs.pattern_id == rhs.pattern_id &&
                                      lhs.class_id == rhs.class_id;
                           } );
    }

    bool lesson_equals_sentinel( const training::Lesson& a, const training::Lesson& b ) noexcept
    {
        return header_equals( a.header, b.header ) &&
               a.num_classes == b.num_classes &&
               a.readout_groups == b.readout_groups &&
               biases_equal( a.biases, b.biases ) &&
               patterns_equal( a.patterns, b.patterns ) &&
               trials_equal( a.trials, b.trials ) &&
               a.record_count == b.record_count &&
               a.crc32c == b.crc32c &&
               a.crc32c_hex == b.crc32c_hex;
    }

    void expect_rejected_atomic( TestRun& t, const training::Lesson& sentinel, std::string_view bad_input )
    {
        training::Lesson out = sentinel;
        const Status st = training::parse_lesson_v1( bad_input, out );
        CHECK( t, !st.ok() );
        CHECK( t, st.code() == Errc::Invalid );
        CHECK( t, lesson_equals_sentinel( out, sentinel ) );
    }

    uint64_t next_xorshift64( uint64_t& state ) noexcept
    {
        state ^= state << 13u;
        state ^= state >> 7u;
        state ^= state << 17u;
        return state;
    }

    void test_canonical_fixtures( TestRun& t )
    {
        const std::vector<training::LessonEdge> gen0 = make_gen0_edges();

        training::Lesson min_lesson {};
        const Status st_min = training::parse_lesson_v1( kMinimalLessonV1, min_lesson );
        CHECK( t, st_min.ok() );
        CHECK( t, min_lesson.header.format == 1u );
        CHECK( t, min_lesson.header.lesson_seq == 17u );
        CHECK( t, min_lesson.header.phase == 1u );
        CHECK( t, min_lesson.header.base_generation == 0u );
        CHECK( t, std::string_view( min_lesson.header.base_crc32c_hex.data() ) == "1234abcd" );
        CHECK( t, min_lesson.header.base_crc32c == 0x1234abcdu );
        CHECK( t, min_lesson.header.seed == 42u );
        CHECK( t, min_lesson.header.da_abs_q16 == 16384u );
        CHECK( t, std::fabs( min_lesson.header.da_abs() - 0.25 ) < 1e-12 );
        CHECK( t, min_lesson.num_classes == 2u );
        CHECK( t, min_lesson.readout_groups[0u].size() == 4u );
        CHECK( t, min_lesson.biases.size() == 8u );
        CHECK( t, min_lesson.patterns.size() == 2u );
        CHECK( t, min_lesson.trials.size() == 2u );
        CHECK( t, min_lesson.record_count == 39u );
        CHECK( t, min_lesson.crc32c == 0x7128bd9cu );
        CHECK( t, training::validate_lesson_readout_connectivity( min_lesson, gen0 ).ok() );

        training::Lesson comp {};
        const Status st_comp = training::parse_lesson_v1( kCompiledLessonV1, comp );
        CHECK( t, st_comp.ok() );
        CHECK( t, comp.header.lesson_seq == 1u );
        CHECK( t, comp.header.seed == 2026u );
        CHECK( t, comp.header.base_crc32c == 0xe3069283u );
        CHECK( t, comp.patterns.size() == 7u );
        CHECK( t, comp.find_pattern( 2u ) == nullptr );
        const training::LessonPattern* pat3 = comp.find_pattern( 3u );
        CHECK( t, pat3 != nullptr );
        CHECK( t, pat3 != nullptr && pat3->currents.size() == 5u );
        CHECK( t, comp.trials.size() == 12u );
        CHECK( t, comp.record_count == 76u );
        CHECK( t, comp.crc32c == 0xeaf86babu );
        CHECK( t, training::validate_lesson_readout_connectivity( comp, gen0 ).ok() );
    }

    void test_lexical_and_framing_rejections( TestRun& t, const training::Lesson& sentinel )
    {
        const std::string body = body_of_minimal();
        expect_rejected_atomic( t, sentinel, "" );
        expect_rejected_atomic( t, sentinel, std::string( training::kMaxLessonBytes + 1u, 'a' ) );
        const std::string no_lf = std::string( kMinimalLessonV1 ).substr( 0u, std::string( kMinimalLessonV1 ).size() - 1u );
        expect_rejected_atomic( t, sentinel, no_lf );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "\n", "\r\n" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( body + "#comment\n" ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,seed,42\n", "H,seed,42 #c\n" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,seed,42", "H,seed, 42" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,seed,42", "H,seed,\t42" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( body + "\n" ) );
        expect_rejected_atomic( t, sentinel, std::string( kMinimalLessonV1 ) + "T,2,0,0\n" );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,seed,42", "H,seed,+42" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,seed,42", "H,seed,042" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "1234abcd", "1234ABCD" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "P,0,0,12", "P,0,0,1e1" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "P,0,0,12", "P,0,0,nan" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "P,0,0,12", "P,0,0,inf" ) ) );
    }

    void test_header_and_section_rejections( TestRun& t, const training::Lesson& sentinel )
    {
        const std::string body = body_of_minimal();
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,format,1", "H,format,2" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,lesson_seq,17", "H,lesson_seq,0" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,phase,1", "H,phase,0" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,phase,1", "H,phase,3" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,da_abs_q16,16384", "H,da_abs_q16,16385" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,margin_spikes,2", "H,margin_spikes,0" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,stim_ticks,2000", "H,stim_ticks,2005" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,resp_end,3000", "H,resp_end,1000" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,trial_ticks,10500", "H,trial_ticks,3000" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,seed,42\n", "H,seed,42\nH,seed,42\n" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "H,seed,42\n", "H,unknown,1\n" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( body + "X,1,2\n" ) );
        expect_rejected_atomic( t, sentinel, replace_once( kMinimalLessonV1, "E,39,7128bd9c", "E,38,7128bd9c" ) );
        expect_rejected_atomic( t, sentinel, replace_once( kMinimalLessonV1, "E,39,7128bd9c", "E,39,00000000" ) );
    }

    void test_t2_consistency_and_bounds( TestRun& t, const training::Lesson& sentinel )
    {
        const std::string body = body_of_minimal();
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "R,1,23", "R,1,208" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "R,1,23", "R,1,4" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "R,0,7", "R,0,4" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "P,0,0,12", "P,0,4,12" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "P,0,0,12", "P,0,0,14.000001" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "P,0,0,12", "P,0,0,0" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "B,4,6", "B,4,8" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "B,4,6\n", "B,4,6\nB,4,5\n" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "T,1,1,1", "T,1,99,1" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "T,1,1,1", "T,1,1,2" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "T,1,1,1", "T,2,1,1" ) ) );
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( replace_once( body, "T,1,1,1\n", "T,1,0,0\n" ) ) );

        // Optional biases (0 B lines) and boundary values (da=0, current=14, phase=2) must pass.
        std::string no_bias = replace_once( body, "H,phase,1", "H,phase,2" );
        no_bias = replace_once( no_bias, "H,da_abs_q16,16384", "H,da_abs_q16,0" );
        no_bias = replace_once( no_bias, "P,0,0,12", "P,0,0,14" );
        no_bias = replace_once( no_bias, "B,4,6\nB,5,6\nB,6,6\nB,7,6\nB,20,6\nB,21,6\nB,22,6\nB,23,6\n", "" );
        training::Lesson ok_lesson {};
        CHECK( t, training::parse_lesson_v1( finalize_body_with_e( no_bias ), ok_lesson ).ok() );
        CHECK( t, ok_lesson.biases.empty() );
        CHECK( t, ok_lesson.header.phase == 2u );
    }

    void test_trial_limit_and_t3_connectivity( TestRun& t, const training::Lesson& sentinel )
    {
        // Exactly 1000 trials passes; 1001 trials fails.
        std::string base = body_of_minimal();
        base = replace_once( base, "T,0,0,0\nT,1,1,1\n", "" );
        std::string trials_1000 = base;
        for ( uint32_t i = 0u; i < 1000u; ++i )
        {
            const uint32_t cls = i & 1u;
            trials_1000 += "T," + std::to_string( i ) + "," + std::to_string( cls ) + "," + std::to_string( cls ) + "\n";
        }
        training::Lesson parsed_1000 {};
        CHECK( t, training::parse_lesson_v1( finalize_body_with_e( trials_1000 ), parsed_1000 ).ok() );
        CHECK( t, parsed_1000.trials.size() == 1000u );

        const std::string trials_1001 = trials_1000 + "T,1000,0,0\n";
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( trials_1001 ) );

        // T3 connectivity checks.
        const std::vector<training::LessonEdge> gen0 = make_gen0_edges();
        CHECK( t, training::validate_lesson_readout_connectivity( sentinel, gen0 ).ok() );
        CHECK( t, !training::validate_lesson_readout_connectivity( sentinel, nullptr, 1u ).ok() );
        CHECK( t, !training::validate_lesson_readout_connectivity( sentinel, nullptr, 0u ).ok() );
        CHECK( t, !training::validate_lesson_readout_connectivity( sentinel, {} ).ok() );

        // Remove all incoming edges to readout neuron 23 -> must fail T3.
        std::vector<training::LessonEdge> broken_edges;
        broken_edges.reserve( gen0.size() );
        for ( const training::LessonEdge& edge : gen0 )
        {
            if ( edge.post != 23u )
            {
                broken_edges.push_back( edge );
            }
        }
        CHECK( t, !training::validate_lesson_readout_connectivity( sentinel, broken_edges ).ok() );

        // Custom minimal edge list connecting every readout neuron in sentinel -> must pass.
        const std::vector<training::LessonEdge> custom_edges = {
            { 0u, 4u },  { 0u, 5u },  { 1u, 6u },  { 2u, 7u },
            { 16u, 20u }, { 17u, 21u }, { 18u, 22u }, { 19u, 23u }
        };
        CHECK( t, training::validate_lesson_readout_connectivity( sentinel, custom_edges ).ok() );
    }

    std::string build_random_valid_lesson( uint64_t& rng )
    {
        const uint32_t num_classes = 2u + static_cast<uint32_t>( next_xorshift64( rng ) % 7u );
        const uint32_t phase = 1u + static_cast<uint32_t>( next_xorshift64( rng ) & 1u );
        const uint32_t da_q16 = static_cast<uint32_t>( next_xorshift64( rng ) % ( training::kMaxDaAbsQ16 + 1u ) );
        const uint32_t margin = 1u + static_cast<uint32_t>( next_xorshift64( rng ) % 20u );
        const uint32_t resp_b = 10u * static_cast<uint32_t>( next_xorshift64( rng ) % 20u );
        const uint32_t resp_e = resp_b + 10u * ( 1u + static_cast<uint32_t>( next_xorshift64( rng ) % 30u ) );
        const uint32_t stim_steps = resp_e / 10u;
        const uint32_t stim = 10u * ( 1u + static_cast<uint32_t>( next_xorshift64( rng ) % stim_steps ) );
        const uint32_t tt = resp_e + 10u + 10u * static_cast<uint32_t>( next_xorshift64( rng ) % 20u );

        std::string body;
        body.reserve( 1024u );
        body += "H,format,1\nH,lesson_seq," + std::to_string( 1u + ( next_xorshift64( rng ) % 10000u ) ) + "\n";
        body += "H,phase," + std::to_string( phase ) + "\nH,base_generation,0\n";
        body += "H,base_sha256,0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n";
        body += "H,base_crc32c,e3069283\nH,seed," + std::to_string( next_xorshift64( rng ) ) + "\n";
        body += "H,da_abs_q16," + std::to_string( da_q16 ) + "\nH,margin_spikes," + std::to_string( margin ) + "\n";
        body += "H,stim_ticks," + std::to_string( stim ) + "\nH,resp_begin," + std::to_string( resp_b ) + "\n";
        body += "H,resp_end," + std::to_string( resp_e ) + "\nH,trial_ticks," + std::to_string( tt ) + "\n";

        for ( uint32_t c = 0u; c < num_classes; ++c )
        {
            const uint32_t r_neuron = ( c * 16u ) + 4u;
            body += "R," + std::to_string( c ) + "," + std::to_string( r_neuron ) + "\n";
        }
        if ( ( next_xorshift64( rng ) & 1u ) != 0u )
        {
            const uint32_t b_milli = static_cast<uint32_t>( next_xorshift64( rng ) % 8000u );
            const std::string frac3 = std::to_string( 1000u + ( b_milli % 1000u ) ).substr( 1u );
            body += "B,4," + std::to_string( b_milli / 1000u ) + "." + frac3 + "\n";
        }
        for ( uint32_t c = 0u; c < num_classes; ++c )
        {
            const uint32_t s_neuron = c * 16u;
            const uint32_t cur_milli = 1u + static_cast<uint32_t>( next_xorshift64( rng ) % 14000u );
            const std::string frac3 = std::to_string( 1000u + ( cur_milli % 1000u ) ).substr( 1u );
            body += "P," + std::to_string( c * 2u ) + "," + std::to_string( s_neuron ) + "," +
                    std::to_string( cur_milli / 1000u ) + "." + frac3 + "\n";
        }
        for ( uint32_t c = 0u; c < num_classes; ++c )
        {
            body += "T," + std::to_string( c ) + "," + std::to_string( c * 2u ) + "," + std::to_string( c ) + "\n";
        }
        return finalize_body_with_e( body );
    }

    std::string replace_line_by_prefix( const std::string& body,
                                        std::string_view prefix,
                                        std::string_view replacement )
    {
        const size_t pos = body.find( prefix );
        if ( pos == std::string::npos )
        {
            return body;
        }
        const size_t lf = body.find( '\n', pos );
        if ( lf == std::string::npos )
        {
            return body;
        }
        std::string out = body;
        out.replace( pos, lf - pos, replacement );
        return out;
    }

    std::string insert_before_marker( const std::string& body,
                                      std::string_view marker,
                                      std::string_view line )
    {
        const size_t pos = body.find( marker );
        if ( pos == std::string::npos )
        {
            return body + std::string( line );
        }
        std::string out = body;
        out.insert( pos + 1u, line );
        return out;
    }

    std::string corrupt_lesson_recomputed_crc( const std::string& sample, uint32_t submode )
    {
        const size_t e_pos = sample.rfind( "\nE," );
        const std::string body = ( e_pos == std::string::npos ) ? sample : sample.substr( 0u, e_pos + 1u );
        switch ( submode )
        {
            case 0u:
                return finalize_body_with_e( replace_line_by_prefix( body, "H,da_abs_q16,", "H,da_abs_q16,16385" ) );
            case 1u:
                return finalize_body_with_e( replace_line_by_prefix( body, "H,stim_ticks,", "H,stim_ticks,15" ) );
            case 2u:
                return finalize_body_with_e( replace_line_by_prefix( body, "H,phase,", "H,phase,0" ) );
            case 3u:
                return finalize_body_with_e( insert_before_marker( body, "\nT,", "P,999,4,1.0\n" ) );
            case 4u:
                return finalize_body_with_e( insert_before_marker( body, "\nT,", "P,777,10,14.5\n" ) );
            case 5u:
                return finalize_body_with_e( insert_before_marker( body, "\nT,", "P,888,12,2.0\n" ) );
            case 6u:
                return finalize_body_with_e( insert_before_marker( body, "\nP,", "B,0,8.0\n" ) );
            default:
                return finalize_body_with_e( body + "T,999,99999,0\n" );
        }
    }

    std::string corrupt_lesson( std::string sample, uint64_t& rng )
    {
        const uint32_t mode = static_cast<uint32_t>( next_xorshift64( rng ) % 10u );
        switch ( mode )
        {
            case 0u:
                return sample.substr( 0u, static_cast<size_t>( next_xorshift64( rng ) % sample.size() ) );
            case 1u:
            {
                const size_t pos = static_cast<size_t>( next_xorshift64( rng ) % sample.size() );
                sample[pos] = static_cast<char>( static_cast<unsigned char>( sample[pos] ) ^ 0x01u );
                return sample;
            }
            case 2u:
            {
                const size_t pos = static_cast<size_t>( next_xorshift64( rng ) % sample.size() );
                sample.insert( pos, 1u, ( ( next_xorshift64( rng ) & 1u ) != 0u ) ? '#' : ' ' );
                return sample;
            }
            case 3u:
                return replace_once( sample, "\n", "\r\n" );
            case 4u:
                return sample + "Z,0,0\n";
            case 5u:
            {
                const size_t len = static_cast<size_t>( next_xorshift64( rng ) % 128u );
                std::string junk( len, '\0' );
                for ( size_t i = 0u; i < len; ++i )
                {
                    junk[i] = static_cast<char>( next_xorshift64( rng ) & 0xFFu );
                }
                return junk;
            }
            default:
            {
                const uint32_t submode = static_cast<uint32_t>( next_xorshift64( rng ) % 8u );
                return corrupt_lesson_recomputed_crc( sample, submode );
            }
        }
    }

    void test_pattern_limit_rejection( TestRun& t, const training::Lesson& sentinel )
    {
        const std::string base = body_of_minimal();
        const size_t p_pos = base.find( "\nP," );
        CHECK( t, p_pos != std::string::npos );
        std::string body = base.substr( 0u, p_pos + 1u );
        for ( uint32_t pid = 0u; pid <= static_cast<uint32_t>( training::kMaxPatterns ); ++pid )
        {
            body += "P," + std::to_string( pid ) + ",0,4.0\n";
        }
        body += "T,0,0,0\n";
        expect_rejected_atomic( t, sentinel, finalize_body_with_e( body ) );
    }

    void test_fuzzer_100k( TestRun& t, const training::Lesson& sentinel )
    {
        uint64_t rng = 0x9E3779B97F4A7C15uLL;
        const std::vector<training::LessonEdge> gen0 = make_gen0_edges();
        uint32_t valid_ok = 0u;
        uint32_t corrupt_rejected = 0u;
        uint32_t atomic_violations = 0u;

        for ( uint32_t i = 0u; i < 50000u; ++i )
        {
            const std::string valid = build_random_valid_lesson( rng );
            training::Lesson parsed {};
            if ( training::parse_lesson_v1( valid, parsed ).ok() &&
                 training::validate_lesson_readout_connectivity( parsed, gen0 ).ok() )
            {
                valid_ok += 1u;
            }

            const std::string bad = corrupt_lesson( valid, rng );
            training::Lesson out = sentinel;
            const Status bad_st = training::parse_lesson_v1( bad, out );
            if ( !bad_st.ok() )
            {
                corrupt_rejected += 1u;
                if ( !lesson_equals_sentinel( out, sentinel ) )
                {
                    atomic_violations += 1u;
                }
            }
        }
        CHECK( t, valid_ok == 50000u );
        CHECK( t, corrupt_rejected == 50000u );
        CHECK( t, atomic_violations == 0u );
    }

    void test_entry075_n5_stim_gt_resp_end_rejected( TestRun& t, const training::Lesson& sentinel )
    {
        const std::string body = body_of_minimal();
        const std::string bad_stim =
            finalize_body_with_e( replace_once( body, "H,stim_ticks,2000", "H,stim_ticks,3010" ) );
        expect_rejected_atomic( t, sentinel, bad_stim );

        // Boundary stim_ticks == resp_end remains valid.
        const std::string eq_stim =
            finalize_body_with_e( replace_once( body, "H,stim_ticks,2000", "H,stim_ticks,3000" ) );
        training::Lesson parsed {};
        CHECK( t, training::parse_lesson_v1( eq_stim, parsed ).ok() );
        CHECK_EQ( t, parsed.header.stim_ticks, 3000u );
    }
}  // namespace

void test_training_lesson( TestRun& t )
{
    test_canonical_fixtures( t );
    training::Lesson sentinel {};
    CHECK( t, training::parse_lesson_v1( kMinimalLessonV1, sentinel ).ok() );
    test_lexical_and_framing_rejections( t, sentinel );
    test_header_and_section_rejections( t, sentinel );
    test_t2_consistency_and_bounds( t, sentinel );
    test_trial_limit_and_t3_connectivity( t, sentinel );
    test_pattern_limit_rejection( t, sentinel );
    test_entry075_n5_stim_gt_resp_end_rejected( t, sentinel );
    test_fuzzer_100k( t, sentinel );
}
