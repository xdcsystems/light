// SPDX-License-Identifier: MIT
// Unit tests for PR-STAGE4-02 (Teacher exam >= 196/200, Wilson 95% CI,
// pack SHA-256 enforcement, read-only 0-weight-mutation invariant, negative control,
// and deterministic JSON certificate).

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "bion_patch.hpp"
#include "check.hpp"
#include "core/crc32c.hpp"
#include "core/sha256.hpp"
#include "suites.hpp"
#include "teacher_exam.hpp"

namespace
{

std::vector<uint8_t> make_candidate_bion_bytes( TestRun& t, const uint64_t generation_id )
{
    biocore::CpuNeonFp64Backend cpu {};
    biocore::BioBackendInitConfig icfg {};
    icfg.active_neurons = 32u;
    icfg.active_compartments = 32u;
    icfg.active_synapses = 1024u;
    icfg.min_axonal_delay_ticks = training::kFusedK;
    CHECK( t, cpu.init( icfg ).ok() );
    std::vector<uint8_t> bytes {};
    CHECK( t, cpu.export_bion_v15( generation_id, 0uLL, bytes ).ok() );
    const bion_patch::Layout lay( bytes );
    const bion_patch::Field w_base = lay.w_curr();
    for ( uint16_t s = 0u; s < 1024u; ++s )
    {
        const uint16_t pre = static_cast<uint16_t>( s % 32u );
        const uint16_t post_n = static_cast<uint16_t>( ( pre + 1u + ( s / 32u ) ) % 32u );
        const bool exc = ( ( s % 5u ) != 4u );
        const double wval = ( exc && ( post_n == 4u ) ) ? 2.0 : 0.0;
        const bion_patch::Field f { w_base.section, w_base.offset + ( static_cast<std::size_t>( s ) * sizeof( double ) ) };
        bytes = bion_patch::with_value<double>( bytes, f, wval );
    }
    return bytes;
}

std::string build_exam_pack_v1( const uint32_t trial_count, const uint32_t class0_trials )
{
    std::ostringstream body {};
    body.imbue( std::locale::classic() );
    body << "H,format,1\n"
         << "H,lesson_seq,1\n"
         << "H,phase,2\n"
         << "H,base_generation,7\n"
         << "H,base_sha256,aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
         << "H,base_crc32c,1234abcd\n"
         << "H,seed,2026\n"
         << "H,da_abs_q16,16384\n"
         << "H,margin_spikes,1\n"
         << "H,stim_ticks,60\n"
         << "H,resp_begin,0\n"
         << "H,resp_end,140\n"
         << "H,trial_ticks,600\n"
         << "R,0,4\n"
         << "R,0,5\n"
         << "R,1,10\n"
         << "R,1,11\n"
         << "P,0,0,14\n"
         << "P,0,1,14\n"
         << "P,0,2,14\n"
         << "P,0,3,14\n"
         << "P,0,6,14\n"
         << "P,0,7,14\n"
         << "P,0,8,14\n"
         << "P,0,9,14\n"
         << "P,0,12,14\n"
         << "P,0,13,14\n"
         << "P,0,14,14\n"
         << "P,0,15,14\n"
         << "P,0,16,14\n"
         << "P,0,17,14\n"
         << "P,0,18,14\n"
         << "P,0,19,14\n"
         << "P,0,20,14\n"
         << "P,0,21,14\n"
         << "P,0,22,14\n"
         << "P,0,23,14\n"
         << "P,0,24,14\n"
         << "P,0,25,14\n"
         << "P,0,26,14\n"
         << "P,0,27,14\n"
         << "P,0,28,14\n"
         << "P,0,29,14\n"
         << "P,0,30,14\n"
         << "P,0,31,14\n";
    for ( uint32_t i = 0u; i < trial_count; ++i )
    {
        const uint32_t cls = ( i < class0_trials ) ? 0u : 1u;
        body << "T," << i << ",0," << cls << "\n";
    }
    const std::string payload = body.str();
    const uint32_t crc = core::crc32c( payload.data(), payload.size() );
    uint32_t line_count = 0u;
    for ( const char ch : payload )
    {
        if ( ch == '\n' )
        {
            ++line_count;
        }
    }
    std::ostringstream full {};
    full.imbue( std::locale::classic() );
    full << payload << "E," << line_count << "," << std::hex << std::nouppercase << std::setfill( '0' ) << std::setw( 8 ) << crc << "\n";
    return full.str();
}

void test_wilson_ci_and_threshold_constants( TestRun& t )
{
    CHECK_EQ( t, training::kTeacherExamProbeCount, 200u );
    CHECK_EQ( t, training::kTeacherExamPassThresholdHits, 196u );

    const training::WilsonCi95 ci196 = training::compute_wilson_ci95( 196u, 200u );
    CHECK( t, std::fabs( ci196.mean - 0.98 ) < 1e-12 );
    CHECK( t, ( ci196.low > 0.945 ) && ( ci196.low < 0.955 ) );
    CHECK( t, ( ci196.high > 0.990 ) && ( ci196.high < 0.996 ) );

    const training::WilsonCi95 ci0 = training::compute_wilson_ci95( 0u, 200u );
    CHECK( t, ci0.mean == 0.0 );
    CHECK( t, ci0.low == 0.0 );
    CHECK( t, ( ci0.high > 0.01 ) && ( ci0.high < 0.03 ) );

    const training::WilsonCi95 ci200 = training::compute_wilson_ci95( 200u, 200u );
    CHECK( t, ci200.mean == 1.0 );
    CHECK( t, ci200.high == 1.0 );
    CHECK( t, ( ci200.low > 0.98 ) && ( ci200.low < 1.0 ) );
}

void test_pack_sha_and_probe_count_validation( TestRun& t )
{
    const std::vector<uint8_t> cand = make_candidate_bion_bytes( t, 7uLL );
    const std::string pack200 = build_exam_pack_v1( 200u, 200u );
    const std::string pack200_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack200.data() ), pack200.size() );

    training::TeacherExamReport rep {};
    const std::string bad_sha( 64u, '0' );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", pack200, bad_sha, rep ).ok() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", pack200, "not-a-sha", rep ).ok() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, bad_sha, pack200, pack200_sha, rep ).ok() );

    const std::string pack199 = build_exam_pack_v1( 199u, 199u );
    const std::string pack199_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack199.data() ), pack199.size() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", pack199, pack199_sha, rep ).ok() );

    const std::string pack201 = build_exam_pack_v1( 201u, 201u );
    const std::string pack201_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack201.data() ), pack201.size() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", pack201, pack201_sha, rep ).ok() );
}

void test_exam_pass_boundary_zero_mutation_and_negative_control( TestRun& t )
{
    const std::vector<uint8_t> cand = make_candidate_bion_bytes( t, 7uLL );
    const std::string cand_sha = core::sha256_bytes_hex( cand.data(), cand.size() );

    // Exactly 196/200 hits must PASS with zero weight mutations.
    const std::string pack_pass = build_exam_pack_v1( 200u, 196u );
    const std::string pack_pass_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack_pass.data() ), pack_pass.size() );
    training::TeacherExamReport rep_pass {};
    CHECK( t, training::run_teacher_exam_from_bytes( cand, cand_sha, pack_pass, pack_pass_sha, rep_pass ).ok() );
    CHECK( t, rep_pass.pass );
    CHECK_EQ( t, rep_pass.probe_count, 200u );
    CHECK_EQ( t, rep_pass.hits, 196u );
    CHECK_EQ( t, rep_pass.incorrect, 4u );
    CHECK( t, rep_pass.zero_weight_mutations );
    CHECK_EQ( t, rep_pass.slow_stdp_passes_delta, 0uLL );
    CHECK_EQ( t, rep_pass.w_curr_hash_before, rep_pass.w_curr_hash_after );
    CHECK_EQ( t, rep_pass.w_late_hash_before, rep_pass.w_late_hash_after );
    CHECK_EQ( t, rep_pass.candidate_generation, 7uLL );
    CHECK( t, rep_pass.pack_sha256 == pack_pass_sha );
    CHECK( t, rep_pass.candidate_sha256 == cand_sha );

    // Deterministic certificate JSON across two runs.
    training::TeacherExamReport rep_pass_2 {};
    CHECK( t, training::run_teacher_exam_from_bytes( cand, cand_sha, pack_pass, pack_pass_sha, rep_pass_2 ).ok() );
    const std::string cert1 = training::format_teacher_exam_certificate_json( rep_pass );
    const std::string cert2 = training::format_teacher_exam_certificate_json( rep_pass_2 );
    CHECK( t, cert1 == cert2 );
    CHECK( t, cert1.find( R"("schema": "teacher_exam_cert_v1")" ) != std::string::npos );
    CHECK( t, cert1.find( R"("pass": true)" ) != std::string::npos );
    CHECK( t, cert1.find( R"("zero_weight_mutations": true)" ) != std::string::npos );

    // Exactly 195/200 hits must FAIL (immutable >= 196 threshold).
    const std::string pack_fail = build_exam_pack_v1( 200u, 195u );
    const std::string pack_fail_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack_fail.data() ), pack_fail.size() );
    training::TeacherExamReport rep_fail {};
    CHECK( t, training::run_teacher_exam_from_bytes( cand, cand_sha, pack_fail, pack_fail_sha, rep_fail ).ok() );
    CHECK( t, !rep_fail.pass );
    CHECK_EQ( t, rep_fail.hits, 195u );
    CHECK( t, rep_fail.zero_weight_mutations );

    // Negative control (permuted target labels) must FAIL with hits < 196.
    training::TeacherExamReport rep_neg {};
    CHECK( t, training::run_teacher_exam_negative_control( cand, pack_pass, pack_pass_sha, 42uLL, rep_neg ).ok() );
    CHECK( t, !rep_neg.pass );
    CHECK( t, rep_neg.hits < training::kTeacherExamPassThresholdHits );
    CHECK( t, rep_neg.zero_weight_mutations );
}

} // namespace

void test_teacher_exam( TestRun& t )
{
    test_wilson_ci_and_threshold_constants( t );
    test_pack_sha_and_probe_count_validation( t );
    test_exam_pass_boundary_zero_mutation_and_negative_control( t );
}
