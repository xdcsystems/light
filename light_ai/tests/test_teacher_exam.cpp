// SPDX-License-Identifier: MIT
// Unit tests for PR-STAGE4-02 (Teacher exam >= 196/200, 0 forbidden errors, Wilson 95% CI,
// pack/candidate SHA-256 enforcement, read-only 0-weight-mutation invariant, negative control
// provenance isolation, and deterministic JSON certificate).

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

std::string finalize_exam_pack_v1( const std::string& payload )
{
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

std::string build_exam_pack_v1_impl( const uint32_t trial_count,
                                     const uint32_t class0_trials,
                                     const uint32_t silent_trials,
                                     const bool single_class )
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
         << "R,0,5\n";
    if ( !single_class )
    {
        body << "R,1,10\n"
             << "R,1,11\n";
    }
    for ( uint32_t n = 0u; n < 32u; ++n )
    {
        if ( ( n != 4u ) && ( n != 5u ) && ( n != 10u ) && ( n != 11u ) )
        {
            body << "P,0," << n << ",14\n";
        }
    }
    if ( silent_trials > 0u )
    {
        // Pattern 1 drives zero excitatory current into readout neurons -> NoResponse.
        body << "P,1,0,1\n";
    }
    for ( uint32_t i = 0u; i < trial_count; ++i )
    {
        const bool is_silent = ( i >= ( trial_count - silent_trials ) );
        const uint32_t pat = is_silent ? 1u : 0u;
        const uint32_t cls = ( single_class || ( i < class0_trials ) ) ? 0u : 1u;
        body << "T," << i << "," << pat << "," << cls << "\n";
    }
    return finalize_exam_pack_v1( body.str() );
}

std::string build_exam_pack_v1( const uint32_t trial_count, const uint32_t class0_trials )
{
    return build_exam_pack_v1_impl( trial_count, class0_trials, 0u, false );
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
    std::string upper_pack_sha = pack200_sha;
    for ( char& ch : upper_pack_sha )
    {
        if ( ( ch >= 'a' ) && ( ch <= 'f' ) )
        {
            ch = static_cast<char>( ch - 'a' + 'A' );
        }
    }

    training::TeacherExamReport rep {};
    const std::string bad_sha( 64u, '0' );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", "", pack200_sha, rep ).ok() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", pack200, bad_sha, rep ).ok() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", pack200, upper_pack_sha, rep ).ok() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", pack200, "not-a-sha", rep ).ok() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, bad_sha, pack200, pack200_sha, rep ).ok() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, upper_pack_sha, pack200, pack200_sha, rep ).ok() );

    // Corrupt candidate .bion bytes must fail closed.
    std::vector<uint8_t> corrupt_cand = cand;
    corrupt_cand[0] ^= 0xFFu;
    CHECK( t, !training::run_teacher_exam_from_bytes( corrupt_cand, "", pack200, pack200_sha, rep ).ok() );

    const std::string pack199 = build_exam_pack_v1( 199u, 199u );
    const std::string pack199_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack199.data() ), pack199.size() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", pack199, pack199_sha, rep ).ok() );

    const std::string pack201 = build_exam_pack_v1( 201u, 201u );
    const std::string pack201_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack201.data() ), pack201.size() );
    CHECK( t, !training::run_teacher_exam_from_bytes( cand, "", pack201, pack201_sha, rep ).ok() );
}

void test_forbidden_errors_gate_and_json( TestRun& t )
{
    // Pure gate contract: hits >= 196 with forbidden_errors > 0 MUST fail.
    training::TeacherExamReport gate_rep {};
    gate_rep.zero_weight_mutations = true;
    gate_rep.trial_exit_code = training::kTrialExitOk;
    gate_rep.probe_count = training::kTeacherExamProbeCount;
    gate_rep.hits = training::kTeacherExamPassThresholdHits;
    gate_rep.forbidden_errors = 0u;
    CHECK( t, training::compute_teacher_exam_pass( gate_rep ) );
    gate_rep.forbidden_errors = 1u;
    CHECK( t, !training::compute_teacher_exam_pass( gate_rep ) );
    gate_rep.forbidden_errors = 0u;
    gate_rep.trial_exit_code = 1;
    CHECK( t, !training::compute_teacher_exam_pass( gate_rep ) );

    // End-to-end: 196 hits + 4 NoResponse trials -> forbidden_errors == 4 -> pass MUST be false.
    const std::vector<uint8_t> cand = make_candidate_bion_bytes( t, 7uLL );
    const std::string cand_sha = core::sha256_bytes_hex( cand.data(), cand.size() );
    const std::string pack_nr = build_exam_pack_v1_impl( 200u, 196u, 4u, false );
    const std::string pack_nr_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack_nr.data() ), pack_nr.size() );

    training::TeacherExamReport rep_nr {};
    CHECK( t, training::run_teacher_exam_from_bytes( cand, cand_sha, pack_nr, pack_nr_sha, rep_nr ).ok() );
    CHECK_EQ( t, rep_nr.hits, 196u );
    CHECK_EQ( t, rep_nr.no_response, 4u );
    CHECK_EQ( t, rep_nr.forbidden_errors, 4u );
    CHECK( t, rep_nr.zero_weight_mutations );
    CHECK( t, !rep_nr.pass );

    const std::string json_nr = training::format_teacher_exam_certificate_json( rep_nr );
    CHECK( t, json_nr.find( R"("forbidden_errors": 4)" ) != std::string::npos );
    CHECK( t, json_nr.find( R"("pass": false)" ) != std::string::npos );
}

void test_exam_pass_boundary_zero_mutation_and_negative_control( TestRun& t )
{
    const std::vector<uint8_t> cand = make_candidate_bion_bytes( t, 7uLL );
    const std::string cand_sha = core::sha256_bytes_hex( cand.data(), cand.size() );
    const std::string bad_sha( 64u, '0' );

    // Exactly 196/200 hits with 0 forbidden errors must PASS with zero weight mutations.
    const std::string pack_pass = build_exam_pack_v1( 200u, 196u );
    const std::string pack_pass_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack_pass.data() ), pack_pass.size() );
    training::TeacherExamReport rep_pass {};
    CHECK( t, training::run_teacher_exam_from_bytes( cand, cand_sha, pack_pass, pack_pass_sha, rep_pass ).ok() );
    CHECK( t, rep_pass.pass );
    CHECK( t, !rep_pass.negative_control );
    CHECK_EQ( t, rep_pass.probe_count, 200u );
    CHECK_EQ( t, rep_pass.hits, 196u );
    CHECK_EQ( t, rep_pass.incorrect, 4u );
    CHECK_EQ( t, rep_pass.forbidden_errors, 0u );
    CHECK_EQ( t, rep_pass.trial_exit_code, training::kTrialExitOk );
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
    CHECK( t, cert1.find( R"("negative_control": false)" ) != std::string::npos );
    CHECK( t, cert1.find( R"("forbidden_errors": 0)" ) != std::string::npos );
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

    // Negative control: enforces expected_candidate_sha256, rejects class_count <= 1, isolates schema/provenance.
    training::TeacherExamReport rep_neg {};
    CHECK( t, !training::run_teacher_exam_negative_control( cand, bad_sha, pack_pass, pack_pass_sha, 42uLL, rep_neg ).ok() );
    CHECK( t, training::run_teacher_exam_negative_control( cand, cand_sha, pack_pass, pack_pass_sha, 42uLL, rep_neg ).ok() );
    CHECK( t, !rep_neg.pass );
    CHECK( t, rep_neg.negative_control );
    CHECK_EQ( t, rep_neg.negative_control_seed, 42uLL );
    CHECK( t, rep_neg.hits < training::kTeacherExamPassThresholdHits );
    CHECK( t, rep_neg.zero_weight_mutations );

    const std::string neg_json = training::format_teacher_exam_certificate_json( rep_neg );
    CHECK( t, neg_json.find( R"("schema": "teacher_exam_negative_control_v1")" ) != std::string::npos );
    CHECK( t, neg_json.find( R"("negative_control": true)" ) != std::string::npos );
    CHECK( t, neg_json.find( R"("negative_control_seed": 42)" ) != std::string::npos );
    CHECK( t, neg_json.find( R"("pass": false)" ) != std::string::npos );

    // Single-class pack rejected in negative-control mode.
    const std::string pack_1c = build_exam_pack_v1_impl( 200u, 200u, 0u, true );
    const std::string pack_1c_sha =
        core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( pack_1c.data() ), pack_1c.size() );
    CHECK( t, !training::run_teacher_exam_negative_control( cand, cand_sha, pack_1c, pack_1c_sha, 42uLL, rep_neg ).ok() );
}

} // namespace

void test_teacher_exam( TestRun& t )
{
    test_wilson_ci_and_threshold_constants( t );
    test_pack_sha_and_probe_count_validation( t );
    test_forbidden_errors_gate_and_json( t );
    test_exam_pass_boundary_zero_mutation_and_negative_control( t );
}
