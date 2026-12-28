// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/bion_format.hpp"
#include "core/sha256.hpp"
#include "core/status.hpp"
#include "training/lesson_format.hpp"
#include "training_trial.hpp"

namespace training
{

inline constexpr uint32_t kTeacherExamProbeCount = 200u;
inline constexpr uint32_t kTeacherExamPassThresholdHits = 196u;
inline constexpr double kTeacherExamWilsonZ95 = 1.959963984540054;
inline constexpr const char* kTeacherExamCertSchema = "teacher_exam_cert_v1";
inline constexpr const char* kTeacherExamNegControlSchema = "teacher_exam_negative_control_v1";

struct WilsonCi95
{
    double mean = 0.0;
    double low = 0.0;
    double high = 0.0;
};

struct TeacherExamReport
{
    bool pass = false;
    bool negative_control = false;
    uint64_t negative_control_seed = 0u;
    uint32_t probe_count = 0u;
    uint32_t threshold_hits = kTeacherExamPassThresholdHits;
    uint32_t hits = 0u;
    uint32_t incorrect = 0u;
    uint32_t no_response = 0u;
    uint32_t forbidden_errors = 0u;
    int trial_exit_code = kTrialExitOk;
    WilsonCi95 ci95 {};
    std::string pack_sha256 {};
    std::string candidate_sha256 {};
    uint64_t candidate_generation = 0u;
    bool zero_weight_mutations = false;
    uint64_t slow_stdp_passes_delta = 0u;
    uint64_t w_curr_hash_before = 0u;
    uint64_t w_curr_hash_after = 0u;
    uint64_t w_late_hash_before = 0u;
    uint64_t w_late_hash_after = 0u;
};

inline bool compute_teacher_exam_pass( const TeacherExamReport& rep ) noexcept
{
    return !rep.negative_control && rep.zero_weight_mutations &&
           ( rep.trial_exit_code == kTrialExitOk ) &&
           ( rep.probe_count == kTeacherExamProbeCount ) &&
           ( rep.hits >= kTeacherExamPassThresholdHits ) &&
           ( rep.forbidden_errors == 0u );
}

inline bool is_valid_lower_sha256_hex( const std::string_view hex ) noexcept
{
    if ( hex.size() != 64u )
    {
        return false;
    }
    for ( const char ch : hex )
    {
        const bool is_digit = ( ch >= '0' ) && ( ch <= '9' );
        const bool is_lower_hex = ( ch >= 'a' ) && ( ch <= 'f' );
        if ( !is_digit && !is_lower_hex )
        {
            return false;
        }
    }
    return true;
}

inline WilsonCi95 compute_wilson_ci95( const uint32_t hits, const uint32_t total ) noexcept
{
    WilsonCi95 out {};
    if ( total == 0u )
    {
        return out;
    }
    const uint32_t clamped_hits = std::min( hits, total );
    const double n = static_cast<double>( total );
    const double p = static_cast<double>( clamped_hits ) / n;
    const double z = kTeacherExamWilsonZ95;
    const double z2 = z * z;
    const double denom = 1.0 + ( z2 / n );
    const double center = ( p + ( z2 / ( 2.0 * n ) ) ) / denom;
    const double radical = ( ( p * ( 1.0 - p ) ) + ( z2 / ( 4.0 * n ) ) ) / n;
    const double half = ( z / denom ) * std::sqrt( std::max( 0.0, radical ) );
    out.mean = p;
    out.low = std::clamp( center - half, 0.0, 1.0 );
    out.high = std::clamp( center + half, 0.0, 1.0 );
    return out;
}

inline std::string format_u64_hex16( const uint64_t val )
{
    std::ostringstream oss {};
    oss.imbue( std::locale::classic() );
    oss << std::hex << std::nouppercase << std::setfill( '0' ) << std::setw( 16 ) << val;
    return oss.str();
}

namespace exam_detail
{

inline Status validate_and_load_candidate( const std::vector<uint8_t>& candidate_bytes,
                                           const std::string_view expected_candidate_sha256,
                                           biocore::CpuNeonFp64Backend& out_backend,
                                           std::string& out_sha256,
                                           uint64_t& out_generation )
{
    if ( ( candidate_bytes.size() < bion::kHeaderBytes ) || ( candidate_bytes.size() > bion::kMaxBionFileBytes ) )
    {
        return make_status( Errc::Invalid, "teacher_exam: candidate bion size out of bounds" );
    }
    const std::string actual_sha = core::sha256_bytes_hex( candidate_bytes.data(), candidate_bytes.size() );
    if ( !expected_candidate_sha256.empty() )
    {
        if ( !is_valid_lower_sha256_hex( expected_candidate_sha256 ) )
        {
            return make_status( Errc::Invalid, "teacher_exam: invalid expected candidate sha256" );
        }
        if ( actual_sha != expected_candidate_sha256 )
        {
            return make_status( Errc::Invalid, "teacher_exam: candidate sha256 mismatch" );
        }
    }
    const Status vst = bion::validate_file_v15( candidate_bytes.data(), static_cast<uint64_t>( candidate_bytes.size() ) );
    if ( !vst.ok() )
    {
        return vst;
    }
    bion::HeaderV15 hdr {};
    std::memcpy( &hdr, candidate_bytes.data(), sizeof( hdr ) );
    const Status ist = out_backend.import_bion_v15( candidate_bytes.data(), static_cast<uint64_t>( candidate_bytes.size() ) );
    if ( !ist.ok() )
    {
        return ist;
    }
    out_sha256 = actual_sha;
    out_generation = hdr.generation_id;
    return Status{};
}

inline Status validate_and_parse_exam_pack( const std::string_view pack_text,
                                            const std::string_view expected_pack_sha256,
                                            Lesson& out_lesson,
                                            std::string& out_pack_sha256 )
{
    if ( pack_text.empty() )
    {
        return make_status( Errc::Invalid, "teacher_exam: pack text is empty" );
    }
    if ( !is_valid_lower_sha256_hex( expected_pack_sha256 ) )
    {
        return make_status( Errc::Invalid, "teacher_exam: pack sha256 must be 64 lowercase hex" );
    }
    const std::string actual_pack_sha = core::sha256_bytes_hex(
        reinterpret_cast<const uint8_t*>( pack_text.data() ), pack_text.size() );
    if ( actual_pack_sha != expected_pack_sha256 )
    {
        return make_status( Errc::Invalid, "teacher_exam: pack sha256 mismatch" );
    }
    Lesson parsed {};
    const Status pst = parse_lesson_v1( pack_text, parsed );
    if ( !pst.ok() )
    {
        return pst;
    }
    if ( parsed.trials.size() != kTeacherExamProbeCount )
    {
        return make_status( Errc::Invalid, "teacher_exam: exam pack must contain exactly 200 probes" );
    }
    out_lesson = std::move( parsed );
    out_pack_sha256 = actual_pack_sha;
    return Status{};
}

inline uint32_t count_fatal_trial_aborts( const TrialSessionSummary& summary ) noexcept
{
    uint32_t aborts = 0u;
    for ( const TrialResult& tr : summary.trials )
    {
        if ( tr.invariant_aborted || tr.ion_drift_aborted || tr.governor_aborted || tr.guard_aborted )
        {
            ++aborts;
        }
    }
    return aborts;
}

inline Status evaluate_loaded_exam_readonly( biocore::CpuNeonFp64Backend& backend,
                                             const Lesson& lesson,
                                             const std::string& pack_sha256,
                                             const std::string& candidate_sha256,
                                             const uint64_t candidate_generation,
                                             const bool is_negative_control,
                                             const uint64_t negative_control_seed,
                                             TeacherExamReport& out_report )
{
    std::vector<double> w_curr_before {};
    snapshot_active_w_curr( backend, w_curr_before );
    const std::vector<double> w_late_before = backend.w_late_view();
    const uint64_t w_curr_hash_before = hash_weights_fnv1a( w_curr_before );
    const uint64_t w_late_hash_before = hash_weights_fnv1a( w_late_before );
    const uint64_t slow_before = backend.slow_stdp_pass_count();

    TrialSessionConfig eval_cfg {};
    eval_cfg.mode = TrialMode::Eval;

    TrialSessionSummary summary {};
    const Status rst = run_lesson_trials( backend, lesson, eval_cfg, summary, nullptr, nullptr );
    if ( !rst.ok() )
    {
        return rst;
    }

    std::vector<double> w_curr_after {};
    snapshot_active_w_curr( backend, w_curr_after );
    const std::vector<double> w_late_after = backend.w_late_view();
    const uint64_t w_curr_hash_after = hash_weights_fnv1a( w_curr_after );
    const uint64_t w_late_hash_after = hash_weights_fnv1a( w_late_after );
    const uint64_t slow_after = backend.slow_stdp_pass_count();

    const bool curr_unchanged = double_vectors_bit_equal( w_curr_before, w_curr_after );
    const bool late_unchanged = double_vectors_bit_equal( w_late_before, w_late_after );
    const bool slow_unchanged = ( slow_after == slow_before );

    TeacherExamReport rep {};
    rep.negative_control = is_negative_control;
    rep.negative_control_seed = is_negative_control ? negative_control_seed : 0uLL;
    rep.probe_count = summary.trials_executed;
    rep.threshold_hits = kTeacherExamPassThresholdHits;
    rep.hits = summary.correct_count;
    rep.incorrect = summary.incorrect_count;
    rep.no_response = summary.no_response_count;
    rep.forbidden_errors = summary.no_response_count + count_fatal_trial_aborts( summary );
    rep.trial_exit_code = summary.exit_code;
    rep.ci95 = compute_wilson_ci95( rep.hits, rep.probe_count );
    rep.pack_sha256 = pack_sha256;
    rep.candidate_sha256 = candidate_sha256;
    rep.candidate_generation = candidate_generation;
    rep.zero_weight_mutations = curr_unchanged && late_unchanged && slow_unchanged;
    rep.slow_stdp_passes_delta = ( slow_after >= slow_before ) ? ( slow_after - slow_before ) : 0u;
    rep.w_curr_hash_before = w_curr_hash_before;
    rep.w_curr_hash_after = w_curr_hash_after;
    rep.w_late_hash_before = w_late_hash_before;
    rep.w_late_hash_after = w_late_hash_after;
    rep.pass = compute_teacher_exam_pass( rep );
    out_report = std::move( rep );
    return Status{};
}

} // namespace exam_detail

inline Status run_teacher_exam_from_bytes( const std::vector<uint8_t>& candidate_bion_bytes,
                                           const std::string_view expected_candidate_sha256,
                                           const std::string_view pack_text,
                                           const std::string_view expected_pack_sha256,
                                           TeacherExamReport& out_report )
{
    Lesson lesson {};
    std::string pack_sha {};
    const Status pst = exam_detail::validate_and_parse_exam_pack( pack_text, expected_pack_sha256, lesson, pack_sha );
    if ( !pst.ok() )
    {
        return pst;
    }
    biocore::CpuNeonFp64Backend backend {};
    std::string cand_sha {};
    uint64_t cand_gen = 0u;
    const Status cst =
        exam_detail::validate_and_load_candidate( candidate_bion_bytes, expected_candidate_sha256, backend, cand_sha, cand_gen );
    if ( !cst.ok() )
    {
        return cst;
    }
    return exam_detail::evaluate_loaded_exam_readonly(
        backend, lesson, pack_sha, cand_sha, cand_gen, false, 0uLL, out_report );
}

inline Status run_teacher_exam_negative_control( const std::vector<uint8_t>& candidate_bion_bytes,
                                                 const std::string_view expected_candidate_sha256,
                                                 const std::string_view pack_text,
                                                 const std::string_view expected_pack_sha256,
                                                 const uint64_t shuffle_seed,
                                                 TeacherExamReport& out_report )
{
    Lesson lesson {};
    std::string pack_sha {};
    const Status pst = exam_detail::validate_and_parse_exam_pack( pack_text, expected_pack_sha256, lesson, pack_sha );
    if ( !pst.ok() )
    {
        return pst;
    }
    const uint32_t class_count = lesson.num_classes;
    if ( class_count <= 1u )
    {
        return make_status( Errc::Invalid, "teacher_exam: negative control requires at least 2 classes" );
    }
    biocore::CpuNeonFp64Backend backend {};
    std::string cand_sha {};
    uint64_t cand_gen = 0u;
    const Status cst =
        exam_detail::validate_and_load_candidate( candidate_bion_bytes, expected_candidate_sha256, backend, cand_sha, cand_gen );
    if ( !cst.ok() )
    {
        return cst;
    }

    // Seeded Fisher-Yates shuffle over balanced target labels so binary classes depend on shuffle_seed
    // rather than deterministically inverting 100% of labels.
    const std::size_t n_trials = lesson.trials.size();
    std::vector<uint32_t> shuffled_labels( n_trials, 0u );
    for ( std::size_t i = 0u; i < n_trials; ++i )
    {
        shuffled_labels[i] = static_cast<uint32_t>( i % static_cast<std::size_t>( class_count ) );
    }
    uint64_t rng = shuffle_seed ^ 0x9E3779B97F4A7C15uLL;
    for ( std::size_t i = n_trials; i > 1u; --i )
    {
        const std::size_t j = static_cast<std::size_t>( splitmix64_next( rng ) % static_cast<uint64_t>( i ) );
        std::swap( shuffled_labels[i - 1u], shuffled_labels[j] );
    }
    for ( std::size_t i = 0u; i < n_trials; ++i )
    {
        lesson.trials[i].class_id = shuffled_labels[i];
    }

    return exam_detail::evaluate_loaded_exam_readonly(
        backend, lesson, pack_sha, cand_sha, cand_gen, true, shuffle_seed, out_report );
}

inline std::string format_teacher_exam_certificate_json( const TeacherExamReport& r )
{
    const char* const schema = r.negative_control ? kTeacherExamNegControlSchema : kTeacherExamCertSchema;
    const bool cert_pass = !r.negative_control && r.pass;
    std::ostringstream os {};
    os.imbue( std::locale::classic() );
    os << std::fixed << std::setprecision( 6 );
    os << "{\n";
    os << R"(  "schema": ")" << schema << "\",\n";
    os << R"(  "pass": )" << ( cert_pass ? "true" : "false" ) << ",\n";
    os << R"(  "negative_control": )" << ( r.negative_control ? "true" : "false" ) << ",\n";
    os << R"(  "negative_control_seed": )" << r.negative_control_seed << ",\n";
    os << R"(  "threshold_hits": )" << r.threshold_hits << ",\n";
    os << R"(  "probe_count": )" << r.probe_count << ",\n";
    os << R"(  "hits": )" << r.hits << ",\n";
    os << R"(  "incorrect": )" << r.incorrect << ",\n";
    os << R"(  "no_response": )" << r.no_response << ",\n";
    os << R"(  "forbidden_errors": )" << r.forbidden_errors << ",\n";
    os << R"(  "trial_exit_code": )" << r.trial_exit_code << ",\n";
    os << R"(  "accuracy": )" << r.ci95.mean << ",\n";
    os << R"(  "wilson_ci95_low": )" << r.ci95.low << ",\n";
    os << R"(  "wilson_ci95_high": )" << r.ci95.high << ",\n";
    os << R"(  "pack_sha256": ")" << r.pack_sha256 << "\",\n";
    os << R"(  "candidate_sha256": ")" << r.candidate_sha256 << "\",\n";
    os << R"(  "candidate_generation": )" << r.candidate_generation << ",\n";
    os << R"(  "zero_weight_mutations": )" << ( r.zero_weight_mutations ? "true" : "false" ) << ",\n";
    os << R"(  "slow_stdp_passes_delta": )" << r.slow_stdp_passes_delta << ",\n";
    os << R"(  "w_curr_hash_before": ")" << format_u64_hex16( r.w_curr_hash_before ) << "\",\n";
    os << R"(  "w_curr_hash_after": ")" << format_u64_hex16( r.w_curr_hash_after ) << "\",\n";
    os << R"(  "w_late_hash_before": ")" << format_u64_hex16( r.w_late_hash_before ) << "\",\n";
    os << R"(  "w_late_hash_after": ")" << format_u64_hex16( r.w_late_hash_after ) << "\"\n";
    os << "}\n";
    return os.str();
}

} // namespace training
