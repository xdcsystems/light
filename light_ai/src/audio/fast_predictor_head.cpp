// SPDX-License-Identifier: MIT
// src/audio/fast_predictor_head.cpp
// Wave 8 (PR-W8-02): Zero-heap C++17 online predictor head and atomic CRC32C A/B .fpred double-buffer.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

#include "audio/fast_predictor_head.hpp"
#include "core/crc32c.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::audio
{

namespace
{

constexpr std::string_view kSlotAName = "fast_pred_a.fpred";
constexpr std::string_view kSlotBName = "fast_pred_b.fpred";
constexpr std::string_view kPairManifestAName = "pair_manifest_a.bin";
constexpr std::string_view kPairManifestBName = "pair_manifest_b.bin";

uint32_t compute_fpred_crc( const FpredFileImage& img ) noexcept
{
    return core::crc32c( &img, offsetof( FpredFileImage, crc32c ) );
}

uint32_t compute_pair_manifest_crc( const PairManifest& img ) noexcept
{
    return core::crc32c( &img, offsetof( PairManifest, crc32c ) );
}

bool is_playback_state( const ArbiterState st ) noexcept
{
    return st == ArbiterState::PlayingA || st == ArbiterState::PlayingB;
}

std::string join_path( const std::string_view dir, const std::string_view name )
{
    std::string out( dir );
    if ( !out.empty() && out.back() != '/' )
        out.push_back( '/' );
    out.append( name );
    return out;
}

bool path_is_symlink( const std::string& path ) noexcept
{
    struct stat st {};
    return ::lstat( path.c_str(), &st ) == 0 && S_ISLNK( st.st_mode );
}

Status write_all_fd( const int fd, const uint8_t* const data, const std::size_t bytes ) noexcept
{
    std::size_t written = 0u;
    while ( written < bytes )
    {
        const ssize_t n = ::write( fd, data + written, bytes - written );
        if ( n < 0 )
        {
            if ( errno == EINTR )
                continue;
            return make_status( Errc::Failed, "write failed for .fpred temp file" );
        }
        if ( n == 0 )
            return make_status( Errc::Failed, "short zero write for .fpred temp file" );
        written += static_cast<std::size_t>( n );
    }
    return {};
}

Status read_exact_bytes( const std::string& path, uint8_t* const dst, const std::size_t expected ) noexcept
{
    const light_ai::platform::UniqueFd fd( ::open( path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW ) );
    if ( !fd.valid() )
        return make_status( Errc::Absent, "cannot open persistence slot" );

    struct stat st {};
    if ( ::fstat( fd.get(), &st ) != 0 || !S_ISREG( st.st_mode ) )
        return make_status( Errc::Invalid, "persistence slot is not a regular file" );
    if ( st.st_size != static_cast<off_t>( expected ) )
        return make_status( Errc::Invalid, "persistence slot file size mismatch" );

    std::size_t total = 0u;
    while ( total < expected )
    {
        const ssize_t n = ::read( fd.get(), dst + total, expected - total );
        if ( n < 0 )
        {
            if ( errno == EINTR )
                continue;
            return make_status( Errc::Failed, "read failed for persistence slot" );
        }
        if ( n == 0 )
            return make_status( Errc::Invalid, "unexpected EOF reading persistence slot" );
        total += static_cast<std::size_t>( n );
    }
    return {};
}

Status read_exact_file( const std::string& path, FpredFileImage& out_img ) noexcept
{
    FpredFileImage img {};
    const Status rd = read_exact_bytes( path, reinterpret_cast<uint8_t*>( &img ), sizeof( FpredFileImage ) );
    if ( !rd.ok() )
        return rd;

    if ( img.magic != kFpredMagic || img.version != kFpredFormatVersion )
        return make_status( Errc::Invalid, ".fpred header magic or version mismatch" );
    if ( img.crc32c != compute_fpred_crc( img ) )
        return make_status( Errc::Invalid, ".fpred CRC32C checksum mismatch" );

    const Status param_st = validate_fast_predictor_params( img.params );
    if ( !param_st.ok() )
        return param_st;

    out_img = img;
    return {};
}

Status read_exact_pair_manifest( const std::string& path, PairManifest& out_img ) noexcept
{
    PairManifest img {};
    const Status rd = read_exact_bytes( path, reinterpret_cast<uint8_t*>( &img ), sizeof( PairManifest ) );
    if ( !rd.ok() )
        return rd;
    if ( img.magic != kPairManifestMagic || img.version != kPairManifestVersion )
        return make_status( Errc::Invalid, "PairManifest magic or version mismatch" );
    if ( img.crc32c != compute_pair_manifest_crc( img ) )
        return make_status( Errc::Invalid, "PairManifest CRC32C mismatch" );
    out_img = img;
    return {};
}

Status fsync_directory( const std::string_view dir_path ) noexcept
{
    const std::string dir_str( dir_path );
    const light_ai::platform::UniqueFd dfd( ::open( dir_str.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW ) );
    if ( !dfd.valid() )
        return make_status( Errc::Failed, "cannot open directory for .fpred fsync" );
    if ( ::fsync( dfd.get() ) != 0 )
        return make_status( Errc::Failed, "directory fsync failed for .fpred" );
    return {};
}

Status open_unique_temp_fpred( const std::string_view dir_path,
                               const uint64_t generation,
                               light_ai::platform::UniqueFd& out_fd,
                               std::string& out_tmp_path ) noexcept
{
    const long pid = static_cast<long>( ::getpid() );
    for ( uint32_t attempt = 0u; attempt < 64u; ++attempt )
    {
        const std::string name = ".fast_pred.tmp." + std::to_string( pid ) + "." +
                                 std::to_string( generation ) + "." + std::to_string( attempt );
        const std::string candidate = join_path( dir_path, name );
        const int raw_fd = ::open( candidate.c_str(), O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC | O_WRONLY, 0644 );
        if ( raw_fd >= 0 )
        {
            if ( ::fchmod( raw_fd, 0644 ) != 0 )
            {
                ::close( raw_fd );
                ::unlink( candidate.c_str() );
                return make_status( Errc::Failed, "fchmod failed for temp file" );
            }
            out_fd.reset( raw_fd );
            out_tmp_path = candidate;
            return {};
        }
        if ( errno != EEXIST )
            return make_status( Errc::Failed, "cannot create temp .fpred file" );
    }
    return make_status( Errc::Busy, "exhausted unique temp filenames for .fpred" );
}

Status atomic_write_slot( const std::string_view dir_path,
                          const std::string_view slot_name,
                          const uint64_t seq,
                          const uint8_t* const data,
                          const std::size_t bytes,
                          std::string* const out_written_path ) noexcept
{
    if ( path_is_symlink( std::string( dir_path ) ) )
        return make_status( Errc::Invalid, "refusing symlink directory" );
    const std::string target_path = join_path( dir_path, slot_name );
    if ( path_is_symlink( target_path ) )
        return make_status( Errc::Invalid, "refusing symlink target slot" );

    light_ai::platform::UniqueFd fd;
    std::string tmp_path;
    const Status open_st = open_unique_temp_fpred( dir_path, seq, fd, tmp_path );
    if ( !open_st.ok() )
        return open_st;

    const Status wr_st = write_all_fd( fd.get(), data, bytes );
    if ( !wr_st.ok() )
    {
        fd.reset();
        ::unlink( tmp_path.c_str() );
        return wr_st;
    }
    if ( ::fsync( fd.get() ) != 0 )
    {
        fd.reset();
        ::unlink( tmp_path.c_str() );
        return make_status( Errc::Failed, "fsync failed for temp file" );
    }
    fd.reset();

    if ( ::rename( tmp_path.c_str(), target_path.c_str() ) != 0 )
    {
        ::unlink( tmp_path.c_str() );
        return make_status( Errc::Failed, "atomic rename failed for slot" );
    }
    const Status dir_st = fsync_directory( dir_path );
    if ( !dir_st.ok() )
        return dir_st;

    if ( out_written_path != nullptr )
        *out_written_path = target_path;
    return {};
}

bool features_are_finite( const std::array<float, kFastPredFeatureDim>& features ) noexcept
{
    for ( std::size_t d = 0u; d < kFastPredFeatureDim; ++d )
    {
        if ( !std::isfinite( features[d] ) )
            return false;
    }
    return true;
}

float compute_scaled_logits( const FastPredictorHeadParams& params,
                             const std::array<float, kFastPredFeatureDim>& features,
                             std::array<float, kFastPredMaxClasses>& out_logits ) noexcept
{
    float max_logit = -std::numeric_limits<float>::infinity();
    for ( std::size_t c = 0u; c < params.num_classes; ++c )
    {
        const std::size_t row = c * kFastPredFeatureDim;
        float acc = params.biases[c];
        for ( std::size_t d = 0u; d < kFastPredFeatureDim; ++d )
            acc += params.weights[row + d] * features[d];
        const float scaled = acc / params.tau;
        out_logits[c] = scaled;
        if ( scaled > max_logit )
            max_logit = scaled;
    }
    return max_logit;
}

void select_top_two_probs( const uint32_t num_classes,
                           const float sum_exp,
                           FastPredictorPrediction& pred ) noexcept
{
    float best_p = -1.0f;
    float second_p = 0.0f;
    uint16_t best_c = 0u;
    for ( std::size_t c = 0u; c < num_classes; ++c )
    {
        const float p = pred.probs[c] / sum_exp;
        pred.probs[c] = p;
        if ( p > best_p )
        {
            second_p = ( best_p > 0.0f ) ? best_p : 0.0f;
            best_p = p;
            best_c = static_cast<uint16_t>( c );
            continue;
        }
        if ( p > second_p )
            second_p = p;
    }
    pred.pred_class = best_c;
    pred.confidence = best_p;
    pred.margin = std::max( 0.0f, best_p - second_p );
}

}  // namespace

Status validate_fast_predictor_params( const FastPredictorHeadParams& params ) noexcept
{
    if ( params.num_classes == 0u || params.num_classes > kFastPredMaxClasses )
        return make_status( Errc::Invalid, "FastPredictorHeadParams num_classes must be in [1, 8]" );
    if ( !std::isfinite( params.tau ) || params.tau < kFastPredMinTau || params.tau > kFastPredMaxTau )
        return make_status( Errc::Invalid, "FastPredictorHeadParams tau must be finite in [0.05, 10.0]" );
    for ( std::size_t c = 0u; c < params.num_classes; ++c )
    {
        if ( !std::isfinite( params.biases[c] ) )
            return make_status( Errc::Invalid, "FastPredictorHeadParams contains non-finite bias" );
        const std::size_t row = c * kFastPredFeatureDim;
        for ( std::size_t d = 0u; d < kFastPredFeatureDim; ++d )
        {
            if ( !std::isfinite( params.weights[row + d] ) )
                return make_status( Errc::Invalid, "FastPredictorHeadParams contains non-finite weight" );
        }
    }
    return {};
}

uint32_t compute_fpred_image_crc32c( const FastPredictorHeadParams& params,
                                     const uint64_t generation,
                                     const uint64_t paired_bion_gen_id ) noexcept
{
    FpredFileImage img {};
    img.magic = kFpredMagic;
    img.version = kFpredFormatVersion;
    img.generation = generation;
    img.paired_bion_gen_id = paired_bion_gen_id;
    img.params = params;
    return compute_fpred_crc( img );
}

Status infer_fast_predictor_head( const FastPredictorHeadParams& params,
                                  const std::array<float, kFastPredFeatureDim>& features,
                                  FastPredictorPrediction& out_pred ) noexcept
{
    const Status pst = validate_fast_predictor_params( params );
    if ( !pst.ok() )
        return pst;

    if ( !features_are_finite( features ) )
        return make_status( Errc::Invalid, "FastPredictorHead input features contain non-finite value" );

    std::array<float, kFastPredMaxClasses> logits {};
    const float max_logit = compute_scaled_logits( params, features, logits );

    FastPredictorPrediction pred {};
    float sum_exp = 0.0f;
    for ( std::size_t c = 0u; c < params.num_classes; ++c )
    {
        const float e = std::exp( logits[c] - max_logit );
        pred.probs[c] = e;
        sum_exp += e;
    }
    if ( !std::isfinite( sum_exp ) || sum_exp <= 0.0f )
        return make_status( Errc::Failed, "FastPredictorHead softmax underflow/overflow" );

    select_top_two_probs( params.num_classes, sum_exp, pred );
    pred.trust_q16 = params.trust_q16;
    pred.triggered = false;
    pred.veto = FastPredStepVeto::None;
    out_pred = pred;
    return {};
}

Status FastPredictorOnlineHead::load_params( const FastPredictorHeadParams& params,
                                             const FastPredictorHeadConfig& cfg ) noexcept
{
    const Status st = validate_fast_predictor_params( params );
    if ( !st.ok() )
        return st;
    if ( !std::isfinite( cfg.agreement_threshold ) || cfg.agreement_threshold <= 0.0f || cfg.agreement_threshold > 1.0f )
        return make_status( Errc::Invalid, "FastPredictorHeadConfig agreement_threshold out of (0, 1]" );
    if ( !std::isfinite( cfg.trust_decay_factor ) || cfg.trust_decay_factor <= 0.0f || cfg.trust_decay_factor >= 1.0f )
        return make_status( Errc::Invalid, "FastPredictorHeadConfig trust_decay_factor out of (0, 1)" );
    if ( !std::isfinite( cfg.min_confidence ) || cfg.min_confidence < 0.0f || cfg.min_confidence > 1.0f )
        return make_status( Errc::Invalid, "FastPredictorHeadConfig min_confidence out of [0, 1]" );

    params_ = params;
    cfg_ = cfg;
    loaded_ = true;
    has_inferred_ = false;
    last_vad_infer_ns_ = 0uLL;
    return {};
}

void FastPredictorOnlineHead::reset_runtime_state() noexcept
{
    has_inferred_ = false;
    last_vad_infer_ns_ = 0uLL;
    ++reset_count_;
}

void FastPredictorOnlineHead::disable_trust_fail_closed() noexcept
{
    params_.trust_q16 = 0u;
    reset_runtime_state();
}

void FastPredictorOnlineHead::on_arbiter_state( const ArbiterState arbiter_state ) noexcept
{
    if ( is_playback_state( arbiter_state ) )
        reset_runtime_state();
}

void FastPredictorOnlineHead::on_barge_in( const ipc::EventBargeIn& ev ) noexcept
{
    last_barge_in_gen_ = ev.gen_id;
    reset_runtime_state();
}

FastPredictorPrediction FastPredictorOnlineHead::step( const uint64_t now_mono_ns,
                                                       const bool vad_active,
                                                       const uint32_t audio_frame_flags,
                                                       const ArbiterState arbiter_state,
                                                       const std::array<float, kFastPredFeatureDim>& features ) noexcept
{
    FastPredictorPrediction out {};
    out.trust_q16 = params_.trust_q16;

    if ( !loaded_ )
    {
        out.veto = FastPredStepVeto::NotLoaded;
        return out;
    }
    if ( is_playback_state( arbiter_state ) )
    {
        reset_runtime_state();
        out.veto = FastPredStepVeto::PlaybackOrBargeIn;
        return out;
    }
    if ( ( audio_frame_flags & kAudioFlagSelfVoice ) != 0u )
    {
        out.veto = FastPredStepVeto::SelfVoice;
        return out;
    }
    if ( !vad_active )
    {
        out.veto = FastPredStepVeto::VadInactive;
        return out;
    }
    if ( params_.trust_q16 < cfg_.min_trust_q16 )
    {
        out.veto = FastPredStepVeto::LowTrust;
        return out;
    }
    if ( has_inferred_ )
    {
        if ( now_mono_ns < last_vad_infer_ns_ || ( now_mono_ns - last_vad_infer_ns_ ) < kFastPredMinVadIntervalNs )
        {
            out.veto = FastPredStepVeto::RateLimited;
            return out;
        }
    }

    FastPredictorPrediction pred {};
    const Status inf_st = infer_fast_predictor_head( params_, features, pred );
    if ( !inf_st.ok() )
    {
        out.veto = FastPredStepVeto::NonFiniteInput;
        return out;
    }

    last_vad_infer_ns_ = now_mono_ns;
    has_inferred_ = true;
    ++inference_count_;
    pred.triggered = ( pred.confidence >= cfg_.min_confidence && params_.trust_q16 >= cfg_.min_trust_q16 );
    return pred;
}

void FastPredictorOnlineHead::observe_slow_path_agreement( const float agreement_ratio ) noexcept
{
    if ( !loaded_ || !std::isfinite( agreement_ratio ) )
        return;

    const float clamped = std::clamp( agreement_ratio, 0.0f, 1.0f );
    if ( clamped < cfg_.agreement_threshold )
    {
        const float decayed = static_cast<float>( params_.trust_q16 ) * cfg_.trust_decay_factor;
        params_.trust_q16 = static_cast<uint16_t>( std::clamp( decayed, 0.0f, static_cast<float>( kFastPredMaxTrustQ16 ) ) );
        return;
    }

    const float boosted = static_cast<float>( params_.trust_q16 ) + 1024.0f;
    params_.trust_q16 = static_cast<uint16_t>( std::min( boosted, static_cast<float>( kFastPredMaxTrustQ16 ) ) );
}

Status save_fpred_ab( const std::string_view dir_path,
                      const FastPredictorHeadParams& params,
                      const uint64_t generation,
                      std::string* const out_written_path,
                      const uint64_t paired_bion_gen_id ) noexcept
{
    if ( dir_path.empty() )
        return make_status( Errc::Invalid, ".fpred directory path is empty" );
    const Status pst = validate_fast_predictor_params( params );
    if ( !pst.ok() )
        return pst;

    FpredFileImage img {};
    img.magic = kFpredMagic;
    img.version = kFpredFormatVersion;
    img.generation = generation;
    img.paired_bion_gen_id = paired_bion_gen_id;
    img.params = params;
    img.crc32c = compute_fpred_crc( img );
    img.pad0 = 0u;

    const std::string_view slot_name = ( ( generation & 1uLL ) == 0uLL ) ? kSlotAName : kSlotBName;
    return atomic_write_slot( dir_path,
                              slot_name,
                              generation,
                              reinterpret_cast<const uint8_t*>( &img ),
                              sizeof( FpredFileImage ),
                              out_written_path );
}

Status load_fpred_ab( const std::string_view dir_path,
                      FastPredictorHeadParams& out_params,
                      uint64_t& out_generation,
                      char* const out_slot_tag ) noexcept
{
    if ( dir_path.empty() )
        return make_status( Errc::Invalid, ".fpred directory path is empty" );

    FpredFileImage img_a {};
    FpredFileImage img_b {};
    const bool ok_a = read_exact_file( join_path( dir_path, kSlotAName ), img_a ).ok();
    const bool ok_b = read_exact_file( join_path( dir_path, kSlotBName ), img_b ).ok();

    if ( !ok_a && !ok_b )
        return make_status( Errc::Absent, "no valid .fpred A/B slot available" );

    const bool pick_a = ok_a && ( !ok_b || img_a.generation >= img_b.generation );
    if ( pick_a )
    {
        out_params = img_a.params;
        out_generation = img_a.generation;
        if ( out_slot_tag != nullptr )
            *out_slot_tag = 'A';
        return {};
    }

    out_params = img_b.params;
    out_generation = img_b.generation;
    if ( out_slot_tag != nullptr )
        *out_slot_tag = 'B';
    return {};
}

FpredPairMatch load_fpred_ab_for_bion( const std::string_view dir_path,
                                       const uint64_t expected_bion_gen_id,
                                       FastPredictorHeadParams& out_params,
                                       uint64_t& out_generation,
                                       char* const out_slot_tag ) noexcept
{
    if ( dir_path.empty() )
        return FpredPairMatch::kIoError;

    FpredFileImage img_a {};
    FpredFileImage img_b {};
    const bool ok_a = read_exact_file( join_path( dir_path, kSlotAName ), img_a ).ok();
    const bool ok_b = read_exact_file( join_path( dir_path, kSlotBName ), img_b ).ok();
    if ( !ok_a && !ok_b )
        return FpredPairMatch::kIoError;

    const bool match_a = ok_a && ( img_a.paired_bion_gen_id == expected_bion_gen_id );
    const bool match_b = ok_b && ( img_b.paired_bion_gen_id == expected_bion_gen_id );
    if ( !match_a && !match_b )
        return FpredPairMatch::kMismatchFailClosed;

    const bool primary_is_a = ok_a && ( !ok_b || img_a.generation >= img_b.generation );
    const bool pick_a = match_a && ( !match_b || img_a.generation >= img_b.generation );
    const FpredFileImage& chosen = pick_a ? img_a : img_b;

    out_params = chosen.params;
    out_generation = chosen.generation;
    if ( out_slot_tag != nullptr )
        *out_slot_tag = pick_a ? 'A' : 'B';

    return ( pick_a == primary_is_a ) ? FpredPairMatch::kMatchedPrimary : FpredPairMatch::kMatchedFallbackSlot;
}

Status save_pair_manifest_ab( const std::string_view dir_path,
                              const PairManifest& manifest,
                              std::string* const out_written_path ) noexcept
{
    if ( dir_path.empty() )
        return make_status( Errc::Invalid, "PairManifest directory path is empty" );

    PairManifest img = manifest;
    img.magic = kPairManifestMagic;
    img.version = kPairManifestVersion;
    img.crc32c = compute_pair_manifest_crc( img );

    const std::string_view slot_name = ( ( img.pair_seq & 1uLL ) == 0uLL ) ? kPairManifestAName : kPairManifestBName;
    return atomic_write_slot( dir_path,
                              slot_name,
                              img.pair_seq,
                              reinterpret_cast<const uint8_t*>( &img ),
                              sizeof( PairManifest ),
                              out_written_path );
}

Status load_pair_manifest_ab( const std::string_view dir_path,
                              PairManifest& out_manifest,
                              char* const out_slot_tag ) noexcept
{
    if ( dir_path.empty() )
        return make_status( Errc::Invalid, "PairManifest directory path is empty" );

    PairManifest img_a {};
    PairManifest img_b {};
    const bool ok_a = read_exact_pair_manifest( join_path( dir_path, kPairManifestAName ), img_a ).ok();
    const bool ok_b = read_exact_pair_manifest( join_path( dir_path, kPairManifestBName ), img_b ).ok();
    if ( !ok_a && !ok_b )
        return make_status( Errc::Absent, "no valid PairManifest A/B slot available" );

    const bool pick_a = ok_a && ( !ok_b || img_a.pair_seq >= img_b.pair_seq );
    out_manifest = pick_a ? img_a : img_b;
    if ( out_slot_tag != nullptr )
        *out_slot_tag = pick_a ? 'A' : 'B';
    return {};
}

}  // namespace light_ai::audio
