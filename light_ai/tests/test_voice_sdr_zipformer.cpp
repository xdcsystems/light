// SPDX-License-Identifier: MIT
// tests/test_voice_sdr_zipformer.cpp
// Unit tests for PR-W4-07 (PR-VOICE-SDR-ZIPFORMER):
// - SdrEncoder (256 x k=24, R/D/T modes, 300 ms look-back, onset+offset delta, 8 KiB W, 256 B STDP trace)
// - 3-condition EMA c_sil gating (VAD=silence && !playback && !consolidation)
// - Two-level utterance-pooled Jaccard (> 0.50 intra, < 0.15 inter)
// - Marchenko-Pastur + corrected JL PCA bounds & fail-closed zero error-path mutation

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "audio/voice_sdr_zipformer.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    using light_ai::audio::SdrCode;
    using light_ai::audio::SdrEncoder;
    using light_ai::audio::SdrEncoderConfig;
    using light_ai::audio::SdrJaccardReport;
    using light_ai::audio::SdrMode;
    using light_ai::audio::kMelBins;
    using light_ai::audio::kSdrDefaultK;
    using light_ai::audio::kSdrLookbackFrames;
    using light_ai::audio::kSdrPackedWBytes;
    using light_ai::audio::kSdrReadoutBudgetBytes;
    using light_ai::audio::kSdrStdpTraceBytes;

    void make_class_mel( const uint32_t class_id, const uint32_t utt_id, const uint32_t frame_idx,
                         std::array<float, kMelBins>& out ) noexcept
    {
        const float base_freq = 0.25f + ( 0.45f * static_cast<float>( class_id ) );
        const float phase = 0.08f * static_cast<float>( utt_id );
        const float env = 1.0f + ( 0.15f * std::sin( 0.2f * static_cast<float>( frame_idx ) ) );
        for ( std::size_t b = 0u; b < kMelBins; ++b )
        {
            const float bf = static_cast<float>( b );
            const float center = 10.0f + ( 14.0f * static_cast<float>( class_id ) );
            const float dist = ( bf - center ) / 6.0f;
            const float formant = 2.5f * std::exp( -0.5f * dist * dist );
            const float harmonic = 0.6f * std::sin( ( base_freq * bf ) + phase );
            const float jitter = 0.04f * std::cos( ( 0.31f * bf ) + ( 0.7f * static_cast<float>( utt_id + frame_idx ) ) );
            out[b] = ( env * ( formant + harmonic ) ) + jitter;
        }
    }

    void check_sdr_encoder_modes_and_budget( TestRun& t )
    {
        CHECK_EQ( t, kSdrPackedWBytes, 8192u );
        CHECK_EQ( t, kSdrStdpTraceBytes, 256u );
        CHECK( t, sizeof( SdrEncoder ) <= kSdrReadoutBudgetBytes );

        SdrEncoder enc;
        const SdrEncoderConfig cfg {};
        CHECK( t, enc.configure( cfg ).ok() );
        CHECK( t, enc.configured() );

        std::array<float, kMelBins> mel {};
        make_class_mel( 1u, 0u, 0u, mel );

        // Recall mode: k=24 active bits, STDP trace stays frozen at 0.
        SdrCode code_r {};
        CHECK( t, enc.encode_frame( mel, SdrMode::Recall, code_r ).ok() );
        CHECK_EQ( t, light_ai::audio::sdr_popcount( code_r ), kSdrDefaultK );
        CHECK_EQ( t, static_cast<uint32_t>( code_r.active_count ), kSdrDefaultK );
        uint32_t trace_sum_r = 0u;
        for ( const uint8_t v : enc.stdp_trace() )
        {
            trace_sum_r += static_cast<uint32_t>( v );
        }
        CHECK_EQ( t, trace_sum_r, 0u );

        // Training mode: updates 256 B STDP trace and advances 300 ms look-back ring.
        SdrCode code_t {};
        for ( uint32_t f = 0u; f < kSdrLookbackFrames + 5u; ++f )
        {
            make_class_mel( 1u, 0u, f, mel );
            CHECK( t, enc.encode_frame( mel, SdrMode::Training, code_t ).ok() );
            CHECK_EQ( t, light_ai::audio::sdr_popcount( code_t ), kSdrDefaultK );
        }
        CHECK_EQ( t, enc.lookback_filled(), kSdrLookbackFrames );
        uint32_t trace_sum_t = 0u;
        for ( const uint8_t v : enc.stdp_trace() )
        {
            trace_sum_t += static_cast<uint32_t>( v );
        }
        CHECK( t, trace_sum_t > 0u );
    }

    void check_silence_ema_three_condition_gate( TestRun& t )
    {
        SdrEncoder enc;
        const SdrEncoderConfig cfg {};
        CHECK( t, enc.configure( cfg ).ok() );

        std::array<float, kMelBins> sil {};
        sil.fill( 1.0f );
        // Blocked when playback is active.
        CHECK( t, enc.update_silence_ema( sil, true, true, false ).ok() );
        CHECK_EQ( t, enc.health_stats().silence_updates, 0u );
        // Blocked when consolidation is active.
        CHECK( t, enc.update_silence_ema( sil, true, false, true ).ok() );
        CHECK_EQ( t, enc.health_stats().silence_updates, 0u );
        // Blocked when VAD is not silent.
        CHECK( t, enc.update_silence_ema( sil, false, false, false ).ok() );
        CHECK_EQ( t, enc.health_stats().silence_updates, 0u );

        // Allowed ONLY when vad_silence && !playback && !consolidation.
        CHECK( t, enc.update_silence_ema( sil, true, false, false ).ok() );
        CHECK_EQ( t, enc.health_stats().silence_updates, 1u );
        CHECK( t, std::fabs( enc.silence_ema()[0] - 1.0f ) < 1e-6f );

        // Non-finite input fails closed without mutating c_sil.
        std::array<float, kMelBins> bad = sil;
        bad[5] = std::numeric_limits<float>::quiet_NaN();
        CHECK( t, !enc.update_silence_ema( bad, true, false, false ).ok() );
        CHECK_EQ( t, enc.health_stats().silence_updates, 1u );
        CHECK( t, std::fabs( enc.silence_ema()[5] - 1.0f ) < 1e-6f );
    }

    void check_two_level_jaccard_and_mp_jl( TestRun& t )
    {
        SdrEncoder enc;
        const SdrEncoderConfig cfg {};
        CHECK( t, enc.configure( cfg ).ok() );

        const uint32_t num_classes = 5u;
        const uint32_t utts_per_class = 4u;
        const uint32_t frames_per_utt = 16u;
        std::vector<SdrCode> utt_codes;
        std::vector<uint32_t> class_ids;
        std::array<SdrCode, 16u> frame_codes {};
        std::array<float, kMelBins> mel {};

        for ( uint32_t c = 0u; c < num_classes; ++c )
        {
            for ( uint32_t u = 0u; u < utts_per_class; ++u )
            {
                for ( uint32_t f = 0u; f < frames_per_utt; ++f )
                {
                    make_class_mel( c, u, f, mel );
                    CHECK( t, enc.encode_frame( mel, SdrMode::Discovery, frame_codes[f] ).ok() );
                }
                SdrCode pooled {};
                CHECK( t, light_ai::audio::pool_utterance_sdr( frame_codes.data(), frames_per_utt, kSdrDefaultK, pooled ).ok() );
                CHECK_EQ( t, light_ai::audio::sdr_popcount( pooled ), kSdrDefaultK );
                utt_codes.push_back( pooled );
                class_ids.push_back( c );
            }
        }

        SdrJaccardReport rep {};
        CHECK( t, light_ai::audio::evaluate_two_level_jaccard( utt_codes.data(), class_ids.data(),
                                                               utt_codes.size(), 0.50, 0.15, rep ).ok() );
        CHECK( t, rep.intra_mean > 0.50 );
        CHECK( t, rep.inter_mean < 0.15 );
        CHECK( t, rep.passed );

        // Marchenko-Pastur upper edge & corrected JL bound.
        const double mp = light_ai::audio::marchenko_pastur_upper_edge( 1000u, 80u, 1.0 );
        CHECK( t, mp > 1.60 );
        CHECK( t, mp < 1.70 );
        const uint32_t jl = light_ai::audio::corrected_jl_min_dim( 1000u, 0.25 );
        CHECK( t, jl > 1000u );
        CHECK_EQ( t, light_ai::audio::corrected_jl_min_dim( 1u, 0.25 ), 0u );
    }

    void check_overflow_and_jl_saturation( TestRun& t )
    {
        CHECK_EQ( t, light_ai::audio::corrected_jl_min_dim( 1000u, 1.0e-4 ),
                  std::numeric_limits<uint32_t>::max() );
        CHECK_EQ( t, light_ai::audio::corrected_jl_min_dim( 1000u, 1.0e-200 ),
                  std::numeric_limits<uint32_t>::max() );

        SdrEncoder enc;
        const SdrEncoderConfig cfg {};
        CHECK( t, enc.configure( cfg ).ok() );
        std::array<float, kMelBins> huge {};
        huge.fill( 1.0e38f );
        SdrCode code {};
        code.active_count = 7u;
        CHECK( t, !enc.encode_frame( huge, SdrMode::Discovery, code ).ok() );
        CHECK_EQ( t, enc.health_stats().frames_encoded, 0u );
        CHECK_EQ( t, code.active_count, 7u );
    }
}  // namespace

void test_voice_sdr_zipformer( TestRun& t )
{
    check_sdr_encoder_modes_and_budget( t );
    check_silence_ema_three_condition_gate( t );
    check_two_level_jaccard_and_mp_jl( t );
    check_overflow_and_jl_saturation( t );
}
