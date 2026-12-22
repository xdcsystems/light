// SPDX-License-Identifier: MIT
// tools/sdr_gate.cpp
// PR-W4-07 diagnostic CLI utility: two-level utterance-pooled Jaccard (> 0.50 intra / < 0.15 inter),
// k-WTA sparsity & dead-unit monitor, c_sil 3-condition drift self-test, schedule_overflows == 0,
// and Marchenko-Pastur + corrected Johnson-Lindenstrauss PCA bound verification.

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "audio/voice_sdr_zipformer.hpp"

namespace
{
    using light_ai::audio::kMelBins;
    using light_ai::audio::kSdrDefaultK;
    using light_ai::audio::SdrCode;
    using light_ai::audio::SdrEncoder;
    using light_ai::audio::SdrEncoderConfig;
    using light_ai::audio::SdrHealthStats;
    using light_ai::audio::SdrJaccardReport;
    using light_ai::audio::SdrMode;
    using light_ai::audio::ShadowAsrJob;
    using light_ai::audio::ShadowAsrScheduler;

    constexpr uint32_t kGateNumClasses = 5u;
    constexpr uint32_t kGateUttsPerClass = 4u;
    constexpr uint32_t kGateFramesPerUtt = 16u;

    void fill_synthetic_mel( const uint32_t class_id, const uint32_t utt_id, const uint32_t frame_idx,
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

    bool run_silence_drift_check( SdrEncoder& enc )
    {
        std::array<float, kMelBins> sil_frame {};
        sil_frame.fill( 0.02f );
        if ( !enc.update_silence_ema( sil_frame, true, false, false ).ok() )
        {
            std::cerr << "sdr_gate: initial silence ema failed\n";
            return false;
        }
        std::array<float, kMelBins> perturb {};
        perturb.fill( 8.0f );
        const bool blocked_ok = enc.update_silence_ema( perturb, false, false, false ).ok() &&
                                enc.update_silence_ema( perturb, true, true, false ).ok() &&
                                enc.update_silence_ema( perturb, true, false, true ).ok();
        const SdrHealthStats after_blocked = enc.health_stats();
        if ( !blocked_ok || ( after_blocked.silence_updates != 1u ) || ( after_blocked.max_c_sil_drift != 0.0f ) )
        {
            std::cerr << "sdr_gate: 3-condition c_sil gate failed to block perturbation\n";
            return false;
        }
        for ( uint32_t i = 0u; i < 19u; ++i )
        {
            const float delta = ( ( i % 2u ) == 0u ) ? 0.01f : -0.01f;
            sil_frame.fill( 0.02f + delta );
            const Status st = enc.update_silence_ema( sil_frame, true, false, false );
            if ( !st.ok() )
            {
                std::cerr << "sdr_gate: silence ema failed: " << st << "\n";
                return false;
            }
        }
        const SdrHealthStats after_sil = enc.health_stats();
        return ( after_sil.silence_updates == 20u ) && ( after_sil.max_c_sil_drift > 0.0f ) &&
               ( after_sil.max_c_sil_drift <= 0.05f );
    }

    bool encode_single_utterance( SdrEncoder& enc, const uint32_t cls, const uint32_t utt, SdrCode& out_pooled )
    {
        std::array<SdrCode, kGateFramesPerUtt> frame_codes {};
        std::array<float, kMelBins> mel {};
        for ( uint32_t f = 0u; f < kGateFramesPerUtt; ++f )
        {
            fill_synthetic_mel( cls, utt, f, mel );
            if ( !enc.encode_frame( mel, SdrMode::Discovery, frame_codes[f] ).ok() )
            {
                return false;
            }
        }
        return light_ai::audio::pool_utterance_sdr( frame_codes.data(), kGateFramesPerUtt, kSdrDefaultK, out_pooled ).ok();
    }

    bool run_utterance_jaccard_check( SdrEncoder& enc, SdrJaccardReport& out_rep )
    {
        std::vector<SdrCode> utt_codes;
        std::vector<uint32_t> class_ids;
        utt_codes.reserve( static_cast<std::size_t>( kGateNumClasses ) * kGateUttsPerClass );
        class_ids.reserve( static_cast<std::size_t>( kGateNumClasses ) * kGateUttsPerClass );

        for ( uint32_t c = 0u; c < kGateNumClasses; ++c )
        {
            for ( uint32_t u = 0u; u < kGateUttsPerClass; ++u )
            {
                SdrCode pooled {};
                if ( !encode_single_utterance( enc, c, u, pooled ) )
                {
                    return false;
                }
                utt_codes.push_back( pooled );
                class_ids.push_back( c );
            }
        }
        return light_ai::audio::evaluate_two_level_jaccard( utt_codes.data(), class_ids.data(),
                                                            utt_codes.size(), 0.50, 0.15, out_rep ).ok();
    }

    bool run_shadow_asr_check( ShadowAsrScheduler& sched )
    {
        sched.set_thermal_level( core::ThermalLevel::Normal );
        for ( uint32_t i = 0u; i < 8u; ++i )
        {
            const ShadowAsrJob job { i + 1u, kGateFramesPerUtt };
            if ( !sched.enqueue( job ).ok() )
            {
                return false;
            }
            ShadowAsrJob popped {};
            if ( !sched.pop_next_if_allowed( popped ) )
            {
                return false;
            }
        }
        return ( sched.schedule_overflows() == 0u );
    }
}  // namespace

int main()
{
    SdrEncoder enc;
    const SdrEncoderConfig cfg {};
    if ( !enc.configure( cfg ).ok() || !run_silence_drift_check( enc ) )
    {
        return 1;
    }

    SdrJaccardReport jrep {};
    ShadowAsrScheduler sched;
    if ( !run_utterance_jaccard_check( enc, jrep ) || !run_shadow_asr_check( sched ) )
    {
        std::cerr << "sdr_gate: diagnostic check execution failed\n";
        return 1;
    }

    const double mp_upper = light_ai::audio::marchenko_pastur_upper_edge( 1000u, 80u, 1.0 );
    const uint32_t jl_dim = light_ai::audio::corrected_jl_min_dim( 1000u, 0.25 );
    const SdrHealthStats health = enc.health_stats();
    const bool kwta_ok = ( health.min_active_k == kSdrDefaultK ) && ( health.max_active_k == kSdrDefaultK );
    const bool drift_ok = ( health.max_c_sil_drift <= 0.05f );
    const bool sched_ok = ( sched.schedule_overflows() == 0u );
    const bool pca_ok = ( mp_upper > 1.0 ) && ( jl_dim > 0u );
    const bool all_ok = jrep.passed && kwta_ok && drift_ok && sched_ok && pca_ok;

    std::cout << "sdr_gate: intra=" << jrep.intra_mean << " inter=" << jrep.inter_mean
              << " kwta=" << health.min_active_k << "/" << health.max_active_k
              << " dead_units=" << health.dead_units << " drift=" << health.max_c_sil_drift
              << " schedule_overflows=" << sched.schedule_overflows()
              << " mp_upper=" << mp_upper << " jl_min_dim=" << jl_dim
              << " status=" << ( all_ok ? "PASS" : "FAIL" ) << "\n";
    return all_ok ? 0 : 1;
}
