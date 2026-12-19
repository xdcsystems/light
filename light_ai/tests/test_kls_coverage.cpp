// SPDX-License-Identifier: MIT
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "biocore/bio_invariant_telemetry.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/kls_coverage.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    uint64_t resolve_kls_step_budget( const uint64_t default_steps ) noexcept
    {
        const char* const env_val = std::getenv( "BIOCORE_KLS_STEPS" );
        if ( ( env_val == nullptr ) || ( env_val[0] == '\0' ) )
        {
            return default_steps;
        }
        const std::size_t len = std::strlen( env_val );
        uint64_t parsed = 0uLL;
        const std::from_chars_result res = std::from_chars( env_val, env_val + len, parsed );
        if ( ( res.ec != std::errc {} ) || ( res.ptr != ( env_val + len ) ) )
        {
            return default_steps;
        }
        if ( parsed < default_steps )
        {
            return default_steps;
        }
        if ( parsed > 200000uLL )
        {
            return 200000uLL;
        }
        return parsed;
    }

    void check_kls_contract_fail_closed( TestRun& t )
    {
        const std::array<biocore::KlsAxisBound, 4u> ok_bounds = { {
            { 0.015, 0.030 },
            { 0.0, 80.0 },
            { -0.25, 0.25 },
            { 0.0, 1.0 },
        } };
        const uint64_t min_kls = biocore::kls_required_mixing_steps( 4u, 0.05 );
        CHECK( t, min_kls >= 190uLL );
        const biocore::KlsBudgetContract ok_contract { 4u, 0.05, 1.0e-3, 1200uLL, 0xA0123456789ABCDEuLL };
        CHECK( t, biocore::validate_kls_contract( ok_contract, ok_bounds.data() ) );

        // Null bounds, bad dim, bad target_eps, bad min_box_width.
        CHECK( t, !biocore::validate_kls_contract( ok_contract, nullptr ) );

        biocore::KlsBudgetContract bad = ok_contract;
        bad.dim = 0u;
        CHECK( t, !biocore::validate_kls_contract( bad, ok_bounds.data() ) );

        bad = ok_contract;
        bad.dim = biocore::kMaxKlsDim + 1u;
        CHECK( t, !biocore::validate_kls_contract( bad, ok_bounds.data() ) );

        bad = ok_contract;
        bad.target_eps = 0.0;
        CHECK( t, !biocore::validate_kls_contract( bad, ok_bounds.data() ) );

        bad = ok_contract;
        bad.target_eps = 1.0;
        CHECK( t, !biocore::validate_kls_contract( bad, ok_bounds.data() ) );

        bad = ok_contract;
        bad.target_eps = std::numeric_limits<double>::quiet_NaN();
        CHECK( t, !biocore::validate_kls_contract( bad, ok_bounds.data() ) );

        bad = ok_contract;
        bad.min_box_width = 0.0;
        CHECK( t, !biocore::validate_kls_contract( bad, ok_bounds.data() ) );

        bad = ok_contract;
        bad.certified_steps = min_kls - 1uLL;
        CHECK( t, !biocore::validate_kls_contract( bad, ok_bounds.data() ) );

        // Collapsed axis (< min_box_width) and non-finite bound must fail closed.
        std::array<biocore::KlsAxisBound, 4u> bad_bounds = ok_bounds;
        bad_bounds[1] = { 10.0, 10.0001 };
        CHECK( t, !biocore::validate_kls_contract( ok_contract, bad_bounds.data() ) );

        bad_bounds = ok_bounds;
        bad_bounds[2].high = std::numeric_limits<double>::infinity();
        CHECK( t, !biocore::validate_kls_contract( ok_contract, bad_bounds.data() ) );

        // Sampler rejects invalid contract and refuses step() when uninitialized.
        biocore::KlsHitAndRunSampler sampler;
        CHECK( t, !sampler.init( bad, ok_bounds.data() ) );
        CHECK( t, !sampler.initialized() );
        CHECK( t, !sampler.step() );
    }

    void check_kls_determinism( TestRun& t )
    {
        const std::array<biocore::KlsAxisBound, 3u> bounds = { {
            { -2.0, 4.0 },
            { 0.1, 1.1 },
            { 10.0, 20.0 },
        } };
        const biocore::KlsBudgetContract c1 { 3u, 0.05, 1.0e-3, 512uLL, 0x1122334455667788uLL };
        const biocore::KlsBudgetContract c2 { 3u, 0.05, 1.0e-3, 512uLL, 0x8877665544332211uLL };
        biocore::KlsHitAndRunSampler s1;
        biocore::KlsHitAndRunSampler s1_copy;
        biocore::KlsHitAndRunSampler s2;
        CHECK( t, s1.init( c1, bounds.data() ) );
        CHECK( t, s1_copy.init( c1, bounds.data() ) );
        CHECK( t, s2.init( c2, bounds.data() ) );

        bool diverged = false;
        for ( uint32_t k = 0u; k < 64u; ++k )
        {
            CHECK( t, s1.step() );
            CHECK( t, s1_copy.step() );
            CHECK( t, s2.step() );
            std::array<double, 3u> x1 {};
            std::array<double, 3u> x1_copy {};
            std::array<double, 3u> x2 {};
            s1.current_physical( x1.data() );
            s1_copy.current_physical( x1_copy.data() );
            s2.current_physical( x2.data() );
            for ( uint32_t d = 0u; d < 3u; ++d )
            {
                CHECK_EQ( t, x1[d], x1_copy[d] );
                if ( std::abs( x1[d] - x2[d] ) > 1.0e-9 )
                {
                    diverged = true;
                }
            }
        }
        CHECK( t, diverged );
    }

    void check_biocore_point_invariants( TestRun& t, const std::array<double, 4u>& phys )
    {
        biocore::CpuNeonFp64Backend cpu;
        const biocore::BioBackendInitConfig icfg { 16u, 48u, 64u, 10u, nullptr };
        CHECK( t, cpu.init( icfg ).ok() );

        const std::array<uint16_t, 2u> idx = { { 0u, 5u } };
        const float current_na = static_cast<float>( phys[1] );
        const std::array<float, 2u> cur = { { current_na, current_na * 0.5f } };
        const biocore::SensorySpikeBatch spk { idx.data(), 2u, cur.data(), 2u };

        biocore::FastStepConfig fcfg {};
        fcfg.dt_ms = phys[0];
        fcfg.fused_k = 10u;
        fcfg.run_slow_stdp = ( phys[3] > 0.5 ) ? 1u : 0u;
        fcfg.da_stdp_gate = fcfg.run_slow_stdp;
        fcfg.da_delta = static_cast<float>( phys[2] );

        biocore::FastStepMetrics metrics {};
        CHECK( t, cpu.step_fused( fcfg, spk, -1, -1, metrics ).ok() );
        const biocore::BioInvariantTelemetry tel = cpu.last_invariant_telemetry();
        CHECK_EQ( t, tel.flags, 0u );
        CHECK_EQ( t, tel.fault_count, 0u );
        CHECK( t, metrics.ion_drift_max < 1.0e-12 );
    }

    void check_kls_whitened_mixing_and_biocore_invariants( TestRun& t )
    {
        constexpr uint32_t dim = 4u;
        const std::array<biocore::KlsAxisBound, dim> bounds = { {
            { 0.015, 0.030 },  // dt_ms
            { 0.0, 80.0 },     // physiological soma current (nA)
            { -0.25, 0.25 },   // dopamine delta
            { 0.0, 1.0 },      // slow STDP gate threshold
        } };
        const uint64_t total_steps = resolve_kls_step_budget( 1200uLL );
        const biocore::KlsBudgetContract contract { dim, 0.05, 1.0e-3, total_steps, 0x5EED20261218A001uLL };

        biocore::KlsHitAndRunSampler sampler;
        CHECK( t, sampler.init( contract, bounds.data() ) );

        const uint64_t burn_in = biocore::kls_burn_in_steps( total_steps );
        const uint64_t post_samples = total_steps - burn_in;
        const uint64_t bio_stride = ( post_samples >= 16uLL ) ? ( post_samples / 16uLL ) : 1uLL;

        std::array<double, dim> sum_z {};
        std::array<double, dim> sum_z2 {};
        uint64_t bio_checks = 0uLL;

        for ( uint64_t step = 0uLL; step < total_steps; ++step )
        {
            CHECK( t, sampler.step() );
            if ( step < burn_in )
            {
                continue;
            }
            std::array<double, dim> z {};
            std::array<double, dim> phys {};
            sampler.current_whitened( z.data() );
            sampler.current_physical( phys.data() );
            for ( uint32_t d = 0u; d < dim; ++d )
            {
                CHECK( t, std::isfinite( z[d] ) && ( z[d] >= -1.0 ) && ( z[d] <= 1.0 ) );
                CHECK( t, std::isfinite( phys[d] ) && ( phys[d] >= bounds[d].low ) && ( phys[d] <= bounds[d].high ) );
                sum_z[d] += z[d];
                sum_z2[d] += z[d] * z[d];
            }
            const uint64_t post_idx = step - burn_in;
            if ( ( ( post_idx % bio_stride ) == 0uLL ) && ( bio_checks < 16uLL ) )
            {
                check_biocore_point_invariants( t, phys );
                ++bio_checks;
            }
        }
        CHECK_EQ( t, bio_checks, 16uLL );

        const double n = static_cast<double>( post_samples );
        for ( uint32_t d = 0u; d < dim; ++d )
        {
            const double mean = sum_z[d] / n;
            const double var = ( sum_z2[d] / n ) - ( mean * mean );
            CHECK( t, std::abs( mean ) <= 0.15 );
            CHECK( t, std::abs( var - ( 1.0 / 3.0 ) ) <= 0.08 );
        }
    }
}  // namespace

void test_kls_coverage( TestRun& t )
{
    check_kls_contract_fail_closed( t );
    check_kls_determinism( t );
    check_kls_whitened_mixing_and_biocore_invariants( t );
}
