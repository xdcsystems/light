// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "biocore/ec_gini_allocator.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        using AreaVec16 = std::array<double, kAreaRegistryCount>;
        using AreaMatrix16 = std::array<AreaVec16, kAreaRegistryCount>;
        using AreaIdx16 = std::array<uint32_t, kAreaRegistryCount>;

        constexpr uint32_t kPowerIterMax = 64u;
        constexpr double kPowerIterTol = 1.0e-9;
        constexpr double kPowerNormFloor = 1.0e-15;

        constexpr double kRcPairBoth = 1.00;
        constexpr double kRcPairOne = 0.70;
        constexpr double kRcPairNone = 0.45;
        constexpr double kMacroShareScale = 4.0;

        constexpr double kCueP1 = 0.15;
        constexpr double kCueP2 = 0.25;
        constexpr double kCueP3 = 0.50;
        constexpr double kCueBScale = 0.88;
        constexpr double kLateralInh = 0.30;
        constexpr double kGlobalRcInh = 0.15;
        constexpr double kMinScoreA = 0.05;
        constexpr double kMinRivalrySep = 0.50;

        Status validate_registry( const AreaRegistry& reg ) noexcept
        {
            if ( !reg.is_initialized() )
            {
                return make_status( Errc::Invalid, "AreaRegistry is not initialized" );
            }
            const std::array<AreaSpec, kAreaRegistryCount>& areas = reg.areas();
            uint32_t rc_count = 0u;
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                if ( areas[ i ].col_id != static_cast<uint8_t>( i ) || areas[ i ].n_neurons == 0u )
                {
                    return make_status( Errc::Invalid, "AreaRegistry contains invalid area spec" );
                }
                if ( areas[ i ].is_rich_club )
                {
                    ++rc_count;
                }
            }
            if ( rc_count == 0u )
            {
                return make_status( Errc::Invalid, "AreaRegistry has zero Rich-Club hubs" );
            }
            return Status{};
        }

        Status validate_gini_config( const EcGiniConfig& cfg ) noexcept
        {
            if ( cfg.total_ec_edges == 0uLL )
            {
                return make_status( Errc::Invalid, "total_ec_edges must be positive" );
            }
            if ( !std::isfinite( cfg.lambda ) || cfg.lambda < 0.0 )
            {
                return make_status( Errc::Invalid, "lambda must be finite and non-negative" );
            }
            if ( !std::isfinite( cfg.rich_club_boost ) || cfg.rich_club_boost <= 0.0 )
            {
                return make_status( Errc::Invalid, "rich_club_boost must be finite and positive" );
            }
            if ( !std::isfinite( cfg.gini_min ) || !std::isfinite( cfg.gini_max ) ||
                 cfg.gini_min < 0.0 || cfg.gini_max > 1.0 || cfg.gini_min > cfg.gini_max )
            {
                return make_status( Errc::Invalid, "invalid Gini corridor bounds" );
            }
            if ( !std::isfinite( cfg.max_macro_weight ) || cfg.max_macro_weight <= 0.0 )
            {
                return make_status( Errc::Invalid, "max_macro_weight must be finite and positive" );
            }
            const uint64_t area_cnt = static_cast<uint64_t>( kAreaRegistryCount );
            const uint64_t base_total = area_cnt * static_cast<uint64_t>( cfg.min_edges_per_area );
            const uint64_t max_total =
                area_cnt * static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
            if ( base_total > cfg.total_ec_edges || cfg.total_ec_edges > max_total )
            {
                return make_status( Errc::Invalid,
                                    "total_ec_edges outside [16 * min_edges_per_area, 16 * UINT32_MAX]" );
            }
            return Status{};
        }

        void compute_area_ranks( const std::array<AreaSpec, kAreaRegistryCount>& areas,
                                 AreaIdx16& out_ranks ) noexcept
        {
            AreaIdx16 order{};
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                order[ i ] = i;
            }
            const auto cmp = [ &areas ]( const uint32_t a, const uint32_t b ) noexcept
            {
                if ( areas[ a ].is_rich_club != areas[ b ].is_rich_club )
                {
                    return areas[ a ].is_rich_club;
                }
                if ( areas[ a ].n_neurons != areas[ b ].n_neurons )
                {
                    return areas[ a ].n_neurons > areas[ b ].n_neurons;
                }
                return areas[ a ].col_id < areas[ b ].col_id;
            };
            std::sort( order.begin(), order.end(), cmp );
            for ( uint32_t r = 0u; r < kAreaRegistryCount; ++r )
            {
                out_ranks[ order[ r ] ] = r;
            }
        }

        bool compute_area_weights( const std::array<AreaSpec, kAreaRegistryCount>& areas,
                                   const AreaIdx16& ranks, const double lambda,
                                   const double rc_boost, AreaVec16& out_weights,
                                   double& out_sum ) noexcept
        {
            double weight_sum = 0.0;
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                const double decay = std::exp( -lambda * static_cast<double>( ranks[ i ] ) );
                const double boost = areas[ i ].is_rich_club ? rc_boost : 1.0;
                const double w = static_cast<double>( areas[ i ].n_neurons ) * decay * boost;
                if ( !std::isfinite( w ) || w < 0.0 )
                {
                    return false;
                }
                out_weights[ i ] = w;
                weight_sum += w;
            }
            if ( !std::isfinite( weight_sum ) || weight_sum <= 0.0 )
            {
                return false;
            }
            out_sum = weight_sum;
            return true;
        }

        void sort_remainder_order( const std::array<AreaSpec, kAreaRegistryCount>& areas,
                                   const AreaIdx16& ranks, const AreaVec16& fracs,
                                   AreaIdx16& out_order ) noexcept
        {
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                out_order[ i ] = i;
            }
            const auto cmp =
                [ &areas, &ranks, &fracs ]( const uint32_t a, const uint32_t b ) noexcept
            {
                if ( fracs[ a ] != fracs[ b ] )
                {
                    return fracs[ a ] > fracs[ b ];
                }
                if ( ranks[ a ] != ranks[ b ] )
                {
                    return ranks[ a ] < ranks[ b ];
                }
                return areas[ a ].col_id < areas[ b ].col_id;
            };
            std::sort( out_order.begin(), out_order.end(), cmp );
        }

        void assign_floor_edges( const AreaVec16& weights, const double weight_sum,
                                 const uint64_t distributable,
                                 std::array<uint32_t, kAreaRegistryCount>& counts,
                                 AreaVec16& out_fracs, uint64_t& out_assigned ) noexcept
        {
            uint64_t assigned_extra = 0uLL;
            const uint64_t max_u32 = static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                const double exact =
                    static_cast<double>( distributable ) * ( weights[ i ] / weight_sum );
                const double floored = std::floor( exact );
                const uint64_t cap_room = max_u32 - static_cast<uint64_t>( counts[ i ] );
                const uint64_t raw_want = ( floored >= static_cast<double>( cap_room ) )
                                              ? cap_room
                                              : static_cast<uint64_t>( floored );
                const uint64_t want = std::min( raw_want, distributable - assigned_extra );
                counts[ i ] += static_cast<uint32_t>( want );
                assigned_extra += want;
                out_fracs[ i ] = ( want < cap_room ) ? ( exact - floored ) : -1.0;
            }
            out_assigned = assigned_extra;
        }

        void distribute_leftover_edges( const AreaIdx16& rem_order, uint64_t leftover,
                                        std::array<uint32_t, kAreaRegistryCount>& counts ) noexcept
        {
            const uint32_t max_u32 = std::numeric_limits<uint32_t>::max();
            for ( const uint32_t idx : rem_order )
            {
                if ( leftover == 0uLL )
                {
                    break;
                }
                if ( counts[ idx ] < max_u32 )
                {
                    ++counts[ idx ];
                    --leftover;
                }
            }
            for ( const uint32_t idx : rem_order )
            {
                if ( leftover == 0uLL )
                {
                    break;
                }
                const uint64_t room =
                    static_cast<uint64_t>( max_u32 ) - static_cast<uint64_t>( counts[ idx ] );
                const uint64_t add = std::min( leftover, room );
                counts[ idx ] += static_cast<uint32_t>( add );
                leftover -= add;
            }
        }

        Status validate_allocation_for_recall( const EcGiniAllocation& alloc,
                                               const double max_macro_weight ) noexcept
        {
            if ( alloc.total_edges_assigned == 0uLL )
            {
                return make_status( Errc::Invalid, "allocation total_edges_assigned must be positive" );
            }
            if ( !std::isfinite( alloc.gini ) || alloc.gini < 0.0 || alloc.gini > 1.0 )
            {
                return make_status( Errc::Invalid, "allocation gini must be finite in [0, 1]" );
            }
            if ( !std::isfinite( alloc.rich_club_share ) || alloc.rich_club_share < 0.0 ||
                 alloc.rich_club_share > 1.0 )
            {
                return make_status( Errc::Invalid,
                                    "allocation rich_club_share must be finite in [0, 1]" );
            }
            if ( !std::isfinite( max_macro_weight ) || max_macro_weight <= 0.0 )
            {
                return make_status( Errc::Invalid, "max_macro_weight must be finite and positive" );
            }
            uint64_t edge_sum = 0uLL;
            for ( const uint32_t e : alloc.area_edges )
            {
                edge_sum += static_cast<uint64_t>( e );
            }
            if ( edge_sum != alloc.total_edges_assigned )
            {
                return make_status( Errc::Invalid,
                                    "allocation area_edges sum does not match total_edges_assigned" );
            }
            return Status{};
        }

        double pair_rich_club_gain( const bool src_rc, const bool dst_rc ) noexcept
        {
            if ( src_rc && dst_rc )
            {
                return kRcPairBoth;
            }
            if ( src_rc || dst_rc )
            {
                return kRcPairOne;
            }
            return kRcPairNone;
        }

        void build_macro_coupling( const std::array<AreaSpec, kAreaRegistryCount>& areas,
                                   const EcGiniAllocation& alloc, const double max_macro_weight,
                                   AreaVec16& out_shares, AreaMatrix16& out_w ) noexcept
        {
            const double total_d = static_cast<double>( alloc.total_edges_assigned );
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                out_shares[ i ] = static_cast<double>( alloc.area_edges[ i ] ) / total_d;
            }
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                for ( uint32_t j = 0u; j < kAreaRegistryCount; ++j )
                {
                    if ( i == j )
                    {
                        out_w[ i ][ j ] = 0.0;
                        continue;
                    }
                    const double rc_mult =
                        pair_rich_club_gain( areas[ i ].is_rich_club, areas[ j ].is_rich_club );
                    const double raw = max_macro_weight * rc_mult * kMacroShareScale *
                                       ( out_shares[ i ] + out_shares[ j ] );
                    out_w[ i ][ j ] = std::min( max_macro_weight, raw );
                }
            }
        }

        void matvec_16( const AreaMatrix16& mat, const AreaVec16& vec, AreaVec16& out ) noexcept
        {
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                double acc = 0.0;
                for ( uint32_t j = 0u; j < kAreaRegistryCount; ++j )
                {
                    acc += mat[ i ][ j ] * vec[ j ];
                }
                out[ i ] = acc;
            }
        }

        double compute_spectral_radius( const AreaMatrix16& mat ) noexcept
        {
            const double inv_sqrt_n = 1.0 / std::sqrt( static_cast<double>( kAreaRegistryCount ) );
            AreaVec16 v{};
            v.fill( inv_sqrt_n );

            double rho = 0.0;
            double prev_rho = 0.0;
            for ( uint32_t iter = 0u; iter < kPowerIterMax; ++iter )
            {
                AreaVec16 w{};
                matvec_16( mat, v, w );
                double norm_sq = 0.0;
                double rayleigh = 0.0;
                for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
                {
                    norm_sq += w[ i ] * w[ i ];
                    rayleigh += v[ i ] * w[ i ];
                }
                const double norm = std::sqrt( norm_sq );
                if ( !std::isfinite( norm ) || !std::isfinite( rayleigh ) )
                {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                if ( norm <= kPowerNormFloor )
                {
                    return 0.0;
                }
                for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
                {
                    v[ i ] = w[ i ] / norm;
                }
                rho = rayleigh;
                if ( iter > 0u && std::fabs( rho - prev_rho ) <= kPowerIterTol )
                {
                    break;
                }
                prev_rho = rho;
            }
            return rho;
        }

        double cue_for_priority( const AreaPriorityClass prio ) noexcept
        {
            switch ( prio )
            {
            case AreaPriorityClass::P1PfcSalience:
                return kCueP1;
            case AreaPriorityClass::P2AssocMemory:
                return kCueP2;
            case AreaPriorityClass::P3SensoryFoa:
                return kCueP3;
            }
            return 0.0;
        }

        double mean_rich_club_activity( const std::array<AreaSpec, kAreaRegistryCount>& areas,
                                        const AreaVec16& act ) noexcept
        {
            double sum = 0.0;
            uint32_t count = 0u;
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                if ( areas[ i ].is_rich_club )
                {
                    sum += act[ i ];
                    ++count;
                }
            }
            if ( count == 0u )
            {
                return 0.0;
            }
            return sum / static_cast<double>( count );
        }

        double weighted_activity_score( const AreaVec16& shares, const AreaVec16& act ) noexcept
        {
            double score = 0.0;
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                score += shares[ i ] * act[ i ];
            }
            return score;
        }

        void step_rivalry_cascade( const AreaMatrix16& w_eff,
                                   const std::array<AreaSpec, kAreaRegistryCount>& areas,
                                   const AreaVec16& act_a, const AreaVec16& act_b,
                                   AreaVec16& next_a, AreaVec16& next_b ) noexcept
        {
            AreaVec16 exc_a{};
            AreaVec16 exc_b{};
            matvec_16( w_eff, act_a, exc_a );
            matvec_16( w_eff, act_b, exc_b );
            const double rc_a = mean_rich_club_activity( areas, act_a );
            const double rc_b = mean_rich_club_activity( areas, act_b );
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                const double raw_a =
                    act_a[ i ] + exc_a[ i ] - ( kLateralInh * act_b[ i ] ) - ( kGlobalRcInh * rc_b );
                const double raw_b =
                    act_b[ i ] + exc_b[ i ] - ( kLateralInh * act_a[ i ] ) - ( kGlobalRcInh * rc_a );
                next_a[ i ] = std::max( 0.0, raw_a );
                next_b[ i ] = std::max( 0.0, raw_b );
            }
        }

        void simulate_rivalry_cascade( const AreaMatrix16& w_eff,
                                       const std::array<AreaSpec, kAreaRegistryCount>& areas,
                                       const AreaVec16& shares, uint32_t& out_steps,
                                       bool& out_resolved ) noexcept
        {
            AreaVec16 act_a{};
            AreaVec16 act_b{};
            for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
            {
                act_a[ i ] = cue_for_priority( areas[ i ].priority );
                act_b[ i ] = kCueBScale * act_a[ i ];
            }

            for ( uint32_t step = 1u; step <= kEcRecallMaxCascadeSteps; ++step )
            {
                AreaVec16 next_a{};
                AreaVec16 next_b{};
                step_rivalry_cascade( w_eff, areas, act_a, act_b, next_a, next_b );
                act_a = next_a;
                act_b = next_b;

                const double score_a = weighted_activity_score( shares, act_a );
                const double score_b = weighted_activity_score( shares, act_b );
                const double denom = score_a + score_b;
                const bool separated =
                    ( score_a >= kMinScoreA ) && ( denom > 0.0 ) &&
                    ( ( ( score_a - score_b ) / denom ) >= kMinRivalrySep );
                if ( separated )
                {
                    out_steps = step;
                    out_resolved = true;
                    return;
                }
            }
            out_steps = kEcRecallMaxCascadeSteps;
            out_resolved = false;
        }

        Status validate_search_spec( const EcCalibSearchSpec& spec ) noexcept
        {
            if ( spec.total_ec_edges == 0uLL || spec.lambda_steps == 0u ||
                 spec.rc_boost_steps == 0u )
            {
                return make_status( Errc::Invalid,
                                    "calibration spec requires positive edges and grid steps" );
            }
            if ( !std::isfinite( spec.lambda_min ) || !std::isfinite( spec.lambda_max ) ||
                 spec.lambda_min < 0.0 || spec.lambda_min > spec.lambda_max )
            {
                return make_status( Errc::Invalid, "invalid lambda grid range" );
            }
            if ( !std::isfinite( spec.rc_boost_min ) || !std::isfinite( spec.rc_boost_max ) ||
                 spec.rc_boost_min <= 0.0 || spec.rc_boost_min > spec.rc_boost_max )
            {
                return make_status( Errc::Invalid, "invalid rc_boost grid range" );
            }
            if ( !std::isfinite( spec.gini_min ) || !std::isfinite( spec.gini_max ) ||
                 spec.gini_min < 0.0 || spec.gini_max > 1.0 || spec.gini_min > spec.gini_max )
            {
                return make_status( Errc::Invalid, "invalid calibration Gini corridor" );
            }
            if ( !std::isfinite( spec.target_gini ) || spec.target_gini < spec.gini_min ||
                 spec.target_gini > spec.gini_max )
            {
                return make_status( Errc::Invalid, "target_gini outside calibration corridor" );
            }
            if ( !std::isfinite( spec.max_macro_weight ) || spec.max_macro_weight <= 0.0 )
            {
                return make_status( Errc::Invalid, "max_macro_weight must be finite and positive" );
            }
            return Status{};
        }

        double grid_point( const double lo, const double hi, const uint32_t idx,
                           const uint32_t steps ) noexcept
        {
            if ( steps <= 1u )
            {
                return lo;
            }
            const double frac = static_cast<double>( idx ) / static_cast<double>( steps - 1u );
            return lo + ( ( hi - lo ) * frac );
        }

        bool try_eval_calib_candidate( const AreaRegistry& reg, const EcCalibSearchSpec& spec,
                                       const double lambda, const double rc_boost,
                                       EcGiniAllocation& out_alloc,
                                       EcMacroRecallMetrics& out_recall ) noexcept
        {
            EcGiniConfig cfg{};
            cfg.total_ec_edges = spec.total_ec_edges;
            cfg.lambda = lambda;
            cfg.rich_club_boost = rc_boost;
            cfg.gini_min = spec.gini_min;
            cfg.gini_max = spec.gini_max;
            cfg.max_macro_weight = spec.max_macro_weight;

            EcGiniAllocation cand_alloc{};
            const Status alloc_st = allocate_ec_edges_gini( reg, cfg, cand_alloc );
            if ( !alloc_st.ok() || !cand_alloc.gini_in_corridor )
            {
                return false;
            }
            EcMacroRecallMetrics cand_recall{};
            const Status recall_st =
                evaluate_ec_macro_recall( reg, cand_alloc, spec.max_macro_weight, cand_recall );
            if ( !recall_st.ok() || !cand_recall.pass )
            {
                return false;
            }
            out_alloc = cand_alloc;
            out_recall = cand_recall;
            return true;
        }

    }  // namespace

    double compute_ec_area_gini(
        const std::array<uint32_t, kAreaRegistryCount>& counts ) noexcept
    {
        std::array<uint32_t, kAreaRegistryCount> sorted = counts;
        std::sort( sorted.begin(), sorted.end() );

        uint64_t sum_u64 = 0uLL;
        double weighted_sum = 0.0;
        for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
        {
            const uint64_t val = static_cast<uint64_t>( sorted[ i ] );
            sum_u64 += val;
            weighted_sum += static_cast<double>( i + 1u ) * static_cast<double>( val );
        }
        if ( sum_u64 == 0uLL )
        {
            return 0.0;
        }
        const double n = static_cast<double>( kAreaRegistryCount );
        const double sum_d = static_cast<double>( sum_u64 );
        const double raw = ( ( 2.0 * weighted_sum ) / ( n * sum_d ) ) - ( ( n + 1.0 ) / n );
        return std::clamp( raw, 0.0, 1.0 );
    }

    Status allocate_ec_edges_gini( const AreaRegistry& reg, const EcGiniConfig& cfg,
                                   EcGiniAllocation& out_alloc ) noexcept
    {
        const Status reg_st = validate_registry( reg );
        if ( !reg_st.ok() )
        {
            return reg_st;
        }
        const Status cfg_st = validate_gini_config( cfg );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }

        const std::array<AreaSpec, kAreaRegistryCount>& areas = reg.areas();
        AreaIdx16 ranks{};
        compute_area_ranks( areas, ranks );

        AreaVec16 weights{};
        double weight_sum = 0.0;
        if ( !compute_area_weights( areas, ranks, cfg.lambda, cfg.rich_club_boost, weights,
                                    weight_sum ) )
        {
            return make_status( Errc::Invalid, "area weight computation overflowed" );
        }

        const uint64_t base_total = static_cast<uint64_t>( kAreaRegistryCount ) *
                                    static_cast<uint64_t>( cfg.min_edges_per_area );
        const uint64_t distributable = cfg.total_ec_edges - base_total;

        std::array<uint32_t, kAreaRegistryCount> counts{};
        counts.fill( cfg.min_edges_per_area );
        AreaVec16 fracs{};
        uint64_t assigned_extra = 0uLL;
        assign_floor_edges( weights, weight_sum, distributable, counts, fracs, assigned_extra );

        AreaIdx16 rem_order{};
        sort_remainder_order( areas, ranks, fracs, rem_order );
        distribute_leftover_edges( rem_order, distributable - assigned_extra, counts );

        EcGiniAllocation alloc{};
        alloc.area_edges = counts;
        for ( uint32_t i = 0u; i < kAreaRegistryCount; ++i )
        {
            if ( counts[ i ] < cfg.min_edges_per_area )
            {
                return make_status( Errc::Failed, "area edge floor invariant violated" );
            }
            alloc.total_edges_assigned += static_cast<uint64_t>( counts[ i ] );
            if ( areas[ i ].is_rich_club )
            {
                alloc.rich_club_edges += static_cast<uint64_t>( counts[ i ] );
            }
        }
        if ( alloc.total_edges_assigned != cfg.total_ec_edges )
        {
            return make_status( Errc::Failed, "exact EC edge conservation invariant violated" );
        }
        alloc.rich_club_share = static_cast<double>( alloc.rich_club_edges ) /
                                static_cast<double>( alloc.total_edges_assigned );
        alloc.gini = compute_ec_area_gini( alloc.area_edges );
        alloc.gini_in_corridor = ( alloc.gini >= cfg.gini_min ) && ( alloc.gini <= cfg.gini_max );

        out_alloc = alloc;
        return Status{};
    }

    Status evaluate_ec_macro_recall( const AreaRegistry& reg, const EcGiniAllocation& alloc,
                                     const double max_macro_weight,
                                     EcMacroRecallMetrics& out_metrics ) noexcept
    {
        const Status reg_st = validate_registry( reg );
        if ( !reg_st.ok() )
        {
            return reg_st;
        }
        const Status alloc_st = validate_allocation_for_recall( alloc, max_macro_weight );
        if ( !alloc_st.ok() )
        {
            return alloc_st;
        }

        const std::array<AreaSpec, kAreaRegistryCount>& areas = reg.areas();
        AreaVec16 shares{};
        AreaMatrix16 w_eff{};
        build_macro_coupling( areas, alloc, max_macro_weight, shares, w_eff );

        const double rho_eff = compute_spectral_radius( w_eff );
        uint32_t cascade_steps = 0u;
        bool rivalry_resolved = false;
        simulate_rivalry_cascade( w_eff, areas, shares, cascade_steps, rivalry_resolved );

        EcMacroRecallMetrics metrics{};
        metrics.rho_eff = rho_eff;
        metrics.cascade_steps = cascade_steps;
        metrics.rivalry_resolved = rivalry_resolved;
        metrics.async_recall_period_ms = kEcRecallAsyncPeriodMs;
        metrics.pass = std::isfinite( rho_eff ) && ( rho_eff < 1.0 ) && rivalry_resolved &&
                       ( cascade_steps >= 1u ) && ( cascade_steps <= kEcRecallMaxCascadeSteps );

        out_metrics = metrics;
        return Status{};
    }

    Status calibrate_ec_gini_params( const AreaRegistry& reg, const EcCalibSearchSpec& spec,
                                     EcCalibResult& out_res ) noexcept
    {
        const Status reg_st = validate_registry( reg );
        if ( !reg_st.ok() )
        {
            return reg_st;
        }
        const Status spec_st = validate_search_spec( spec );
        if ( !spec_st.ok() )
        {
            return spec_st;
        }

        bool found = false;
        double best_err = std::numeric_limits<double>::infinity();
        EcCalibResult best{};

        for ( uint32_t li = 0u; li < spec.lambda_steps; ++li )
        {
            const double lambda = grid_point( spec.lambda_min, spec.lambda_max, li,
                                              spec.lambda_steps );
            for ( uint32_t ri = 0u; ri < spec.rc_boost_steps; ++ri )
            {
                const double rc_boost = grid_point( spec.rc_boost_min, spec.rc_boost_max, ri,
                                                    spec.rc_boost_steps );
                EcGiniAllocation cand_alloc{};
                EcMacroRecallMetrics cand_recall{};
                if ( !try_eval_calib_candidate( reg, spec, lambda, rc_boost, cand_alloc,
                                                cand_recall ) )
                {
                    continue;
                }
                const double err = std::fabs( cand_alloc.gini - spec.target_gini );
                if ( !found || ( err < best_err ) )
                {
                    found = true;
                    best_err = err;
                    best.calibrated_lambda = lambda;
                    best.calibrated_c_rc = rc_boost;
                    best.allocation = cand_alloc;
                    best.recall = cand_recall;
                    best.converged = true;
                }
            }
        }

        if ( !found )
        {
            return make_status( Errc::Failed, "no EC Gini calibration candidate converged" );
        }
        out_res = best;
        return Status{};
    }

    uint64_t make_stratified_ec_route( const uint16_t local_post, const uint8_t col_id,
                                       const uint8_t delay_ticks, const bool is_rich_club,
                                       const EcRouteDirection dir, const int16_t weight_q,
                                       const uint16_t src_module ) noexcept
    {
        const uint8_t max_col = static_cast<uint8_t>( kAreaRegistryCount - 1u );
        const uint8_t clamped_col = ( col_id > max_col ) ? max_col : col_id;
        const uint8_t max_delay = static_cast<uint8_t>( kEcMaxDelayTicks );
        const uint8_t clamped_delay = std::clamp<uint8_t>( delay_ticks, 1u, max_delay );
        const EcRouteTractClass tract =
            is_rich_club ? EcRouteTractClass::RichClub : EcRouteTractClass::Standard;
        const uint8_t flags = make_ec_tag_flags( true, true, true, dir, tract );
        const EcRouteFields fields( local_post, clamped_col, clamped_delay, flags, weight_q,
                                    src_module );
        return pack_ec_route64( fields );
    }

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
