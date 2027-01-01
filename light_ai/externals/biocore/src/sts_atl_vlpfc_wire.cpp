// SPDX-License-Identifier: MIT
// externals/biocore/src/sts_atl_vlpfc_wire.cpp
// STS_BIND -> ATL_SEM -> Col 14 VLPFC_E wire (see the header).
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <new>
#include <utility>

#include "biocore/kls_coverage.hpp"
#include "biocore/sts_atl_vlpfc_wire.hpp"

// A score on the threshold must not depend on fused multiply-add: 24.0 rounded step by step is 23.999998 fused. The
// biocore targets build with -ffp-contract=off; this keeps the file exact under any other flags. GCC does not
// implement the standard pragma (-Wunknown-pragmas), clang does.
#if defined( __clang__ )
#pragma STDC FP_CONTRACT OFF
#elif defined( __GNUC__ )
#pragma GCC push_options
#pragma GCC optimize( "fp-contract=off" )
#endif

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        constexpr uint64_t kAtlVlpfcSeedSalt = 0xD1B54A32D192ED03uLL;  // Separates the two projection streams.

        bool is_finite_non_negative( const float v ) noexcept
        {
            return std::isfinite( v ) && ( v >= 0.0f );
        }

        bool is_finite_non_negative_ms( const double v ) noexcept
        {
            return std::isfinite( v ) && ( v >= 0.0 );
        }

        // Strict total order of the k-WTA: the higher score first, the lower index on a tie.
        bool ranks_before( const ScoredNeuron& a, const ScoredNeuron& b ) noexcept
        {
            return ( a.score > b.score ) || ( ( a.score == b.score ) && ( a.idx < b.idx ) );
        }

        // Ascending indices of the best min(k, candidates.size()) candidates. No heap: out holds k already.
        void select_k_winners( std::vector<ScoredNeuron>& candidates, const uint32_t k, std::vector<uint32_t>& out ) noexcept
        {
            if ( candidates.size() > k )
            {
                const auto kth = candidates.begin() + static_cast<std::ptrdiff_t>( k );
                std::nth_element( candidates.begin(), kth, candidates.end(), ranks_before );
                candidates.erase( kth, candidates.end() );
            }
            out.clear();
            std::transform( candidates.begin(), candidates.end(), std::back_inserter( out ),
                            []( const ScoredNeuron& c ) noexcept { return c.idx; } );
            std::sort( out.begin(), out.end() );
        }

        // Rows of `fanout` distinct targets in [0, n_targets); needs 0 < fanout <= n_targets <= 65536.
        void fill_projection( std::vector<uint16_t>& lut, const uint32_t fanout, const uint32_t n_targets,
                              const uint64_t seed ) noexcept
        {
            KlsSplitMix64 rng{ seed };
            for ( size_t row = 0u; row < lut.size(); row += fanout )
            {
                const auto row_begin = lut.begin() + static_cast<std::ptrdiff_t>( row );
                for ( uint32_t s = 0u; s < fanout; ++s )
                {
                    const auto row_end = row_begin + static_cast<std::ptrdiff_t>( s );
                    uint32_t target = static_cast<uint32_t>( rng.next_u64() % n_targets );
                    while ( std::find( row_begin, row_end, static_cast<uint16_t>( target ) ) != row_end )
                    {
                        target = ( target + 1u ) % n_targets;
                    }
                    *row_end = static_cast<uint16_t>( target );
                }
            }
        }

        Status validate_step_input( const StsAtlVlpfcStepInput& in, const uint32_t sts_neurons ) noexcept
        {
            if ( ( in.drive_v == nullptr ) || ( in.drive_a == nullptr ) || ( in.drive_count != sts_neurons ) )
            {
                return make_status( Errc::Invalid, "sts_atl_vlpfc: drives must cover every STS_BIND neuron" );
            }
            if ( !is_finite_non_negative_ms( in.t_vision_ms ) || !is_finite_non_negative_ms( in.t_audio_ms ) ||
                 !is_finite_non_negative( in.dt_step_ms ) )
            {
                return make_status( Errc::Invalid, "sts_atl_vlpfc: times must be finite and >= 0" );
            }
            if ( !std::all_of( in.drive_v, in.drive_v + in.drive_count, is_finite_non_negative ) ||
                 !std::all_of( in.drive_a, in.drive_a + in.drive_count, is_finite_non_negative ) )
            {
                return make_status( Errc::Invalid, "sts_atl_vlpfc: drives must be finite and >= 0" );
            }
            return Status{};
        }

        bool is_silent( const float* const drive, const size_t count ) noexcept
        {
            return std::all_of( drive, drive + count, []( const float v ) noexcept { return v == 0.0f; } );
        }

        // Whether this step may bind at all. The window compares two inputs, so recall from one modality alone does not
        // depend on it.
        bool is_binding_gate_open( const StsAtlVlpfcStepInput& in, const BindingGateMode mode, const bool in_window ) noexcept
        {
            if ( !in.binding_allowed || in_window )
            {
                return in.binding_allowed;
            }
            return ( mode == BindingGateMode::kCrossRouteRecall ) &&
                   ( is_silent( in.drive_v, in.drive_count ) || is_silent( in.drive_a, in.drive_count ) );
        }

        bool admits_drives( const BindingGateMode mode, const float drive_v, const float drive_a ) noexcept
        {
            if ( mode == BindingGateMode::kCrossRouteRecall )
            {
                return ( drive_v > 0.0f ) || ( drive_a > 0.0f );
            }
            return ( drive_v > 0.0f ) && ( drive_a > 0.0f );
        }

        // W_hot of one Profile A1 column with the given SDR banks.
        Status column_hot_bytes( const AreaSpec& spec, const uint64_t sdr_hot_bytes, uint64_t& out ) noexcept
        {
            HotActiveBreakdown hot{};
            const Status st = check_w_hot_active_budget( kDefaultTier0HotBytes, spec.n_neurons, spec.n_neurons,
                                                         sdr_hot_bytes, hot );
            if ( !st.ok() )
            {
                return st;
            }
            const uint64_t total = hot.total_hot_active_bytes + spec.extra_hot_bytes;
            const bool is_vlpfc = spec.col_id == static_cast<uint8_t>( CorticalAreaId::VlpfcE );
            if ( total > ( is_vlpfc ? kVlpfcMaxHotBytes : static_cast<uint64_t>( kL2HotBudgetBytes ) ) )
            {
                return make_status( Errc::NoMemory, "sts_atl_vlpfc: column W_hot exceeds its budget" );
            }
            out = total;
            return Status{};
        }

        bool is_consistent_route( const StsAtlVlpfcRoute& route, const StsAtlVlpfcRouteClass& cls,
                                  const uint32_t dst_neurons ) noexcept
        {
            const EcRouteFields& f = route.fields;
            const EcStreamKind stream = ( cls.dst_area == CorticalAreaId::EcMem )
                                                ? expected_ec_stream_for_source( cls.src_area )
                                                : EcStreamKind::kNone;
            return ( f.delay_ticks >= cls.min_delay_ticks ) && ( f.delay_ticks <= cls.max_delay_ticks ) &&
                   ( ( f.tag_flags & kEcRouteFlagActive ) != 0u ) &&
                   ( unpack_ec_direction( f.tag_flags ) == cls.direction ) &&
                   ( unpack_ec_tract_class( f.tag_flags ) == cls.tract ) && ( f.weight_q > 0 ) &&
                   ( f.local_post < dst_neurons ) && ( route.ec_stream == stream );
        }

        bool packs_losslessly( const EcRouteFields& f ) noexcept
        {
            const EcRouteFields u = unpack_ec_route64( pack_ec_route64( f ) );
            return ( u.local_post == f.local_post ) && ( u.column_id == f.column_id ) && ( u.delay_ticks == f.delay_ticks ) &&
                   ( u.tag_flags == f.tag_flags ) && ( u.weight_q == f.weight_q ) && ( u.src_module == f.src_module );
        }

        // The EC_MEM split contract with the ATL_SEM edge of the canonical table replaced by this route.
        Status verify_atl_to_ec_stream( const StsAtlVlpfcRoute& route ) noexcept
        {
            auto edges = make_profile_a1_ec_split_routes();
            for ( EcRouteEdge& edge : edges )
            {
                if ( edge.src_area == route.src_area )
                {
                    edge.target_stream = route.ec_stream;
                    edge.weight = static_cast<float>( route.fields.weight_q ) / kAdexQScale;
                }
            }
            EcSplitStreamReport report{};
            return verify_ec_mem_split_stream( edges.data(), edges.size(), report );
        }
    }  // namespace

    Status validate_sts_atl_vlpfc_config( const StsAtlVlpfcConfig& cfg ) noexcept
    {
        if ( ( cfg.sts_neurons == 0u ) || ( cfg.sts_neurons > kStsFullNeurons ) || ( ( cfg.sts_neurons % 16u ) != 0u ) ||
             ( cfg.atl_neurons == 0u ) || ( cfg.atl_neurons > kAtlFullNeurons ) || ( ( cfg.atl_neurons % 16u ) != 0u ) )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: neuron counts must be multiples of 16 within Profile A1" );
        }
        if ( ( cfg.sts_kwta == 0u ) || ( cfg.sts_kwta > cfg.sts_neurons ) || ( cfg.atl_kwta == 0u ) ||
             ( cfg.atl_kwta > cfg.atl_neurons ) )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: k-WTA must be in [1, neurons]" );
        }
        if ( !std::isfinite( cfg.theta_sts ) || ( cfg.theta_sts < kMinThetaSts ) || !std::isfinite( cfg.theta_atl ) ||
             ( cfg.theta_atl < kMinThetaAtl ) )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: theta_sts must be >= 20 and theta_atl >= 23" );
        }
        if ( !is_finite_non_negative( cfg.bilinear_alpha ) || ( cfg.bilinear_alpha > 1.0f ) )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: bilinear_alpha must be in [0, 1]" );
        }
        if ( !is_finite_non_negative( cfg.tbw_audio_leads_ms ) || !is_finite_non_negative( cfg.tbw_vision_leads_ms ) ||
             !std::isfinite( cfg.trace_tau_ms ) || ( cfg.trace_tau_ms <= 0.0f ) )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: binding window must be >= 0 and trace_tau_ms > 0" );
        }
        if ( !std::isfinite( cfg.readout_decay ) || ( cfg.readout_decay <= 0.0f ) || ( cfg.readout_decay >= 1.0f ) )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: readout_decay must be in (0, 1)" );
        }
        if ( ( cfg.binding_mode != BindingGateMode::kConjunctiveAv ) &&
             ( cfg.binding_mode != BindingGateMode::kCrossRouteRecall ) )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: unknown binding_mode" );
        }
        // The largest ATL_SEM score is finite, so the projection cannot overflow later.
        const float max_atl_score = cfg.sts_atl_gain * static_cast<float>( cfg.sts_kwta );
        if ( ( cfg.sts_atl_fanout == 0u ) || ( cfg.sts_atl_fanout > cfg.atl_neurons ) || !( cfg.sts_atl_gain > 0.0f ) ||
             !std::isfinite( max_atl_score ) )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: fanout must be in [1, atl_neurons] and gain finite and > 0" );
        }
        return Status{};
    }

    StsAtlVlpfcMemoryBytes sts_atl_vlpfc_memory_bytes( const StsAtlVlpfcConfig& cfg ) noexcept
    {
        const uint64_t sts = cfg.sts_neurons;
        const uint64_t atl = cfg.atl_neurons;
        const uint64_t active = uint64_t{ cfg.sts_kwta } + cfg.atl_kwta;
        StsAtlVlpfcMemoryBytes b{};
        b.sts_trace_bytes = sts * sizeof( float );
        b.sts_lut_bytes = ( ( sts * cfg.sts_atl_fanout ) + atl ) * sizeof( uint16_t );
        b.scratch_bytes = ( sts * sizeof( float ) ) + ( std::max( sts, atl ) * sizeof( ScoredNeuron ) ) +
                          ( atl * sizeof( uint16_t ) ) + ( ( ( 2uLL * active ) + cfg.atl_kwta ) * sizeof( uint32_t ) );
        return b;
    }

    Status verify_sts_atl_vlpfc_budgets( const StsAtlVlpfcConfig& cfg, StsAtlVlpfcBudgetReport& out ) noexcept
    {
        const Status cfg_st = validate_sts_atl_vlpfc_config( cfg );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        StsAtlVlpfcBudgetReport report{};
        report.memory = sts_atl_vlpfc_memory_bytes( cfg );
        if ( ( report.memory.sts_trace_bytes + report.memory.sts_lut_bytes ) > kStsBindMaxLutTraceBytes )
        {
            return make_status( Errc::NoMemory, "sts_atl_vlpfc: traces + projection tables exceed 0.56 MiB" );
        }
        const auto specs = make_profile_a1_specs();
        for ( size_t i = 0u; i < kStsAtlVlpfcHotColumns.size(); ++i )
        {
            const AreaSpec& spec = specs[static_cast<size_t>( kStsAtlVlpfcHotColumns[i] )];
            const Status sdr1_st = column_hot_bytes( spec, kDefaultSdrSingleBankBytes, report.col_hot_sdr1_bytes[i] );
            if ( !sdr1_st.ok() )
            {
                return sdr1_st;
            }
            const Status sdr2_st = column_hot_bytes( spec, kDefaultSdrDualBankBytes, report.col_hot_sdr2_bytes[i] );
            if ( !sdr2_st.ok() )
            {
                return sdr2_st;
            }
            if ( kStsAtlVlpfcHotColumns[i] == CorticalAreaId::StsBind )
            {
                report.sts_col_with_trace_sdr2_bytes = report.col_hot_sdr2_bytes[i] + report.memory.sts_trace_bytes;
            }
        }
        if ( report.sts_col_with_trace_sdr2_bytes > kL2HotBudgetBytes )
        {
            return make_status( Errc::NoMemory, "sts_atl_vlpfc: STS_BIND with its traces exceeds 768 KiB" );
        }
        out = report;
        return Status{};
    }

    float sts_conjunctive_score( const float drive_v, const float drive_a, const float bilinear_alpha ) noexcept
    {
        return ( drive_v + drive_a ) + ( ( bilinear_alpha * drive_v ) * drive_a );
    }

    float sts_trace_decay( const float dt_step_ms, const float trace_tau_ms ) noexcept
    {
        if ( !is_finite_non_negative( dt_step_ms ) || !std::isfinite( trace_tau_ms ) || ( trace_tau_ms <= 0.0f ) )
        {
            return 0.0f;
        }
        const double cutoff_ms = static_cast<double>( kTraceDecayCutoffTaus ) * static_cast<double>( trace_tau_ms );
        return ( static_cast<double>( dt_step_ms ) >= cutoff_ms ) ? 0.0f : std::exp( -dt_step_ms / trace_tau_ms );
    }

    bool sts_tbw_in_window( const StsAtlVlpfcConfig& cfg, const double t_vision_ms, const double t_audio_ms ) noexcept
    {
        const double dt_av_ms = t_audio_ms - t_vision_ms;
        return ( dt_av_ms >= -static_cast<double>( cfg.tbw_audio_leads_ms ) ) &&
               ( dt_av_ms <= static_cast<double>( cfg.tbw_vision_leads_ms ) );
    }

    Status make_sts_atl_vlpfc_canonical_routes( const int16_t weight_q, StsAtlVlpfcRoutes& out ) noexcept
    {
        StsAtlVlpfcRoutes routes{};
        for ( size_t i = 0u; i < routes.size(); ++i )
        {
            const StsAtlVlpfcRouteClass& cls = kStsAtlVlpfcRouteClasses[i];
            const uint32_t delay = ( uint32_t{ cls.min_delay_ticks } + cls.max_delay_ticks ) / 2u;
            const uint8_t flags = make_ec_tag_flags( true, false, false, cls.direction, cls.tract );
            routes[i].src_area = cls.src_area;
            routes[i].fields = EcRouteFields( 0u, static_cast<uint8_t>( cls.dst_area ), static_cast<uint8_t>( delay ), flags,
                                              weight_q, 0u );
            if ( cls.dst_area == CorticalAreaId::EcMem )
            {
                routes[i].ec_stream = expected_ec_stream_for_source( cls.src_area );
            }
        }
        const Status st = verify_sts_atl_vlpfc_routes( routes.data(), routes.size() );
        if ( !st.ok() )
        {
            return st;
        }
        out = routes;
        return Status{};
    }

    Status verify_sts_atl_vlpfc_routes( const StsAtlVlpfcRoute* const routes, const size_t count ) noexcept
    {
        if ( ( routes == nullptr ) || ( count == 0u ) )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: empty route table" );
        }
        const auto specs = make_profile_a1_specs();
        for ( size_t i = 0u; i < count; ++i )
        {
            const StsAtlVlpfcRoute& route = routes[i];
            const auto* const cls = std::find_if( kStsAtlVlpfcRouteClasses.begin(), kStsAtlVlpfcRouteClasses.end(),
                                                  [&route]( const StsAtlVlpfcRouteClass& c ) noexcept {
                                                      return ( c.src_area == route.src_area ) &&
                                                             ( static_cast<uint8_t>( c.dst_area ) == route.fields.column_id );
                                                  } );
            if ( cls == kStsAtlVlpfcRouteClasses.end() )
            {
                return make_status( Errc::Invalid, "sts_atl_vlpfc: route joins areas the wire does not connect" );
            }
            if ( !is_consistent_route( route, *cls, specs[static_cast<size_t>( cls->dst_area )].n_neurons ) ||
                 !packs_losslessly( route.fields ) )
            {
                return make_status( Errc::Invalid, "sts_atl_vlpfc: route breaks the contract of its class" );
            }
            if ( cls->dst_area == CorticalAreaId::EcMem )
            {
                const Status ec_st = verify_atl_to_ec_stream( route );
                if ( !ec_st.ok() )
                {
                    return ec_st;
                }
            }
        }
        return Status{};
    }

    Status StsAtlVlpfcWire::init( const StsAtlVlpfcConfig& cfg ) noexcept
    {
        StsAtlVlpfcBudgetReport report{};
        const Status budget_st = verify_sts_atl_vlpfc_budgets( cfg, report );
        if ( !budget_st.ok() )
        {
            return budget_st;
        }
        StsAtlVlpfcState state{};
        StsAtlVlpfcLut lut{};
        StsAtlVlpfcScratch scratch{};
        try
        {
            state.sts_trace.assign( cfg.sts_neurons, 0.0f );
            state.sts_active.reserve( cfg.sts_kwta );
            state.atl_active.reserve( cfg.atl_kwta );
            lut.sts_to_atl.assign( static_cast<size_t>( cfg.sts_neurons ) * cfg.sts_atl_fanout, 0u );
            lut.atl_to_vlpfc.assign( cfg.atl_neurons, 0u );
            scratch.next_trace.assign( cfg.sts_neurons, 0.0f );
            scratch.candidates.reserve( std::max( cfg.sts_neurons, cfg.atl_neurons ) );
            scratch.atl_hits.assign( cfg.atl_neurons, 0u );
            scratch.next_sts_active.reserve( cfg.sts_kwta );
            scratch.next_atl_active.reserve( cfg.atl_kwta );
            scratch.vlpfc_spikes.reserve( cfg.atl_kwta );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "sts_atl_vlpfc: buffer allocation failed" );
        }
        fill_projection( lut.sts_to_atl, cfg.sts_atl_fanout, cfg.atl_neurons, cfg.projection_seed );
        fill_projection( lut.atl_to_vlpfc, 1u, kVlpfcFullNeurons, cfg.projection_seed ^ kAtlVlpfcSeedSalt );
        intent_readout_reset( state.vlpfc_readout );

        cfg_ = cfg;
        state_ = std::move( state );
        lut_ = std::move( lut );
        scratch_ = std::move( scratch );
        initialized_ = true;
        return Status{};
    }

    void StsAtlVlpfcWire::reset() noexcept
    {
        std::fill( state_.sts_trace.begin(), state_.sts_trace.end(), 0.0f );
        state_.sts_active.clear();
        state_.atl_active.clear();
        intent_readout_reset( state_.vlpfc_readout );
    }

    Status StsAtlVlpfcWire::step( const StsAtlVlpfcStepInput& in, StsAtlVlpfcStepOutput& out ) noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "sts_atl_vlpfc: step() before init()" );
        }
        const Status in_st = validate_step_input( in, cfg_.sts_neurons );
        if ( !in_st.ok() )
        {
            return in_st;
        }
        // Everything up to the readout goes to scratch_; intent_readout_step() is atomic and the last that can fail.
        StsAtlVlpfcStepOutput next{};
        next.tbw_in_window = sts_tbw_in_window( cfg_, in.t_vision_ms, in.t_audio_ms );
        next.binding_suppressed = !in.binding_allowed;
        const Status sts_st = integrate_sts( in, is_binding_gate_open( in, cfg_.binding_mode, next.tbw_in_window ) );
        if ( !sts_st.ok() )
        {
            return sts_st;
        }
        select_k_winners( scratch_.candidates, cfg_.sts_kwta, scratch_.next_sts_active );
        project_sts_to_atl();
        select_k_winners( scratch_.candidates, cfg_.atl_kwta, scratch_.next_atl_active );
        project_atl_to_vlpfc();
        const Status readout_st = intent_readout_step( state_.vlpfc_readout, scratch_.vlpfc_spikes.data(),
                                                       scratch_.vlpfc_spikes.size(), kVlpfcFullNeurons,
                                                       in.t0_vlpfc_slice_activity, in.bg_speech_disinhibited,
                                                       in.stn_brake_fired, cfg_.readout_decay, next.readout );
        if ( !readout_st.ok() )
        {
            return readout_st;
        }
        state_.sts_trace.swap( scratch_.next_trace );
        state_.sts_active.swap( scratch_.next_sts_active );
        state_.atl_active.swap( scratch_.next_atl_active );
        next.sts_active = static_cast<uint32_t>( state_.sts_active.size() );
        next.atl_active = static_cast<uint32_t>( state_.atl_active.size() );
        out = next;
        return Status{};
    }

    StsAtlVlpfcMemoryBytes StsAtlVlpfcWire::allocated_bytes() const noexcept
    {
        StsAtlVlpfcMemoryBytes b{};
        b.sts_trace_bytes = state_.sts_trace.capacity() * sizeof( float );
        b.sts_lut_bytes = ( lut_.sts_to_atl.capacity() + lut_.atl_to_vlpfc.capacity() ) * sizeof( uint16_t );
        const size_t index_slots = state_.sts_active.capacity() + state_.atl_active.capacity() +
                                   scratch_.next_sts_active.capacity() + scratch_.next_atl_active.capacity() +
                                   scratch_.vlpfc_spikes.capacity();
        b.scratch_bytes = ( scratch_.next_trace.capacity() * sizeof( float ) ) +
                          ( scratch_.candidates.capacity() * sizeof( ScoredNeuron ) ) +
                          ( scratch_.atl_hits.capacity() * sizeof( uint16_t ) ) + ( index_slots * sizeof( uint32_t ) );
        return b;
    }

    // Fills next_trace and the STS_BIND candidates at or over theta_sts.
    Status StsAtlVlpfcWire::integrate_sts( const StsAtlVlpfcStepInput& in, const bool gate_open ) noexcept
    {
        const float decay = sts_trace_decay( in.dt_step_ms, cfg_.trace_tau_ms );
        scratch_.candidates.clear();
        for ( uint32_t i = 0u; i < cfg_.sts_neurons; ++i )
        {
            const bool admitted = gate_open && admits_drives( cfg_.binding_mode, in.drive_v[i], in.drive_a[i] );
            const float score =
                    admitted ? sts_conjunctive_score( in.drive_v[i], in.drive_a[i], cfg_.bilinear_alpha ) : 0.0f;
            const float trace = ( state_.sts_trace[i] * decay ) + score;
            if ( !std::isfinite( score ) || !std::isfinite( trace ) )
            {
                return make_status( Errc::Invalid, "sts_atl_vlpfc: STS_BIND score or trace overflow" );
            }
            // A denormal trace is dropped: FTZ/DAZ and IEEE cores then agree.
            scratch_.next_trace[i] = ( trace < std::numeric_limits<float>::min() ) ? 0.0f : trace;
            if ( admitted && ( score >= cfg_.theta_sts ) )
            {
                scratch_.candidates.push_back( ScoredNeuron{ score, i } );
            }
        }
        return Status{};
    }

    // Counts the STS_BIND inputs of every ATL_SEM neuron and collects the candidates at or over theta_atl.
    void StsAtlVlpfcWire::project_sts_to_atl() noexcept
    {
        std::fill( scratch_.atl_hits.begin(), scratch_.atl_hits.end(), uint16_t{ 0u } );
        for ( const uint32_t src : scratch_.next_sts_active )
        {
            const size_t row = static_cast<size_t>( src ) * cfg_.sts_atl_fanout;
            for ( size_t s = 0u; s < cfg_.sts_atl_fanout; ++s )
            {
                ++scratch_.atl_hits[lut_.sts_to_atl[row + s]];
            }
        }
        scratch_.candidates.clear();
        for ( uint32_t i = 0u; i < cfg_.atl_neurons; ++i )
        {
            const float score = cfg_.sts_atl_gain * static_cast<float>( scratch_.atl_hits[i] );
            if ( score >= cfg_.theta_atl )
            {
                scratch_.candidates.push_back( ScoredNeuron{ score, i } );
            }
        }
    }

    // Two ATL_SEM neurons may share a VLPFC_E target; that neuron still spikes once.
    void StsAtlVlpfcWire::project_atl_to_vlpfc() noexcept
    {
        std::vector<uint32_t>& spikes = scratch_.vlpfc_spikes;
        spikes.clear();
        std::transform( scratch_.next_atl_active.begin(), scratch_.next_atl_active.end(), std::back_inserter( spikes ),
                        [this]( const uint32_t atl ) noexcept { return uint32_t{ lut_.atl_to_vlpfc[atl] }; } );
        std::sort( spikes.begin(), spikes.end() );
        spikes.erase( std::unique( spikes.begin(), spikes.end() ), spikes.end() );
    }
}  // namespace BIOCORE_FLAVOUR_NS

    void sts_atl_vlpfc_wire_one_flavour_per_binary() noexcept {}
}  // namespace biocore

#if defined( __GNUC__ ) && !defined( __clang__ )
#pragma GCC pop_options
#endif
