// SPDX-License-Identifier: MIT
// tests/test_sts_atl_vlpfc_wire.cpp
// Unit, boundary and determinism tests of the opt-in STS_BIND -> ATL_SEM -> Col 14 VLPFC_E wire.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

#include "biocore/kls_coverage.hpp"
#include "biocore/sts_atl_vlpfc_wire.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    using biocore::BindingGateMode;
    using biocore::CorticalAreaId;
    using biocore::EcStreamKind;
    using biocore::StsAtlVlpfcBudgetReport;
    using biocore::StsAtlVlpfcConfig;
    using biocore::StsAtlVlpfcRoute;
    using biocore::StsAtlVlpfcRoutes;
    using biocore::StsAtlVlpfcState;
    using biocore::StsAtlVlpfcStepInput;
    using biocore::StsAtlVlpfcStepOutput;
    using biocore::StsAtlVlpfcWire;

    constexpr float kNanF = std::numeric_limits<float>::quiet_NaN();
    constexpr float kInfF = std::numeric_limits<float>::infinity();
    constexpr double kNanD = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInfD = std::numeric_limits<double>::infinity();

    struct Drives
    {
        std::vector<float> v;
        std::vector<float> a;
    };

    StsAtlVlpfcConfig make_compact_config()
    {
        StsAtlVlpfcConfig cfg {};
        cfg.sts_neurons = 256u;
        cfg.atl_neurons = 512u;
        cfg.sts_kwta = 24u;
        cfg.atl_kwta = 16u;
        return cfg;
    }

    Drives make_silent_drives( const size_t n )
    {
        return Drives { std::vector<float>( n, 0.0f ), std::vector<float>( n, 0.0f ) };
    }

    // drive_v = drive_a = 12 in [first, first + count): score 24 + 0.02 * 144 = 26.88.
    Drives make_block_drives( const size_t n, const size_t first, const size_t count )
    {
        Drives d = make_silent_drives( n );
        std::fill_n( d.v.begin() + static_cast<std::ptrdiff_t>( first ), count, 12.0f );
        std::fill_n( d.a.begin() + static_cast<std::ptrdiff_t>( first ), count, 12.0f );
        return d;
    }

    StsAtlVlpfcStepInput make_input( const Drives& d )
    {
        StsAtlVlpfcStepInput in {};
        in.drive_v = d.v.data();
        in.drive_a = d.a.data();
        in.drive_count = d.v.size();
        in.t_vision_ms = 1000.0;
        in.t_audio_ms = 1000.0;
        in.dt_step_ms = 10.0f;
        in.binding_allowed = true;
        in.bg_speech_disinhibited = true;
        return in;
    }

    bool same_readout( const biocore::IntentReadoutHotState& a, const biocore::IntentReadoutHotState& b )
    {
        return ( a.activity == b.activity ) && ( a.trace == b.trace ) && ( a.intent_class == b.intent_class ) &&
               ( a.flags == b.flags );
    }

    bool same_state( const StsAtlVlpfcState& a, const StsAtlVlpfcState& b )
    {
        return ( a.sts_trace == b.sts_trace ) && ( a.sts_active == b.sts_active ) && ( a.atl_active == b.atl_active ) &&
               same_readout( a.vlpfc_readout, b.vlpfc_readout );
    }

    bool same_output( const StsAtlVlpfcStepOutput& a, const StsAtlVlpfcStepOutput& b )
    {
        return ( a.sts_active == b.sts_active ) && ( a.atl_active == b.atl_active ) &&
               ( a.tbw_in_window == b.tbw_in_window ) && ( a.binding_suppressed == b.binding_suppressed ) &&
               ( a.readout.top_node == b.readout.top_node ) &&
               ( a.readout.top_intent_class == b.readout.top_intent_class ) &&
               ( a.readout.confidence == b.readout.confidence ) && ( a.readout.speech_ready == b.readout.speech_ready );
    }

    std::vector<uint32_t> index_range( const uint32_t first, const uint32_t count )
    {
        std::vector<uint32_t> out( count, 0u );
        uint32_t next = first;
        for ( uint32_t& v : out )
        {
            v = next;
            ++next;
        }
        return out;
    }

    uint64_t fnv1a_indices( const std::vector<uint32_t>& ids )
    {
        uint64_t h = 0xCBF29CE484222325uLL;
        for ( const uint32_t id : ids )
        {
            for ( uint32_t byte = 0u; byte < 4u; ++byte )
            {
                h = ( h ^ ( ( id >> ( 8u * byte ) ) & 0xFFu ) ) * 0x100000001B3uLL;
            }
        }
        return h;
    }

    // ATL_SEM winners recomputed from the public table in the most direct way: full sort instead of a selection.
    std::vector<uint32_t> expected_atl_active( const StsAtlVlpfcWire& wire )
    {
        const StsAtlVlpfcConfig& cfg = wire.config();
        std::vector<uint32_t> hits( cfg.atl_neurons, 0u );
        for ( const uint32_t src : wire.state().sts_active )
        {
            for ( uint32_t s = 0u; s < cfg.sts_atl_fanout; ++s )
            {
                ++hits[wire.lut().sts_to_atl[( static_cast<size_t>( src ) * cfg.sts_atl_fanout ) + s]];
            }
        }
        std::vector<uint32_t> ids;
        for ( uint32_t i = 0u; i < cfg.atl_neurons; ++i )
        {
            if ( ( cfg.sts_atl_gain * static_cast<float>( hits[i] ) ) >= cfg.theta_atl )
            {
                ids.push_back( i );
            }
        }
        std::stable_sort( ids.begin(), ids.end(),
                          [&hits]( const uint32_t a, const uint32_t b ) { return hits[a] > hits[b]; } );
        ids.resize( std::min<size_t>( ids.size(), cfg.atl_kwta ) );
        std::sort( ids.begin(), ids.end() );
        return ids;
    }

    void check_opt_in_and_constants( TestRun& t )
    {
        static_assert( !std::is_copy_constructible_v<StsAtlVlpfcWire> && !std::is_move_constructible_v<StsAtlVlpfcWire>,
                       "a copy would lose the reserved capacity that keeps step() off the heap" );
        static_assert( sizeof( StsAtlVlpfcWire ) < 4096u, "a wire on the stack must stay small: buffers live on the heap" );
        static_assert( sizeof( biocore::IntentReadoutHotState ) == 768u, "IntentReadoutHotState ABI" );
        static_assert( sizeof( biocore::EcRouteFields ) == 8u, "EcRouteFields ABI" );

        StsAtlVlpfcWire wire;
        CHECK( t, !wire.is_initialized() );
        const biocore::StsAtlVlpfcMemoryBytes none = wire.allocated_bytes();
        CHECK_EQ( t, none.sts_trace_bytes + none.sts_lut_bytes + none.scratch_bytes, 0uLL );

        const StsAtlVlpfcConfig cfg {};
        CHECK_EQ( t, cfg.sts_neurons, 18432u );
        CHECK_EQ( t, cfg.atl_neurons, 20480u );
        CHECK_EQ( t, cfg.sts_kwta, 368u );
        CHECK_EQ( t, cfg.atl_kwta, 410u );
        CHECK_EQ( t, cfg.theta_sts, 24.0f );
        CHECK_EQ( t, cfg.theta_atl, 25.0f );
        CHECK_EQ( t, cfg.bilinear_alpha, 0.02f );
        CHECK_EQ( t, cfg.readout_decay, 0.8f );
        CHECK( t, cfg.binding_mode == BindingGateMode::kConjunctiveAv );
        const auto specs = biocore::make_profile_a1_specs();
        CHECK_EQ( t, specs[4].n_neurons, biocore::kStsFullNeurons );
        CHECK_EQ( t, specs[6].n_neurons, biocore::kAtlFullNeurons );
        CHECK_EQ( t, specs[14].n_neurons, biocore::kVlpfcFullNeurons );

        // step() before init() is refused and leaves the output alone.
        const Drives d = make_silent_drives( 256u );
        StsAtlVlpfcStepOutput out {};
        out.sts_active = 77u;
        CHECK_EQ( t, wire.step( make_input( d ), out ).code(), Errc::Invalid );
        CHECK_EQ( t, out.sts_active, 77u );
    }

    template <typename Mutate>
    Errc config_code( const Mutate mutate )
    {
        StsAtlVlpfcConfig cfg = make_compact_config();
        mutate( cfg );
        return biocore::validate_sts_atl_vlpfc_config( cfg ).code();
    }

    void check_config_neuron_limits( TestRun& t )
    {
        using C = StsAtlVlpfcConfig;
        CHECK_EQ( t, config_code( []( C& ) {} ), Errc::Ok );
        CHECK_EQ( t, biocore::validate_sts_atl_vlpfc_config( C {} ).code(), Errc::Ok );
        for ( const uint32_t bad : { 0u, 8u, 250u, 18448u } )
        {
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.sts_neurons = bad; } ), Errc::Invalid );
        }
        for ( const uint32_t bad : { 0u, 8u, 500u, 20496u } )
        {
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.atl_neurons = bad; } ), Errc::Invalid );
        }
        CHECK_EQ( t, config_code( []( C& c ) { c.sts_kwta = 0u; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.sts_kwta = 257u; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.sts_kwta = 256u; } ), Errc::Ok );
        CHECK_EQ( t, config_code( []( C& c ) { c.atl_kwta = 0u; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.atl_kwta = 513u; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.atl_kwta = 512u; } ), Errc::Ok );
        CHECK_EQ( t, config_code( []( C& c ) { c.sts_atl_fanout = 0u; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.sts_atl_fanout = 513u; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.sts_atl_fanout = 512u; } ), Errc::Ok );
        CHECK_EQ( t, config_code( []( C& c ) { c.binding_mode = static_cast<BindingGateMode>( 2u ); } ), Errc::Invalid );
    }

    void check_config_float_limits( TestRun& t )
    {
        using C = StsAtlVlpfcConfig;
        for ( const float bad : { kNanF, kInfF, -kInfF, -0.5f } )
        {
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.theta_sts = bad; } ), Errc::Invalid );
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.theta_atl = bad; } ), Errc::Invalid );
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.bilinear_alpha = bad; } ), Errc::Invalid );
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.tbw_audio_leads_ms = bad; } ), Errc::Invalid );
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.tbw_vision_leads_ms = bad; } ), Errc::Invalid );
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.trace_tau_ms = bad; } ), Errc::Invalid );
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.readout_decay = bad; } ), Errc::Invalid );
            CHECK_EQ( t, config_code( [bad]( C& c ) { c.sts_atl_gain = bad; } ), Errc::Invalid );
        }
        CHECK_EQ( t, config_code( []( C& c ) { c.theta_sts = 20.0f; } ), Errc::Ok );
        CHECK_EQ( t, config_code( []( C& c ) { c.theta_sts = 19.99f; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.theta_atl = 23.0f; } ), Errc::Ok );
        CHECK_EQ( t, config_code( []( C& c ) { c.theta_atl = 22.99f; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.bilinear_alpha = 0.0f; } ), Errc::Ok );
        CHECK_EQ( t, config_code( []( C& c ) { c.bilinear_alpha = 1.0f; } ), Errc::Ok );
        CHECK_EQ( t, config_code( []( C& c ) { c.bilinear_alpha = 1.01f; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.tbw_audio_leads_ms = 0.0f; } ), Errc::Ok );
        CHECK_EQ( t, config_code( []( C& c ) { c.tbw_vision_leads_ms = 0.0f; } ), Errc::Ok );
        CHECK_EQ( t, config_code( []( C& c ) { c.trace_tau_ms = 0.0f; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.readout_decay = 0.0f; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.readout_decay = 1.0f; } ), Errc::Invalid );
        CHECK_EQ( t, config_code( []( C& c ) { c.sts_atl_gain = 0.0f; } ), Errc::Invalid );
        // gain * sts_kwta must stay finite as well.
        CHECK_EQ( t, config_code( []( C& c ) { c.sts_atl_gain = std::numeric_limits<float>::max(); } ), Errc::Invalid );
    }

    void check_full_profile_budgets( TestRun& t )
    {
        const StsAtlVlpfcConfig cfg {};
        StsAtlVlpfcBudgetReport rep {};
        CHECK( t, biocore::verify_sts_atl_vlpfc_budgets( cfg, rep ).ok() );
        CHECK_EQ( t, rep.memory.sts_trace_bytes, 73728uLL );
        CHECK_EQ( t, rep.memory.sts_lut_bytes, 483328uLL );  // 18432 * 12 * 2 + 20480 * 2.
        CHECK( t, ( rep.memory.sts_trace_bytes + rep.memory.sts_lut_bytes ) <= 587202uLL );

        biocore::AreaRegistry reg;
        CHECK( t, reg.init_profile_a1().ok() );
        for ( size_t i = 0u; i < biocore::kStsAtlVlpfcHotColumns.size(); ++i )
        {
            const size_t col = static_cast<size_t>( biocore::kStsAtlVlpfcHotColumns[i] );
            CHECK_EQ( t, rep.col_hot_sdr1_bytes[i], reg.budgets().col_hot_sdr1_bytes[col] );
            CHECK_EQ( t, rep.col_hot_sdr2_bytes[i], reg.budgets().col_hot_sdr2_bytes[col] );
            CHECK( t, rep.col_hot_sdr2_bytes[i] <= 786432uLL );
        }
        CHECK_EQ( t, rep.col_hot_sdr2_bytes[0], reg.budgets().max_col_hot_sdr2_bytes );
        CHECK( t, rep.col_hot_sdr2_bytes[3] <= 635187uLL );
        CHECK_EQ( t, rep.sts_col_with_trace_sdr2_bytes, rep.col_hot_sdr2_bytes[1] + 73728uLL );
        CHECK( t, rep.sts_col_with_trace_sdr2_bytes <= 786432uLL );

        // One more target per neuron does not fit; a refusal writes nothing and allocates nothing.
        StsAtlVlpfcConfig wide = cfg;
        wide.sts_atl_fanout = 13u;
        StsAtlVlpfcBudgetReport untouched {};
        untouched.memory.sts_trace_bytes = 5uLL;
        CHECK_EQ( t, biocore::verify_sts_atl_vlpfc_budgets( wide, untouched ).code(), Errc::NoMemory );
        wide.sts_neurons = 0u;
        CHECK_EQ( t, biocore::verify_sts_atl_vlpfc_budgets( wide, untouched ).code(), Errc::Invalid );
        CHECK_EQ( t, untouched.memory.sts_trace_bytes, 5uLL );
        StsAtlVlpfcWire wire;
        wide = cfg;
        wide.sts_atl_fanout = 13u;
        CHECK_EQ( t, wire.init( wide ).code(), Errc::NoMemory );
        CHECK( t, !wire.is_initialized() );
        CHECK_EQ( t, wire.allocated_bytes().sts_lut_bytes, 0uLL );
    }

    void check_projection_tables( TestRun& t )
    {
        StsAtlVlpfcWire wire;
        const StsAtlVlpfcConfig cfg {};
        CHECK( t, wire.init( cfg ).ok() );
        const biocore::StsAtlVlpfcMemoryBytes planned = biocore::sts_atl_vlpfc_memory_bytes( cfg );
        const biocore::StsAtlVlpfcMemoryBytes held = wire.allocated_bytes();
        CHECK_EQ( t, held.sts_trace_bytes, planned.sts_trace_bytes );
        CHECK_EQ( t, held.sts_lut_bytes, planned.sts_lut_bytes );
        CHECK_EQ( t, held.scratch_bytes, planned.scratch_bytes );

        // A repeated target in one row would let a single STS_BIND spike count as a coincidence.
        bool rows_distinct = true;
        bool targets_in_range = true;
        const std::vector<uint16_t>& lut = wire.lut().sts_to_atl;
        for ( size_t row = 0u; row < lut.size(); row += cfg.sts_atl_fanout )
        {
            std::array<uint16_t, biocore::kStsAtlDefaultFanout> r {};
            std::copy_n( lut.begin() + static_cast<std::ptrdiff_t>( row ), r.size(), r.begin() );
            std::sort( r.begin(), r.end() );
            rows_distinct = rows_distinct && ( std::adjacent_find( r.begin(), r.end() ) == r.end() );
            targets_in_range = targets_in_range && ( r.back() < cfg.atl_neurons );
        }
        CHECK( t, rows_distinct );
        CHECK( t, targets_in_range );
        const std::vector<uint16_t>& vl = wire.lut().atl_to_vlpfc;
        CHECK_EQ( t, vl.size(), size_t { 20480u } );
        CHECK( t, *std::max_element( vl.begin(), vl.end() ) < biocore::kVlpfcFullNeurons );

        // Every ATL_SEM neuron is a target when the rows cover the whole area.
        StsAtlVlpfcConfig dense = make_compact_config();
        dense.sts_neurons = 16u;
        dense.sts_kwta = 16u;
        dense.atl_neurons = 16u;
        dense.atl_kwta = 16u;
        dense.sts_atl_fanout = 16u;
        CHECK( t, wire.init( dense ).ok() );
        std::vector<uint16_t> row( wire.lut().sts_to_atl.begin(), wire.lut().sts_to_atl.begin() + 16 );
        std::sort( row.begin(), row.end() );
        CHECK( t, ( std::adjacent_find( row.begin(), row.end() ) == row.end() ) && ( row.back() == 15u ) );

        // The seed selects the projection; the same seed repeats it.
        StsAtlVlpfcWire other;
        StsAtlVlpfcConfig seeded = make_compact_config();
        CHECK( t, wire.init( seeded ).ok() );
        CHECK( t, other.init( seeded ).ok() );
        CHECK( t, wire.lut().sts_to_atl == other.lut().sts_to_atl );
        seeded.projection_seed += 1uLL;
        CHECK( t, other.init( seeded ).ok() );
        CHECK( t, wire.lut().sts_to_atl != other.lut().sts_to_atl );
    }

    void check_threshold_before_kwta( TestRun& t )
    {
        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( make_compact_config() ).ok() );
        StsAtlVlpfcStepOutput out {};

        // m < k: exactly the m neurons over theta spike, the k-WTA never tops them up.
        const Drives few = make_block_drives( 256u, 40u, 5u );
        CHECK( t, wire.step( make_input( few ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 5u );
        CHECK( t, wire.state().sts_active == index_range( 40u, 5u ) );

        // m == 0: both modalities everywhere, but below theta. Silence all the way to ATL_SEM.
        const Drives noise { std::vector<float>( 256u, 9.0f ), std::vector<float>( 256u, 9.0f ) };
        CHECK( t, wire.step( make_input( noise ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 0u );
        CHECK_EQ( t, out.atl_active, 0u );
        CHECK( t, wire.state().sts_active.empty() );

        // m == k and m == k + 1 with equal scores: the lowest indices win.
        const Drives exact = make_block_drives( 256u, 100u, 24u );
        CHECK( t, wire.step( make_input( exact ), out ).ok() );
        CHECK( t, wire.state().sts_active == index_range( 100u, 24u ) );
        const Drives tie = make_block_drives( 256u, 100u, 25u );
        CHECK( t, wire.step( make_input( tie ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 24u );
        CHECK( t, wire.state().sts_active == index_range( 100u, 24u ) );

        // A higher score beats a lower index.
        Drives ranked = make_block_drives( 256u, 0u, 256u );
        std::fill_n( ranked.v.begin() + 200, 24u, 13.0f );
        CHECK( t, wire.step( make_input( ranked ), out ).ok() );
        CHECK( t, wire.state().sts_active == index_range( 200u, 24u ) );

        // The threshold itself is inclusive: 12 + 12 with alpha 0 is exactly 24.
        StsAtlVlpfcConfig linear = make_compact_config();
        linear.bilinear_alpha = 0.0f;
        CHECK( t, wire.init( linear ).ok() );
        CHECK( t, wire.step( make_input( few ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 5u );
        Drives below = few;
        std::fill( below.v.begin(), below.v.end(), std::nextafter( 12.0f, 0.0f ) * 0.999f );
        CHECK( t, wire.step( make_input( below ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 0u );
    }

    void check_binding_window_and_gate( TestRun& t )
    {
        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( make_compact_config() ).ok() );
        const Drives d = make_block_drives( 256u, 8u, 6u );
        StsAtlVlpfcStepOutput out {};

        struct WindowCase
        {
            double dt_av_ms;
            bool inside;
        };
        // Far from 0 as well: a monotonic clock of 100 days must keep the same edges.
        for ( const double base : { 100.0, 8.64e9 } )
        {
            for ( const WindowCase c : { WindowCase { -40.0, true }, WindowCase { -40.001, false }, WindowCase { 0.0, true },
                                         WindowCase { 80.0, true }, WindowCase { 80.001, false } } )
            {
                StsAtlVlpfcStepInput in = make_input( d );
                in.t_vision_ms = base;
                in.t_audio_ms = base + c.dt_av_ms;
                CHECK( t, wire.step( in, out ).ok() );
                CHECK_EQ( t, out.tbw_in_window, c.inside );
                CHECK_EQ( t, out.sts_active, c.inside ? 6u : 0u );
                CHECK( t, !out.binding_suppressed );
            }
        }

        // One modality alone never binds in the conjunctive mode, however strong.
        Drives only_v = make_silent_drives( 256u );
        std::fill( only_v.v.begin(), only_v.v.end(), 100.0f );
        CHECK( t, wire.step( make_input( only_v ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 0u );
        const Drives only_a { only_v.a, only_v.v };
        CHECK( t, wire.step( make_input( only_a ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 0u );

        // After a saccade: no spike, and the traces only decay.
        wire.reset();
        CHECK( t, wire.step( make_input( d ), out ).ok() );
        const std::vector<float> before = wire.state().sts_trace;
        StsAtlVlpfcStepInput saccade = make_input( d );
        saccade.binding_allowed = false;
        CHECK( t, wire.step( saccade, out ).ok() );
        CHECK( t, out.binding_suppressed );
        CHECK( t, out.tbw_in_window );
        CHECK_EQ( t, out.sts_active, 0u );
        CHECK_EQ( t, out.atl_active, 0u );
        CHECK_EQ( t, wire.state().sts_trace[8], before[8] * biocore::sts_trace_decay( 10.0f, 40.0f ) );
        CHECK_EQ( t, wire.state().sts_trace[7], 0.0f );
    }

    void check_cross_route_recall( TestRun& t )
    {
        StsAtlVlpfcConfig cfg = make_compact_config();
        cfg.binding_mode = BindingGateMode::kCrossRouteRecall;
        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( cfg ).ok() );
        StsAtlVlpfcStepOutput out {};

        // One modality fires the same neurons at the same hard threshold, whatever the other clock says.
        Drives cue = make_silent_drives( 256u );
        std::fill_n( cue.a.begin() + 30, 4u, 24.0f );
        std::fill_n( cue.a.begin() + 60, 4u, 23.99f );
        StsAtlVlpfcStepInput in = make_input( cue );
        in.t_vision_ms = 0.0;
        in.t_audio_ms = 5000.0;
        CHECK( t, wire.step( in, out ).ok() );
        CHECK( t, !out.tbw_in_window );
        CHECK( t, wire.state().sts_active == index_range( 30u, 4u ) );
        const Drives visual_cue { cue.a, cue.v };
        StsAtlVlpfcStepInput in_v = make_input( visual_cue );
        in_v.t_vision_ms = 5000.0;
        in_v.t_audio_ms = 0.0;
        CHECK( t, wire.step( in_v, out ).ok() );
        CHECK( t, wire.state().sts_active == index_range( 30u, 4u ) );

        // Both modalities present: the window counts again.
        const Drives both = make_block_drives( 256u, 50u, 3u );
        StsAtlVlpfcStepInput in_both = make_input( both );
        CHECK( t, wire.step( in_both, out ).ok() );
        CHECK_EQ( t, out.sts_active, 3u );
        in_both.t_audio_ms = in_both.t_vision_ms + 200.0;
        CHECK( t, wire.step( in_both, out ).ok() );
        CHECK_EQ( t, out.sts_active, 0u );

        // A saccade suppresses recall too.
        in.binding_allowed = false;
        CHECK( t, wire.step( in, out ).ok() );
        CHECK_EQ( t, out.sts_active, 0u );
    }

    // Runs one refused step and checks that neither the state nor the output moved.
    void check_refused( TestRun& t, StsAtlVlpfcWire& wire, const StsAtlVlpfcStepInput& in )
    {
        const StsAtlVlpfcState before = wire.state();
        StsAtlVlpfcStepOutput sentinel {};
        sentinel.sts_active = 901u;
        sentinel.atl_active = 902u;
        sentinel.tbw_in_window = true;
        sentinel.binding_suppressed = true;
        sentinel.readout.top_node = 42u;
        sentinel.readout.confidence = 0.25f;
        StsAtlVlpfcStepOutput out = sentinel;
        CHECK_EQ( t, wire.step( in, out ).code(), Errc::Invalid );
        CHECK( t, same_state( wire.state(), before ) );
        CHECK( t, same_output( out, sentinel ) );
    }

    void check_fail_closed_inputs( TestRun& t )
    {
        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( make_compact_config() ).ok() );
        const Drives d = make_block_drives( 256u, 0u, 20u );
        StsAtlVlpfcStepOutput out {};
        CHECK( t, wire.step( make_input( d ), out ).ok() );
        CHECK( t, out.sts_active > 0u );

        StsAtlVlpfcStepInput in = make_input( d );
        in.drive_v = nullptr;
        check_refused( t, wire, in );
        in = make_input( d );
        in.drive_a = nullptr;
        check_refused( t, wire, in );
        in = make_input( d );
        in.drive_count = 255u;
        check_refused( t, wire, in );

        for ( const double bad : { kNanD, kInfD, -1.0e-9 } )
        {
            in = make_input( d );
            in.t_vision_ms = bad;
            check_refused( t, wire, in );
            in = make_input( d );
            in.t_audio_ms = bad;
            check_refused( t, wire, in );
        }
        for ( const float bad : { kNanF, kInfF, -1.0e-9f } )
        {
            in = make_input( d );
            in.dt_step_ms = bad;
            check_refused( t, wire, in );
            // The last element, so the whole input is read before anything is written.
            Drives bad_v = d;
            bad_v.v.back() = bad;
            check_refused( t, wire, make_input( bad_v ) );
            Drives bad_a = d;
            bad_a.a.back() = bad;
            check_refused( t, wire, make_input( bad_a ) );
            // A closed gate does not hide a bad drive.
            in = make_input( bad_a );
            in.binding_allowed = false;
            check_refused( t, wire, in );
        }

        // Finite drives whose score overflows, and a readout input only intent_readout_step() can refuse.
        Drives huge = d;
        huge.v.back() = std::numeric_limits<float>::max();
        huge.a.back() = std::numeric_limits<float>::max();
        check_refused( t, wire, make_input( huge ) );
        in = make_input( d );
        in.t0_vlpfc_slice_activity[3] = kNanF;
        check_refused( t, wire, in );

        // The wire still works, and a failed init() keeps the old one.
        CHECK( t, wire.step( make_input( d ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 20u );
        StsAtlVlpfcConfig bad_cfg = make_compact_config();
        bad_cfg.theta_sts = 1.0f;
        const StsAtlVlpfcState before = wire.state();
        CHECK_EQ( t, wire.init( bad_cfg ).code(), Errc::Invalid );
        CHECK( t, wire.is_initialized() );
        CHECK( t, same_state( wire.state(), before ) );
        CHECK_EQ( t, wire.config().theta_sts, 24.0f );
    }

    void check_trace_dynamics( TestRun& t )
    {
        CHECK_EQ( t, biocore::sts_trace_decay( 0.0f, 40.0f ), 1.0f );
        CHECK_NEAR( t, biocore::sts_trace_decay( 40.0f, 40.0f ), 0.36787944f, 1e-7 );
        CHECK( t, biocore::sts_trace_decay( std::nextafter( 3200.0f, 0.0f ), 40.0f ) > 0.0f );
        CHECK_EQ( t, biocore::sts_trace_decay( 3200.0f, 40.0f ), 0.0f );
        CHECK_EQ( t, biocore::sts_trace_decay( std::numeric_limits<float>::max(), std::numeric_limits<float>::min() ), 0.0f );
        CHECK_EQ( t, biocore::sts_trace_decay( -1.0f, 40.0f ), 0.0f );
        CHECK_EQ( t, biocore::sts_trace_decay( kNanF, 40.0f ), 0.0f );
        CHECK_EQ( t, biocore::sts_trace_decay( 1.0f, 0.0f ), 0.0f );

        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( make_compact_config() ).ok() );
        // Sub-threshold binding leaves a trace too: it is dendritic, not a spike trace.
        Drives d = make_silent_drives( 256u );
        d.v[3] = 4.0f;
        d.a[3] = 4.0f;
        d.v[9] = 4.0f;
        StsAtlVlpfcStepOutput out {};
        const float score = biocore::sts_conjunctive_score( 4.0f, 4.0f, 0.02f );
        CHECK_NEAR( t, score, 8.32f, 1e-5 );
        CHECK( t, wire.step( make_input( d ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 0u );
        CHECK_EQ( t, wire.state().sts_trace[3], score );
        CHECK_EQ( t, wire.state().sts_trace[9], 0.0f );
        CHECK( t, wire.step( make_input( d ), out ).ok() );
        CHECK_NEAR( t, wire.state().sts_trace[3], score * ( 1.0f + std::exp( -0.25f ) ), 1e-4 );

        // dt is the step of the trace, not the audio-visual offset.
        const float held = wire.state().sts_trace[3];
        const Drives silent = make_silent_drives( 256u );
        StsAtlVlpfcStepInput in = make_input( silent );
        in.dt_step_ms = 0.0f;
        in.t_audio_ms = in.t_vision_ms + 60.0;
        CHECK( t, wire.step( in, out ).ok() );
        CHECK_EQ( t, wire.state().sts_trace[3], held );

        // After 92.5 tau in two steps the trace would be denormal: it is dropped to an exact 0.
        in.dt_step_ms = 1800.0f;
        CHECK( t, wire.step( in, out ).ok() );
        CHECK( t, wire.state().sts_trace[3] > 0.0f );
        in.dt_step_ms = 1900.0f;
        CHECK( t, wire.step( in, out ).ok() );
        CHECK_EQ( t, wire.state().sts_trace[3], 0.0f );

        // A trace that overflows over many steps is refused like any other overflow.
        StsAtlVlpfcConfig linear = make_compact_config();
        linear.bilinear_alpha = 0.0f;
        CHECK( t, wire.init( linear ).ok() );
        d.v[3] = 1.0e38f;
        d.a[3] = 1.0e38f;
        in = make_input( d );
        in.dt_step_ms = 0.0f;
        CHECK( t, wire.step( in, out ).ok() );
        check_refused( t, wire, in );
    }

    void check_atl_projection_and_readout( TestRun& t )
    {
        StsAtlVlpfcConfig cfg = make_compact_config();
        cfg.sts_kwta = 64u;
        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( cfg ).ok() );
        biocore::IntentReadoutHotState ref {};
        biocore::intent_readout_reset( ref );
        StsAtlVlpfcStepOutput out {};
        bool saw_partial = false;
        bool saw_clamped = false;
        for ( size_t count = 0u; count <= 64u; count += 8u )
        {
            const Drives d = make_block_drives( 256u, count, count );
            StsAtlVlpfcStepInput in = make_input( d );
            in.t0_vlpfc_slice_activity = { 0.0f, 0.1f, 0.0f, 0.4f };
            in.stn_brake_fired = ( count == 32u );
            in.bg_speech_disinhibited = ( count != 40u );
            CHECK( t, wire.step( in, out ).ok() );
            const std::vector<uint32_t> expected = expected_atl_active( wire );
            CHECK( t, wire.state().atl_active == expected );
            CHECK_EQ( t, static_cast<size_t>( out.atl_active ), expected.size() );
            saw_partial = saw_partial || ( !expected.empty() && ( expected.size() < cfg.atl_kwta ) );
            saw_clamped = saw_clamped || ( expected.size() == cfg.atl_kwta );

            std::vector<uint32_t> spikes;
            spikes.reserve( expected.size() );
            for ( const uint32_t atl : expected )
            {
                spikes.push_back( wire.lut().atl_to_vlpfc[atl] );
            }
            std::sort( spikes.begin(), spikes.end() );
            spikes.erase( std::unique( spikes.begin(), spikes.end() ), spikes.end() );
            biocore::IntentReadoutOutput ref_out {};
            CHECK( t, biocore::intent_readout_step( ref, spikes.data(), spikes.size(), 16384u, in.t0_vlpfc_slice_activity,
                                                    in.bg_speech_disinhibited, in.stn_brake_fired, 0.8f, ref_out )
                          .ok() );
            CHECK( t, same_readout( wire.state().vlpfc_readout, ref ) );
            CHECK_EQ( t, out.readout.top_node, ref_out.top_node );
            CHECK_EQ( t, out.readout.top_intent_class, ref_out.top_intent_class );
            CHECK_EQ( t, out.readout.confidence, ref_out.confidence );
            CHECK_EQ( t, out.readout.speech_ready, in.bg_speech_disinhibited && !in.stn_brake_fired );
        }
        CHECK( t, saw_partial );
        CHECK( t, saw_clamped );

        // One STS_BIND spike is no coincidence: ATL_SEM stays silent.
        const Drives one = make_block_drives( 256u, 17u, 1u );
        CHECK( t, wire.step( make_input( one ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 1u );
        CHECK_EQ( t, out.atl_active, 0u );

        wire.reset();
        biocore::intent_readout_reset( ref );
        CHECK( t, same_readout( wire.state().vlpfc_readout, ref ) );
        CHECK( t, wire.state().atl_active.empty() && wire.state().sts_active.empty() );
        CHECK( t, std::all_of( wire.state().sts_trace.begin(), wire.state().sts_trace.end(),
                               []( const float v ) { return v == 0.0f; } ) );
    }

    void check_shared_vlpfc_target_spikes_once( TestRun& t )
    {
        // 20480 ATL_SEM neurons share 16384 targets. With every one active the readout adds one per distinct target.
        StsAtlVlpfcConfig cfg {};
        cfg.sts_kwta = cfg.sts_neurons;
        cfg.atl_kwta = cfg.atl_neurons;
        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( cfg ).ok() );
        const Drives d = make_block_drives( cfg.sts_neurons, 0u, cfg.sts_neurons );
        StsAtlVlpfcStepOutput out {};
        CHECK( t, wire.step( make_input( d ), out ).ok() );
        CHECK_EQ( t, out.sts_active, cfg.sts_neurons );
        std::vector<uint16_t> targets;
        targets.reserve( wire.state().atl_active.size() );
        for ( const uint32_t atl : wire.state().atl_active )
        {
            targets.push_back( wire.lut().atl_to_vlpfc[atl] );
        }
        std::sort( targets.begin(), targets.end() );
        targets.erase( std::unique( targets.begin(), targets.end() ), targets.end() );
        CHECK( t, targets.size() < wire.state().atl_active.size() );
        float total = 0.0f;
        for ( const float a : wire.state().vlpfc_readout.activity )
        {
            total += a;
        }
        CHECK_EQ( t, total, static_cast<float>( targets.size() ) );
    }

    void check_step_keeps_its_buffers( TestRun& t )
    {
        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( StsAtlVlpfcConfig {} ).ok() );
        const Drives d = make_block_drives( biocore::kStsFullNeurons, 0u, biocore::kStsFullNeurons );
        StsAtlVlpfcStepOutput out {};
        const biocore::StsAtlVlpfcMemoryBytes before = wire.allocated_bytes();
        const float* const trace_0 = wire.state().sts_trace.data();
        CHECK( t, wire.step( make_input( d ), out ).ok() );
        const float* const trace_1 = wire.state().sts_trace.data();
        CHECK( t, wire.step( make_input( d ), out ).ok() );
        // The two trace buffers swap; nothing grows even when every neuron is a candidate.
        CHECK( t, wire.state().sts_trace.data() == trace_0 );
        CHECK( t, trace_1 != trace_0 );
        const biocore::StsAtlVlpfcMemoryBytes after = wire.allocated_bytes();
        CHECK_EQ( t, after.sts_trace_bytes, before.sts_trace_bytes );
        CHECK_EQ( t, after.sts_lut_bytes, before.sts_lut_bytes );
        CHECK_EQ( t, after.scratch_bytes, before.scratch_bytes );
        CHECK_EQ( t, out.sts_active, 368u );
    }

    void check_canonical_routes( TestRun& t )
    {
        StsAtlVlpfcRoutes routes {};
        CHECK( t, biocore::make_sts_atl_vlpfc_canonical_routes( 128, routes ).ok() );
        struct Expected
        {
            CorticalAreaId src;
            CorticalAreaId dst;
            uint8_t lo;
            uint8_t hi;
        };
        constexpr std::array<Expected, 6> expected = { {
            { CorticalAreaId::V2It, CorticalAreaId::StsBind, 4u, 7u },
            { CorticalAreaId::A1Aud, CorticalAreaId::StsBind, 4u, 7u },
            { CorticalAreaId::StsBind, CorticalAreaId::AtlSem, 3u, 6u },
            { CorticalAreaId::AtlSem, CorticalAreaId::StsBind, 3u, 6u },
            { CorticalAreaId::AtlSem, CorticalAreaId::VlpfcE, 4u, 7u },
            { CorticalAreaId::AtlSem, CorticalAreaId::EcMem, 8u, 15u },
        } };
        for ( size_t i = 0u; i < expected.size(); ++i )
        {
            const Expected& e = expected[i];
            CHECK( t, routes[i].src_area == e.src );
            const biocore::EcRouteFields f = biocore::unpack_ec_route64( biocore::pack_ec_route64( routes[i].fields ) );
            CHECK_EQ( t, static_cast<uint32_t>( f.column_id ), static_cast<uint32_t>( e.dst ) );
            CHECK_EQ( t, f.weight_q, int16_t { 128 } );
            CHECK( t, !biocore::ec_plasticity_gate_open( f.tag_flags ) );
            CHECK_EQ( t, f.tag_flags & biocore::kEcRouteFlagLearnable, 0 );
            CHECK( t, routes[i].ec_stream == ( ( i == 5u ) ? EcStreamKind::kLecWhat : EcStreamKind::kNone ) );
            // Both ends of the delay range pass, one tick beyond them does not.
            for ( uint8_t delay = 0u; delay < biocore::kEcDelayRingSlots; ++delay )
            {
                StsAtlVlpfcRoute r = routes[i];
                r.fields.delay_ticks = static_cast<uint8_t>( delay & 15u );
                CHECK_EQ( t, biocore::verify_sts_atl_vlpfc_routes( &r, 1u ).ok(), ( delay >= e.lo ) && ( delay <= e.hi ) );
            }
        }

        // A weight that is not excitatory leaves the caller's table alone.
        StsAtlVlpfcRoutes untouched = routes;
        CHECK_EQ( t, biocore::make_sts_atl_vlpfc_canonical_routes( 0, untouched ).code(), Errc::Invalid );
        CHECK_EQ( t, biocore::make_sts_atl_vlpfc_canonical_routes( -128, untouched ).code(), Errc::Invalid );
        CHECK_EQ( t, untouched[0].fields.weight_q, int16_t { 128 } );
    }

    void check_route_contract_violations( TestRun& t )
    {
        StsAtlVlpfcRoutes routes {};
        CHECK( t, biocore::make_sts_atl_vlpfc_canonical_routes( 64, routes ).ok() );
        CHECK_EQ( t, biocore::verify_sts_atl_vlpfc_routes( nullptr, 1u ).code(), Errc::Invalid );
        CHECK_EQ( t, biocore::verify_sts_atl_vlpfc_routes( routes.data(), 0u ).code(), Errc::Invalid );
        const auto refuses = []( const StsAtlVlpfcRoute& r ) {
            return biocore::verify_sts_atl_vlpfc_routes( &r, 1u ).code() == Errc::Invalid;
        };
        // ATL_SEM may reach EC_MEM on the "what" stream only.
        StsAtlVlpfcRoute r = routes[5];
        r.ec_stream = EcStreamKind::kMecWhere;
        CHECK( t, refuses( r ) );
        r.ec_stream = EcStreamKind::kNone;
        CHECK( t, refuses( r ) );
        r = routes[4];
        r.ec_stream = EcStreamKind::kLecWhat;
        CHECK( t, refuses( r ) );
        // STS_BIND -> EC_MEM and PAR_ATT -> EC_MEM are not routes of this wire.
        r = routes[5];
        r.src_area = CorticalAreaId::StsBind;
        CHECK( t, refuses( r ) );
        r.src_area = CorticalAreaId::ParAtt;
        CHECK( t, refuses( r ) );
        r = routes[2];
        r.fields.tag_flags = biocore::make_ec_tag_flags( false, false, false, biocore::EcRouteDirection::Lateral,
                                                         biocore::EcRouteTractClass::RichClub );
        CHECK( t, refuses( r ) );
        r.fields.tag_flags = biocore::make_ec_tag_flags( true, false, false, biocore::EcRouteDirection::Feedback,
                                                         biocore::EcRouteTractClass::RichClub );
        CHECK( t, refuses( r ) );
        r.fields.tag_flags = biocore::make_ec_tag_flags( true, false, false, biocore::EcRouteDirection::Lateral,
                                                         biocore::EcRouteTractClass::Standard );
        CHECK( t, refuses( r ) );
        r = routes[4];
        r.fields.weight_q = -64;
        CHECK( t, refuses( r ) );
        r = routes[4];
        r.fields.local_post = 16383u;
        CHECK( t, !refuses( r ) );
        r.fields.local_post = 16384u;
        CHECK( t, refuses( r ) );
        // One bad edge in a table is enough.
        routes[3].fields.delay_ticks = 1u;
        CHECK_EQ( t, biocore::verify_sts_atl_vlpfc_routes( routes.data(), routes.size() ).code(), Errc::Invalid );
    }

    // Drives on a 1/256 grid in [0, limit / 256): exact in fp32, so only the operator itself rounds.
    Drives make_grid_drives( const uint64_t seed, const uint64_t limit )
    {
        Drives d = make_silent_drives( biocore::kStsFullNeurons );
        biocore::KlsSplitMix64 rng { seed };
        for ( size_t i = 0u; i < d.v.size(); ++i )
        {
            d.v[i] = static_cast<float>( rng.next_u64() % limit ) / 256.0f;
            d.a[i] = static_cast<float>( rng.next_u64() % limit ) / 256.0f;
        }
        return d;
    }

    struct GoldenFrame
    {
        uint64_t seed;
        uint64_t limit;
        uint32_t sts_active;
        uint32_t atl_active;
        uint64_t sts_hash;
        uint64_t atl_hash;
        uint16_t top_node;
    };

    // The same indices on every build: x86_64 and aarch64, -O2 and -O3 -ffp-contract=fast. The values come from an
    // independent model of the operator, not from a run of this code.
    constexpr std::array<GoldenFrame, 3> kGolden = { {
        { 1uLL, 4096uLL, 368u, 410u, 0x5377A0381956BC45uLL, 0x9A8C02A6B73868D3uLL, 16u },
        { 2uLL, 3072uLL, 351u, 379u, 0x998222B908E996A3uLL, 0x477F99D93D5838A2uLL, 4u },
        { 3uLL, 4096uLL, 368u, 395u, 0x21B7BC3B1CC055A4uLL, 0x33CE6B40A44F25A1uLL, 26u },
    } };

    void check_golden_index_parity( TestRun& t )
    {
        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( StsAtlVlpfcConfig {} ).ok() );
        for ( const GoldenFrame& g : kGolden )
        {
            wire.reset();
            const Drives d = make_grid_drives( g.seed, g.limit );
            StsAtlVlpfcStepOutput out {};
            CHECK( t, wire.step( make_input( d ), out ).ok() );
            CHECK_EQ( t, out.sts_active, g.sts_active );
            CHECK_EQ( t, out.atl_active, g.atl_active );
            CHECK_EQ( t, fnv1a_indices( wire.state().sts_active ), g.sts_hash );
            CHECK_EQ( t, fnv1a_indices( wire.state().atl_active ), g.atl_hash );
            CHECK_EQ( t, out.readout.top_node, g.top_node );
            CHECK( t, wire.state().atl_active == expected_atl_active( wire ) );
        }
    }

    // Operand pairs whose score is exactly 24.0 when every operation rounds, and 23.999998 with a fused multiply-add.
    constexpr std::array<std::array<float, 2>, 4> kFusionSensitive = { {
        { 0x1.1d087cp+3f, 0x1.99f028p+3f },
        { 0x1.55b5c4p+3f, 0x1.5f450ap+3f },
        { 0x1.0efaf8p+3f, 0x1.a908dcp+3f },
        { 0x1.aecd3ap+3f, 0x1.09aacap+3f },
    } };

    void check_no_fused_multiply_add( TestRun& t )
    {
        StsAtlVlpfcConfig cfg = make_compact_config();
        cfg.sts_kwta = 256u;
        StsAtlVlpfcWire wire;
        CHECK( t, wire.init( cfg ).ok() );
        Drives d = make_silent_drives( 256u );
        for ( size_t i = 0u; i < d.v.size(); ++i )
        {
            const std::array<float, 2>& p = kFusionSensitive[i % kFusionSensitive.size()];
            CHECK_EQ( t, biocore::sts_conjunctive_score( p[0], p[1], 0.02f ), 24.0f );
            d.v[i] = p[0];
            d.a[i] = p[1];
        }
        StsAtlVlpfcStepOutput out {};
        CHECK( t, wire.step( make_input( d ), out ).ok() );
        CHECK_EQ( t, out.sts_active, 256u );
    }

    void check_independent_instances_on_threads( TestRun& t )
    {
        // Wires share no hidden state: four threads over the same read-only drives agree bit for bit.
        const Drives d = make_block_drives( 256u, 10u, 60u );
        std::array<StsAtlVlpfcWire, 4> wires {};
        for ( StsAtlVlpfcWire& w : wires )
        {
            CHECK( t, w.init( make_compact_config() ).ok() );
        }
        std::array<bool, 4> ok {};
        const auto run = [&d]( StsAtlVlpfcWire& w, bool& result ) {
            StsAtlVlpfcStepOutput out {};
            bool all_ok = true;
            for ( uint32_t i = 0u; i < 50u; ++i )
            {
                all_ok = w.step( make_input( d ), out ).ok() && all_ok;
            }
            result = all_ok;
        };
        {
            std::thread t0( [&]() { run( wires[0], ok[0] ); } );
            std::thread t1( [&]() { run( wires[1], ok[1] ); } );
            std::thread t2( [&]() { run( wires[2], ok[2] ); } );
            std::thread t3( [&]() { run( wires[3], ok[3] ); } );
            t0.join();
            t1.join();
            t2.join();
            t3.join();
        }
        for ( size_t i = 0u; i < wires.size(); ++i )
        {
            CHECK( t, ok[i] );
            CHECK( t, same_state( wires[i].state(), wires[0].state() ) );
        }
    }
}  // namespace

void test_sts_atl_vlpfc_wire( TestRun& t )
{
    check_opt_in_and_constants( t );
    check_config_neuron_limits( t );
    check_config_float_limits( t );
    check_full_profile_budgets( t );
    check_projection_tables( t );
    check_threshold_before_kwta( t );
    check_binding_window_and_gate( t );
    check_cross_route_recall( t );
    check_fail_closed_inputs( t );
    check_trace_dynamics( t );
    check_atl_projection_and_readout( t );
    check_shared_vlpfc_target_spikes_once( t );
    check_step_keeps_its_buffers( t );
    check_canonical_routes( t );
    check_route_contract_violations( t );
    check_golden_index_parity( t );
    check_no_fused_multiply_add( t );
    check_independent_instances_on_threads( t );
}
