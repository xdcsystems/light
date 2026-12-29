// SPDX-License-Identifier: MIT
// PR-W4-06 (PR-TIER1-L2-EVENT-QOS): Event-driven Tier 1 SoA tick, GPU QoS cascade slicing,
// runtime Sigma W_hot_active <= 768 KiB gate, offline sparse CSR spectral radius gate,
// and optional Lyapunov checkerboard mask.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>

#include "biocore/adex_tier1_event_qos.hpp"
#include "biocore/modular_cortex_scale.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    namespace
    {
        bool valid_dt_ms( const float dt_ms ) noexcept
        {
            return ( dt_ms == kAdexDt05Ms ) || ( dt_ms == kAdexDt10Ms );
        }

        bool valid_spectral_cfg( const SpectralGateConfig& cfg ) noexcept
        {
            if ( ( cfg.max_iters == 0u ) || ( cfg.freeze_streak_threshold == 0u ) )
            {
                return false;
            }
            if ( ( cfg.mode != SpectralMatrixMode::ExcitatoryOnly ) &&
                 ( cfg.mode != SpectralMatrixMode::EffectiveSigned ) )
            {
                return false;
            }
            if ( !std::isfinite( cfg.residual_tol ) || ( cfg.residual_tol <= 0.0 ) )
            {
                return false;
            }
            if ( !std::isfinite( cfg.sigma_max_threshold ) || ( cfg.sigma_max_threshold <= 0.0 ) )
            {
                return false;
            }
            if ( !std::isfinite( cfg.weight_scale ) || ( cfg.weight_scale <= 0.0 ) )
            {
                return false;
            }
            return std::isfinite( cfg.homeo_scale ) && ( cfg.homeo_scale >= 0.0 );
        }

        bool validate_csr_structure( const uint32_t* const row_ptr, const uint32_t* const syn_packed,
                                     const uint32_t n_neurons ) noexcept
        {
            if ( ( row_ptr == nullptr ) || ( n_neurons == 0u ) )
            {
                return false;
            }
            if ( row_ptr[0] != 0u )
            {
                return false;
            }
            for ( uint32_t i = 0u; i < n_neurons; ++i )
            {
                if ( row_ptr[i + 1u] < row_ptr[i] )
                {
                    return false;
                }
            }
            const uint32_t n_edges = row_ptr[n_neurons];
            if ( ( n_edges > 0u ) && ( syn_packed == nullptr ) )
            {
                return false;
            }
            for ( uint32_t e = 0u; e < n_edges; ++e )
            {
                const uint32_t dst = syn_packed[e] & kAdexSynDstMask;
                if ( dst >= n_neurons )
                {
                    return false;
                }
            }
            return true;
        }

        double vector_l2_norm( const std::vector<double>& vec ) noexcept
        {
            double sum_sq = 0.0;
            for ( const double x : vec )
            {
                sum_sq += x * x;
            }
            return std::sqrt( sum_sq );
        }

        double vector_dot( const std::vector<double>& a, const std::vector<double>& b ) noexcept
        {
            double acc = 0.0;
            const size_t n = a.size();
            for ( size_t i = 0u; i < n; ++i )
            {
                acc += a[i] * b[i];
            }
            return acc;
        }

        double compute_relative_residual( const std::vector<double>& v, const std::vector<double>& y,
                                          const double lambda ) noexcept
        {
            double diff_sq = 0.0;
            const size_t n = v.size();
            for ( size_t i = 0u; i < n; ++i )
            {
                const double d = y[i] - ( lambda * v[i] );
                diff_sq += d * d;
            }
            return std::sqrt( diff_sq ) / ( std::fabs( lambda ) + 1.0e-12 );
        }

        uint64_t encode_rho_q16( const double rho ) noexcept
        {
            if ( !std::isfinite( rho ) || ( rho <= 0.0 ) )
            {
                return 0uLL;
            }
            const double scaled = std::min( rho * 65536.0, static_cast<double>( std::numeric_limits<uint32_t>::max() ) );
            return static_cast<uint64_t>( std::llround( scaled ) );
        }
    }  // namespace

    uint32_t compute_t_full_ticks( const float tau_ms, const float dt_ms ) noexcept
    {
        if ( !std::isfinite( tau_ms ) || !std::isfinite( dt_ms ) || ( tau_ms <= 0.0f ) || ( dt_ms <= 0.0f ) )
        {
            return 0u;
        }
        const double raw = std::ceil( ( 5.0 * static_cast<double>( tau_ms ) ) / static_cast<double>( dt_ms ) );
        if ( !std::isfinite( raw ) || ( raw < 1.0 ) || ( raw > static_cast<double>( std::numeric_limits<uint32_t>::max() ) ) )
        {
            return 0u;
        }
        return static_cast<uint32_t>( raw );
    }

    bool lyapunov_checkerboard_allow( const uint32_t neuron_idx, const uint32_t tick, const bool enabled ) noexcept
    {
        if ( !enabled )
        {
            return true;
        }
        return ( ( neuron_idx ^ tick ) & 1u ) == 0u;
    }

    Status check_w_hot_active_budget( const uint64_t tier0_hot_bytes, const uint32_t tier1_active_neurons,
                                      const uint32_t tier1_total_neurons, const uint64_t sdr_hot_bytes,
                                      HotActiveBreakdown& out ) noexcept
    {
        if ( tier1_active_neurons > tier1_total_neurons )
        {
            return make_status( Errc::Invalid, "active neurons exceed total neurons" );
        }
        const uint64_t active_u64 = static_cast<uint64_t>( tier1_active_neurons );
        const uint64_t total_u64 = static_cast<uint64_t>( tier1_total_neurons );
        const uint64_t t1_hot = active_u64 * static_cast<uint64_t>( kSoaHotBytesPerNeuron );
        const uint64_t bitmask_bytes = ( total_u64 + 7uLL ) / 8uLL;
        const uint64_t t1_overhead = ( active_u64 * 4uLL ) + bitmask_bytes + 4uLL;

        constexpr uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        if ( ( tier0_hot_bytes > ( max_u64 - sdr_hot_bytes ) ) ||
             ( ( tier0_hot_bytes + sdr_hot_bytes ) > ( max_u64 - t1_hot ) ) ||
             ( ( tier0_hot_bytes + sdr_hot_bytes + t1_hot ) > ( max_u64 - t1_overhead ) ) )
        {
            return make_status( Errc::NoMemory, "hot active byte sum overflow" );
        }
        const uint64_t total = tier0_hot_bytes + sdr_hot_bytes + t1_hot + t1_overhead;
        const bool ok = ( total <= static_cast<uint64_t>( kL2HotBudgetBytes ) );

        HotActiveBreakdown res {};
        res.tier0_hot_bytes = tier0_hot_bytes;
        res.tier1_active_bytes = t1_hot;
        res.tier1_overhead_bytes = t1_overhead;
        res.sdr_hot_bytes = sdr_hot_bytes;
        res.total_hot_active_bytes = total;
        res.within_budget = ok;
        out = res;

        if ( !ok )
        {
            return make_status( Errc::NoMemory, "Sigma W_hot_active exceeds 768 KiB L2 budget" );
        }
        return {};
    }

    Status compute_gpu_qos_schedule( const GpuQosBudget& budget, const double p0_elapsed_ms,
                                     const double p1_est_edge_ms, const uint32_t p1_pending_edges,
                                     const bool idle_replay_requested, GpuQosDecision& out ) noexcept
    {
        const bool finite_ok = std::isfinite( budget.frame_budget_ms ) && std::isfinite( budget.p0_reserved_ms ) &&
                               std::isfinite( budget.p1_max_ms ) && std::isfinite( budget.p2_max_ms ) &&
                               std::isfinite( budget.p3_min_slack_ms ) && std::isfinite( p0_elapsed_ms ) &&
                               std::isfinite( p1_est_edge_ms );
        if ( !finite_ok || ( budget.frame_budget_ms <= 0.0 ) || ( budget.p0_reserved_ms < 0.0 ) ||
             ( budget.p1_max_ms < 0.0 ) || ( budget.p2_max_ms < 0.0 ) || ( budget.p3_min_slack_ms < 0.0 ) ||
             ( p0_elapsed_ms < 0.0 ) || ( p1_est_edge_ms < 0.0 ) )
        {
            return make_status( Errc::Invalid, "invalid gpu qos budget or timing" );
        }

        GpuQosDecision dec {};
        dec.allow_p0 = true;
        double remaining_ms = budget.frame_budget_ms - p0_elapsed_ms;
        if ( remaining_ms <= 0.0 )
        {
            dec.overrun = true;
            out = dec;
            return {};
        }

        // P1 recall is strictly capped at <= 30% of frame budget.
        const double p1_cap_ms = std::min( { remaining_ms, budget.p1_max_ms, budget.frame_budget_ms * kQosP1MaxFrameFrac } );
        if ( ( p1_pending_edges > 0u ) && ( p1_cap_ms > 0.0 ) )
        {
            uint32_t edges = p1_pending_edges;
            if ( p1_est_edge_ms > 0.0 )
            {
                const double raw_edges = std::floor( p1_cap_ms / p1_est_edge_ms );
                edges = static_cast<uint32_t>( std::min<double>( static_cast<double>( p1_pending_edges ), raw_edges ) );
            }
            if ( edges > 0u )
            {
                dec.allow_p1 = true;
                dec.p1_edge_budget = edges;
                dec.p1_allocated_ms = std::min( p1_cap_ms, static_cast<double>( edges ) * p1_est_edge_ms );
                remaining_ms -= dec.p1_allocated_ms;
            }
        }

        if ( ( budget.p2_max_ms > 0.0 ) && ( remaining_ms >= budget.p2_max_ms ) )
        {
            dec.allow_p2 = true;
            remaining_ms -= budget.p2_max_ms;
        }
        if ( idle_replay_requested && ( remaining_ms >= budget.p3_min_slack_ms ) )
        {
            dec.allow_p3 = true;
        }

        out = dec;
        return {};
    }

    Status compute_gpu_qos_schedule_ex( const GpuQosBudget& budget, const double p0_elapsed_ms,
                                        const double p1_est_edge_ms, const uint32_t p1_pending_edges,
                                        const bool idle_replay_requested, const bool human_addressed,
                                        const uint32_t p1_human_floor_edges, GpuQosDecision& out ) noexcept
    {
        GpuQosDecision dec {};
        const Status st = compute_gpu_qos_schedule( budget, p0_elapsed_ms, p1_est_edge_ms, p1_pending_edges,
                                                    idle_replay_requested, dec );
        if ( !st.ok() )
        {
            return st;
        }
        if ( human_addressed && ( p1_pending_edges > 0u ) && ( dec.p1_edge_budget == 0u ) )
        {
            const uint32_t floor_req = std::max<uint32_t>( 1u, p1_human_floor_edges );
            dec.allow_p1 = true;
            dec.p1_edge_budget = std::min<uint32_t>( p1_pending_edges, floor_req );
            dec.p1_allocated_ms = ( p1_est_edge_ms > 0.0 )
                                      ? ( static_cast<double>( dec.p1_edge_budget ) * p1_est_edge_ms )
                                      : 0.0;
            dec.human_floor_applied = true;
        }
        out = dec;
        return {};
    }

    Status AdexTier1EventState::init( const uint32_t n_neurons, const EventTickConfig& cfg ) noexcept
    {
        if ( ( n_neurons == 0u ) || ( n_neurons > kAdexMaxNeurons ) || !valid_dt_ms( cfg.dt_ms ) )
        {
            return make_status( Errc::Invalid, "invalid event tier1 config" );
        }
        const uint32_t t_full = ( cfg.t_full_ticks > 0u ) ? cfg.t_full_ticks : compute_t_full_ticks( cfg.tau_max_ms, cfg.dt_ms );
        if ( t_full == 0u )
        {
            return make_status( Errc::Invalid, "invalid t_full_ticks" );
        }

        HotActiveBreakdown budget_chk {};
        const Status budget_st = check_w_hot_active_budget( cfg.tier0_hot_bytes, 0u, n_neurons, cfg.sdr_hot_bytes, budget_chk );
        if ( !budget_st.ok() )
        {
            return budget_st;
        }

        const size_t n_words = ( static_cast<size_t>( n_neurons ) + 63u ) / 64u;
        std::vector<uint32_t> new_last_t;
        std::vector<uint64_t> new_active_bits;
        std::vector<uint64_t> new_next_bits;
        std::vector<uint32_t> new_active_q;
        std::vector<uint32_t> new_next_q;
        std::vector<uint32_t> new_out_list;
        try
        {
            new_last_t.assign( n_neurons, 0u );
            new_active_bits.assign( n_words, 0uLL );
            new_next_bits.assign( n_words, 0uLL );
            new_active_q.reserve( n_neurons );
            new_next_q.reserve( n_neurons );
            new_out_list.assign( n_neurons, 0u );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "event tier1 allocation failed" );
        }

        initialized_ = true;
        enable_lyapunov_mask_ = cfg.enable_lyapunov_mask;
        n_neurons_ = n_neurons;
        t_full_ticks_ = t_full;
        last_seen_tick_ = 0u;
        refresh_cursor_ = 0u;
        tier0_hot_bytes_ = cfg.tier0_hot_bytes;
        sdr_hot_bytes_ = cfg.sdr_hot_bytes;
        last_t_ = std::move( new_last_t );
        active_bits_ = std::move( new_active_bits );
        next_active_bits_ = std::move( new_next_bits );
        active_queue_ = std::move( new_active_q );
        next_active_queue_ = std::move( new_next_q );
        sparse_out_list_ = std::move( new_out_list );
        sparse_out_count_.store( 0, std::memory_order_relaxed );
        mark_all_active();
        return {};
    }

    void AdexTier1EventState::reset() noexcept
    {
        if ( !initialized_ )
        {
            return;
        }
        std::fill( last_t_.begin(), last_t_.end(), 0u );
        std::fill( active_bits_.begin(), active_bits_.end(), 0uLL );
        std::fill( next_active_bits_.begin(), next_active_bits_.end(), 0uLL );
        active_queue_.clear();
        next_active_queue_.clear();
        last_seen_tick_ = 0u;
        refresh_cursor_ = 0u;
        sparse_out_count_.store( 0, std::memory_order_relaxed );
        mark_all_active();
    }

    void AdexTier1EventState::mark_active( const uint32_t neuron_idx ) noexcept
    {
        if ( !initialized_ || ( neuron_idx >= n_neurons_ ) )
        {
            return;
        }
        const uint32_t word_idx = neuron_idx >> 6u;
        const uint64_t bit_mask = uint64_t { 1u } << ( neuron_idx & 63u );
        if ( ( active_bits_[word_idx] & bit_mask ) == 0uLL )
        {
            active_bits_[word_idx] |= bit_mask;
            if ( active_queue_.size() < active_queue_.capacity() )
            {
                active_queue_.push_back( neuron_idx );
            }
        }
    }

    void AdexTier1EventState::mark_all_active() noexcept
    {
        if ( !initialized_ )
        {
            return;
        }
        std::fill( active_bits_.begin(), active_bits_.end(), 0uLL );
        active_queue_.clear();
        for ( uint32_t i = 0u; i < n_neurons_; ++i )
        {
            active_bits_[i >> 6u] |= ( uint64_t { 1u } << ( i & 63u ) );
            active_queue_.push_back( i );
        }
    }

    void AdexTier1EventState::sync_external_inputs( const AdexTier1SoaCore& core ) noexcept
    {
        if ( !initialized_ || !core.initialized() || ( core.n_neurons() != n_neurons_ ) )
        {
            return;
        }
        const std::vector<int32_t>& i_ext = core.i_ext_q8();
        for ( uint32_t i = 0u; i < n_neurons_; ++i )
        {
            if ( i_ext[i] != 0 )
            {
                mark_active( i );
            }
        }
    }

    void AdexTier1EventState::enqueue_next_active( const uint32_t neuron_idx ) noexcept
    {
        const uint32_t word_idx = neuron_idx >> 6u;
        const uint64_t bit_mask = uint64_t { 1u } << ( neuron_idx & 63u );
        if ( ( next_active_bits_[word_idx] & bit_mask ) == 0uLL )
        {
            next_active_bits_[word_idx] |= bit_mask;
            if ( next_active_queue_.size() < next_active_queue_.capacity() )
            {
                next_active_queue_.push_back( neuron_idx );
            }
        }
    }

    void AdexTier1EventState::clear_next_active() noexcept
    {
        for ( const uint32_t idx : next_active_queue_ )
        {
            next_active_bits_[idx >> 6u] = 0uLL;
        }
        next_active_queue_.clear();
    }

    void AdexTier1EventState::enqueue_t_full_refresh( const uint32_t tick_now ) noexcept
    {
        if ( ( t_full_ticks_ == 0u ) || ( n_neurons_ == 0u ) )
        {
            return;
        }
        const uint32_t stride = 1u + ( ( n_neurons_ - 1u ) / t_full_ticks_ );
        const uint32_t scan_n = std::min<uint32_t>( stride, n_neurons_ );
        for ( uint32_t k = 0u; k < scan_n; ++k )
        {
            const uint32_t idx = refresh_cursor_;
            refresh_cursor_ = ( refresh_cursor_ + 1u < n_neurons_ ) ? ( refresh_cursor_ + 1u ) : 0u;
            if ( ( tick_now >= last_t_[idx] ) && ( ( tick_now - last_t_[idx] ) >= t_full_ticks_ ) )
            {
                mark_active( idx );
            }
        }
    }

    uint32_t AdexTier1EventState::sparse_out_count() const noexcept
    {
        const int32_t raw = sparse_out_count_.load( std::memory_order_relaxed );
        return ( raw > 0 ) ? static_cast<uint32_t>( raw ) : 0u;
    }

    uint32_t AdexTier1EventState::process_active_queue( AdexTier1SoaCore& core, const uint16_t tick_u16,
                                                        const uint32_t tick_now ) noexcept
    {
        uint32_t updated = 0u;
        for ( const uint32_t idx : active_queue_ )
        {
            if ( !lyapunov_checkerboard_allow( idx, tick_now, enable_lyapunov_mask_ ) )
            {
                enqueue_next_active( idx );
                continue;
            }
            bool spiked = false;
            const bool keep_active = core.step_single_neuron_event( idx, tick_u16, spiked );
            last_t_[idx] = tick_now;
            ++updated;
            if ( spiked )
            {
                const int32_t slot = sparse_out_count_.fetch_add( 1, std::memory_order_relaxed );
                if ( ( slot >= 0 ) && ( static_cast<uint32_t>( slot ) < n_neurons_ ) )
                {
                    sparse_out_list_[static_cast<size_t>( slot )] = idx;
                }
            }
            if ( keep_active )
            {
                enqueue_next_active( idx );
            }
        }
        return updated;
    }

    Status AdexTier1EventState::step_event( AdexTier1SoaCore& core, const AdexTier1StepConfig& step_cfg,
                                            EventStepMetrics& out_metrics ) noexcept
    {
        if ( !initialized_ || !core.initialized() || ( core.n_neurons() != n_neurons_ ) )
        {
            return make_status( Errc::Invalid, "event tier1 or core not initialized" );
        }
        if ( !std::isfinite( step_cfg.da_delta ) )
        {
            return make_status( Errc::Invalid, "event tier1 non-finite da_delta" );
        }
        if ( core.tick() < last_seen_tick_ )
        {
            return make_status( Errc::Invalid, "event tier1 desynced after core reset" );
        }

        const uint32_t tick_now = core.tick() + 1u;
        const uint32_t prev_cursor = refresh_cursor_;
        const size_t prev_q_size = active_queue_.size();
        enqueue_t_full_refresh( tick_now );

        const uint32_t active_n = static_cast<uint32_t>( active_queue_.size() );
        HotActiveBreakdown breakdown {};
        const Status l2_st = check_w_hot_active_budget( tier0_hot_bytes_, active_n, n_neurons_, sdr_hot_bytes_, breakdown );
        if ( !l2_st.ok() )
        {
            refresh_cursor_ = prev_cursor;
            while ( active_queue_.size() > prev_q_size )
            {
                const uint32_t back = active_queue_.back();
                active_queue_.pop_back();
                active_bits_[back >> 6u] &= ~( uint64_t { 1u } << ( back & 63u ) );
            }
            return l2_st;
        }

        clear_next_active();
        sparse_out_count_.store( 0, std::memory_order_relaxed );
        const uint16_t tick_u16 = static_cast<uint16_t>( tick_now & 0xFFFFu );
        const uint32_t updated = process_active_queue( core, tick_u16, tick_now );

        const uint32_t spike_n = std::min<uint32_t>( sparse_out_count(), n_neurons_ );
        if ( spike_n > 1u )
        {
            std::sort( sparse_out_list_.begin(), sparse_out_list_.begin() + static_cast<std::ptrdiff_t>( spike_n ) );
        }

        core.scatter_sparse_spikes( sparse_out_list_, spike_n, step_cfg, next_active_bits_, next_active_queue_ );
        core.advance_event_tick( step_cfg, sparse_out_list_, spike_n );

        for ( const uint32_t idx : active_queue_ )
        {
            active_bits_[idx >> 6u] = 0uLL;
        }
        active_queue_.clear();
        active_bits_.swap( next_active_bits_ );
        active_queue_.swap( next_active_queue_ );
        last_seen_tick_ = core.tick();

        EventStepMetrics m {};
        m.active_neurons = active_n;
        m.updated_neurons = updated;
        m.spike_count = spike_n;
        m.sat_flag = core.sat_flag();
        m.active_frac = static_cast<double>( updated ) / static_cast<double>( n_neurons_ );
        m.w_hot_active_bytes = breakdown.total_hot_active_bytes;
        out_metrics = m;
        return {};
    }

    namespace
    {
        bool validate_intra_csr( const CompactCsrView& view ) noexcept
        {
            if ( view.row_ptr[ 0u ] != 0u )
            {
                return false;
            }
            for ( uint32_t i = 0u; i < view.n_neurons; ++i )
            {
                if ( view.row_ptr[ i + 1u ] < view.row_ptr[ i ] )
                {
                    return false;
                }
            }
            const uint32_t n_edges = view.row_ptr[ view.n_neurons ];
            if ( ( n_edges > 0u ) &&
                 ( ( view.dst_local == nullptr ) || ( view.weights_packed == nullptr ) ) )
            {
                return false;
            }
            for ( uint32_t e = 0u; e < n_edges; ++e )
            {
                if ( static_cast<uint32_t>( view.dst_local[ e ] ) >= view.n_neurons )
                {
                    return false;
                }
            }
            return true;
        }

        bool validate_ec_row_ptr( const CompactCsrView& view ) noexcept
        {
            const bool has_ec_row = ( view.ec_row_ptr != nullptr );
            const bool has_ec_ent = ( view.ec_entries != nullptr );
            if ( has_ec_row != has_ec_ent )
            {
                return false;
            }
            if ( !has_ec_row )
            {
                return true;
            }
            const uint64_t end_row_idx =
                static_cast<uint64_t>( view.ec_col_offset ) + static_cast<uint64_t>( view.n_neurons );
            if ( ( view.ec_col_id >= kModularMaxColumns ) ||
                 ( end_row_idx >= static_cast<uint64_t>( view.ec_row_ptr_count ) ) )
            {
                return false;
            }
            for ( uint32_t i = 0u; i < view.n_neurons; ++i )
            {
                const uint32_t g = view.ec_col_offset + i;
                const uint32_t beg = view.ec_row_ptr[ g ];
                const uint32_t end = view.ec_row_ptr[ g + 1u ];
                if ( ( end < beg ) || ( end > view.ec_entries_count ) )
                {
                    return false;
                }
            }
            return true;
        }

        bool validate_compact_csr_view( const CompactCsrView& view,
                                        const uint32_t expected_n ) noexcept
        {
            if ( ( view.n_neurons != expected_n ) || ( view.row_ptr == nullptr ) )
            {
                return false;
            }
            const bool fmt_ok = ( view.format == CompactCsrFormat::Bin1bU16Col ) ||
                                ( view.format == CompactCsrFormat::Int4U16Col ) ||
                                ( view.format == CompactCsrFormat::Int8U16Col );
            if ( !fmt_ok || !std::isfinite( view.scale_pa ) || ( view.scale_pa <= 0.0f ) )
            {
                return false;
            }
            return validate_intra_csr( view ) && validate_ec_row_ptr( view );
        }

        double unpack_compact_weight_pa( const CompactCsrView& view,
                                         const uint32_t edge_idx ) noexcept
        {
            if ( view.format == CompactCsrFormat::Bin1bU16Col )
            {
                const uint8_t byte_val = view.weights_packed[ edge_idx >> 3u ];
                const uint8_t bit = static_cast<uint8_t>( ( byte_val >> ( edge_idx & 7u ) ) & 1u );
                return static_cast<double>( unpack_bin1b_weight_pa( bit, view.scale_pa ) );
            }
            if ( view.format == CompactCsrFormat::Int8U16Col )
            {
                const int8_t q_val = static_cast<int8_t>( view.weights_packed[ edge_idx ] );
                return dequantize_int8_weight_pa_fp64( q_val, view.scale_pa );
            }
            const uint8_t byte_val = view.weights_packed[ edge_idx >> 1u ];
            const int8_t q_val = unpack_int4_nibble( byte_val, ( edge_idx & 1u ) != 0u );
            return static_cast<double>( dequantize_int4_weight_pa( q_val, view.scale_pa ) );
        }

        void accumulate_compact_intra_row( const CompactCsrView& view, const uint32_t src,
                                           const double x, const double gain,
                                           const bool signed_mode,
                                           std::vector<double>& y_out ) noexcept
        {
            const uint32_t row_beg = view.row_ptr[ src ];
            const uint32_t row_end = view.row_ptr[ src + 1u ];
            for ( uint32_t e = row_beg; e < row_end; ++e )
            {
                const double w_pa = unpack_compact_weight_pa( view, e );
                if ( !signed_mode && ( w_pa < 0.0 ) )
                {
                    continue;
                }
                const uint32_t dst = static_cast<uint32_t>( view.dst_local[ e ] );
                y_out[ dst ] += ( w_pa * gain ) * x;
            }
        }

        void accumulate_compact_ec_row( const CompactCsrView& view, const uint32_t src,
                                        const uint32_t n_neurons, const double x,
                                        const double gain, const bool signed_mode,
                                        std::vector<double>& y_out ) noexcept
        {
            const uint32_t g_src = view.ec_col_offset + src;
            const uint32_t ec_beg = view.ec_row_ptr[ g_src ];
            const uint32_t ec_end = view.ec_row_ptr[ g_src + 1u ];
            for ( uint32_t e = ec_beg; e < ec_end; ++e )
            {
                const EcRouteFields f = unpack_ec_route64( view.ec_entries[ e ] );
                const bool active = ( ( f.tag_flags & kEcRouteFlagActive ) != 0u );
                const bool same_col = ( static_cast<uint32_t>( f.column_id ) == view.ec_col_id );
                if ( !active || !same_col || ( static_cast<uint32_t>( f.local_post ) >= n_neurons ) )
                {
                    continue;
                }
                const double w_pa = static_cast<double>( f.weight_q ) *
                                    static_cast<double>( kAdexInvQScale );
                if ( !signed_mode && ( w_pa < 0.0 ) )
                {
                    continue;
                }
                y_out[ f.local_post ] += ( w_pa * gain ) * x;
            }
        }

        template <typename SpMvFn>
        bool check_complex_pair_2d_generic( const uint32_t n_neurons, const SpectralGateConfig& cfg,
                                            const std::vector<double>& v_cur,
                                            std::vector<double>& v_next, std::vector<double>& v_aux,
                                            const SpMvFn& spmv, double& rho_est,
                                            double& residual ) noexcept
        {
            spmv( v_cur, v_next );
            const double h11 = vector_dot( v_cur, v_next );
            for ( uint32_t i = 0u; i < n_neurons; ++i )
            {
                v_aux[ i ] = v_next[ i ] - ( h11 * v_cur[ i ] );
            }
            const double h21 = vector_l2_norm( v_aux );
            if ( !std::isfinite( h21 ) || ( h21 <= 1.0e-12 ) )
            {
                return false;
            }
            for ( uint32_t i = 0u; i < n_neurons; ++i )
            {
                v_aux[ i ] /= h21;
            }
            spmv( v_aux, v_next );
            const double h12 = vector_dot( v_cur, v_next );
            const double h22 = vector_dot( v_aux, v_next );
            const double disc = ( ( h11 - h22 ) * ( h11 - h22 ) ) + ( 4.0 * h12 * h21 );
            if ( !std::isfinite( disc ) || ( disc >= 0.0 ) )
            {
                return false;
            }
            const double det = ( h11 * h22 ) - ( h12 * h21 );
            if ( !std::isfinite( det ) )
            {
                return false;
            }
            const double rho_2d = std::sqrt( std::max( 0.0, det ) );
            double err_sq = 0.0;
            for ( uint32_t i = 0u; i < n_neurons; ++i )
            {
                const double d = v_next[ i ] - ( h12 * v_cur[ i ] ) - ( h22 * v_aux[ i ] );
                err_sq += d * d;
            }
            const double res_2d = std::sqrt( err_sq ) / ( rho_2d + 1.0e-12 );
            if ( std::isfinite( res_2d ) && ( res_2d <= cfg.residual_tol ) )
            {
                rho_est = rho_2d;
                residual = res_2d;
                return true;
            }
            return false;
        }

        template <typename SpMvFn>
        bool run_power_iteration_generic( const uint32_t n_neurons, const SpectralGateConfig& cfg,
                                          std::vector<double>& v_cur, std::vector<double>& v_next,
                                          std::vector<double>& v_aux, const SpMvFn& spmv,
                                          double& rho_est, double& residual,
                                          uint32_t& iters_run ) noexcept
        {
            rho_est = 0.0;
            residual = 0.0;
            iters_run = 0u;
            double last_y_norm = 0.0;

            for ( uint32_t k = 1u; k <= cfg.max_iters; ++k )
            {
                iters_run = k;
                spmv( v_cur, v_next );
                const double y_norm = vector_l2_norm( v_next );
                if ( !std::isfinite( y_norm ) )
                {
                    rho_est = std::numeric_limits<double>::quiet_NaN();
                    return false;
                }
                if ( y_norm == 0.0 )
                {
                    rho_est = 0.0;
                    residual = 0.0;
                    return true;
                }
                last_y_norm = y_norm;
                const double lambda = vector_dot( v_cur, v_next );
                residual = compute_relative_residual( v_cur, v_next, lambda );
                rho_est = std::fabs( lambda );
                const double inv_norm = 1.0 / y_norm;
                for ( uint32_t i = 0u; i < n_neurons; ++i )
                {
                    v_cur[ i ] = v_next[ i ] * inv_norm;
                }
                if ( std::isfinite( residual ) && ( residual <= cfg.residual_tol ) )
                {
                    return true;
                }
            }
            if ( check_complex_pair_2d_generic( n_neurons, cfg, v_cur, v_next, v_aux, spmv,
                                                rho_est, residual ) )
            {
                return true;
            }
            rho_est = std::max( rho_est, last_y_norm );
            return false;
        }
    }  // namespace

    Status SpectralRadiusGate::init( const uint32_t n_neurons ) noexcept
    {
        if ( ( n_neurons == 0u ) || ( n_neurons > kAdexMaxNeurons ) )
        {
            return make_status( Errc::Invalid, "invalid spectral gate neuron count" );
        }
        std::vector<double> new_cur;
        std::vector<double> new_next;
        std::vector<double> new_aux;
        try
        {
            new_cur.assign( n_neurons, 0.0 );
            new_next.assign( n_neurons, 0.0 );
            new_aux.assign( n_neurons, 0.0 );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "spectral gate allocation failed" );
        }

        initialized_ = true;
        frozen_ = false;
        n_neurons_ = n_neurons;
        consecutive_violations_ = 0u;
        v_cur_ = std::move( new_cur );
        v_next_ = std::move( new_next );
        v_aux_ = std::move( new_aux );
        return {};
    }

    void SpectralRadiusGate::reset_freeze() noexcept
    {
        frozen_ = false;
        consecutive_violations_ = 0u;
    }

    void SpectralRadiusGate::init_power_vector( const SpectralMatrixMode mode ) noexcept
    {
        const bool signed_mode = ( mode == SpectralMatrixMode::EffectiveSigned );
        for ( uint32_t i = 0u; i < n_neurons_; ++i )
        {
            const double mag = 0.5 + ( static_cast<double>( compute_weyl_phase_u8( i + 1u ) ) * ( 1.0 / 255.0 ) );
            const double sgn = ( signed_mode && ( ( i & 1u ) != 0u ) ) ? -1.0 : 1.0;
            v_cur_[i] = sgn * mag;
        }
        const double norm = vector_l2_norm( v_cur_ );
        const double inv = ( norm > 0.0 ) ? ( 1.0 / norm ) : 1.0;
        for ( uint32_t i = 0u; i < n_neurons_; ++i )
        {
            v_cur_[i] *= inv;
        }
    }

    void SpectralRadiusGate::spmv_csr( const uint32_t* const row_ptr, const uint32_t* const syn_packed,
                                       const SpectralGateConfig& cfg, const std::vector<double>& x_in,
                                       std::vector<double>& y_out ) const noexcept
    {
        std::fill( y_out.begin(), y_out.end(), 0.0 );
        const double gain = static_cast<double>( kAdexInvQScale ) * cfg.weight_scale * cfg.homeo_scale;
        const bool signed_mode = ( cfg.mode == SpectralMatrixMode::EffectiveSigned );
        for ( uint32_t src = 0u; src < n_neurons_; ++src )
        {
            const double x = x_in[src];
            if ( x == 0.0 )
            {
                continue;
            }
            const uint32_t row_beg = row_ptr[src];
            const uint32_t row_end = row_ptr[src + 1u];
            for ( uint32_t e = row_beg; e < row_end; ++e )
            {
                const uint32_t packed = syn_packed[e];
                const bool is_inh = ( ( packed >> kAdexSynInhShift ) != 0u );
                if ( !signed_mode && is_inh )
                {
                    continue;
                }
                const uint32_t dst = packed & kAdexSynDstMask;
                const double w_mag = static_cast<double>( unpack_adex_weight_q( packed ) ) * gain;
                const double w_eff = is_inh ? -w_mag : w_mag;
                y_out[dst] += w_eff * x;
            }
        }
    }

    void SpectralRadiusGate::record_outcome( const SpectralGateConfig& cfg, const bool violated, const double rho_est,
                                             const uint32_t iters_run, core::AuditLog* const audit_log,
                                             const uint64_t ts_mono_ns ) noexcept
    {
        if ( !violated )
        {
            consecutive_violations_ = 0u;
            return;
        }
        if ( consecutive_violations_ < std::numeric_limits<uint32_t>::max() )
        {
            ++consecutive_violations_;
        }
        const uint64_t rho_q16 = encode_rho_q16( rho_est );
        if ( audit_log != nullptr )
        {
            static_cast<void>( audit_log->record( core::AuditEventKind::SpectralGateViolation, ts_mono_ns,
                                                  static_cast<uint64_t>( consecutive_violations_ ), rho_q16,
                                                  static_cast<int64_t>( iters_run ), n_neurons_ ) );
        }
        if ( consecutive_violations_ >= cfg.freeze_streak_threshold )
        {
            frozen_ = true;
            if ( audit_log != nullptr )
            {
                static_cast<void>( audit_log->record( core::AuditEventKind::PlasticityFrozen, ts_mono_ns,
                                                      static_cast<uint64_t>( consecutive_violations_ ), rho_q16,
                                                      static_cast<int64_t>( iters_run ), n_neurons_ ) );
            }
        }
    }

    bool SpectralRadiusGate::check_complex_pair_2d( const uint32_t* const row_ptr,
                                                    const uint32_t* const syn_packed,
                                                    const SpectralGateConfig& cfg, double& rho_est,
                                                    double& residual ) noexcept
    {
        const auto spmv = [this, row_ptr, syn_packed, &cfg]( const std::vector<double>& x_in,
                                                             std::vector<double>& y_out ) noexcept {
            this->spmv_csr( row_ptr, syn_packed, cfg, x_in, y_out );
        };
        return check_complex_pair_2d_generic( n_neurons_, cfg, v_cur_, v_next_, v_aux_, spmv,
                                              rho_est, residual );
    }

    bool SpectralRadiusGate::run_power_iteration( const uint32_t* const row_ptr,
                                                  const uint32_t* const syn_packed,
                                                  const SpectralGateConfig& cfg, double& rho_est,
                                                  double& residual, uint32_t& iters_run ) noexcept
    {
        init_power_vector( cfg.mode );
        const auto spmv = [this, row_ptr, syn_packed, &cfg]( const std::vector<double>& x_in,
                                                             std::vector<double>& y_out ) noexcept {
            this->spmv_csr( row_ptr, syn_packed, cfg, x_in, y_out );
        };
        return run_power_iteration_generic( n_neurons_, cfg, v_cur_, v_next_, v_aux_, spmv,
                                            rho_est, residual, iters_run );
    }

    Status SpectralRadiusGate::evaluate_csr( const uint32_t* const row_ptr, const uint32_t* const syn_packed,
                                             const uint32_t n_neurons, const SpectralGateConfig& cfg,
                                             SpectralGateResult& out, core::AuditLog* const audit_log,
                                             const uint64_t ts_mono_ns ) noexcept
    {
        if ( !initialized_ || ( n_neurons != n_neurons_ ) || !valid_spectral_cfg( cfg ) )
        {
            return make_status( Errc::Invalid, "invalid spectral gate call or config" );
        }
        if ( !validate_csr_structure( row_ptr, syn_packed, n_neurons ) )
        {
            return make_status( Errc::Invalid, "invalid CSR structure for spectral gate" );
        }

        double rho_est = 0.0;
        double residual = 0.0;
        uint32_t iters_run = 0u;
        const bool converged = run_power_iteration( row_ptr, syn_packed, cfg, rho_est, residual, iters_run );
        const bool violated = !converged || !std::isfinite( rho_est ) || ( rho_est > cfg.sigma_max_threshold );
        record_outcome( cfg, violated, rho_est, iters_run, audit_log, ts_mono_ns );

        SpectralGateResult res {};
        res.rho_est = rho_est;
        res.residual = residual;
        res.iters_run = iters_run;
        res.converged = converged;
        res.violated = violated;
        res.plasticity_frozen = frozen_;
        res.consecutive_violations = consecutive_violations_;
        out = res;
        return {};
    }

    void SpectralRadiusGate::spmv_compact_csr( const CompactCsrView& view,
                                               const SpectralGateConfig& cfg,
                                               const std::vector<double>& x_in,
                                               std::vector<double>& y_out ) const noexcept
    {
        std::fill( y_out.begin(), y_out.end(), 0.0 );
        const double gain = cfg.weight_scale * cfg.homeo_scale;
        const bool signed_mode = ( cfg.mode == SpectralMatrixMode::EffectiveSigned );
        const bool has_ec = ( view.ec_row_ptr != nullptr );

        for ( uint32_t src = 0u; src < n_neurons_; ++src )
        {
            const double x = x_in[ src ];
            if ( x == 0.0 )
            {
                continue;
            }
            accumulate_compact_intra_row( view, src, x, gain, signed_mode, y_out );
            if ( has_ec )
            {
                accumulate_compact_ec_row( view, src, n_neurons_, x, gain, signed_mode, y_out );
            }
        }
    }

    Status SpectralRadiusGate::evaluate_compact_csr( const CompactCsrView& view,
                                                     const SpectralGateConfig& cfg,
                                                     SpectralGateResult& out,
                                                     core::AuditLog* const audit_log,
                                                     const uint64_t ts_mono_ns ) noexcept
    {
        if ( !initialized_ || !valid_spectral_cfg( cfg ) ||
             !validate_compact_csr_view( view, n_neurons_ ) )
        {
            return make_status( Errc::Invalid, "invalid compact CSR spectral gate call or view" );
        }

        init_power_vector( cfg.mode );
        double rho_est = 0.0;
        double residual = 0.0;
        uint32_t iters_run = 0u;
        const auto spmv = [this, &view, &cfg]( const std::vector<double>& x_in,
                                               std::vector<double>& y_out ) noexcept {
            this->spmv_compact_csr( view, cfg, x_in, y_out );
        };
        const bool converged = run_power_iteration_generic( n_neurons_, cfg, v_cur_, v_next_,
                                                            v_aux_, spmv, rho_est, residual,
                                                            iters_run );
        const bool violated = !converged || !std::isfinite( rho_est ) ||
                              ( rho_est > cfg.sigma_max_threshold );
        record_outcome( cfg, violated, rho_est, iters_run, audit_log, ts_mono_ns );

        SpectralGateResult res {};
        res.rho_est = rho_est;
        res.residual = residual;
        res.iters_run = iters_run;
        res.converged = converged;
        res.violated = violated;
        res.plasticity_frozen = frozen_;
        res.consecutive_violations = consecutive_violations_;
        out = res;
        return {};
    }
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
