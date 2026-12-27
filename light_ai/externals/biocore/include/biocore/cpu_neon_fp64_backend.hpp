// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/cpu_neon_fp64_backend.hpp
// Deterministic IEEE-754 FP64 CPU reference BioCore engine (0 ULP A55 vs A76, 0 hot-path allocs, 0 RT PRNG calls).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/bio_invariant_telemetry.hpp"
#include "biocore/curator_voice.hpp"
#include "biocore/hines_cn_sg.hpp"
#include "biocore/retina_y8.hpp"
#include "core/bion_format.hpp"
#include "core/status.hpp"

namespace biocore
{
    // FNV-1a 64 of the schema text below. Change the text with any change of the layout or of the meaning of a field: an
    // older snapshot is then rejected with Errc::Unsupported instead of being misread.
    constexpr uint64_t schema_fnv1a_64( const std::string_view text ) noexcept
    {
        uint64_t hash = 14695981039346656037uLL;
        for ( const char ch : text )
        {
            hash = ( hash ^ static_cast<uint8_t>( ch ) ) * 1099511628211uLL;
        }
        return hash;
    }
    inline constexpr uint64_t kBioCoreSchemaHashV15 =
        schema_fnv1a_64( "biocore/v15/r3:topology,fast_state,mod256,slow+curator(remaining_ns,elapsed_ns)+bg208,grn68" );
    inline constexpr uint32_t kDefaultCompsPerNeuron = 3u;
    inline constexpr uint32_t kDefaultMaxAxonalDelayTicks = 20u;
    // Synthetic synapse delays are min_axonal_delay_ticks + (s % 4): the largest is min + 3 (both backends).
    inline constexpr uint32_t kSynapseDelaySpreadTicks = 3u;
    inline constexpr uint32_t kMaxSynapseDelayTicks = 0xFFFFu;  // syn_delay_ticks is uint16_t

    // Largest axonal delay any synapse of the topology can carry.
    constexpr uint32_t actual_max_axonal_delay_ticks( const uint32_t min_axonal_delay_ticks ) noexcept
    {
        return min_axonal_delay_ticks + kSynapseDelaySpreadTicks;
    }

    // Delay the ring is sized for: compute_delay_ring_depth( ring_max_axonal_delay_ticks( min ), min ) is a power of two
    // >= actual_max_axonal_delay_ticks + fused_k for every fused_k <= min, so a fused window never overwrites a slot it
    // still has to read (no write-after-read reuse inside one step_fused).
    constexpr uint32_t ring_max_axonal_delay_ticks( const uint32_t min_axonal_delay_ticks ) noexcept
    {
        const uint32_t max_delay = actual_max_axonal_delay_ticks( min_axonal_delay_ticks );
        return ( max_delay > kDefaultMaxAxonalDelayTicks ) ? max_delay : kDefaultMaxAxonalDelayTicks;
    }
    inline constexpr uint32_t kGrnGeneCount = 68u;
    // Per-pass DA-STDP RPE clamp (exact power of two so FP64 CPU and FP32 Mali match bit-for-bit).
    inline constexpr double kDaDeltaClampAbs = 0.25;
    inline constexpr uint32_t kModTableEntries = 256u;
    // Canonical default and Variant C synaptic dynamics constants (PR-SYN-01, shared by CPU and Mali).
    inline constexpr double kDefaultTauSynMs = 0.0;
    inline constexpr double kDefaultAxialConductance = 0.25;
    inline constexpr double kVariantCTauSynMs = 5.0;
    inline constexpr double kVariantCAxialConductance = 1.0;
    inline constexpr double kSynapticCurrentScaleNa = 6.0;

    struct alignas( 8 ) FastStepConfig
    {
        double dt_ms = 0.05;        // 0.05 ms (ordered first: 0 implicit padding)
        uint32_t fused_k = 10u;     // K = min(K_target[10..20], min_axonal_delay_ticks)
        float da_delta = 0.0f;      // RPE for 20-50 Hz DA-STDP pass
        uint8_t da_stdp_gate = 1u;  // 1 in Awake, 0 in QuietWatch (decouples DA_curiosity from STDP)
        uint8_t run_slow_stdp = 0u;
        uint8_t pad[2] = { 0u, 0u };
    };
    static_assert( sizeof( FastStepConfig ) == 24 );

    struct alignas( 8 ) FastStepMetrics
    {
        double ion_drift_max = 0.0;  // max_ion(|sum(M_ion) - M_total_ref| / M_total_ref)
        float wall_time_ms = 0.0f;
        uint32_t spike_count = 0u;
        uint32_t w_hot_bytes = 0u;  // <= 786432 (768 KiB), AoSoA-16 tile-aligned
        uint8_t nan_inf_detected = 0u;
        uint8_t pad[3] = { 0u, 0u, 0u };
    };
    static_assert( sizeof( FastStepMetrics ) == 24 );

    struct alignas( 8 ) SensorySpikeBatch
    {
        const uint16_t* neuron_indices = nullptr;
        std::size_t neuron_count = 0u;
        const float* input_currents_na = nullptr;
        std::size_t current_count = 0u;
    };

    // Shared step-input check of both backends (no state touched): Invalid on a null pointer with a nonzero count, a count
    // mismatch, an index >= active_neurons, a non-finite current, or a non-finite da_delta when the DA-STDP pass runs.
    // The caller still checks its accumulated per-neuron sums for overflow.
    Status validate_step_inputs( const FastStepConfig& cfg, const SensorySpikeBatch& spikes, uint16_t active_neurons ) noexcept;

    struct BioBackendInitConfig
    {
        uint16_t active_neurons = 16u;
        uint16_t active_compartments = 48u;
        uint16_t active_synapses = 64u;
        uint16_t min_axonal_delay_ticks = 10u;
        const char* ocl_cache_dir = nullptr;
        // Stage 2 retina Y8 plane (biocore/retina_y8.hpp). All three zero: retina input disabled, step_fused then
        // rejects any retina fd. Otherwise validated at init by make_retina_geometry (Errc::Invalid on mismatch).
        uint16_t retina_width = 0u;
        uint16_t retina_height = 0u;
        uint32_t retina_stride_bytes = 0u;
        // Diagnostics only (bench): MaliOpenCl3Backend creates its queue with CL_QUEUE_PROFILING_ENABLE and records a
        // per-command breakdown of every step_fused (last_step_profile()). Off in production; the CPU backend ignores it.
        bool ocl_profiling = false;
    };

    struct NeuromodulatorState
    {
        double da = 0.5;
        double sht = 0.5;
        double ne = 0.5;
        double ach = 0.5;
        double adenosine = 0.1;
        double melatonin = 0.05;
    };

    // Extremes of one ion over all compartments (molar pool units), for telemetry and the soak gates.
    struct IonLevels
    {
        double intra_min = 0.0;
        double intra_max = 0.0;
        double extra_min = 0.0;
        double extra_max = 0.0;
    };

    struct StateDigest
    {
        uint64_t fnv1a_64 = 0uLL;
        uint32_t crc32c = 0u;
        uint64_t tick_count = 0uLL;
        double ion_drift_max = 0.0;
        double soma_v0_mv = 0.0;
    };

    // Canonical full-state snapshot for the CPU/GPU parity check (tools/biocore_mali_bench.cpp). Off the frame path:
    // the export functions allocate. Flat canonical order, independent of any device layout.
    struct BiocoreParityState
    {
        std::vector<double> ion_intra {};        // [comp * kIonCount + ion], mol
        std::vector<double> ion_extra {};        // [comp * kIonCount + ion], mol
        std::vector<double> w_curr {};           // [synapse]
        std::vector<double> w_late {};           // [synapse]
        std::vector<double> w_init {};           // [synapse]
        std::vector<double> e_ij {};             // [synapse]
        std::vector<double> pre_trace {};        // [synapse]
        std::vector<double> post_trace {};       // [neuron]
        std::vector<double> firing_rate_ema {};  // [neuron]
        std::vector<double> gate_m {};           // [neuron], soma HH gates
        std::vector<double> gate_h {};           // [neuron]
        std::vector<double> gate_n {};           // [neuron]
        std::vector<uint64_t> d_ring {};         // [slot * 6 + word]
        std::vector<double> comp_i_syn {};       // [comp], persistent synaptic current (nA)
        NeuromodulatorState mods {};
        uint32_t delay_ring_cursor = 0u;
        uint16_t comps_per_neuron = 0u;
    };

    // Pre-allocated zero-RT-alloc rollback snapshot for BioEngine pre-commit halt on blow-up.
    struct CpuRollbackState
    {
        std::vector<double> v_m {};
        std::vector<HhGates> gates {};
        std::vector<IonMolarPool> ion_pools {};
        std::vector<double> neuron_prev_v {};
        std::vector<double> post_trace {};
        std::vector<double> firing_rate_ema {};
        std::vector<double> w_curr {};
        std::vector<double> w_late {};
        std::vector<double> e_ij {};
        std::vector<double> pre_trace {};
        std::vector<uint64_t> d_ring {};
        std::vector<double> grn_matrix {};
        std::vector<double> comp_i_syn {};
        std::vector<double> g_axial {};
        NeuromodulatorState mods {};
        BgState bg_state {};
        uint32_t delay_ring_cursor = 0u;
        uint32_t grn_flags = 0u;
        uint64_t tick_count = 0uLL;
        double last_dt_ms = 0.05;
        double tau_syn_ms = 0.0;
        double g_axial_scalar = 0.25;
        uint32_t last_fused_k = 10u;
        bool valid = false;
    };

    // Canonical host-side readback payload used by MaliOpenCl3Backend::export_bion_v15() to reuse the CPU
    // backend's exact .bion v15 validation and serialization path without duplicating section layout code.
    struct CanonicalParitySnapshot
    {
        const BiocoreParityState* parity = nullptr;
        const std::vector<double>* v_m = nullptr;
        const std::vector<double>* grn_matrix = nullptr;
        std::array<double, kIonCount> m_total_ref_mol {};
        BgState bg_state {};
        uint64_t tick_count = 0uLL;
        double last_dt_ms = 0.05;
        uint32_t last_fused_k = 10u;
        double tau_syn_ms = kDefaultTauSynMs;
        double g_axial_scalar = kDefaultAxialConductance;
    };

    // Deterministic initial weight of canonical synapse s (D2 every fifth synapse), shared by both backends.
    constexpr double canonical_synapse_init_weight( uint32_t s ) noexcept
    {
        return ( ( s % 5u ) == 4u ) ? 0.35 : 0.45;
    }

    class CpuNeonFp64Backend
    {
    public:
        CpuNeonFp64Backend() noexcept = default;

        // Builds a fresh neural state while preserving CuratorVoice config and anti-spam timers (unlike import_bion_v15,
        // which keeps the config but loads the timers from the snapshot). Errc::Busy while a live >= 256N connectome
        // is held, whatever the new size is: only an explicit reset() (after a checkpoint) discards it and CuratorVoice.
        Status init( const BioBackendInitConfig& cfg );
        // Drops the whole state, including CuratorVoice: the engine is as default-constructed.
        void reset() noexcept;
        bool holds_production_state() const noexcept
        {
            return initialized_ && active_neurons_ >= kMinProductionConnectomeNeurons;
        }
        Status run_canary() noexcept;

        // retina_y8_dma_fd / retina_release_fence_fd are BORROWED (never closed here); -1 = absent. With a frame fd the
        // fence (if any) is awaited for kRetinaFenceTimeoutMs, the Y8 plane is read through a read-only mmap bracketed by
        // DMA_BUF_SYNC_START/END | READ, and the retina currents are added to the sensory sums. A fence without a frame,
        // a frame without an init-time retina geometry, or any fence / dma-buf failure fails closed before any tick.
        Status step_fused( const FastStepConfig& cfg,
                           const SensorySpikeBatch& spikes,
                           int retina_y8_dma_fd,
                           int retina_release_fence_fd,
                           FastStepMetrics& out ) noexcept;

        // Canonical FP64 pull/push for SLEEP_CONSOLIDATION (0 ULP on CPU backend).
        Status pull_dirty_for_sleep( double* canonical_fp64_out, std::size_t count ) const noexcept;
        Status push_consolidated_topology_sync( const double* canonical_fp64_in, std::size_t count ) noexcept;

        // Bit-exact .bion v15 serialization / transactional deserialization (0 ULP round-trip). The import parses and
        // range-checks into a temporary engine and swaps only on success: on any error the live state is untouched. A live
        // production connectome takes only a snapshot of its own size, a live smaller one only a snapshot below 256N: for
        // anything else reset() first. The export refuses a state the import would reject (NaN, out of range).
        // Note (N4): on late serialization/finalize error, out_bytes may be cleared; callers must check Status::ok()
        // before reading out_bytes. The *_noalloc variants fail closed with Errc::NoMemory without allocating or
        // modifying out_bytes when out_bytes.capacity() < estimate_bion_v15_bytes(...).
        std::size_t estimate_bion_v15_bytes( bool include_horizon ) const noexcept;
        Status export_bion_v15( uint64_t generation_id,
                                uint64_t timestamp_utc_ns,
                                std::vector<uint8_t>& out_bytes ) const;
        Status export_bion_v15_noalloc( uint64_t generation_id,
                                        uint64_t timestamp_utc_ns,
                                        std::vector<uint8_t>& out_bytes ) const noexcept;
        Status export_bion_v15_with_horizon( uint64_t generation_id,
                                             uint64_t timestamp_utc_ns,
                                             const bion::BionHorizonContract& contract,
                                             std::vector<uint8_t>& out_bytes ) const;
        Status export_bion_v15_with_horizon_noalloc( uint64_t generation_id,
                                                     uint64_t timestamp_utc_ns,
                                                     const bion::BionHorizonContract& contract,
                                                     std::vector<uint8_t>& out_bytes ) const noexcept;
        // Quarantined post-mortem export (strictly snapshot_reason != Normal; never weakens canonical export).
        Status export_bion_v15_quarantined( uint64_t generation_id,
                                            uint64_t timestamp_utc_ns,
                                            const bion::BionHorizonContract& contract,
                                            std::vector<uint8_t>& out_bytes ) const;
        // Loads a canonical readback parity payload into this initialized engine (used by export_bion_v15_from_parity).
        // Validates payload dimensions before mutating state; caller validates ranges via export_bion_v15().
        Status load_canonical_parity( const CanonicalParitySnapshot& snap ) noexcept;
        Status init_rollback_state( CpuRollbackState& out ) const;
        void capture_rollback_state( CpuRollbackState& out ) const noexcept;
        Status restore_rollback_state( const CpuRollbackState& snap ) noexcept;
        Status import_bion_v15( const uint8_t* file_bytes, uint64_t file_len );

        // Sleep consolidation FP64 ion renormalization hook.
        void run_sleep_ion_renormalize( double out_delta_mol[kIonCount] ) noexcept;

        // CPU-only opt-in exponential synaptic current decay (0.0 = OFF, bit-exact default).
        Status set_synaptic_decay_tau_ms( double tau_ms ) noexcept;
        double synaptic_decay_tau_ms() const noexcept { return tau_syn_ms_; }

        // CPU-only opt-in axial conductance override for probes (0.25 = production default).
        Status set_axial_conductance( double g_axial ) noexcept;
        double axial_conductance() const noexcept { return g_axial_scalar_; }
        // Applies Variant C synaptic profile (tau_syn=5.0 ms, g_axial=1.0, 6.0 nA scale; PR-SYN-01).
        Status apply_variant_c_synapse_profile() noexcept;

        StateDigest compute_state_digest() const noexcept;

        bool initialized() const noexcept { return initialized_; }
        uint16_t active_neurons() const noexcept { return active_neurons_; }
        uint16_t active_compartments() const noexcept { return active_compartments_; }
        uint16_t active_synapses() const noexcept { return active_synapses_; }
        uint64_t tick_count() const noexcept { return tick_count_; }
        uint32_t w_hot_bytes() const noexcept { return w_hot_bytes_; }
        const bion::BioRngState& rng_state() const noexcept { return rng_state_; }
        const NeuromodulatorState& neuromodulators() const noexcept { return mods_; }
        BgState& bg_state() noexcept { return bg_state_; }
        const BgState& bg_state() const noexcept { return bg_state_; }
        Status export_parity_state( BiocoreParityState& out ) const noexcept;
        CuratorVoice& curator() noexcept { return curator_; }
        const CuratorVoice& curator() const noexcept { return curator_; }
        double synapse_weight( size_t idx ) const noexcept;
        double firing_rate_ema( size_t neuron ) const noexcept;
        IonLevels ion_levels( uint32_t ion_idx ) const noexcept;

        // Sleep-consolidation accessors for BioEngine sync.
        double get_m_total_ref_mol( std::size_t i ) const noexcept
        {
            return ( i < kIonCount ) ? m_total_ref_mol_[i] : 0.0;
        }
        // Live max relative ion drift; +Inf (fail closed) before init().
        double compute_live_ion_drift_max() const noexcept;
        uint16_t comps_per_neuron() const noexcept { return comps_per_neuron_; }
        uint32_t delay_ring_depth() const noexcept { return delay_ring_depth_; }
        uint32_t delay_ring_cursor() const noexcept { return delay_ring_cursor_; }
        uint64_t init_generation() const noexcept { return init_generation_; }
        const uint64_t* delay_ring_data() const noexcept { return d_ring_.empty() ? nullptr : d_ring_.data(); }
        const std::vector<double>& w_init_view() const noexcept { return w_init_; }
        const std::vector<double>& w_late_view() const noexcept { return w_late_; }
        const std::vector<uint8_t>& prune_streak_view() const noexcept { return prune_streak_; }
        const std::vector<double>& grn_matrix_view() const noexcept { return grn_matrix_; }
        const std::vector<double>& homeo_scale_view() const noexcept { return homeo_scale_; }
        const std::vector<double>& e_ij_view() const noexcept { return e_ij_; }
        const std::vector<uint32_t>& last_step_neuron_spikes_view() const noexcept { return last_step_neuron_spikes_; }
        uint32_t last_step_neuron_spikes( std::size_t neuron ) const noexcept
        {
            return ( neuron < last_step_neuron_spikes_.size() ) ? last_step_neuron_spikes_[neuron] : 0u;
        }
        // Runtime-only counter of actual apply_da_stdp_pass executions (after early exit); never written to .bion.
        uint64_t slow_stdp_pass_count() const noexcept { return slow_stdp_pass_count_; }
        const std::array<uint64_t, 256>& syn_active_view() const noexcept { return syn_active_; }
        const std::array<uint64_t, 256>& syn_structural_lock_view() const noexcept { return syn_structural_lock_; }
        bool synapse_active( std::size_t s ) const noexcept;
        uint32_t synapse_pre_neuron( const std::size_t s ) const noexcept
        {
            return ( s < syn_pre_neuron_.size() ) ? static_cast<uint32_t>( syn_pre_neuron_[s] ) : 0u;
        }
        uint32_t synapse_post_neuron( const std::size_t s ) const noexcept
        {
            if ( ( s >= syn_post_comp_.size() ) || ( comps_per_neuron_ == 0u ) )
            {
                return 0u;
            }
            return static_cast<uint32_t>( syn_post_comp_[s] / comps_per_neuron_ );
        }
        // True when every synapse touching the BG motor / gating slice [208, 256) carries FLAG_STRUCTURAL_LOCK (also
        // true below 256N, where the slice does not exist).
        bool motor_slice_locked() const noexcept;

        // Sleep Phase C structural flush (caller holds the BioEngine commit lock). syn_active / w_late cover the first
        // n synapses (n == active_synapses()). Validated before any write (Errc::Invalid, state untouched): a change of
        // a structurally locked synapse, or a w_late outside [0, kWeightMax] / non-finite. Then a pruned synapse
        // (active -> inactive) gets its bit cleared and w_curr / w_late / e_ij / prune_streak zeroed; a sprouted one
        // (inactive -> active) gets its bit set and w_curr = w_late = the given w_late.
        Status apply_sleep_synapse_commit( const uint64_t* syn_active,
                                           const double* w_late,
                                           std::size_t n,
                                           const uint8_t* prune_streak = nullptr ) noexcept;

        // Test / diagnostic seams (never called by the runtime): break ion conservation of one compartment by
        // adding delta_mol to its intracellular pool, and force one synapse's late/current weight and prune streak.
        void debug_perturb_ion( std::size_t comp, uint32_t ion, double delta_mol ) noexcept;
        void debug_set_synapse( std::size_t s, double w, uint8_t prune_streak ) noexcept;
        // PR-VERIFY-1 invariant-injection seams (tests / bench only): the HH gates of one neuron's soma (gate_idx 0 = m,
        // 1 = h, 2 = n), one compartment's V_m, one flat grn_matrix_ entry; debug_perturb_ion_dd adds delta_hi then
        // delta_lo (the Mali dd split) to one intracellular pool.
        void debug_set_gate( std::size_t neuron, uint32_t gate_idx, double value ) noexcept;
        void debug_set_vm( std::size_t comp, double v_mv ) noexcept;
        void debug_set_grn( std::size_t idx, double value ) noexcept;
        void debug_perturb_ion_dd( std::size_t comp, uint32_t ion, double delta_hi, double delta_lo ) noexcept;
        void debug_set_synapse_weight_raw( std::size_t s, double w ) noexcept;

        // Invariant telemetry of the last step_fused() window (all zero before the first step). Populated on Errc::Ok
        // and on the Errc::Failed non-finite path alike.
        const BioInvariantTelemetry& last_invariant_telemetry() const noexcept { return last_telemetry_; }

    private:
        void assign_arenas();
        void init_topology_and_pools() noexcept;
        void build_post_synaptic_csr();
        void step_single_tick( const FastStepConfig& cfg, uint32_t& tick_spikes, uint8_t& nan_flag ) noexcept;
        void scan_edge_invariants( BioInvariantTelemetry& tel, bool window_exit ) noexcept;
        void scan_vm_invariants( BioInvariantTelemetry& tel, double dt_ms ) noexcept;
        Status run_fused_ticks( const FastStepConfig& cfg, BioInvariantTelemetry& tel, uint32_t& total_spikes ) noexcept;
        double run_window_slow_passes( const FastStepConfig& cfg, uint64_t tick_before, BioInvariantTelemetry& tel ) noexcept;
        void apply_synaptic_inputs_and_stdp( const FastStepConfig& cfg ) noexcept;
        void apply_post_spike_ltp( uint16_t post_neuron, uint8_t da_stdp_gate ) noexcept;
        void apply_homeostatic_pumps( size_t comp_idx, double dt_ms ) noexcept;
        void apply_da_stdp_pass( float da_delta, uint8_t da_stdp_gate, BioInvariantTelemetry& tel ) noexcept;
        void update_neuromodulators( double dt_ms, uint32_t tick_spikes ) noexcept;
        Status export_bion_v15_impl( uint64_t generation_id,
                                     uint64_t timestamp_utc_ns,
                                     const bion::BionHorizonContract* contract,
                                     bool allow_quarantined,
                                     bool allow_alloc,
                                     std::vector<uint8_t>& out_bytes ) const noexcept;
        bool write_bion_sections( const bion::HeaderV15& hdr,
                                  const bion::BionHorizonContract* contract,
                                  std::vector<uint8_t>& out_bytes ) const noexcept;
        bool read_bion_sections( const bion::HeaderV15& hdr, const uint8_t* file_bytes );
        Status validate_state() const noexcept;
        bool synapses_valid() const noexcept;
        bool slow_state_valid() const noexcept;
        void sync_prev_soma_v() noexcept;
        Status add_retina_currents( int retina_y8_dma_fd, int retina_release_fence_fd ) noexcept;
        Status prepare_ext_currents( const SensorySpikeBatch& spikes, int retina_y8_dma_fd, int retina_release_fence_fd ) noexcept;
        void tally_faulted_compartments( BioInvariantTelemetry& tel ) const noexcept;
        bool rollback_sizes_match( const CpuRollbackState& snap ) const noexcept;

    private:
        bool initialized_ = false;
        uint16_t active_neurons_ = 0u;
        uint16_t comps_per_neuron_ = 0u;
        uint16_t active_compartments_ = 0u;
        uint16_t active_synapses_ = 0u;
        uint16_t min_axonal_delay_ticks_ = 0u;
        uint32_t delay_ring_depth_ = 0u;
        uint32_t delay_ring_cursor_ = 0u;
        uint32_t w_hot_bytes_ = 0u;
        uint64_t tick_count_ = 0uLL;
        uint64_t slow_stdp_pass_count_ = 0uLL;
        uint64_t init_generation_ = 0uLL;
        double last_dt_ms_ = 0.05;
        double tau_syn_ms_ = 0.0;
        double g_axial_scalar_ = 0.25;
        uint32_t last_fused_k_ = 10u;

        std::array<double, kIonCount> m_total_ref_mol_{};
        std::array<uint64_t, 6> active_mask_{};
        std::array<uint64_t, 256> syn_active_{};
        std::array<uint64_t, 256> syn_structural_lock_{};
        NeuromodulatorState mods_{};
        BgState bg_state_{};
        bion::BioRngState rng_state_{ { 0x9E3779B97F4A7C15uLL, 0xBF58476D1CE4E5B9uLL, 0x94D049BB133111EBuLL, 0x2545F4914F6CDD1DuLL },
                                      0u,
                                      0u };
        CuratorVoice curator_{};
        BioInvariantTelemetry last_telemetry_{};
        uint32_t grn_flags_ = 0u;  // grn_invariant_flags( grn_matrix_ ), refreshed wherever grn_matrix_ changes

        // Preallocated flat FP64 arenas (allocated once in init(); 0 hot-path allocations).
        std::vector<int32_t> parent_local_;
        std::vector<double> cm_;
        std::vector<double> g_axial_;
        std::vector<double> v_m_;
        std::vector<HhGates> gates_;
        std::vector<IonMolarPool> ion_pools_;
        std::vector<uint32_t> inv_comp_flags_;  // per-compartment invariant bits OR-ed over one step_fused window
        std::vector<double> v_m_prev_tick_;
        std::vector<double> comp_i_syn_;
        std::vector<double> comp_g_tot_;
        std::vector<double> comp_i_drive_;
        std::vector<double> hines_diag_;
        std::vector<double> hines_rhs_;
        std::vector<double> hines_upper_;

        std::vector<double> neuron_ext_current_;
        std::vector<float> retina_current_;
        RetinaGeometry retina_geo_{};
        std::vector<double> neuron_prev_v_;
        std::vector<double> post_trace_;
        std::vector<double> firing_rate_ema_;
        std::vector<uint32_t> last_step_neuron_spikes_;
        std::vector<double> homeo_scale_;

        std::vector<uint16_t> syn_pre_neuron_;
        std::vector<uint16_t> syn_post_comp_;
        std::vector<uint16_t> syn_delay_ticks_;
        std::vector<uint8_t> syn_type_;
        std::vector<uint8_t> prune_streak_;
        std::vector<double> w_init_;
        std::vector<double> w_curr_;
        std::vector<double> w_late_;
        std::vector<double> e_ij_;
        std::vector<double> pre_trace_;

        // Gather-CSR incoming synapses per post-synaptic neuron for O(in-degree) LTP on post spikes.
        std::vector<uint32_t> post_syn_row_ptr_;
        std::vector<uint16_t> post_syn_indices_;

        std::vector<uint64_t> d_ring_;
        std::vector<double> mod_table_256nt_;
        std::vector<double> grn_matrix_;
    };
    static_assert( sizeof( CpuNeonFp64Backend ) < 32768 );

    // Builds a canonical .bion v15 snapshot from a readback parity payload (used by MaliOpenCl3Backend).
    // Fail-closed with zero mutation of out_bytes on any validation, size, or allocation error.
    Status export_bion_v15_from_parity( const BioBackendInitConfig& init_cfg,
                                        const CanonicalParitySnapshot& snap,
                                        uint64_t generation_id,
                                        uint64_t timestamp_utc_ns,
                                        std::vector<uint8_t>& out_bytes );
}  // namespace biocore
