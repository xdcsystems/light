// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

#include "biocore/adex_tier1_backend.hpp"
#include "biocore/adex_tier1_event_qos.hpp"
#include "biocore/adex_tier1_soa.hpp"
#include "biocore/flavour.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    // Modular cortex scaling constants (PR-W7-01a / Unified Architecture v2.1.2 SSOT).
    inline constexpr uint32_t kModularMaxColumns = 16u;
    inline constexpr uint32_t kModularDefaultColumns300k = 16u;
    inline constexpr uint32_t kModularDefaultNeuronsPerCol300k = 18750u;
    inline constexpr uint32_t kModularDefaultFanout = 1000u;

    // CoolPi RK3588 4 GB LPDDR4X memory envelopes (Unified Architecture v2.1.2).
    inline constexpr uint64_t kCoolPiUsableRamBytes = 4080009216uLL;           // 3,891.00 MiB
    inline constexpr uint64_t kCoolPiMaxAppRssBytes = 3006477107uLL;           // 2.8 GiB (2,867.20 MiB)
    inline constexpr uint64_t kCoolPiConservativeCortexCapBytes = 933232640uLL;  // 890.00 MiB (fits light_ai 1150M)
    inline constexpr uint64_t kCoolPiMinMemAvailableBytes = 629145600uLL;      // 600.00 MiB
    inline constexpr uint64_t kCoolPiMinCmaFreeBytes = 157286400uLL;           // 150.00 MiB

    // 64-bit EC inter-column routing index defaults (30,000 * 400 * 8 B = 91.552734 MiB).
    inline constexpr uint32_t kEcScaleDefaultModules = 30000u;
    inline constexpr uint32_t kEcScaleDefaultFanout = 400u;
    inline constexpr uint64_t kEcRouteEntryBytes = 8uLL;

    // NVMe dirty-module sleep replay ping-pong buffer (300N * 2000 syn * 4 B * 2 = 4.58 MiB).
    inline constexpr uint64_t kDirtyModulePingPongBytes = 4800000uLL;

    // Delay ring depth for inter-column 4-bit delay_ticks (0..15 ticks).
    inline constexpr uint32_t kEcDelayRingSlots = 16u;
    inline constexpr uint32_t kEcMaxDelayTicks = 15u;

    // 64-bit EC route entry bit-field masks and shifts.
    inline constexpr uint64_t kEcRoutePostMask = 0xFFFFuLL;
    inline constexpr uint32_t kEcRouteColShift = 16u;
    inline constexpr uint64_t kEcRouteColMask = 0xFuLL;
    inline constexpr uint32_t kEcRouteDelayShift = 20u;
    inline constexpr uint64_t kEcRouteDelayMask = 0xFuLL;
    inline constexpr uint32_t kEcRouteFlagsShift = 24u;
    inline constexpr uint64_t kEcRouteFlagsMask = 0xFFuLL;
    inline constexpr uint32_t kEcRouteWeightShift = 32u;
    inline constexpr uint64_t kEcRouteWeightMask = 0xFFFFuLL;
    inline constexpr uint32_t kEcRouteSrcModShift = 48u;
    inline constexpr uint64_t kEcRouteSrcModMask = 0xFFFFuLL;

    // Sign of EC synaptic weight is carried directly in int16_t EcRouteFields::weight_q.
    // 8-bit tag_flags layout (PR-W7-02, 0 B ABI growth):
    //   bit 0: plasticity gate open | bit 1: active | bit 2: learnable
    //   bits 3..4: EcRouteDirection (FF/FB/Lat) | bits 5..7: EcRouteTractClass
    inline constexpr uint8_t kEcRouteFlagPlasticityGate = 0x01u;
    inline constexpr uint8_t kEcRouteFlagActive = 0x02u;
    inline constexpr uint8_t kEcRouteFlagLearnable = 0x04u;
    inline constexpr uint32_t kEcRouteDirShift = 3u;
    inline constexpr uint8_t kEcRouteDirMask = 0x03u;
    inline constexpr uint32_t kEcRouteTractShift = 5u;
    inline constexpr uint8_t kEcRouteTractMask = 0x07u;

    enum class EcRouteDirection : uint8_t
    {
        Feedforward = 0u,
        Feedback = 1u,
        Lateral = 2u,
        Reserved = 3u,
    };

    enum class EcRouteTractClass : uint8_t
    {
        Standard = 0u,
        RichClub = 1u,
        ThalamocorticalPulvinar = 2u,
        Hippocampal = 3u,
    };

    inline constexpr uint8_t make_ec_tag_flags( const bool active, const bool learnable,
                                                const bool plasticity_gate,
                                                const EcRouteDirection dir,
                                                const EcRouteTractClass tract ) noexcept
    {
        const uint8_t b0 = plasticity_gate ? kEcRouteFlagPlasticityGate : 0u;
        const uint8_t b1 = active ? kEcRouteFlagActive : 0u;
        const uint8_t b2 = learnable ? kEcRouteFlagLearnable : 0u;
        const uint8_t d = static_cast<uint8_t>(
            ( static_cast<uint8_t>( dir ) & kEcRouteDirMask ) << kEcRouteDirShift );
        const uint8_t t = static_cast<uint8_t>(
            ( static_cast<uint8_t>( tract ) & kEcRouteTractMask ) << kEcRouteTractShift );
        return static_cast<uint8_t>( b0 | b1 | b2 | d | t );
    }

    inline constexpr EcRouteDirection unpack_ec_direction( const uint8_t tag_flags ) noexcept
    {
        return static_cast<EcRouteDirection>( ( tag_flags >> kEcRouteDirShift ) & kEcRouteDirMask );
    }

    inline constexpr EcRouteTractClass unpack_ec_tract_class( const uint8_t tag_flags ) noexcept
    {
        return static_cast<EcRouteTractClass>( ( tag_flags >> kEcRouteTractShift ) &
                                               kEcRouteTractMask );
    }

    inline constexpr bool ec_plasticity_gate_open( const uint8_t tag_flags ) noexcept
    {
        return ( tag_flags & kEcRouteFlagPlasticityGate ) != 0u;
    }

    enum class CortexScaleProfile : uint8_t
    {
        CoolPi4GbCompact = 0u,
    };

    enum class SynapseStorageFormat : uint8_t
    {
        Bin1bU16Col = 0u,
        Int4U16Col = 1u,
        Int8U16Col = 2u,
    };

    enum class PlasticityStorageMode : uint8_t
    {
        Disabled = 0u,
        NvmeDirtyModulePaging = 1u,
    };

    struct ModularCortexConfig
    {
        CortexScaleProfile profile = CortexScaleProfile::CoolPi4GbCompact;
        SynapseStorageFormat syn_format = SynapseStorageFormat::Int4U16Col;
        PlasticityStorageMode plasticity_mode = PlasticityStorageMode::Disabled;
        uint32_t num_columns = kModularDefaultColumns300k;
        uint32_t neurons_per_col = kModularDefaultNeuronsPerCol300k;
        uint32_t fanout_per_neuron = kModularDefaultFanout;
        uint32_t ec_modules = kEcScaleDefaultModules;
        uint32_t ec_fanout = kEcScaleDefaultFanout;
        float dt_ms = kAdexDt05Ms;
        float compact_weight_scale_pa = 1.0f;
        bool enable_weyl_phase = true;
        // Per-column heterogeneous overrides (PR-W7-01a): col_neurons[c] == 0 falls back to neurons_per_col.
        std::array<uint32_t, kModularMaxColumns> col_neurons{};
        std::array<SynapseStorageFormat, kModularMaxColumns> col_formats{};
        bool use_per_column_formats = false;
    };

    struct RuntimeMemorySnapshot
    {
        uint64_t mem_available_bytes = 0uLL;
        uint64_t current_rss_bytes = 0uLL;
        uint64_t cma_free_bytes = 0uLL;
    };

    struct ModularCortexMemoryBudget
    {
        uint64_t total_neurons = 0uLL;
        uint64_t total_edges = 0uLL;
        uint64_t per_col_hot_bytes = 0uLL;
        uint64_t total_hot_bytes = 0uLL;
        uint64_t total_row_ptr_bytes = 0uLL;
        uint64_t syn_index_bytes = 0uLL;
        uint64_t syn_weight_bytes = 0uLL;
        uint64_t plasticity_ram_bytes = 0uLL;
        uint64_t dirty_ping_pong_bytes = 0uLL;
        uint64_t ec_index_bytes = 0uLL;
        uint64_t total_cortex_bytes = 0uLL;
        uint64_t total_with_ec_bytes = 0uLL;
    };

    struct EcRouteFields
    {
        uint16_t local_post = 0u;
        uint8_t column_id : 4;    // 0..15 (C++17 bit-field).
        uint8_t delay_ticks : 4;  // 0 maps to 1-tick causal delay in ring buffer (1..15).
        uint8_t tag_flags = 0u;
        int16_t weight_q = 0;
        uint16_t src_module = 0u;

        constexpr EcRouteFields() noexcept : column_id( 0u ), delay_ticks( 0u ) {}

        constexpr EcRouteFields( const uint16_t local_post_in, const uint8_t column_id_in,
                                 const uint8_t delay_ticks_in, const uint8_t tag_flags_in,
                                 const int16_t weight_q_in, const uint16_t src_module_in ) noexcept
            : local_post( local_post_in ),
              column_id( column_id_in ),
              delay_ticks( delay_ticks_in ),
              tag_flags( tag_flags_in ),
              weight_q( weight_q_in ),
              src_module( src_module_in )
        {
        }
    };
    static_assert( sizeof( EcRouteFields ) == 8u, "EcRouteFields must be exactly 8 bytes" );

    struct ModularCortexStepMetrics
    {
        uint32_t total_spikes = 0u;
        uint32_t total_active_neurons = 0u;
        uint32_t ec_routes_dispatched = 0u;
        uint32_t ec_routes_delivered = 0u;
        uint32_t dirty_modules_marked = 0u;
        uint32_t sat_flag_or = 0u;
        uint64_t max_col_hot_active_bytes = 0uLL;
    };

    // Per-column dimension & format resolution helpers (PR-W7-01a).
    uint32_t resolve_column_neurons( const ModularCortexConfig& cfg, uint32_t col_id ) noexcept;
    SynapseStorageFormat resolve_column_format( const ModularCortexConfig& cfg,
                                                uint32_t col_id ) noexcept;

    // Checked 64-bit budget computation & fail-closed profile validation.
    Status compute_modular_cortex_budget( const ModularCortexConfig& cfg,
                                          ModularCortexMemoryBudget& out_budget ) noexcept;

    Status validate_modular_cortex_config( const ModularCortexConfig& cfg,
                                           const RuntimeMemorySnapshot* mem_snap,
                                           ModularCortexMemoryBudget& out_budget ) noexcept;

    // Deterministic quantization & bit-packing helpers (runtime_stochastic_enabled == 0).
    // 1-bit sign encoding has no zero state: weight_pa >= 0 -> 1 (+scale_pa), < 0 or non-finite -> 0 (-scale_pa).
    uint8_t pack_bin1b_sign( float weight_pa ) noexcept;
    float unpack_bin1b_weight_pa( uint8_t bit, float scale_pa ) noexcept;

    int8_t quantize_int4_sym( float weight_pa, float scale_pa ) noexcept;
    uint8_t pack_int4_nibble_pair( int8_t even_q, int8_t odd_q ) noexcept;
    int8_t unpack_int4_nibble( uint8_t packed_byte, bool is_odd ) noexcept;
    float dequantize_int4_weight_pa( int8_t q_val, float scale_pa ) noexcept;
    int8_t quantize_int8_sym( float weight_pa, float scale_pa ) noexcept;
    float dequantize_int8_weight_pa( int8_t q_val, float scale_pa ) noexcept;
    double dequantize_int8_weight_pa_fp64( int8_t q_val, float scale_pa ) noexcept;

    uint64_t pack_ec_route64( const EcRouteFields& fields ) noexcept;
    EcRouteFields unpack_ec_route64( uint64_t raw ) noexcept;

    // Compact 1-bit weight + u16 intra-column CSR (2.125 B/edge, 0 B online plasticity).
    class CompactBin1bCsr
    {
    public:
        Status init_from_topology( const AdexTier1Topology& topo, float scale_pa ) noexcept;
        void clear() noexcept;

        Status accumulate_for_spikes( const std::vector<uint32_t>& spikes,
                                      std::vector<float>& out_post_currents ) const noexcept;

        uint32_t n_neurons() const noexcept { return n_neurons_; }
        uint32_t n_edges() const noexcept { return static_cast<uint32_t>( dst_local_.size() ); }
        float scale_pa() const noexcept { return scale_pa_; }
        uint64_t memory_bytes() const noexcept;
        const uint32_t* row_ptr_data() const noexcept
        {
            return row_ptr_.empty() ? nullptr : row_ptr_.data();
        }
        const uint16_t* dst_local_data() const noexcept
        {
            return dst_local_.empty() ? nullptr : dst_local_.data();
        }
        const uint8_t* weight_bits_data() const noexcept
        {
            return weight_bits_.empty() ? nullptr : weight_bits_.data();
        }

    private:
        uint32_t n_neurons_ = 0u;
        float scale_pa_ = 1.0f;
        std::vector<uint32_t> row_ptr_;
        std::vector<uint16_t> dst_local_;
        std::vector<uint8_t> weight_bits_;
    };

    // Compact symmetric INT4 [-7, +7] + u16 intra-column CSR (2.500 B/edge, 0 B online plasticity).
    class CompactInt4Csr
    {
    public:
        Status init_from_topology( const AdexTier1Topology& topo, float scale_pa ) noexcept;
        void clear() noexcept;

        Status accumulate_for_spikes( const std::vector<uint32_t>& spikes,
                                      std::vector<float>& out_post_currents ) const noexcept;

        uint32_t n_neurons() const noexcept { return n_neurons_; }
        uint32_t n_edges() const noexcept { return static_cast<uint32_t>( dst_local_.size() ); }
        float scale_pa() const noexcept { return scale_pa_; }
        uint64_t memory_bytes() const noexcept;
        const uint32_t* row_ptr_data() const noexcept
        {
            return row_ptr_.empty() ? nullptr : row_ptr_.data();
        }
        const uint16_t* dst_local_data() const noexcept
        {
            return dst_local_.empty() ? nullptr : dst_local_.data();
        }
        const uint8_t* weight_nibbles_data() const noexcept
        {
            return weight_nibbles_.empty() ? nullptr : weight_nibbles_.data();
        }

    private:
        uint32_t n_neurons_ = 0u;
        float scale_pa_ = 1.0f;
        std::vector<uint32_t> row_ptr_;
        std::vector<uint16_t> dst_local_;
        std::vector<uint8_t> weight_nibbles_;
    };

    // Compact symmetric INT8 [-127, +127] + u16 intra-column CSR (3.000 B/edge, FP64 accumulation).
    class CompactInt8Csr
    {
    public:
        Status init_from_topology( const AdexTier1Topology& topo, float scale_pa ) noexcept;
        void clear() noexcept;

        Status accumulate_for_spikes( const std::vector<uint32_t>& spikes,
                                      std::vector<float>& out_post_currents ) const noexcept;
        Status accumulate_for_spikes_fp64( const std::vector<uint32_t>& spikes,
                                           std::vector<double>& out_post_currents ) const noexcept;

        uint32_t n_neurons() const noexcept { return n_neurons_; }
        uint32_t n_edges() const noexcept { return static_cast<uint32_t>( dst_local_.size() ); }
        float scale_pa() const noexcept { return scale_pa_; }
        uint64_t memory_bytes() const noexcept;
        const uint32_t* row_ptr_data() const noexcept
        {
            return row_ptr_.empty() ? nullptr : row_ptr_.data();
        }
        const uint16_t* dst_local_data() const noexcept
        {
            return dst_local_.empty() ? nullptr : dst_local_.data();
        }
        const int8_t* weights_i8_data() const noexcept
        {
            return weights_i8_.empty() ? nullptr : weights_i8_.data();
        }

    private:
        uint32_t n_neurons_ = 0u;
        float scale_pa_ = 1.0f;
        std::vector<uint32_t> row_ptr_;
        std::vector<uint16_t> dst_local_;
        std::vector<int8_t> weights_i8_;
    };

    // Bitset tracker for incremental NVMe dirty-module paging (no full 2.4-4.8 GB nightly rewrite).
    class DirtyModuleTracker
    {
    public:
        Status init( uint32_t module_count ) noexcept;
        void reset() noexcept;

        bool mark_dirty( uint32_t module_idx ) noexcept;
        bool is_dirty( uint32_t module_idx ) const noexcept;
        uint32_t dirty_count() const noexcept { return dirty_count_; }
        uint32_t module_count() const noexcept { return module_count_; }
        uint64_t ping_pong_buffer_bytes() const noexcept { return kDirtyModulePingPongBytes; }

        // Drains up to min(max_batch, out_modules.capacity()) dirty module IDs with zero heap allocation.
        uint32_t drain_dirty_batch( std::vector<uint32_t>& out_modules,
                                    uint32_t max_batch ) noexcept;

    private:
        uint32_t module_count_ = 0u;
        uint32_t dirty_count_ = 0u;
        std::vector<uint64_t> dirty_words_;
    };

    // Streaming per-column topology provider for O(1 column) peak initialization RAM.
    // Invoked once per column in order col_id = 0..num_columns-1; engine releases out_topo after each column.
    using ColumnTopologyProviderFn = Status ( * )( uint32_t col_id, uint32_t col_neurons,
                                                   SynapseStorageFormat col_format,
                                                   AdexTier1Topology& out_topo,
                                                   const void* ctx ) noexcept;

    // Multi-column modular cortex coordinator composing AdexTier1SoaCore + AdexTier1EventState.
    class ModularCortexEngine
    {
    public:
        Status init( const ModularCortexConfig& cfg,
                     const std::vector<AdexTier1Topology>& col_topologies,
                     const std::vector<uint32_t>& ec_row_ptr,
                     const std::vector<uint64_t>& ec_entries,
                     const RuntimeMemorySnapshot* mem_snap ) noexcept;

        // Streaming initialization: materializes at most one temporary AdexTier1Topology at a time
        // and moves validated non-empty EC routing tables without copying. Atomic on error.
        Status init_streaming( const ModularCortexConfig& cfg,
                               ColumnTopologyProviderFn col_provider, const void* provider_ctx,
                               std::vector<uint32_t>& ec_row_ptr_io,
                               std::vector<uint64_t>& ec_entries_io,
                               const RuntimeMemorySnapshot* mem_snap ) noexcept;

        Status inject_column_current_pa( uint32_t col_id, uint32_t local_neuron,
                                         float current_pa ) noexcept;
        Status inject_column_syn_current_pa( uint32_t col_id, uint32_t local_neuron,
                                             float current_pa ) noexcept;

        Status step( const AdexTier1StepConfig& step_cfg,
                     ModularCortexStepMetrics& out_metrics ) noexcept;

        void reset() noexcept;

        bool is_initialized() const noexcept { return initialized_; }
        bool is_faulted() const noexcept { return faulted_; }
        uint32_t num_columns() const noexcept { return cfg_.num_columns; }
        uint32_t neurons_per_col() const noexcept { return cfg_.neurons_per_col; }
        uint32_t column_neurons( uint32_t col_id ) const noexcept;
        SynapseStorageFormat column_format( uint32_t col_id ) const noexcept;
        size_t column_global_offset( uint32_t col_id ) const noexcept;
        const ModularCortexConfig& config() const noexcept { return cfg_; }
        const ModularCortexMemoryBudget& budget() const noexcept { return budget_; }
        const DirtyModuleTracker& dirty_tracker() const noexcept { return dirty_tracker_; }
        DirtyModuleTracker& dirty_tracker_mut() noexcept { return dirty_tracker_; }

        uint64_t tick_index() const noexcept { return tick_index_; }
        uint64_t init_generation() const noexcept { return init_generation_; }
        const AdexTier1SoaCore* column_core( uint32_t col_id ) const noexcept;
        const uint32_t* ec_row_ptr_data() const noexcept
        {
            return ec_row_ptr_.empty() ? nullptr : ec_row_ptr_.data();
        }
        const uint64_t* ec_entries_data() const noexcept
        {
            return ec_entries_.empty() ? nullptr : ec_entries_.data();
        }
        size_t ec_row_ptr_size() const noexcept { return ec_row_ptr_.size(); }
        size_t ec_entries_size() const noexcept { return ec_entries_.size(); }
        uint64_t allocated_csr_bytes() const noexcept;
        uint64_t allocated_ec_bytes() const noexcept;
        uint64_t allocated_delay_ring_bytes() const noexcept;

    private:
        Status init_single_column( uint32_t col_id, const ModularCortexConfig& cfg,
                                   const AdexSoaConfig& soa_cfg, const EventTickConfig& ev_cfg,
                                   const AdexTier1Topology& topo ) noexcept;
        uint32_t populate_column_metadata( const ModularCortexConfig& cfg ) noexcept;
        Status prepare_column_containers( const ModularCortexConfig& cfg ) noexcept;
        Status init_columns( const ModularCortexConfig& cfg,
                             const std::vector<AdexTier1Topology>& col_topologies ) noexcept;
        Status init_columns_streaming( const ModularCortexConfig& cfg,
                                       ColumnTopologyProviderFn col_provider,
                                       const void* provider_ctx ) noexcept;
        Status validate_ec_routing_tables( const ModularCortexConfig& cfg,
                                           const std::vector<uint32_t>& ec_row_ptr,
                                           const std::vector<uint64_t>& ec_entries ) const noexcept;
        Status init_ec_routing( const ModularCortexConfig& cfg,
                                const std::vector<uint32_t>& ec_row_ptr,
                                const std::vector<uint64_t>& ec_entries ) noexcept;
        Status finalize_staged_init( const ModularCortexConfig& cfg, uint32_t max_col_n ) noexcept;
        Status validate_step_preconditions( const AdexTier1StepConfig& step_cfg ) const noexcept;
        Status deliver_delayed_ec_word( uint32_t col_id, size_t ring_base, size_t word_idx,
                                        uint64_t word, uint32_t& delivered ) noexcept;
        Status deliver_delayed_ec_for_column( uint32_t col_id, uint32_t& out_delivered ) noexcept;
        Status propagate_compact_intra_column( uint32_t col_id ) noexcept;
        Status enqueue_single_ec_route( uint64_t raw_entry, uint32_t& out_dirty_marked,
                                        uint32_t& out_sat_flag, bool& out_dispatched ) noexcept;
        Status enqueue_ec_routes_for_column( uint32_t col_id, uint32_t& out_dispatched,
                                             uint32_t& out_dirty_marked,
                                             uint32_t& out_sat_flag ) noexcept;

        bool initialized_ = false;
        bool faulted_ = false;
        uint64_t tick_index_ = 0uLL;
        uint64_t init_generation_ = 0uLL;
        ModularCortexConfig cfg_{};
        ModularCortexMemoryBudget budget_{};
        std::array<uint32_t, kModularMaxColumns> col_neurons_{};
        std::array<SynapseStorageFormat, kModularMaxColumns> col_formats_{};
        std::array<size_t, kModularMaxColumns> col_offsets_{};
        std::vector<AdexTier1SoaCore> columns_;
        std::deque<AdexTier1EventState> event_states_;
        std::vector<CompactBin1bCsr> bin1b_csrs_;
        std::vector<CompactInt4Csr> int4_csrs_;
        std::vector<CompactInt8Csr> int8_csrs_;
        std::vector<uint32_t> ec_row_ptr_;
        std::vector<uint64_t> ec_entries_;
        std::vector<std::vector<float>> delay_rings_;
        std::vector<std::vector<uint64_t>> delay_ring_nonzero_bits_;
        std::vector<float> scratch_post_currents_;
        std::vector<double> scratch_post_currents_fp64_;
        DirtyModuleTracker dirty_tracker_;
    };

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
