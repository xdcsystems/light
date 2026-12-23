// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "biocore/adex_tier1_event_qos.hpp"
#include "biocore/flavour.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    // Seed Area Registry constants (PR-W7-01c / Unified Architecture v2.1.2).
    inline constexpr uint32_t kAreaRegistryCount = kModularMaxColumns;
    inline constexpr uint32_t kAreaRegistryTotalNeurons300k = 300000u;
    inline constexpr uint32_t kAreaRegistryNvmeBlockMaxNeurons = 600u;
    inline constexpr uint32_t kAreaRegistryTotalNvmeBlocksA1 = 510u;
    inline constexpr uint32_t kAreaRegistryT0CorticalCount = 208u;
    inline constexpr uint32_t kVlpfcIntentReadoutNeurons = 64u;
    inline constexpr uint64_t kVlpfcIntentReadoutHotBytes = 768uLL;  // 64 * 12 B (+0.75 KiB)
    inline constexpr uint64_t kAreaRegistryMaxHotDualSdrBytes = 766468uLL;  // 748.50 KiB < 768 KiB

    enum class CorticalAreaId : uint8_t
    {
        V1Ret = 0u,
        V2It = 1u,
        A1Aud = 2u,
        WernLx = 3u,
        StsBind = 4u,
        ParAtt = 5u,
        AtlSem = 6u,
        DmnPcc = 7u,
        EcMem = 8u,
        Ca3Ca1 = 9u,
        InsSal = 10u,
        AccCon = 11u,
        OfcVal = 12u,
        DlpfcW = 13u,
        VlpfcE = 14u,
        FpcMet = 15u,
    };

    // Cross-column active-set clamping priority (AC-06-N2): P1 > P2 > P3.
    enum class AreaPriorityClass : uint8_t
    {
        P1PfcSalience = 1u,
        P2AssocMemory = 2u,
        P3SensoryFoa = 3u,
    };

    // Modality identifier for deterministic AreaRegistry SDR column routing.
    enum class SdrModality : uint8_t
    {
        Vision = 0u,
        Audio = 1u,
        SpeechLexicon = 2u,
        MultimodalBind = 3u,
        SpatialFoa = 4u,
        SalienceControl = 5u,
        ExecutiveWm = 6u,
        MemoryEpisodic = 7u,
    };

    struct AreaSdrRoute
    {
        uint8_t primary_col = 0u;
        uint8_t secondary_col = 0u;
        uint16_t t0_slice_begin = 0u;
        uint16_t t0_slice_end = 0u;
        AreaPriorityClass priority = AreaPriorityClass::P3SensoryFoa;
    };

    struct AreaSpec
    {
        uint8_t col_id = 0u;
        const char* code = "";  // Must reference static-lifetime ASCII label.
        AreaPriorityClass priority = AreaPriorityClass::P3SensoryFoa;
        uint32_t n_neurons = 0u;
        uint32_t nvme_blocks = 0u;
        SynapseStorageFormat syn_format = SynapseStorageFormat::Bin1bU16Col;
        uint32_t n_exc = 0u;
        uint32_t n_inh = 0u;
        uint16_t t0_slice_begin = 0u;
        uint16_t t0_slice_end = 0u;
        uint64_t extra_hot_bytes = 0uLL;
        bool is_rich_club = false;
    };

    // Programmatically derived hot and cold budgets from AreaRegistry (AC-AREA-01-N1/N2).
    struct DerivedAreaBudgets
    {
        uint32_t total_neurons = 0u;
        uint32_t total_nvme_blocks = 0u;
        uint32_t p1_neurons = 0u;
        uint32_t p2_neurons = 0u;
        uint32_t p3_neurons = 0u;
        uint32_t rich_club_neurons = 0u;
        uint64_t max_col_hot_sdr1_bytes = 0uLL;
        uint64_t max_col_hot_sdr2_bytes = 0uLL;
        std::array<uint64_t, kAreaRegistryCount> col_hot_sdr1_bytes{};
        std::array<uint64_t, kAreaRegistryCount> col_hot_sdr2_bytes{};
        std::array<size_t, kAreaRegistryCount> col_offsets{};
        ModularCortexMemoryBudget cold_budget{};
    };

    // Cross-column priority clamp decision (AC-06-N2).
    struct PriorityClampResult
    {
        std::array<uint32_t, kAreaRegistryCount> granted_active{};
        std::array<uint32_t, kAreaRegistryCount> dropped_active{};
        uint32_t total_requested = 0u;
        uint32_t total_granted = 0u;
        uint32_t total_dropped = 0u;
        uint32_t p1_dropped = 0u;
        uint32_t p2_dropped = 0u;
        uint32_t p3_dropped = 0u;
        bool clamped = false;
    };

    // Canonical 16-area Profile A1 table (CoolPi RK3588 4 GB, 300,000 N, 6 Int4 + 10 Bin1b).
    std::array<AreaSpec, kAreaRegistryCount> make_profile_a1_specs() noexcept;

    // Immutable seed-time registry of the 16 cortical areas and derived hot/cold budgets.
    class AreaRegistry
    {
    public:
        Status init_profile_a1() noexcept;
        Status init_custom( const std::array<AreaSpec, kAreaRegistryCount>& areas,
                            uint32_t fanout_per_neuron, uint32_t ec_modules,
                            uint32_t ec_fanout ) noexcept;

        bool is_initialized() const noexcept { return initialized_; }
        const AreaSpec* area_ptr( uint32_t col_id ) const noexcept;
        const std::array<AreaSpec, kAreaRegistryCount>& areas() const noexcept { return areas_; }
        const DerivedAreaBudgets& budgets() const noexcept { return budgets_; }

        // Returns default ModularCortexConfig{} if not initialized (check is_initialized() first).
        ModularCortexConfig to_modular_config(
            PlasticityStorageMode plasticity_mode =
                PlasticityStorageMode::NvmeDirtyModulePaging ) const noexcept;

        // Enforces AC-06-N2 cross-column priority clamping (P1 PFC/Salience > P2 Assoc/Mem > P3 Sensory+FOA).
        Status clamp_active_set_by_priority(
            const std::array<uint32_t, kAreaRegistryCount>& requested_active,
            uint32_t max_total_active_neurons, PriorityClampResult& out_result ) const noexcept;

        // Routes an SDR modality to its primary/secondary cortical columns and Tier 0 slice.
        Status route_sdr_by_modality( SdrModality modality,
                                      AreaSdrRoute& out_route ) const noexcept;

    private:
        bool initialized_ = false;
        uint32_t fanout_per_neuron_ = kModularDefaultFanout;
        uint32_t ec_modules_ = kEcScaleDefaultModules;
        uint32_t ec_fanout_ = kEcScaleDefaultFanout;
        std::array<AreaSpec, kAreaRegistryCount> areas_{};
        DerivedAreaBudgets budgets_{};
    };

}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
