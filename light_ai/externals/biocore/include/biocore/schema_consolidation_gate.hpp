// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/schema_consolidation_gate.hpp
// Conditional Phase 4-7 Backlog (roadmap.md): opt-in Schema-Consistent Consolidation Gate (Tse et al., 2007).
// Strictly opt-in (enabled = false by default), zero heap, zero ABI break, noexcept, max_boost <= 2.0.
#pragma once

#include <array>
#include <cstdint>

#include "biocore/flavour.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    inline constexpr uint32_t kSchemaSdrBits = 256u;
    inline constexpr uint32_t kSchemaSdrWords = 4u;
    inline constexpr double kSchemaMaxAllowedBoost = 2.0;
    inline constexpr double kSchemaMinAllowedBoost = 1.0;

    struct SchemaConsolidationConfig
    {
        bool enabled = false;
        double min_consistency_threshold = 0.50;
        double max_boost = kSchemaMaxAllowedBoost;
    };

    struct SchemaEpisodeContext
    {
        std::array<uint64_t, kSchemaSdrWords> episode_sdr {};
        std::array<uint64_t, kSchemaSdrWords> schema_sdr {};
        double base_consolidation_rate = 1.0;
        uint8_t da_stdp_gate_active = 0u;
        bool in_sleep_phase = true;
        bool seizure_detected = false;
    };

    struct SchemaConsolidationDecision
    {
        double jaccard = 0.0;
        double cosine = 0.0;
        double consistency = 0.0;
        double boost_factor = 1.0;
        double effective_rate = 0.0;
        bool boost_applied = false;
        bool blocked_by_safety = false;
    };

    // Validates opt-in schema consolidation config (max_boost in [1.0, 2.0], finite threshold in (0, 1]).
    Status validate_schema_config( const SchemaConsolidationConfig& cfg ) noexcept;

    // Computes exact deterministic Jaccard and Cosine similarity for two non-empty SDR-256 bitvectors.
    // Fail-closed on empty (zero-popcount) SDR without mutating outputs.
    Status compute_sdr256_similarity( const std::array<uint64_t, kSchemaSdrWords>& episode_sdr,
                                      const std::array<uint64_t, kSchemaSdrWords>& schema_sdr,
                                      double& out_jaccard,
                                      double& out_cosine ) noexcept;

    // Evaluates bounded schema-consistent fast consolidation boost (<= 2.0x).
    // Strictly returns 1.0x when !cfg.enabled, seizure_detected, or awake with da_stdp_gate_active != 0.
    // Fail-closed on invalid config, NaN/Inf rate, or empty SDR without mutating out_decision.
    Status evaluate_schema_consolidation( const SchemaConsolidationConfig& cfg,
                                          const SchemaEpisodeContext& ctx,
                                          SchemaConsolidationDecision& out_decision ) noexcept;
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
