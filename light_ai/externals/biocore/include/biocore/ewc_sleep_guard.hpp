// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/ewc_sleep_guard.hpp
// Conditional Phase 4-7 Backlog (roadmap.md): opt-in EWC synaptic protection guard during sleep.
// Strictly opt-in (enabled = false by default), zero heap on RT path, zero ABI break, noexcept.
#pragma once

#include <cstdint>

#include "biocore/flavour.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    // Strict <= 2 MiB RAM budget for uint8_t diagonal importance table (1 byte / synapse).
    inline constexpr uint32_t kEwcMaxBudgetBytes = 2u * 1024u * 1024u;
    inline constexpr uint32_t kEwcMaxProtectedSynapses = kEwcMaxBudgetBytes;
    inline constexpr double kEwcMaxLambdaStrength = 64.0;
    inline constexpr double kEwcMaxAllowedDamping = 0.95;

    struct EwcSleepGuardConfig
    {
        bool enabled = false;
        uint32_t max_protected_synapses = kEwcMaxProtectedSynapses;
        double lambda_strength = 4.0;
        double importance_decay = 0.95;
        double max_damping_ratio = 0.90;
    };

    struct EwcDampStats
    {
        uint32_t processed_count = 0u;
        uint32_t damped_count = 0u;
        uint32_t budget_bytes = 0u;
        double max_damping_applied = 0.0;
        bool guard_active = false;
    };

    // Validates EWC guard configuration and memory budget (<= 2 MiB). Fail-closed on NaN/Inf or out-of-range.
    Status validate_ewc_sleep_config( const EwcSleepGuardConfig& cfg, uint32_t synapse_count ) noexcept;

    // Updates caller-owned uint8_t diagonal importance buffer from non-negative squared gradients.
    // No-op (0 writes) when cfg.enabled == false. Fail-closed before mutating buffer on NaN/Inf/<0.
    Status update_ewc_importance_sample( const EwcSleepGuardConfig& cfg,
                                         uint8_t* importance,
                                         uint32_t count,
                                         const float* grad_sq,
                                         uint32_t& out_saturated ) noexcept;

    // Damps raw_delta_w into out_damped_delta_w during SLEEP_CONSOLIDATION when cfg.enabled == true.
    // Passes raw_delta_w through verbatim when !cfg.enabled or !in_sleep_consolidation.
    // Fail-closed on null pointers, invalid config, budget violation, or NaN/Inf without mutating outputs.
    Status damp_sleep_delta_w( const EwcSleepGuardConfig& cfg,
                               bool in_sleep_consolidation,
                               const uint8_t* importance,
                               uint32_t count,
                               const float* raw_delta_w,
                               float* out_damped_delta_w,
                               EwcDampStats& out_stats ) noexcept;
}  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
