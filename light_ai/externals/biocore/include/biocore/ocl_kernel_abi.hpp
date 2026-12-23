// SPDX-License-Identifier: MIT
// Single source of truth for OpenCL kernel argument counts (CL_KERNEL_NUM_ARGS ABI guard).
#pragma once

#include <cstdint>

namespace biocore
{
    inline constexpr uint32_t kOclCanaryKernelArgs = 2u;
    inline constexpr uint32_t kOclTickNeuronKernelArgs = 38u;
    inline constexpr uint32_t kOclSlowStdpKernelArgs = 9u;
    inline constexpr uint32_t kOclRetinaY8InjectKernelArgs = 9u;

    inline constexpr uint32_t kOclAdexZeroSpikeCountArgs = 1u;
    inline constexpr uint32_t kOclAdexStepArgs = 18u;
    inline constexpr uint32_t kOclAdexScatterArgs = 8u;
    inline constexpr uint32_t kOclAdexTraceUpdateArgs = 8u;
    inline constexpr uint32_t kOclAdexPlasticityQuantizeArgs = 12u;
    inline constexpr uint32_t kOclAdexBridgeT0ToT1Args = 8u;
    inline constexpr uint32_t kOclAdexBridgeT1ToT0Args = 6u;
    inline constexpr uint32_t kOclAdexBridgeT0ToModularArgs = 10u;
    inline constexpr uint32_t kOclAdexBridgeModularToT0Args = 8u;
}  // namespace biocore
