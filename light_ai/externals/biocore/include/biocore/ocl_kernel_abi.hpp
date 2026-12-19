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
}  // namespace biocore
