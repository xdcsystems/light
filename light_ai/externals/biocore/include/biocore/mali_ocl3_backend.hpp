// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/mali_ocl3_backend.hpp
// Stage 1 placeholder for Mali-G610 OpenCL 3.0 float2 backend (implemented in Stage 2).
#pragma once

#include <cstddef>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/status.hpp"

namespace biocore
{
    class MaliOpenCl3Backend
    {
    public:
        MaliOpenCl3Backend() noexcept = default;

        Status init( const BioBackendInitConfig& /*cfg*/ ) noexcept
        {
            return make_status( Errc::Unsupported, "MaliOpenCl3Backend is implemented in Stage 2" );
        }

        Status run_canary() noexcept
        {
            return make_status( Errc::Unsupported, "MaliOpenCl3Backend canary is implemented in Stage 2" );
        }

        Status step_fused( const FastStepConfig& /*cfg*/,
                           const SensorySpikeBatch& /*spikes*/,
                           int /*retina_y8_dma_fd*/,
                           int /*retina_release_fence_fd*/,
                           FastStepMetrics& out ) noexcept
        {
            out = FastStepMetrics{};
            return make_status( Errc::Unsupported, "MaliOpenCl3Backend step_fused is implemented in Stage 2" );
        }

        Status pull_dirty_for_sleep( double* /*canonical_fp64_out*/, std::size_t /*count*/ ) const noexcept
        {
            return make_status( Errc::Unsupported, "MaliOpenCl3Backend pull_dirty_for_sleep is implemented in Stage 2" );
        }

        Status push_consolidated_topology_sync( const double* /*canonical_fp64_in*/, std::size_t /*count*/ ) noexcept
        {
            return make_status( Errc::Unsupported, "MaliOpenCl3Backend push_consolidated_topology_sync is implemented in Stage 2" );
        }
    };
}  // namespace biocore
