// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/bio_backend.hpp
// Static polymorphism BioBackend via std::variant + std::get_if (0 virtual, 0 std::visit, sizeof < 64 KiB).
#pragma once

#include <cstddef>
#include <cstdint>
#include <variant>

#include "biocore/bio_invariant_telemetry.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/flavour.hpp"
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
#include "biocore/mali_ocl3_backend.hpp"
#endif
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace biocore
{
    enum class BioBackendKind : uint8_t
    {
        CpuNeonFp64 = 0,
        MaliOpenCl3 = 1,
    };

    inline namespace BIOCORE_FLAVOUR_NS
    {
        class BioBackend : private NonMovable<BioBackend>
        {
        public:
            BioBackend( const Log& log, BioBackendKind initial_kind );

            // init() and a switch to another backend return Errc::Busy while a live >= 256N connectome is held:
            // checkpoint it, then reset the active backend (cpu_backend()->reset() or mali_backend()->reset()).
            Status init( const BioBackendInitConfig& cfg );
            Status select_backend( BioBackendKind kind );
            Status run_canary() noexcept;
            Status set_synaptic_decay_tau_ms( double tau_ms ) noexcept;
            double synaptic_decay_tau_ms() const noexcept;
            Status set_axial_conductance( double g_axial ) noexcept;
            double axial_conductance() const noexcept;
            Status apply_variant_c_synapse_profile() noexcept;

            Status step_fused( const FastStepConfig& cfg,
                               const SensorySpikeBatch& spikes,
                               int retina_y8_dma_fd,
                               int retina_release_fence_fd,
                               FastStepMetrics& out ) noexcept;

            Status pull_dirty_for_sleep( double* canonical_fp64_out, std::size_t count ) const noexcept;
            Status push_consolidated_topology_sync( const double* canonical_fp64_in, std::size_t count ) noexcept;
            Status export_bion_v15( uint64_t generation_id,
                                    uint64_t timestamp_utc_ns,
                                    std::vector<uint8_t>& out_bytes ) const;

            BioBackendKind active_kind() const noexcept;
            const char* name() const noexcept;
            // Invariant telemetry of the most recent step_fused window (PR-VERIFY-1); zeroed before the first step.
            BioInvariantTelemetry last_invariant_telemetry() const noexcept;
            CpuNeonFp64Backend* cpu_backend() noexcept;
            const CpuNeonFp64Backend* cpu_backend() const noexcept;
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            MaliOpenCl3Backend* mali_backend() noexcept;
            const MaliOpenCl3Backend* mali_backend() const noexcept;
#endif

        private:
            const Log* log_;
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            std::variant<CpuNeonFp64Backend, MaliOpenCl3Backend> impl_;
#else
            std::variant<CpuNeonFp64Backend> impl_;
#endif
        };
    }  // namespace BIOCORE_FLAVOUR_NS
    static_assert( sizeof( BioBackend ) < 65536 );
}  // namespace biocore
