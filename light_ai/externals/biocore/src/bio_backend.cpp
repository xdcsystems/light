// SPDX-License-Identifier: MIT
// externals/biocore/src/bio_backend.cpp
// Static-dispatch BioBackend implementation (strictly std::get_if, zero std::visit, zero virtual).

#include <cstddef>
#include <utility>
#include <variant>

#include "biocore/bio_backend.hpp"

namespace biocore
{
    void bio_backend_one_flavour_per_binary() noexcept {}

    BioBackend::BioBackend( const Log& log, const BioBackendKind initial_kind )
      : log_( &log )
      , impl_( std::in_place_type<CpuNeonFp64Backend> )
    {
        if ( initial_kind == BioBackendKind::MaliOpenCl3 )
        {
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            impl_.emplace<MaliOpenCl3Backend>();
#else
            log_->info() << "biocore: MaliOpenCl3 requested in CPU-only target, using CpuNeonFp64";
#endif
        }
    }

    Status BioBackend::select_backend( const BioBackendKind kind )
    {
        if ( kind == active_kind() )
        {
            return {};
        }
        const CpuNeonFp64Backend* const live = cpu_backend();
        if ( live != nullptr && live->holds_production_state() )
        {
            return make_status( Errc::Busy, "biocore refusing to discard live production connectome; checkpoint first" );
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        const MaliOpenCl3Backend* const live_gpu = mali_backend();
        if ( live_gpu != nullptr && live_gpu->holds_production_state() )
        {
            return make_status( Errc::Busy, "biocore refusing to discard live GPU production connectome; checkpoint first" );
        }
#endif
        if ( kind == BioBackendKind::CpuNeonFp64 )
        {
            impl_.emplace<CpuNeonFp64Backend>();
            return {};
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( kind == BioBackendKind::MaliOpenCl3 )
        {
            impl_.emplace<MaliOpenCl3Backend>();
            return {};
        }
#endif
        if ( log_ != nullptr )
        {
            log_->info() << "biocore: OpenCL backend disabled in CPU-only target";
        }
        return make_status( Errc::Unsupported, "biocore requested backend not compiled in this target" );
    }

    Status BioBackend::init( const BioBackendInitConfig& cfg )
    {
        if ( auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->init( cfg );
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->init( cfg );
        }
#endif
        return make_status( Errc::Failed, "biocore invalid backend variant state" );
    }

    Status BioBackend::run_canary() noexcept
    {
        if ( auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->run_canary();
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->run_canary();
        }
#endif
        return make_status( Errc::Failed, "biocore invalid backend variant state" );
    }

    Status BioBackend::set_synaptic_decay_tau_ms( const double tau_ms ) noexcept
    {
        if ( auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->set_synaptic_decay_tau_ms( tau_ms );
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->set_synaptic_decay_tau_ms( tau_ms );
        }
#endif
        return make_status( Errc::Failed, "biocore invalid backend variant state" );
    }

    double BioBackend::synaptic_decay_tau_ms() const noexcept
    {
        if ( const auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->synaptic_decay_tau_ms();
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( const auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->synaptic_decay_tau_ms();
        }
#endif
        return kDefaultTauSynMs;
    }

    Status BioBackend::set_axial_conductance( const double g_axial ) noexcept
    {
        if ( auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->set_axial_conductance( g_axial );
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->set_axial_conductance( g_axial );
        }
#endif
        return make_status( Errc::Failed, "biocore invalid backend variant state" );
    }

    double BioBackend::axial_conductance() const noexcept
    {
        if ( const auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->axial_conductance();
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( const auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->axial_conductance();
        }
#endif
        return kDefaultAxialConductance;
    }

    Status BioBackend::apply_variant_c_synapse_profile() noexcept
    {
        if ( auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->apply_variant_c_synapse_profile();
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->apply_variant_c_synapse_profile();
        }
#endif
        return make_status( Errc::Failed, "biocore invalid backend variant state" );
    }

    Status BioBackend::step_fused( const FastStepConfig& cfg,
                                   const SensorySpikeBatch& spikes,
                                   const int retina_y8_dma_fd,
                                   const int retina_release_fence_fd,
                                   FastStepMetrics& out ) noexcept
    {
        if ( auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->step_fused( cfg, spikes, retina_y8_dma_fd, retina_release_fence_fd, out );
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->step_fused( cfg, spikes, retina_y8_dma_fd, retina_release_fence_fd, out );
        }
#endif
        return make_status( Errc::Failed, "biocore invalid backend variant state" );
    }

    Status BioBackend::pull_dirty_for_sleep( double* const canonical_fp64_out, const std::size_t count ) const noexcept
    {
        if ( const auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->pull_dirty_for_sleep( canonical_fp64_out, count );
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( const auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->pull_dirty_for_sleep( canonical_fp64_out, count );
        }
#endif
        return make_status( Errc::Failed, "biocore invalid backend variant state" );
    }

    Status BioBackend::push_consolidated_topology_sync( const double* const canonical_fp64_in,
                                                        const std::size_t count ) noexcept
    {
        if ( auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->push_consolidated_topology_sync( canonical_fp64_in, count );
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->push_consolidated_topology_sync( canonical_fp64_in, count );
        }
#endif
        return make_status( Errc::Failed, "biocore invalid backend variant state" );
    }

    Status BioBackend::export_bion_v15( const uint64_t generation_id,
                                        const uint64_t timestamp_utc_ns,
                                        std::vector<uint8_t>& out_bytes ) const
    {
        if ( const auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->export_bion_v15( generation_id, timestamp_utc_ns, out_bytes );
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( const auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->export_bion_v15( generation_id, timestamp_utc_ns, out_bytes );
        }
#endif
        return make_status( Errc::Failed, "biocore invalid backend variant state" );
    }

    BioInvariantTelemetry BioBackend::last_invariant_telemetry() const noexcept
    {
        if ( const auto* const cpu = std::get_if<CpuNeonFp64Backend>( &impl_ ) )
        {
            return cpu->last_invariant_telemetry();
        }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        if ( const auto* const gpu = std::get_if<MaliOpenCl3Backend>( &impl_ ) )
        {
            return gpu->last_invariant_telemetry();
        }
#endif
        return faulted_invariant_telemetry();
    }

    BioBackendKind BioBackend::active_kind() const noexcept
    {
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        return std::holds_alternative<MaliOpenCl3Backend>( impl_ ) ? BioBackendKind::MaliOpenCl3 : BioBackendKind::CpuNeonFp64;
#else
        return BioBackendKind::CpuNeonFp64;
#endif
    }

    const char* BioBackend::name() const noexcept
    {
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        return std::holds_alternative<MaliOpenCl3Backend>( impl_ ) ? "MaliOpenCl3" : "CpuNeonFp64";
#else
        return "CpuNeonFp64";
#endif
    }

    CpuNeonFp64Backend* BioBackend::cpu_backend() noexcept
    {
        return std::get_if<CpuNeonFp64Backend>( &impl_ );
    }

    const CpuNeonFp64Backend* BioBackend::cpu_backend() const noexcept
    {
        return std::get_if<CpuNeonFp64Backend>( &impl_ );
    }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )

    MaliOpenCl3Backend* BioBackend::mali_backend() noexcept
    {
        return std::get_if<MaliOpenCl3Backend>( &impl_ );
    }

    const MaliOpenCl3Backend* BioBackend::mali_backend() const noexcept
    {
        return std::get_if<MaliOpenCl3Backend>( &impl_ );
    }
#endif
}  // namespace biocore
