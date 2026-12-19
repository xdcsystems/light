// SPDX-License-Identifier: MIT
// externals/biocore/src/hybrid_bridge.cpp
// Zero-copy Tier 0 (256N HH+Ion+GRN) <-> Tier 1 (4K..15K trainable AdEx) hybrid bridge (PR-W1-03).
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#include <CL/cl.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/hybrid_bridge.hpp"
#include "biocore/ocl_kernel_abi.hpp"

namespace biocore
{
    void hybrid_bridge_one_flavour_per_binary() noexcept {}

    namespace
    {
        constexpr std::size_t kBridgeLocalSize = 64u;
        constexpr uint32_t kCpuRingWordsPerSlot = 6u;  // 6 * 64 = 384 bits = 24 * 16-bit tiles

        bool is_power_of_two( const uint32_t v ) noexcept
        {
            return ( v > 0u ) && ( ( v & ( v - 1u ) ) == 0u );
        }

        bool resolve_t1_cadence( const float t1_dt_ms, uint32_t& out_steps_per_t1 ) noexcept
        {
            if ( t1_dt_ms == kAdexDt05Ms )
            {
                out_steps_per_t1 = 1u;
                return true;
            }
            if ( t1_dt_ms == kAdexDt10Ms )
            {
                out_steps_per_t1 = 2u;
                return true;
            }
            return false;
        }

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        std::size_t round_up_wg( const uint32_t count ) noexcept
        {
            const std::size_t n = static_cast<std::size_t>( count );
            const std::size_t rem = n % kBridgeLocalSize;
            return ( rem == 0u ) ? n : ( n + ( kBridgeLocalSize - rem ) );
        }

        bool verify_kernel_args( cl_kernel k, const uint32_t expected_args ) noexcept
        {
            cl_uint num_args = 0u;
            const cl_int err = clGetKernelInfo( k, CL_KERNEL_NUM_ARGS, sizeof( num_args ), &num_args, nullptr );
            return ( err == CL_SUCCESS ) && ( num_args == expected_args );
        }

        template <typename T>
        bool set_arg( void* k_ptr, const cl_uint idx, const T& val ) noexcept
        {
            return clSetKernelArg( static_cast<cl_kernel>( k_ptr ), idx, sizeof( T ), &val ) == CL_SUCCESS;
        }

        bool set_mem_arg( void* k_ptr, const cl_uint idx, void* mem_ptr ) noexcept
        {
            cl_mem m = static_cast<cl_mem>( mem_ptr );
            return clSetKernelArg( static_cast<cl_kernel>( k_ptr ), idx, sizeof( cl_mem ), &m ) == CL_SUCCESS;
        }

        bool retain_mem_into( void* src, void*& dst ) noexcept
        {
            if ( src == nullptr )
            {
                return false;
            }
            if ( clRetainMemObject( static_cast<cl_mem>( src ) ) != CL_SUCCESS )
            {
                return false;
            }
            dst = src;
            return true;
        }

        void release_mem( void*& ptr ) noexcept
        {
            if ( ptr != nullptr )
            {
                clReleaseMemObject( static_cast<cl_mem>( ptr ) );
                ptr = nullptr;
            }
        }

        void release_kernel( void*& ptr ) noexcept
        {
            if ( ptr != nullptr )
            {
                clReleaseKernel( static_cast<cl_kernel>( ptr ) );
                ptr = nullptr;
            }
        }

        bool queue_matches_context_and_in_order( cl_command_queue q, cl_context expected_ctx ) noexcept
        {
            cl_context q_ctx = nullptr;
            cl_command_queue_properties props = 0u;
            const bool info_ok =
                ( clGetCommandQueueInfo( q, CL_QUEUE_CONTEXT, sizeof( void* ), &q_ctx, nullptr ) == CL_SUCCESS ) &&
                ( clGetCommandQueueInfo( q, CL_QUEUE_PROPERTIES, sizeof( props ), &props, nullptr ) == CL_SUCCESS );
            return info_ok && ( q_ctx == expected_ctx ) &&
                   ( ( props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE ) == 0u );
        }

        bool mem_belongs_to_context( cl_mem m, cl_context expected_ctx ) noexcept
        {
            cl_context actual_ctx = nullptr;
            if ( clGetMemObjectInfo( m, CL_MEM_CONTEXT, sizeof( void* ), &actual_ctx, nullptr ) != CL_SUCCESS )
            {
                return false;
            }
            return actual_ctx == expected_ctx;
        }
#endif
    }  // namespace

    inline namespace BIOCORE_FLAVOUR_NS
    {
        HybridBridge::~HybridBridge() noexcept
        {
            reset();
        }

        void HybridBridge::reset() noexcept
        {
            release_ocl();
            mode_ = HybridMode::None;
            initialized_ = false;
            faulted_ = false;
            t0_cpu_ = nullptr;
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            t0_mali_ = nullptr;
#endif
            t1_ = nullptr;
            t1_dt_ms_ = kAdexDt05Ms;
            t0_steps_per_t1_ = 1u;
            t0_ring_depth_ = 0u;
            t0_to_t1_gain_q_ = 0u;
            t1_to_t0_gain_na_ = 0.0f;
            t1_to_t0_max_na_ = 0.0f;
            max_ion_drift_ = kHybridMaxIonDrift;
            t0_init_gen_ = 0uLL;
            t1_init_gen_ = 0uLL;
            t1_n_neurons_ = 0u;
            t0_cpu_ring_ptr_ = nullptr;
            t0_accum_steps_ = 0u;
            t0_accum_ticks_ = 0u;
            t0_window_cursor_ = 0u;
            pending_t1_plasticity_ = false;
            pending_t1_quantize_ = false;
            pending_write_gate_ = false;
            pending_recall_gate_ = false;
            pending_replay_gate_ = false;
            pending_da_sum_ = 0.0;
            pending_plast_da_sum_ = 0.0;
            pending_plast_count_ = 0u;
            last_sat_flag_ = 0u;
            last_ion_drift_max_ = 0.0;
            t1_to_t0_fb_na_.fill( 0.0f );
            merged_cur_.fill( 0.0f );
            merged_idx_.fill( 0u );
            merged_cur_packed_.fill( 0.0f );
        }

        Status HybridBridge::validate_common_init( const HybridBridgeConfig& cfg,
                                                   const uint16_t t0_neurons,
                                                   const uint32_t t0_ring_depth,
                                                   const AdexTier1Backend& t1,
                                                   const AdexBackendKind expected_kind,
                                                   uint32_t& out_steps_per_t1,
                                                   uint32_t& out_gain_q ) const noexcept
        {
            if ( !resolve_t1_cadence( cfg.t1_dt_ms, out_steps_per_t1 ) )
            {
                return make_status( Errc::Invalid, "HybridBridge: t1_dt_ms must be 0.5 or 1.0 ms" );
            }
            const bool gains_ok = std::isfinite( cfg.t0_to_t1_gain_pa ) && ( cfg.t0_to_t1_gain_pa >= 0.0f ) &&
                                  ( cfg.t0_to_t1_gain_pa <= kAdexMaxWeightPa ) &&
                                  std::isfinite( cfg.t1_to_t0_gain_na ) && ( cfg.t1_to_t0_gain_na >= 0.0f ) &&
                                  ( cfg.t1_to_t0_gain_na <= kHybridMaxT1ToT0GainNa ) &&
                                  std::isfinite( cfg.t1_to_t0_max_na ) && ( cfg.t1_to_t0_max_na >= 0.0f ) &&
                                  ( cfg.t1_to_t0_max_na <= kHybridMaxT1ToT0CapNa ) &&
                                  std::isfinite( cfg.max_ion_drift ) && ( cfg.max_ion_drift > 0.0 ) &&
                                  ( cfg.max_ion_drift <= kHybridMaxIonDrift );
            if ( !gains_ok )
            {
                return make_status( Errc::Invalid, "HybridBridge: invalid gain or ion drift threshold" );
            }
            if ( ( t0_neurons != kHybridT0Neurons ) || !is_power_of_two( t0_ring_depth ) )
            {
                return make_status( Errc::Invalid, "HybridBridge: Tier 0 must be 256N with power-of-two delay ring" );
            }
            const bool t1_ok = t1.initialized() && ( t1.kind() == expected_kind ) &&
                               ( t1.n_neurons() >= kHybridMinT1Neurons ) &&
                               ( t1.n_neurons() <= kHybridMaxT1Neurons ) && ( t1.dt_ms() == cfg.t1_dt_ms ) &&
                               ( t1.sat_flag() == 0u );
            if ( !t1_ok )
            {
                return make_status( Errc::Invalid, "HybridBridge: Tier 1 backend mismatch, out of 4K..15K, or faulted" );
            }
            out_gain_q = quantize_adex_weight_det( cfg.t0_to_t1_gain_pa, kAdexMaxWeightPa );
            return Status{};
        }

        Status HybridBridge::init_cpu( const HybridBridgeConfig& cfg,
                                       CpuNeonFp64Backend& t0,
                                       AdexTier1Backend& t1 ) noexcept
        {
            if ( !t0.initialized() || ( t0.delay_ring_data() == nullptr ) )
            {
                return make_status( Errc::Invalid, "HybridBridge::init_cpu: Tier 0 backend not initialized" );
            }
            uint32_t steps_per_t1 = 0u;
            uint32_t gain_q = 0u;
            const Status st = validate_common_init( cfg, t0.active_neurons(), t0.delay_ring_depth(), t1,
                                                    AdexBackendKind::CpuFp32, steps_per_t1, gain_q );
            if ( !st.ok() )
            {
                return st;
            }

            reset();
            mode_ = HybridMode::Cpu;
            t0_cpu_ = &t0;
            t1_ = &t1;
            t1_dt_ms_ = cfg.t1_dt_ms;
            t0_steps_per_t1_ = steps_per_t1;
            t0_ring_depth_ = t0.delay_ring_depth();
            t0_init_gen_ = t0.init_generation();
            t1_init_gen_ = t1.init_generation();
            t1_n_neurons_ = t1.n_neurons();
            t0_cpu_ring_ptr_ = t0.delay_ring_data();
            t0_to_t1_gain_q_ = gain_q;
            t1_to_t0_gain_na_ = cfg.t1_to_t0_gain_na;
            t1_to_t0_max_na_ = cfg.t1_to_t0_max_na;
            max_ion_drift_ = cfg.max_ion_drift;
            initialized_ = true;
            return Status{};
        }

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        Status HybridBridge::retain_mali_handles( void* ctx_ptr,
                                                  void* q_ptr,
                                                  void* t0_ring,
                                                  void* t1_exc,
                                                  void* t1_spk_list,
                                                  void* t1_spk_cnt,
                                                  void* t1_sat ) noexcept
        {
            cl_context ctx = static_cast<cl_context>( ctx_ptr );
            cl_command_queue q = static_cast<cl_command_queue>( q_ptr );
            if ( clRetainContext( ctx ) != CL_SUCCESS )
            {
                return make_status( Errc::Failed, "HybridBridge::init_mali: failed to retain shared context" );
            }
            ocl_.context = ctx;
            if ( clRetainCommandQueue( q ) != CL_SUCCESS )
            {
                return make_status( Errc::Failed, "HybridBridge::init_mali: failed to retain shared queue" );
            }
            ocl_.queue = q;
            const bool mem_ok = retain_mem_into( t0_ring, ocl_.t0_d_ring ) &&
                                retain_mem_into( t1_exc, ocl_.t1_i_exc_q ) &&
                                retain_mem_into( t1_spk_list, ocl_.t1_spike_list ) &&
                                retain_mem_into( t1_spk_cnt, ocl_.t1_spike_count ) &&
                                retain_mem_into( t1_sat, ocl_.t1_sat_flag );
            if ( !mem_ok )
            {
                return make_status( Errc::Failed, "HybridBridge::init_mali: failed to retain resident cl_mem handles" );
            }
            cl_int err = CL_SUCCESS;
            cl_mem fb_buf = clCreateBuffer( ctx, CL_MEM_READ_WRITE, kHybridT0CorticalCount * sizeof( float ), nullptr,
                                            &err );
            if ( ( err != CL_SUCCESS ) || ( fb_buf == nullptr ) )
            {
                return make_status( Errc::NoMemory, "HybridBridge::init_mali: feedback buffer allocation failed" );
            }
            ocl_.b_t0_fb_na = fb_buf;
            return Status{};
        }

        Status HybridBridge::build_mali_kernels( void* prog_ptr,
                                                 const uint32_t ring_depth,
                                                 const uint32_t gain_q,
                                                 const float fb_gain,
                                                 const float fb_max,
                                                 const uint32_t n_t1 ) noexcept
        {
            cl_program prog = static_cast<cl_program>( prog_ptr );
            cl_int err = CL_SUCCESS;
            cl_kernel k_fwd = clCreateKernel( prog, "adex_bridge_t0_to_t1", &err );
            if ( ( err != CL_SUCCESS ) || ( k_fwd == nullptr ) || !verify_kernel_args( k_fwd, kOclAdexBridgeT0ToT1Args ) )
            {
                if ( k_fwd != nullptr )
                {
                    clReleaseKernel( k_fwd );
                }
                return make_status( Errc::Invalid, "HybridBridge::init_mali: adex_bridge_t0_to_t1 kernel ABI mismatch" );
            }
            ocl_.k_t0_to_t1 = k_fwd;

            cl_kernel k_bwd = clCreateKernel( prog, "adex_bridge_t1_to_t0", &err );
            if ( ( err != CL_SUCCESS ) || ( k_bwd == nullptr ) || !verify_kernel_args( k_bwd, kOclAdexBridgeT1ToT0Args ) )
            {
                if ( k_bwd != nullptr )
                {
                    clReleaseKernel( k_bwd );
                }
                return make_status( Errc::Invalid, "HybridBridge::init_mali: adex_bridge_t1_to_t0 kernel ABI mismatch" );
            }
            ocl_.k_t1_to_t0 = k_bwd;

            const bool args_ok = set_mem_arg( k_fwd, 0u, ocl_.t0_d_ring ) &&
                                 set_mem_arg( k_fwd, 1u, ocl_.t1_i_exc_q ) &&
                                 set_mem_arg( k_fwd, 2u, ocl_.t1_sat_flag ) && set_arg( k_fwd, 5u, ring_depth ) &&
                                 set_arg( k_fwd, 6u, gain_q ) && set_arg( k_fwd, 7u, n_t1 ) &&
                                 set_mem_arg( k_bwd, 0u, ocl_.t1_spike_list ) &&
                                 set_mem_arg( k_bwd, 1u, ocl_.t1_spike_count ) &&
                                 set_mem_arg( k_bwd, 2u, ocl_.b_t0_fb_na ) && set_arg( k_bwd, 3u, fb_gain ) &&
                                 set_arg( k_bwd, 4u, fb_max ) && set_arg( k_bwd, 5u, n_t1 );
            if ( !args_ok )
            {
                return make_status( Errc::Failed, "HybridBridge::init_mali: clSetKernelArg failed" );
            }
            return Status{};
        }

        Status HybridBridge::init_mali( const HybridBridgeConfig& cfg,
                                        MaliOpenCl3Backend& t0,
                                        AdexTier1Backend& t1 ) noexcept
        {
            if ( !t0.initialized() )
            {
                return make_status( Errc::Invalid, "HybridBridge::init_mali: Tier 0 backend not initialized" );
            }
            const MaliOclSharedContext t0_ocl = t0.shared_ocl_context();
            const AdexOclResidentBuffers t1_ocl = t1.ocl_resident_buffers();
            uint32_t steps_per_t1 = 0u;
            uint32_t gain_q = 0u;
            const Status st = validate_common_init( cfg, t0.active_neurons(), t0_ocl.delay_ring_depth, t1,
                                                    AdexBackendKind::MaliOpenCl3, steps_per_t1, gain_q );
            if ( !st.ok() )
            {
                return st;
            }
            const bool handles_ok = ( t0_ocl.context != nullptr ) && ( t0_ocl.queue != nullptr ) &&
                                    ( t1_ocl.context == t0_ocl.context ) && ( t1_ocl.queue == t0_ocl.queue ) &&
                                    ( t0_ocl.buf_d_ring != nullptr ) && ( t1_ocl.program != nullptr ) &&
                                    ( t1_ocl.b_i_exc_q != nullptr ) && ( t1_ocl.b_spike_list != nullptr ) &&
                                    ( t1_ocl.b_spike_count != nullptr ) && ( t1_ocl.b_sat_flag != nullptr );
            cl_context shared_ctx = static_cast<cl_context>( t0_ocl.context );
            const bool mems_ok =
                handles_ok && queue_matches_context_and_in_order( static_cast<cl_command_queue>( t0_ocl.queue ), shared_ctx ) &&
                mem_belongs_to_context( static_cast<cl_mem>( t0_ocl.buf_d_ring ), shared_ctx ) &&
                mem_belongs_to_context( static_cast<cl_mem>( t1_ocl.b_i_exc_q ), shared_ctx ) &&
                mem_belongs_to_context( static_cast<cl_mem>( t1_ocl.b_spike_list ), shared_ctx ) &&
                mem_belongs_to_context( static_cast<cl_mem>( t1_ocl.b_spike_count ), shared_ctx ) &&
                mem_belongs_to_context( static_cast<cl_mem>( t1_ocl.b_sat_flag ), shared_ctx );
            if ( !mems_ok )
            {
                return make_status( Errc::Invalid, "HybridBridge::init_mali: invalid or non-shared OpenCL handles" );
            }

            HybridBridge staged;
            const Status ret_st = staged.retain_mali_handles( t0_ocl.context, t0_ocl.queue, t0_ocl.buf_d_ring,
                                                              t1_ocl.b_i_exc_q, t1_ocl.b_spike_list,
                                                              t1_ocl.b_spike_count, t1_ocl.b_sat_flag );
            if ( !ret_st.ok() )
            {
                return ret_st;
            }
            const Status kern_st = staged.build_mali_kernels( t1_ocl.program, t0_ocl.delay_ring_depth, gain_q,
                                                              cfg.t1_to_t0_gain_na, cfg.t1_to_t0_max_na,
                                                              t1.n_neurons() );
            if ( !kern_st.ok() )
            {
                return kern_st;
            }

            reset();
            std::swap( ocl_, staged.ocl_ );
            mode_ = HybridMode::MaliOpenCl3;
            t0_mali_ = &t0;
            t1_ = &t1;
            t1_dt_ms_ = cfg.t1_dt_ms;
            t0_steps_per_t1_ = steps_per_t1;
            t0_ring_depth_ = t0_ocl.delay_ring_depth;
            t0_init_gen_ = t0.init_generation();
            t1_init_gen_ = t1.init_generation();
            t1_n_neurons_ = t1.n_neurons();
            t0_to_t1_gain_q_ = gain_q;
            t1_to_t0_gain_na_ = cfg.t1_to_t0_gain_na;
            t1_to_t0_max_na_ = cfg.t1_to_t0_max_na;
            max_ion_drift_ = cfg.max_ion_drift;
            initialized_ = true;
            return Status{};
        }
#endif

        Status HybridBridge::verify_bindings() const noexcept
        {
            const bool t1_ok = ( t1_ != nullptr ) && t1_->initialized() &&
                               ( t1_->init_generation() == t1_init_gen_ ) && ( t1_->n_neurons() == t1_n_neurons_ ) &&
                               ( t1_->dt_ms() == t1_dt_ms_ );
            if ( !t1_ok )
            {
                return make_status( Errc::Failed, "HybridBridge: Tier 1 backend was reset or re-initialized" );
            }
            if ( mode_ == HybridMode::Cpu )
            {
                const bool t0_ok = ( t0_cpu_ != nullptr ) && t0_cpu_->initialized() &&
                                   ( t0_cpu_->init_generation() == t0_init_gen_ ) &&
                                   ( t0_cpu_->active_neurons() == kHybridT0Neurons ) &&
                                   ( t0_cpu_->delay_ring_depth() == t0_ring_depth_ ) &&
                                   ( t0_cpu_->delay_ring_data() == t0_cpu_ring_ptr_ );
                return t0_ok ? Status{}
                             : make_status( Errc::Failed, "HybridBridge: CPU Tier 0 backend was reset or re-initialized" );
            }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            if ( mode_ == HybridMode::MaliOpenCl3 )
            {
                const bool t0_live = ( t0_mali_ != nullptr ) && t0_mali_->initialized() &&
                                     ( t0_mali_->init_generation() == t0_init_gen_ ) &&
                                     ( t0_mali_->active_neurons() == kHybridT0Neurons );
                if ( !t0_live )
                {
                    return make_status( Errc::Failed, "HybridBridge: Mali Tier 0 backend was reset or re-initialized" );
                }
                const MaliOclSharedContext t0_ocl = t0_mali_->shared_ocl_context();
                const AdexOclResidentBuffers t1_ocl = t1_->ocl_resident_buffers();
                const bool handles_match =
                    ( t0_ocl.context == ocl_.context ) && ( t0_ocl.queue == ocl_.queue ) &&
                    ( t0_ocl.buf_d_ring == ocl_.t0_d_ring ) && ( t0_ocl.delay_ring_depth == t0_ring_depth_ ) &&
                    ( t1_ocl.context == ocl_.context ) && ( t1_ocl.queue == ocl_.queue ) &&
                    ( t1_ocl.b_i_exc_q == ocl_.t1_i_exc_q ) && ( t1_ocl.b_spike_list == ocl_.t1_spike_list ) &&
                    ( t1_ocl.b_spike_count == ocl_.t1_spike_count ) && ( t1_ocl.b_sat_flag == ocl_.t1_sat_flag );
                return handles_match
                           ? Status{}
                           : make_status( Errc::Failed, "HybridBridge: OpenCL handles diverged after re-init" );
            }
#endif
            return make_status( Errc::Failed, "HybridBridge: invalid bridge mode" );
        }

        Status HybridBridge::validate_step_cfg( const HybridStepConfig& step_cfg,
                                                const SensorySpikeBatch& spikes ) const noexcept
        {
            const Status base_st = validate_step_inputs( step_cfg.t0_cfg, spikes, kHybridT0Neurons );
            if ( !base_st.ok() )
            {
                return base_st;
            }
            if ( !std::isfinite( step_cfg.t0_cfg.da_delta ) )
            {
                return make_status( Errc::Invalid, "HybridBridge::step: non-finite da_delta" );
            }
            const double t0_step_ms = step_cfg.t0_cfg.dt_ms * static_cast<double>( step_cfg.t0_cfg.fused_k );
            if ( !std::isfinite( t0_step_ms ) || ( std::fabs( t0_step_ms - kHybridT0StepMs ) > kHybridT0StepTolMs ) )
            {
                return make_status( Errc::Invalid, "HybridBridge::step: Tier 0 fused step duration must be 0.5 ms" );
            }
            if ( step_cfg.t0_cfg.fused_k > ( t0_ring_depth_ - t0_accum_ticks_ ) )
            {
                return make_status( Errc::Invalid, "HybridBridge::step: Tier 0 window exceeds delay ring depth" );
            }
            return Status{};
        }

        Status HybridBridge::merge_t0_inputs( const SensorySpikeBatch& spikes, SensorySpikeBatch& out_batch ) noexcept
        {
            merged_cur_.fill( 0.0f );
            for ( std::size_t n = 0u; n < kHybridT0CorticalCount; ++n )
            {
                merged_cur_[n] = t1_to_t0_fb_na_[n];
            }
            for ( std::size_t i = 0u; i < spikes.neuron_count; ++i )
            {
                const uint16_t idx = spikes.neuron_indices[i];
                const float cur = spikes.input_currents_na[i];
                merged_cur_[idx] += cur;
                if ( !std::isfinite( merged_cur_[idx] ) )
                {
                    return make_status( Errc::Invalid, "HybridBridge::step: merged Tier 0 input current overflow" );
                }
            }
            std::size_t packed = 0u;
            for ( uint16_t n = 0u; n < kHybridT0Neurons; ++n )
            {
                if ( merged_cur_[n] != 0.0f )
                {
                    merged_idx_[packed] = n;
                    merged_cur_packed_[packed] = merged_cur_[n];
                    ++packed;
                }
            }
            out_batch.neuron_indices = ( packed > 0u ) ? merged_idx_.data() : nullptr;
            out_batch.neuron_count = packed;
            out_batch.input_currents_na = ( packed > 0u ) ? merged_cur_packed_.data() : nullptr;
            out_batch.current_count = packed;
            return Status{};
        }

        Status HybridBridge::run_t0_step( const FastStepConfig& t0_cfg,
                                          const SensorySpikeBatch& merged,
                                          const int retina_y8_dma_fd,
                                          const int retina_release_fence_fd,
                                          uint32_t& out_cursor_before,
                                          FastStepMetrics& out_t0 ) noexcept
        {
            if ( mode_ == HybridMode::Cpu )
            {
                out_cursor_before = t0_cpu_->delay_ring_cursor();
                return t0_cpu_->step_fused( t0_cfg, merged, retina_y8_dma_fd, retina_release_fence_fd, out_t0 );
            }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            if ( mode_ == HybridMode::MaliOpenCl3 )
            {
                out_cursor_before = t0_mali_->delay_ring_cursor();
                return t0_mali_->step_fused( t0_cfg, merged, retina_y8_dma_fd, retina_release_fence_fd, out_t0 );
            }
#endif
            return make_status( Errc::Failed, "HybridBridge: invalid mode" );
        }

        void HybridBridge::latch_t1_window_inputs( const HybridStepConfig& step_cfg, const uint32_t cursor_before ) noexcept
        {
            if ( t0_accum_steps_ == 0u )
            {
                t0_window_cursor_ = cursor_before;
            }
            t0_accum_ticks_ += step_cfg.t0_cfg.fused_k;
            ++t0_accum_steps_;
            pending_write_gate_ = pending_write_gate_ || step_cfg.write_gate;
            pending_recall_gate_ = pending_recall_gate_ || step_cfg.recall_gate;
            pending_replay_gate_ = pending_replay_gate_ || step_cfg.replay_gate;
            pending_da_sum_ += static_cast<double>( step_cfg.t0_cfg.da_delta );
            if ( step_cfg.run_t1_plasticity || step_cfg.force_t1_quantize )
            {
                pending_plast_da_sum_ += static_cast<double>( step_cfg.t0_cfg.da_delta );
                ++pending_plast_count_;
            }
            pending_t1_plasticity_ = pending_t1_plasticity_ || step_cfg.run_t1_plasticity;
            pending_t1_quantize_ = pending_t1_quantize_ || step_cfg.force_t1_quantize;
        }

        Status HybridBridge::advance_t1_window( const uint32_t window_cursor,
                                                const uint32_t window_ticks,
                                                HybridStepMetrics& next_metrics ) noexcept
        {
            const bool run_plast = pending_t1_plasticity_;
            const bool force_q = pending_t1_quantize_;
            const bool write_g = pending_write_gate_;
            const bool recall_g = pending_recall_gate_;
            const bool replay_g = pending_replay_gate_;
            const double da_mean = ( pending_plast_count_ > 0u )
                                       ? ( pending_plast_da_sum_ / static_cast<double>( pending_plast_count_ ) )
                                       : ( pending_da_sum_ / static_cast<double>( t0_accum_steps_ ) );
            const float da_raw = static_cast<float>( da_mean );
            t0_accum_steps_ = 0u;
            t0_accum_ticks_ = 0u;
            pending_t1_plasticity_ = false;
            pending_t1_quantize_ = false;
            pending_write_gate_ = false;
            pending_recall_gate_ = false;
            pending_replay_gate_ = false;
            pending_da_sum_ = 0.0;
            pending_plast_da_sum_ = 0.0;
            pending_plast_count_ = 0u;

            const Status fwd_st = bridge_t0_to_t1( window_cursor, window_ticks );
            if ( !fwd_st.ok() )
            {
                faulted_ = true;
                return fwd_st;
            }

            AdexTier1StepConfig t1_cfg {};
            t1_cfg.da_delta = std::clamp( da_raw, -kAdexDaClamp, kAdexDaClamp );
            t1_cfg.write_gate = write_g;
            t1_cfg.recall_gate = recall_g;
            t1_cfg.replay_gate = replay_g;
            t1_cfg.run_plasticity = run_plast;
            t1_cfg.force_quantize = force_q;

            AdexTier1StepMetrics t1_m {};
            const Status t1_st = t1_->step( t1_cfg, t1_m );
            if ( !t1_st.ok() || ( t1_m.sat_flag != 0u ) )
            {
                faulted_ = true;
                last_sat_flag_ = t1_m.sat_flag;
                return !t1_st.ok() ? t1_st : make_status( Errc::Failed, "HybridBridge: Tier 1 sat_flag != 0 (fail-closed)" );
            }
            last_sat_flag_ = 0u;

            const Status bwd_st = bridge_t1_to_t0();
            if ( !bwd_st.ok() )
            {
                faulted_ = true;
                return bwd_st;
            }
            next_metrics.t1 = t1_m;
            next_metrics.t1_stepped = true;
            next_metrics.t0_ticks_bridged = window_ticks;
            return Status{};
        }

        Status HybridBridge::step( const HybridStepConfig& step_cfg,
                                   const SensorySpikeBatch& spikes,
                                   const int retina_y8_dma_fd,
                                   const int retina_release_fence_fd,
                                   HybridStepMetrics& out_metrics ) noexcept
        {
            if ( !initialized_ || faulted_ )
            {
                return make_status( Errc::Failed, "HybridBridge::step: uninitialized or fault-latched" );
            }
            const Status bind_st = verify_bindings();
            if ( !bind_st.ok() )
            {
                faulted_ = true;
                return bind_st;
            }
            const Status v_st = validate_step_cfg( step_cfg, spikes );
            if ( !v_st.ok() )
            {
                return v_st;
            }
            SensorySpikeBatch merged {};
            const Status m_st = merge_t0_inputs( spikes, merged );
            if ( !m_st.ok() )
            {
                return m_st;
            }

            uint32_t cursor_before = 0u;
            FastStepMetrics t0_m {};
            const Status t0_st =
                run_t0_step( step_cfg.t0_cfg, merged, retina_y8_dma_fd, retina_release_fence_fd, cursor_before, t0_m );
            const bool physics_bad = ( t0_m.nan_inf_detected != 0u ) || !( t0_m.ion_drift_max <= max_ion_drift_ );
            if ( !t0_st.ok() && !physics_bad && ( t0_st.code() == Errc::Invalid ) )
            {
                return t0_st;
            }
            if ( !t0_st.ok() || physics_bad )
            {
                faulted_ = true;
                if ( physics_bad )
                {
                    last_ion_drift_max_ = t0_m.ion_drift_max;
                }
                return make_status( Errc::Failed, "HybridBridge: Tier 0 fault or ion drift > threshold (fail-closed)" );
            }
            last_ion_drift_max_ = t0_m.ion_drift_max;

            latch_t1_window_inputs( step_cfg, cursor_before );

            HybridStepMetrics next_metrics {};
            next_metrics.t0 = t0_m;
            if ( t0_accum_steps_ >= t0_steps_per_t1_ )
            {
                const Status t1_win_st = advance_t1_window( t0_window_cursor_, t0_accum_ticks_, next_metrics );
                if ( !t1_win_st.ok() )
                {
                    return t1_win_st;
                }
            }
            out_metrics = next_metrics;
            return Status{};
        }

        Status HybridBridge::bridge_t0_to_t1( const uint32_t base_cursor, const uint32_t tick_count ) noexcept
        {
            if ( mode_ == HybridMode::Cpu )
            {
                return bridge_t0_to_t1_cpu( base_cursor, tick_count );
            }
            return bridge_t0_to_t1_ocl( base_cursor, tick_count );
        }

        Status HybridBridge::bridge_t1_to_t0() noexcept
        {
            if ( mode_ == HybridMode::Cpu )
            {
                bridge_t1_to_t0_cpu();
                return Status{};
            }
            return bridge_t1_to_t0_ocl();
        }

        Status HybridBridge::bridge_t0_to_t1_cpu( const uint32_t base_cursor, const uint32_t tick_count ) noexcept
        {
            if ( ( t0_to_t1_gain_q_ == 0u ) || ( tick_count == 0u ) )
            {
                return Status{};
            }
            const uint64_t* const d_ring = t0_cpu_->delay_ring_data();
            if ( d_ring == nullptr )
            {
                return make_status( Errc::Failed, "HybridBridge: Tier 0 delay ring unavailable" );
            }
            const uint32_t ring_mask = t0_ring_depth_ - 1u;
            std::array<uint32_t, kHybridT0CorticalCount> t0_spk {};
            for ( uint32_t t = 0u; t < tick_count; ++t )
            {
                const uint32_t slot = ( base_cursor + t ) & ring_mask;
                const uint64_t* const slot_words = d_ring + ( static_cast<std::size_t>( slot ) * kCpuRingWordsPerSlot );
                for ( uint32_t n = 0u; n < kHybridT0CorticalCount; ++n )
                {
                    const uint64_t bit = ( slot_words[n >> 6u] >> ( n & 63u ) ) & 1uLL;
                    t0_spk[n] += static_cast<uint32_t>( bit );
                }
            }
            const uint32_t n_t1 = t1_->n_neurons();
            for ( uint32_t idx = 0u; idx < n_t1; ++idx )
            {
                const uint32_t spk = t0_spk[idx % kHybridT0CorticalCount];
                if ( spk == 0u )
                {
                    continue;
                }
                const uint64_t delta_u64 = static_cast<uint64_t>( spk ) * static_cast<uint64_t>( t0_to_t1_gain_q_ );
                const Status inj_st = t1_->inject_cpu_exc_current_q( idx, delta_u64 );
                if ( !inj_st.ok() )
                {
                    return inj_st;
                }
            }
            return Status{};
        }

        void HybridBridge::bridge_t1_to_t0_cpu() noexcept
        {
            std::array<uint32_t, kHybridT0CorticalCount> counts {};
            const uint32_t* const spk_list = t1_->cpu_spike_list();
            const uint32_t n_t1 = t1_->n_neurons();
            const uint32_t cnt = std::min( t1_->last_spike_count(), n_t1 );
            if ( spk_list != nullptr )
            {
                for ( uint32_t i = 0u; i < cnt; ++i )
                {
                    const uint32_t id = spk_list[i];
                    if ( id < n_t1 )
                    {
                        ++counts[id % kHybridT0CorticalCount];
                    }
                }
            }
            for ( std::size_t n = 0u; n < kHybridT0CorticalCount; ++n )
            {
                const float cur = static_cast<float>( counts[n] ) * t1_to_t0_gain_na_;
                t1_to_t0_fb_na_[n] = std::fmin( cur, t1_to_t0_max_na_ );
            }
        }

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        Status HybridBridge::bridge_t0_to_t1_ocl( const uint32_t base_cursor, const uint32_t tick_count ) noexcept
        {
            if ( ( t0_to_t1_gain_q_ == 0u ) || ( tick_count == 0u ) )
            {
                return Status{};
            }
            cl_command_queue q = static_cast<cl_command_queue>( ocl_.queue );
            const std::size_t gws = round_up_wg( t1_->n_neurons() );
            if ( !set_arg( ocl_.k_t0_to_t1, 3u, base_cursor ) || !set_arg( ocl_.k_t0_to_t1, 4u, tick_count ) ||
                 ( clEnqueueNDRangeKernel( q, static_cast<cl_kernel>( ocl_.k_t0_to_t1 ), 1u, nullptr, &gws,
                                           &kBridgeLocalSize, 0u, nullptr, nullptr ) != CL_SUCCESS ) )
            {
                clFinish( q );
                return make_status( Errc::Failed, "HybridBridge: adex_bridge_t0_to_t1 enqueue failed" );
            }
            return Status{};
        }

        Status HybridBridge::bridge_t1_to_t0_ocl() noexcept
        {
            cl_command_queue q = static_cast<cl_command_queue>( ocl_.queue );
            const std::size_t gws = kBridgeLocalSize;
            std::array<float, kHybridT0CorticalCount> tmp_fb {};
            if ( ( clEnqueueNDRangeKernel( q, static_cast<cl_kernel>( ocl_.k_t1_to_t0 ), 1u, nullptr, &gws,
                                           &kBridgeLocalSize, 0u, nullptr, nullptr ) != CL_SUCCESS ) ||
                 ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_t0_fb_na ), CL_TRUE, 0u,
                                        tmp_fb.size() * sizeof( float ), tmp_fb.data(), 0u, nullptr, nullptr ) !=
                   CL_SUCCESS ) )
            {
                clFinish( q );
                return make_status( Errc::Failed, "HybridBridge: adex_bridge_t1_to_t0 enqueue/readback failed" );
            }
            for ( const float v : tmp_fb )
            {
                if ( !std::isfinite( v ) || ( v < 0.0f ) || ( v > t1_to_t0_max_na_ ) )
                {
                    return make_status( Errc::Failed, "HybridBridge: non-finite or out-of-range GPU feedback" );
                }
            }
            t1_to_t0_fb_na_ = tmp_fb;
            return Status{};
        }

        void HybridBridge::release_ocl() noexcept
        {
            release_kernel( ocl_.k_t1_to_t0 );
            release_kernel( ocl_.k_t0_to_t1 );
            release_mem( ocl_.b_t0_fb_na );
            release_mem( ocl_.t1_sat_flag );
            release_mem( ocl_.t1_spike_count );
            release_mem( ocl_.t1_spike_list );
            release_mem( ocl_.t1_i_exc_q );
            release_mem( ocl_.t0_d_ring );
            if ( ocl_.queue != nullptr )
            {
                clReleaseCommandQueue( static_cast<cl_command_queue>( ocl_.queue ) );
                ocl_.queue = nullptr;
            }
            if ( ocl_.context != nullptr )
            {
                clReleaseContext( static_cast<cl_context>( ocl_.context ) );
                ocl_.context = nullptr;
            }
        }
#else
        Status HybridBridge::bridge_t0_to_t1_ocl( const uint32_t /*base_cursor*/, const uint32_t /*tick_count*/ ) noexcept
        {
            return make_status( Errc::Failed, "HybridBridge: OpenCL unavailable in CPU build" );
        }

        Status HybridBridge::bridge_t1_to_t0_ocl() noexcept
        {
            return make_status( Errc::Failed, "HybridBridge: OpenCL unavailable in CPU build" );
        }

        void HybridBridge::release_ocl() noexcept
        {
            ocl_ = OclBridgeHandles {};
        }
#endif
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
