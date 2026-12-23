// SPDX-License-Identifier: MIT
// externals/biocore/src/hybrid_bridge.cpp
// Zero-copy Tier 0 (256N HH+Ion+GRN) <-> Tier 1 (4K..15K AdEx or 300K modular cortex) hybrid bridge
// (PR-W1-03, upgraded to 300K modular slab in PR-W7-03).
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#include <CL/cl.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/hybrid_bridge.hpp"
#include "biocore/ocl_helpers.hpp"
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
            AdexDtConstants dtc {};
            if ( !resolve_adex_dt_constants( t1_dt_ms, dtc ) )
            {
                return false;
            }
            out_steps_per_t1 = dtc.t0_steps_per_t1;
            return true;
        }

        void accumulate_t0_cortical_spikes( const uint64_t* const d_ring,
                                            const uint32_t ring_depth,
                                            const uint32_t base_cursor,
                                            const uint32_t tick_count,
                                            std::array<uint32_t, kHybridT0CorticalCount>& out_spk ) noexcept
        {
            out_spk.fill( 0u );
            const uint32_t ring_mask = ring_depth - 1u;
            for ( uint32_t t = 0u; t < tick_count; ++t )
            {
                const uint32_t slot = ( base_cursor + t ) & ring_mask;
                const uint64_t* const slot_words = d_ring + ( static_cast<std::size_t>( slot ) * kCpuRingWordsPerSlot );
                for ( uint32_t n = 0u; n < kHybridT0CorticalCount; ++n )
                {
                    const uint64_t bit = ( slot_words[n >> 6u] >> ( n & 63u ) ) & 1uLL;
                    out_spk[n] += static_cast<uint32_t>( bit );
                }
            }
        }

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        std::size_t round_up_wg( const uint32_t count ) noexcept
        {
            return biocore::ocl::round_up_wg( static_cast<std::size_t>( count ), kBridgeLocalSize );
        }

        using biocore::ocl::release_kernel;
        using biocore::ocl::release_mem;
        using biocore::ocl::set_arg;
        using biocore::ocl::set_mem_arg;
        using biocore::ocl::verify_kernel_args;

        bool retain_mem_into( void* const src, void*& dst ) noexcept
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

        bool program_belongs_to_context( cl_program p, cl_context expected_ctx ) noexcept
        {
            cl_context actual_ctx = nullptr;
            if ( clGetProgramInfo( p, CL_PROGRAM_CONTEXT, sizeof( void* ), &actual_ctx, nullptr ) != CL_SUCCESS )
            {
                return false;
            }
            return actual_ctx == expected_ctx;
        }

        bool mem_has_min_size( cl_mem m, const std::size_t min_bytes ) noexcept
        {
            std::size_t actual_bytes = 0u;
            if ( clGetMemObjectInfo( m, CL_MEM_SIZE, sizeof( actual_bytes ), &actual_bytes, nullptr ) != CL_SUCCESS )
            {
                return false;
            }
            return actual_bytes >= min_bytes;
        }

        bool handles_all_distinct_5( void* const h0,
                                     void* const h1,
                                     void* const h2,
                                     void* const h3,
                                     void* const h4 ) noexcept
        {
            const std::array<void*, 5> arr = { h0, h1, h2, h3, h4 };
            for ( std::size_t i = 0u; i < arr.size(); ++i )
            {
                for ( std::size_t j = i + 1u; j < arr.size(); ++j )
                {
                    if ( arr[i] == arr[j] )
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        bool validate_mali_modular_slab( const MaliOclSharedContext& t0_ocl,
                                         const ModularOclSlabBuffers& slab,
                                         const ModularSlabDescriptor& desc,
                                         const float expected_dt_ms ) noexcept
        {
            const bool meta_ok = ( slab.total_neurons == desc.total_neurons ) && ( slab.dt_ms == expected_dt_ms ) &&
                                 ( slab.step_fn != nullptr );
            const bool handles_ok = meta_ok && ( t0_ocl.context != nullptr ) && ( t0_ocl.queue != nullptr ) &&
                                    ( slab.context == t0_ocl.context ) && ( slab.queue == t0_ocl.queue ) &&
                                    ( t0_ocl.buf_d_ring != nullptr ) && ( slab.program != nullptr ) &&
                                    ( slab.b_i_exc_q != nullptr ) && ( slab.b_spike_list != nullptr ) &&
                                    ( slab.b_spike_count != nullptr ) && ( slab.b_sat_flag != nullptr ) &&
                                    handles_all_distinct_5( t0_ocl.buf_d_ring, slab.b_i_exc_q, slab.b_spike_list,
                                                            slab.b_spike_count, slab.b_sat_flag );
            if ( !handles_ok )
            {
                return false;
            }
            cl_context shared_ctx = static_cast<cl_context>( t0_ocl.context );
            const std::size_t exc_elem_bytes = slab.use_uq64 ? sizeof( uint64_t ) : sizeof( uint32_t );
            const std::size_t min_exc_bytes = static_cast<std::size_t>( desc.total_neurons ) * exc_elem_bytes;
            const std::size_t min_spk_list_bytes = static_cast<std::size_t>( desc.total_neurons ) * sizeof( uint32_t );
            return queue_matches_context_and_in_order( static_cast<cl_command_queue>( t0_ocl.queue ), shared_ctx ) &&
                   program_belongs_to_context( static_cast<cl_program>( slab.program ), shared_ctx ) &&
                   mem_belongs_to_context( static_cast<cl_mem>( t0_ocl.buf_d_ring ), shared_ctx ) &&
                   mem_belongs_to_context( static_cast<cl_mem>( slab.b_i_exc_q ), shared_ctx ) &&
                   mem_belongs_to_context( static_cast<cl_mem>( slab.b_spike_list ), shared_ctx ) &&
                   mem_belongs_to_context( static_cast<cl_mem>( slab.b_spike_count ), shared_ctx ) &&
                   mem_belongs_to_context( static_cast<cl_mem>( slab.b_sat_flag ), shared_ctx ) &&
                   mem_has_min_size( static_cast<cl_mem>( slab.b_i_exc_q ), min_exc_bytes ) &&
                   mem_has_min_size( static_cast<cl_mem>( slab.b_spike_list ), min_spk_list_bytes ) &&
                   mem_has_min_size( static_cast<cl_mem>( slab.b_spike_count ), sizeof( uint32_t ) ) &&
                   mem_has_min_size( static_cast<cl_mem>( slab.b_sat_flag ), sizeof( uint32_t ) );
        }

        std::array<uint32_t, kHybridModularDescWords> pack_modular_desc_words(
            const ModularSlabDescriptor& desc ) noexcept
        {
            std::array<uint32_t, kHybridModularDescWords> words {};
            for ( uint32_t c = 0u; c < kModularMaxColumns; ++c )
            {
                words[c] = desc.col_offsets[c];
                words[kModularMaxColumns + c] = desc.col_neurons[c];
                words[( 2u * kModularMaxColumns ) + c] = desc.t0_slice_begin[c];
                words[( 3u * kModularMaxColumns ) + c] = desc.t0_slice_end[c];
            }
            return words;
        }
#endif
    }  // namespace

    inline namespace BIOCORE_FLAVOUR_NS
    {
        Status validate_modular_slab_descriptor( const ModularSlabDescriptor& desc ) noexcept
        {
            if ( ( desc.num_columns == 0u ) || ( desc.num_columns > kModularMaxColumns ) )
            {
                return make_status( Errc::Invalid, "ModularSlabDescriptor: num_columns out of [1, 16]" );
            }
            if ( ( desc.total_neurons == 0u ) || ( desc.total_neurons > kHybridMaxModularNeurons ) )
            {
                return make_status( Errc::Invalid, "ModularSlabDescriptor: total_neurons out of [1, 300000]" );
            }
            uint64_t running_off = 0uLL;
            for ( uint32_t c = 0u; c < desc.num_columns; ++c )
            {
                if ( ( desc.col_neurons[c] == 0u ) || ( desc.col_offsets[c] != running_off ) )
                {
                    return make_status( Errc::Invalid, "ModularSlabDescriptor: non-contiguous column layout" );
                }
                if ( ( desc.t0_slice_begin[c] >= desc.t0_slice_end[c] ) ||
                     ( desc.t0_slice_end[c] > kHybridT0CorticalCount ) )
                {
                    return make_status( Errc::Invalid,
                                        "ModularSlabDescriptor: Tier 0 slice must be strictly inside [0, 208)" );
                }
                running_off += static_cast<uint64_t>( desc.col_neurons[c] );
                if ( running_off > static_cast<uint64_t>( kHybridMaxModularNeurons ) )
                {
                    return make_status( Errc::Invalid, "ModularSlabDescriptor: neuron sum exceeds 300000" );
                }
            }
            if ( running_off != static_cast<uint64_t>( desc.total_neurons ) )
            {
                return make_status( Errc::Invalid, "ModularSlabDescriptor: total_neurons mismatch" );
            }
            return Status{};
        }

        Status make_modular_slab_descriptor( const AreaRegistry& reg, ModularSlabDescriptor& out_desc ) noexcept
        {
            if ( !reg.is_initialized() )
            {
                return make_status( Errc::Invalid, "make_modular_slab_descriptor: AreaRegistry not initialized" );
            }
            ModularSlabDescriptor staged {};
            staged.num_columns = kAreaRegistryCount;
            uint64_t running_off = 0uLL;
            const auto& areas = reg.areas();
            const auto& budgets = reg.budgets();
            for ( uint32_t c = 0u; c < kAreaRegistryCount; ++c )
            {
                const AreaSpec& a = areas[c];
                if ( ( a.n_neurons == 0u ) || ( budgets.col_offsets[c] != running_off ) )
                {
                    return make_status( Errc::Invalid, "make_modular_slab_descriptor: invalid area layout" );
                }
                if ( ( a.t0_slice_begin >= a.t0_slice_end ) || ( a.t0_slice_end > kHybridT0CorticalCount ) )
                {
                    return make_status( Errc::Invalid,
                                        "make_modular_slab_descriptor: area slice overlaps BG [208, 256)" );
                }
                staged.col_offsets[c] = static_cast<uint32_t>( running_off );
                staged.col_neurons[c] = a.n_neurons;
                staged.t0_slice_begin[c] = a.t0_slice_begin;
                staged.t0_slice_end[c] = a.t0_slice_end;
                running_off += static_cast<uint64_t>( a.n_neurons );
                if ( running_off > static_cast<uint64_t>( kHybridMaxModularNeurons ) )
                {
                    return make_status( Errc::Invalid, "make_modular_slab_descriptor: total neurons > 300000" );
                }
            }
            staged.total_neurons = static_cast<uint32_t>( running_off );
            const Status st = validate_modular_slab_descriptor( staged );
            if ( !st.ok() )
            {
                return st;
            }
            out_desc = staged;
            return Status{};
        }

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
            modular_cpu_ = nullptr;
            mali_mod_step_fn_ = nullptr;
            mali_mod_step_ctx_ = nullptr;
            ocl_mod_sat_staging_ = 0u;
            t1_dt_ms_ = kAdexDt05Ms;
            t0_steps_per_t1_ = 1u;
            t0_ring_depth_ = 0u;
            t0_to_t1_gain_q_ = 0u;
            t0_to_t1_gain_pa_ = 0.0f;
            t1_to_t0_gain_na_ = 0.0f;
            t1_to_t0_max_na_ = 0.0f;
            max_ion_drift_ = kHybridMaxIonDrift;
            t0_init_gen_ = 0uLL;
            t1_init_gen_ = 0uLL;
            modular_init_gen_ = 0uLL;
            t1_n_neurons_ = 0u;
            t0_cpu_ring_ptr_ = nullptr;
            modular_desc_ = ModularSlabDescriptor {};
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

        Status HybridBridge::validate_bridge_cfg( const HybridBridgeConfig& cfg,
                                                  const uint16_t t0_neurons,
                                                  const uint32_t t0_ring_depth,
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
            out_gain_q = quantize_adex_weight_det( cfg.t0_to_t1_gain_pa, kAdexMaxWeightPa );
            return Status{};
        }

        Status HybridBridge::validate_common_init( const HybridBridgeConfig& cfg,
                                                   const uint16_t t0_neurons,
                                                   const uint32_t t0_ring_depth,
                                                   const AdexTier1Backend& t1,
                                                   const AdexBackendKind expected_kind,
                                                   uint32_t& out_steps_per_t1,
                                                   uint32_t& out_gain_q ) const noexcept
        {
            const Status cfg_st = validate_bridge_cfg( cfg, t0_neurons, t0_ring_depth, out_steps_per_t1, out_gain_q );
            if ( !cfg_st.ok() )
            {
                return cfg_st;
            }
            const bool t1_ok = t1.initialized() && ( t1.kind() == expected_kind ) &&
                               ( t1.n_neurons() >= kHybridMinT1Neurons ) &&
                               ( t1.n_neurons() <= kHybridMaxT1Neurons ) && ( t1.dt_ms() == cfg.t1_dt_ms ) &&
                               ( t1.sat_flag() == 0u );
            if ( !t1_ok )
            {
                return make_status( Errc::Invalid, "HybridBridge: Tier 1 backend mismatch, out of 4K..15K, or faulted" );
            }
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
            t0_to_t1_gain_pa_ = cfg.t0_to_t1_gain_pa;
            t1_to_t0_gain_na_ = cfg.t1_to_t0_gain_na;
            t1_to_t0_max_na_ = cfg.t1_to_t0_max_na;
            max_ion_drift_ = cfg.max_ion_drift;
            initialized_ = true;
            return Status{};
        }

        Status HybridBridge::init_cpu_modular( const HybridBridgeConfig& cfg,
                                               CpuNeonFp64Backend& t0,
                                               ModularCortexEngine& modular,
                                               const AreaRegistry& reg ) noexcept
        {
            if ( !t0.initialized() || ( t0.delay_ring_data() == nullptr ) )
            {
                return make_status( Errc::Invalid, "HybridBridge::init_cpu_modular: Tier 0 not initialized" );
            }
            uint32_t steps_per_t1 = 0u;
            uint32_t gain_q = 0u;
            const Status cfg_st =
                validate_bridge_cfg( cfg, t0.active_neurons(), t0.delay_ring_depth(), steps_per_t1, gain_q );
            if ( !cfg_st.ok() )
            {
                return cfg_st;
            }
            ModularSlabDescriptor desc {};
            const Status desc_st = make_modular_slab_descriptor( reg, desc );
            if ( !desc_st.ok() )
            {
                return desc_st;
            }
            if ( !modular.is_initialized() || modular.is_faulted() || ( modular.config().dt_ms != cfg.t1_dt_ms ) ||
                 ( modular.num_columns() != desc.num_columns ) )
            {
                return make_status( Errc::Invalid, "HybridBridge::init_cpu_modular: modular engine mismatch" );
            }
            for ( uint32_t c = 0u; c < desc.num_columns; ++c )
            {
                if ( ( modular.column_neurons( c ) != desc.col_neurons[c] ) ||
                     ( modular.column_global_offset( c ) != desc.col_offsets[c] ) )
                {
                    return make_status( Errc::Invalid, "HybridBridge::init_cpu_modular: column geometry mismatch" );
                }
            }

            reset();
            mode_ = HybridMode::CpuModular;
            t0_cpu_ = &t0;
            modular_cpu_ = &modular;
            modular_desc_ = desc;
            t1_dt_ms_ = cfg.t1_dt_ms;
            t0_steps_per_t1_ = steps_per_t1;
            t0_ring_depth_ = t0.delay_ring_depth();
            t0_init_gen_ = t0.init_generation();
            modular_init_gen_ = modular.init_generation();
            t1_n_neurons_ = desc.total_neurons;
            t0_cpu_ring_ptr_ = t0.delay_ring_data();
            t0_to_t1_gain_q_ = gain_q;
            t0_to_t1_gain_pa_ = cfg.t0_to_t1_gain_pa;
            t1_to_t0_gain_na_ = cfg.t1_to_t0_gain_na;
            t1_to_t0_max_na_ = cfg.t1_to_t0_max_na;
            max_ion_drift_ = cfg.max_ion_drift;
            initialized_ = true;
            return Status{};
        }

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        Status HybridBridge::retain_mali_handles( void* const ctx_ptr,
                                                  void* const q_ptr,
                                                  void* const t0_ring,
                                                  void* const t1_exc,
                                                  void* const t1_spk_list,
                                                  void* const t1_spk_cnt,
                                                  void* const t1_sat,
                                                  const bool alloc_host_ptr ) noexcept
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
            const cl_mem_flags fb_flags =
                alloc_host_ptr ? ( CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR ) : CL_MEM_READ_WRITE;
            cl_mem fb_buf =
                clCreateBuffer( ctx, fb_flags, kHybridT0CorticalCount * sizeof( float ), nullptr, &err );
            if ( ( err != CL_SUCCESS ) || ( fb_buf == nullptr ) )
            {
                return make_status( Errc::NoMemory, "HybridBridge::init_mali: feedback buffer allocation failed" );
            }
            ocl_.b_t0_fb_na = fb_buf;
            return Status{};
        }

        Status HybridBridge::build_mali_kernels( void* const prog_ptr,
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

        Status HybridBridge::build_mali_modular_kernels( void* const prog_ptr,
                                                         const uint32_t ring_depth,
                                                         const uint32_t gain_q,
                                                         const float fb_gain,
                                                         const float fb_max,
                                                         const ModularSlabDescriptor& desc ) noexcept
        {
            cl_context ctx = static_cast<cl_context>( ocl_.context );
            cl_program prog = static_cast<cl_program>( prog_ptr );
            std::array<uint32_t, kHybridModularDescWords> desc_words = pack_modular_desc_words( desc );
            cl_int err = CL_SUCCESS;
            const cl_mem_flags desc_flags = CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR;
            cl_mem b_desc = clCreateBuffer( ctx, desc_flags, desc_words.size() * sizeof( uint32_t ),
                                                  desc_words.data(), &err );
            if ( ( err != CL_SUCCESS ) || ( b_desc == nullptr ) )
            {
                return make_status( Errc::NoMemory, "HybridBridge::init_mali_modular: descriptor buffer alloc failed" );
            }
            ocl_.b_mod_desc = b_desc;

            cl_kernel k_fwd = clCreateKernel( prog, "adex_bridge_t0_to_modular", &err );
            if ( ( err != CL_SUCCESS ) || ( k_fwd == nullptr ) ||
                 !verify_kernel_args( k_fwd, kOclAdexBridgeT0ToModularArgs ) )
            {
                if ( k_fwd != nullptr )
                {
                    clReleaseKernel( k_fwd );
                }
                return make_status( Errc::Invalid,
                                    "HybridBridge::init_mali_modular: adex_bridge_t0_to_modular ABI mismatch" );
            }
            ocl_.k_t0_to_t1 = k_fwd;

            cl_kernel k_bwd = clCreateKernel( prog, "adex_bridge_modular_to_t0", &err );
            if ( ( err != CL_SUCCESS ) || ( k_bwd == nullptr ) ||
                 !verify_kernel_args( k_bwd, kOclAdexBridgeModularToT0Args ) )
            {
                if ( k_bwd != nullptr )
                {
                    clReleaseKernel( k_bwd );
                }
                return make_status( Errc::Invalid,
                                    "HybridBridge::init_mali_modular: adex_bridge_modular_to_t0 ABI mismatch" );
            }
            ocl_.k_t1_to_t0 = k_bwd;

            const bool args_ok = set_mem_arg( k_fwd, 0u, ocl_.t0_d_ring ) &&
                                 set_mem_arg( k_fwd, 1u, ocl_.b_mod_desc ) &&
                                 set_mem_arg( k_fwd, 2u, ocl_.t1_i_exc_q ) &&
                                 set_mem_arg( k_fwd, 3u, ocl_.t1_sat_flag ) && set_arg( k_fwd, 6u, ring_depth ) &&
                                 set_arg( k_fwd, 7u, gain_q ) && set_arg( k_fwd, 8u, desc.total_neurons ) &&
                                 set_arg( k_fwd, 9u, desc.num_columns ) &&
                                 set_mem_arg( k_bwd, 0u, ocl_.t1_spike_list ) &&
                                 set_mem_arg( k_bwd, 1u, ocl_.t1_spike_count ) &&
                                 set_mem_arg( k_bwd, 2u, ocl_.b_mod_desc ) &&
                                 set_mem_arg( k_bwd, 3u, ocl_.b_t0_fb_na ) && set_arg( k_bwd, 4u, fb_gain ) &&
                                 set_arg( k_bwd, 5u, fb_max ) && set_arg( k_bwd, 6u, desc.total_neurons ) &&
                                 set_arg( k_bwd, 7u, desc.num_columns );
            if ( !args_ok )
            {
                return make_status( Errc::Failed, "HybridBridge::init_mali_modular: clSetKernelArg failed" );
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
                handles_ok &&
                queue_matches_context_and_in_order( static_cast<cl_command_queue>( t0_ocl.queue ), shared_ctx ) &&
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
                                                              t1_ocl.b_spike_count, t1_ocl.b_sat_flag, false );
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
            t0_to_t1_gain_pa_ = cfg.t0_to_t1_gain_pa;
            t1_to_t0_gain_na_ = cfg.t1_to_t0_gain_na;
            t1_to_t0_max_na_ = cfg.t1_to_t0_max_na;
            max_ion_drift_ = cfg.max_ion_drift;
            initialized_ = true;
            return Status{};
        }

        Status HybridBridge::init_mali_modular( const HybridBridgeConfig& cfg,
                                                MaliOpenCl3Backend& t0,
                                                const ModularOclSlabBuffers& slab,
                                                const AreaRegistry& reg ) noexcept
        {
            if ( !t0.initialized() )
            {
                return make_status( Errc::Invalid, "HybridBridge::init_mali_modular: Tier 0 not initialized" );
            }
            const MaliOclSharedContext t0_ocl = t0.shared_ocl_context();
            uint32_t steps_per_t1 = 0u;
            uint32_t gain_q = 0u;
            const Status cfg_st =
                validate_bridge_cfg( cfg, t0.active_neurons(), t0_ocl.delay_ring_depth, steps_per_t1, gain_q );
            if ( !cfg_st.ok() )
            {
                return cfg_st;
            }
            ModularSlabDescriptor desc {};
            const Status desc_st = make_modular_slab_descriptor( reg, desc );
            if ( !desc_st.ok() )
            {
                return desc_st;
            }
            if ( !validate_mali_modular_slab( t0_ocl, slab, desc, cfg.t1_dt_ms ) )
            {
                return make_status( Errc::Invalid,
                                    "HybridBridge::init_mali_modular: invalid, undersized, or aliased OpenCL slab" );
            }

            HybridBridge staged;
            const Status ret_st = staged.retain_mali_handles( t0_ocl.context, t0_ocl.queue, t0_ocl.buf_d_ring,
                                                              slab.b_i_exc_q, slab.b_spike_list, slab.b_spike_count,
                                                              slab.b_sat_flag, true );
            if ( !ret_st.ok() )
            {
                return ret_st;
            }
            const Status kern_st = staged.build_mali_modular_kernels(
                slab.program, t0_ocl.delay_ring_depth, gain_q, cfg.t1_to_t0_gain_na, cfg.t1_to_t0_max_na, desc );
            if ( !kern_st.ok() )
            {
                return kern_st;
            }

            reset();
            std::swap( ocl_, staged.ocl_ );
            mode_ = HybridMode::MaliOpenCl3Modular;
            t0_mali_ = &t0;
            mali_mod_step_fn_ = slab.step_fn;
            mali_mod_step_ctx_ = slab.step_user_ctx;
            modular_desc_ = desc;
            t1_dt_ms_ = cfg.t1_dt_ms;
            t0_steps_per_t1_ = steps_per_t1;
            t0_ring_depth_ = t0_ocl.delay_ring_depth;
            t0_init_gen_ = t0.init_generation();
            t1_n_neurons_ = desc.total_neurons;
            t0_to_t1_gain_q_ = gain_q;
            t0_to_t1_gain_pa_ = cfg.t0_to_t1_gain_pa;
            t1_to_t0_gain_na_ = cfg.t1_to_t0_gain_na;
            t1_to_t0_max_na_ = cfg.t1_to_t0_max_na;
            max_ion_drift_ = cfg.max_ion_drift;
            initialized_ = true;
            return Status{};
        }
#endif

        Status HybridBridge::verify_modular_bindings() const noexcept
        {
            if ( mode_ == HybridMode::CpuModular )
            {
                const bool t0_ok = ( t0_cpu_ != nullptr ) && t0_cpu_->initialized() &&
                                   ( t0_cpu_->init_generation() == t0_init_gen_ ) &&
                                   ( t0_cpu_->active_neurons() == kHybridT0Neurons ) &&
                                   ( t0_cpu_->delay_ring_depth() == t0_ring_depth_ ) &&
                                   ( t0_cpu_->delay_ring_data() == t0_cpu_ring_ptr_ );
                const bool mod_ok = ( modular_cpu_ != nullptr ) && modular_cpu_->is_initialized() &&
                                    !modular_cpu_->is_faulted() &&
                                    ( modular_cpu_->init_generation() == modular_init_gen_ ) &&
                                    ( modular_cpu_->num_columns() == modular_desc_.num_columns ) &&
                                    ( modular_cpu_->config().dt_ms == t1_dt_ms_ );
                return ( t0_ok && mod_ok )
                           ? Status{}
                           : make_status( Errc::Failed, "HybridBridge: CPU modular backend reset or re-initialized" );
            }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            if ( mode_ == HybridMode::MaliOpenCl3Modular )
            {
                const bool t0_live = ( t0_mali_ != nullptr ) && t0_mali_->initialized() &&
                                     ( t0_mali_->init_generation() == t0_init_gen_ ) &&
                                     ( t0_mali_->active_neurons() == kHybridT0Neurons );
                if ( !t0_live )
                {
                    return make_status( Errc::Failed, "HybridBridge: Mali Tier 0 backend was reset or re-initialized" );
                }
                const MaliOclSharedContext t0_ocl = t0_mali_->shared_ocl_context();
                const bool handles_match = ( t0_ocl.context == ocl_.context ) && ( t0_ocl.queue == ocl_.queue ) &&
                                           ( t0_ocl.buf_d_ring == ocl_.t0_d_ring ) &&
                                           ( t0_ocl.delay_ring_depth == t0_ring_depth_ ) &&
                                           ( mali_mod_step_fn_ != nullptr );
                return handles_match
                           ? Status{}
                           : make_status( Errc::Failed, "HybridBridge: Mali modular OpenCL handles diverged" );
            }
#endif
            return make_status( Errc::Failed, "HybridBridge: invalid modular mode" );
        }

        Status HybridBridge::verify_bindings() const noexcept
        {
            if ( ( mode_ == HybridMode::CpuModular ) || ( mode_ == HybridMode::MaliOpenCl3Modular ) )
            {
                return verify_modular_bindings();
            }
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
            if ( ( mode_ == HybridMode::Cpu ) || ( mode_ == HybridMode::CpuModular ) )
            {
                out_cursor_before = t0_cpu_->delay_ring_cursor();
                return t0_cpu_->step_fused( t0_cfg, merged, retina_y8_dma_fd, retina_release_fence_fd, out_t0 );
            }
#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
            if ( ( mode_ == HybridMode::MaliOpenCl3 ) || ( mode_ == HybridMode::MaliOpenCl3Modular ) )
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

        Status HybridBridge::advance_modular_window( const uint32_t window_cursor,
                                                     const uint32_t window_ticks,
                                                     const AdexTier1StepConfig& t1_cfg,
                                                     HybridStepMetrics& next_metrics ) noexcept
        {
            if ( mode_ == HybridMode::CpuModular )
            {
                const Status fwd_st = bridge_t0_to_modular_cpu( window_cursor, window_ticks );
                if ( !fwd_st.ok() )
                {
                    faulted_ = true;
                    return fwd_st;
                }
                ModularCortexStepMetrics mod_m {};
                const Status mod_st = modular_cpu_->step( t1_cfg, mod_m );
                if ( !mod_st.ok() || ( mod_m.sat_flag_or != 0u ) )
                {
                    faulted_ = true;
                    last_sat_flag_ = mod_m.sat_flag_or;
                    return !mod_st.ok()
                               ? mod_st
                               : make_status( Errc::Failed, "HybridBridge: modular cortex sat_flag != 0 (fail-closed)" );
                }
                last_sat_flag_ = 0u;
                bridge_modular_to_t0_cpu();
                next_metrics.modular = mod_m;
                next_metrics.t1.spike_count = mod_m.total_spikes;
                next_metrics.t1.sat_flag = mod_m.sat_flag_or;
                next_metrics.t1.firing_rate_pct =
                    ( 100.0 * static_cast<double>( mod_m.total_spikes ) ) /
                    static_cast<double>( modular_desc_.total_neurons );
                next_metrics.t1_stepped = true;
                next_metrics.t0_ticks_bridged = window_ticks;
                return Status{};
            }

            if ( mali_mod_step_fn_ == nullptr )
            {
                faulted_ = true;
                return make_status( Errc::Failed, "HybridBridge: Mali modular step callback unavailable" );
            }
            const Status fwd_st = bridge_t0_to_modular_ocl( window_cursor, window_ticks );
            if ( !fwd_st.ok() )
            {
                faulted_ = true;
                return fwd_st;
            }
            AdexTier1StepMetrics t1_m {};
            const Status step_st = mali_mod_step_fn_( mali_mod_step_ctx_, t1_cfg, t1_m );
            if ( !step_st.ok() || ( t1_m.sat_flag != 0u ) )
            {
                faulted_ = true;
                last_sat_flag_ = t1_m.sat_flag;
                return !step_st.ok()
                           ? step_st
                           : make_status( Errc::Failed, "HybridBridge: Mali modular step sat_flag != 0 (fail-closed)" );
            }
            uint32_t sat_flag = 0u;
            const Status bwd_st = bridge_modular_to_t0_ocl( sat_flag );
            if ( !bwd_st.ok() || ( sat_flag != 0u ) )
            {
                faulted_ = true;
                last_sat_flag_ = sat_flag;
                return !bwd_st.ok()
                           ? bwd_st
                           : make_status( Errc::Failed, "HybridBridge: Mali modular sat_flag != 0 (fail-closed)" );
            }
            last_sat_flag_ = 0u;
            next_metrics.t1 = t1_m;
            next_metrics.t1.sat_flag = 0u;
            next_metrics.t1_stepped = true;
            next_metrics.t0_ticks_bridged = window_ticks;
            return Status{};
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

            AdexTier1StepConfig t1_cfg {};
            t1_cfg.da_delta = std::clamp( da_raw, -kAdexDaClamp, kAdexDaClamp );
            t1_cfg.write_gate = write_g;
            t1_cfg.recall_gate = recall_g;
            t1_cfg.replay_gate = replay_g;
            t1_cfg.run_plasticity = run_plast;
            t1_cfg.force_quantize = force_q;

            if ( ( mode_ == HybridMode::CpuModular ) || ( mode_ == HybridMode::MaliOpenCl3Modular ) )
            {
                return advance_modular_window( window_cursor, window_ticks, t1_cfg, next_metrics );
            }

            const Status fwd_st = bridge_t0_to_t1( window_cursor, window_ticks );
            if ( !fwd_st.ok() )
            {
                faulted_ = true;
                return fwd_st;
            }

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
            std::array<uint32_t, kHybridT0CorticalCount> t0_spk {};
            accumulate_t0_cortical_spikes( d_ring, t0_ring_depth_, base_cursor, tick_count, t0_spk );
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

        Status HybridBridge::bridge_t0_to_modular_cpu( const uint32_t base_cursor, const uint32_t tick_count ) noexcept
        {
            if ( ( t0_to_t1_gain_pa_ <= 0.0f ) || ( tick_count == 0u ) )
            {
                return Status{};
            }
            const uint64_t* const d_ring = t0_cpu_->delay_ring_data();
            if ( d_ring == nullptr )
            {
                return make_status( Errc::Failed, "HybridBridge: Tier 0 delay ring unavailable" );
            }
            std::array<uint32_t, kHybridT0CorticalCount> t0_spk {};
            accumulate_t0_cortical_spikes( d_ring, t0_ring_depth_, base_cursor, tick_count, t0_spk );

            for ( uint32_t c = 0u; c < modular_desc_.num_columns; ++c )
            {
                const uint32_t sb = modular_desc_.t0_slice_begin[c];
                const uint32_t se = modular_desc_.t0_slice_end[c];
                bool any_spk = false;
                for ( uint32_t idx = sb; idx < se; ++idx )
                {
                    if ( t0_spk[idx] != 0u )
                    {
                        any_spk = true;
                        break;
                    }
                }
                if ( !any_spk )
                {
                    continue;
                }
                const uint32_t slice_len = se - sb;
                const uint32_t col_n = modular_desc_.col_neurons[c];
                for ( uint32_t local_n = 0u; local_n < col_n; ++local_n )
                {
                    const uint32_t spk = t0_spk[sb + ( local_n % slice_len )];
                    if ( spk == 0u )
                    {
                        continue;
                    }
                    const float cur_pa = static_cast<float>( spk ) * t0_to_t1_gain_pa_;
                    const Status inj_st = modular_cpu_->inject_column_syn_current_pa( c, local_n, cur_pa );
                    if ( !inj_st.ok() )
                    {
                        return inj_st;
                    }
                }
            }
            return Status{};
        }

        void HybridBridge::bridge_modular_to_t0_cpu() noexcept
        {
            std::array<uint32_t, kHybridT0CorticalCount> counts {};
            for ( uint32_t c = 0u; c < modular_desc_.num_columns; ++c )
            {
                const AdexTier1SoaCore* const core = modular_cpu_->column_core( c );
                if ( core == nullptr )
                {
                    continue;
                }
                const uint32_t sb = modular_desc_.t0_slice_begin[c];
                const uint32_t se = modular_desc_.t0_slice_end[c];
                const uint32_t slice_len = se - sb;
                const uint32_t col_n = modular_desc_.col_neurons[c];
                for ( const uint32_t local_id : core->spike_list() )
                {
                    if ( local_id < col_n )
                    {
                        ++counts[sb + ( local_id % slice_len )];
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

        Status HybridBridge::bridge_t0_to_modular_ocl( const uint32_t base_cursor, const uint32_t tick_count ) const noexcept
        {
            if ( ( t0_to_t1_gain_q_ == 0u ) || ( tick_count == 0u ) )
            {
                return Status{};
            }
            cl_command_queue q = static_cast<cl_command_queue>( ocl_.queue );
            const std::size_t gws = round_up_wg( modular_desc_.total_neurons );
            if ( !set_arg( ocl_.k_t0_to_t1, 4u, base_cursor ) || !set_arg( ocl_.k_t0_to_t1, 5u, tick_count ) ||
                 ( clEnqueueNDRangeKernel( q, static_cast<cl_kernel>( ocl_.k_t0_to_t1 ), 1u, nullptr, &gws,
                                           &kBridgeLocalSize, 0u, nullptr, nullptr ) != CL_SUCCESS ) )
            {
                clFinish( q );
                return make_status( Errc::Failed, "HybridBridge: adex_bridge_t0_to_modular enqueue failed" );
            }
            return Status{};
        }

        Status HybridBridge::bridge_modular_to_t0_ocl( uint32_t& out_sat_flag ) noexcept
        {
            cl_command_queue q = static_cast<cl_command_queue>( ocl_.queue );
            const std::size_t gws = kBridgeLocalSize;
            ocl_mod_sat_staging_ = 0u;
            if ( ( clEnqueueNDRangeKernel( q, static_cast<cl_kernel>( ocl_.k_t1_to_t0 ), 1u, nullptr, &gws,
                                           &kBridgeLocalSize, 0u, nullptr, nullptr ) != CL_SUCCESS ) ||
                 ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.t1_sat_flag ), CL_FALSE, 0u, sizeof( uint32_t ),
                                        &ocl_mod_sat_staging_, 0u, nullptr, nullptr ) != CL_SUCCESS ) )
            {
                clFinish( q );
                return make_status( Errc::Failed, "HybridBridge: adex_bridge_modular_to_t0 enqueue failed" );
            }
            cl_int map_err = CL_SUCCESS;
            void* const mapped = clEnqueueMapBuffer( q, static_cast<cl_mem>( ocl_.b_t0_fb_na ), CL_TRUE, CL_MAP_READ,
                                                     0u, kHybridT0CorticalCount * sizeof( float ), 0u, nullptr, nullptr,
                                                     &map_err );
            if ( ( map_err != CL_SUCCESS ) || ( mapped == nullptr ) )
            {
                clFinish( q );
                return make_status( Errc::Failed, "HybridBridge: zero-copy feedback map failed" );
            }
            std::array<float, kHybridT0CorticalCount> tmp_fb {};
            std::memcpy( tmp_fb.data(), mapped, tmp_fb.size() * sizeof( float ) );
            const cl_int unmap_err = clEnqueueUnmapMemObject( q, static_cast<cl_mem>( ocl_.b_t0_fb_na ), mapped, 0u,
                                                              nullptr, nullptr );
            if ( unmap_err != CL_SUCCESS )
            {
                clFinish( q );
                return make_status( Errc::Failed, "HybridBridge: zero-copy feedback unmap failed" );
            }
            if ( ocl_mod_sat_staging_ != 0u )
            {
                clFinish( q );
                out_sat_flag = ocl_mod_sat_staging_;
                return Status{};
            }
            for ( const float v : tmp_fb )
            {
                if ( !std::isfinite( v ) || ( v < 0.0f ) || ( v > t1_to_t0_max_na_ ) )
                {
                    clFinish( q );
                    return make_status( Errc::Failed, "HybridBridge: non-finite or out-of-range modular GPU feedback" );
                }
            }
            t1_to_t0_fb_na_ = tmp_fb;
            out_sat_flag = 0u;
            return Status{};
        }

        void HybridBridge::release_ocl() noexcept
        {
            release_kernel( ocl_.k_t1_to_t0 );
            release_kernel( ocl_.k_t0_to_t1 );
            release_mem( ocl_.b_mod_desc );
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

        Status HybridBridge::bridge_t0_to_modular_ocl( const uint32_t /*base_cursor*/,
                                                       const uint32_t /*tick_count*/ ) const noexcept
        {
            return make_status( Errc::Failed, "HybridBridge: OpenCL unavailable in CPU build" );
        }

        Status HybridBridge::bridge_modular_to_t0_ocl( uint32_t& /*out_sat_flag*/ ) noexcept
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
