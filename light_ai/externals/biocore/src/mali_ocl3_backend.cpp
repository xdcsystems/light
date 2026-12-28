// SPDX-License-Identifier: MIT
// externals/biocore/src/mali_ocl3_backend.cpp
// Mali-G610 OpenCL 3.0 float2 (Double-Double) BioCore backend (PR-3A.3).
// Offline binary load only (zero runtime JIT), device-only cl_mem buffers (zero host-ptr),
// CL_QUEUE_PRIORITY_LOW_KHR queue, zero post-init dynamic allocations in step_fused.

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/grn68.hpp"
#include "biocore/mali_ocl3_backend.hpp"
#include "biocore/ocl_helpers.hpp"
#include "core/bit_cast.hpp"
#include "biocore/ocl_kernel_abi.hpp"
#include "biocore/retina_y8.hpp"

namespace
{
    constexpr double kRestVmMv = -65.0;
    constexpr float kCapUfCm2 = 1.0f;
    constexpr float kAxialConductance = static_cast<float>( biocore::kDefaultAxialConductance );
    constexpr float kInitGateM = 0.0529f;
    constexpr float kInitGateH = 0.5961f;
    constexpr float kInitGateN = 0.3177f;
    constexpr uint32_t kRingWordsPerSlot = 6u;
    constexpr uint32_t kWorkGroupSize = 64u;
    // biocore_tick_neuron launch geometry and packed readback layout (must match kernels/biocore_step.cl).
    constexpr uint32_t kTickNeurons = 16u;
    constexpr uint32_t kMaxTiles = 24u;
    constexpr uint32_t kRbNanOff = 0u;
    constexpr uint32_t kRbIonOff = 24u;
    constexpr uint32_t kRbInvOff = 216u;  // invariant telemetry: 6 x 24 words (flags, vm, cnt, dvdt, min_ion, first_comp)
    constexpr uint32_t kRbWeightInvOff = 360u;  // DA-STDP weight bound / non-finite bitmask
    constexpr uint32_t kRbSpkOff = 364u;
    static_assert( kRbIonOff == kRbNanOff + kMaxTiles, "readback layout: ion partials follow NaN flags" );
    static_assert( kRbInvOff == kRbIonOff + ( kMaxTiles * 4u * 2u ), "readback layout: invariants follow ion partials" );
    static_assert( kRbWeightInvOff == kRbInvOff + ( kMaxTiles * 6u ), "readback layout: weight inv follows tile inv" );
    static_assert( kRbSpkOff >= kRbWeightInvOff + 1u, "readback layout: spikes follow weight inv" );
    static_assert( kMaxTiles * kTickNeurons == kRingWordsPerSlot * 64u, "ring tiles cover the 384-neuron pool" );
    static_assert( __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "ushort ring tiles alias host ulong ring words" );
    constexpr uint32_t kMaxCompsPerNeuron = 8u;
    constexpr uint32_t kMaxBinaryBytes = 32u * 1024u * 1024u;
    constexpr float kExpectedTsHi = 1.0f;
    constexpr float kExpectedTpHi = 0x1.000004p+0f;
    constexpr float kExpectedTpLo = 1.4210854715202004e-14f;

    constexpr std::array<std::string_view, 4> kRequiredExtensions = {
        "cl_arm_import_memory_dma_buf",
        "cl_khr_external_semaphore_sync_fd",
        "cl_khr_priority_hints",
        "cl_khr_subgroups",
    };

    cl_context as_context( void* const p ) noexcept { return static_cast<cl_context>( p ); }
    cl_command_queue as_queue( void* const p ) noexcept { return static_cast<cl_command_queue>( p ); }
    cl_program as_program( void* const p ) noexcept { return static_cast<cl_program>( p ); }
    cl_kernel as_kernel( void* const p ) noexcept { return static_cast<cl_kernel>( p ); }
    cl_mem as_mem( void* const p ) noexcept { return static_cast<cl_mem>( p ); }

    // Profiling-only event plumbing: a null slot enqueues without an event (the production path, unchanged).
    cl_event* event_arg( void* const* const slot, cl_event& ev ) noexcept { return ( slot != nullptr ) ? &ev : nullptr; }

    void keep_event( void** const slot, cl_event ev ) noexcept
    {
        if ( slot != nullptr )
        {
            *slot = ev;
        }
    }

    bool read_event_times( cl_event ev, const std::size_t cmd, biocore::MaliStepProfile& p ) noexcept
    {
        const auto get = [ev]( const cl_profiling_info what, uint64_t& out ) {
            cl_ulong t = 0u;
            const bool ok = clGetEventProfilingInfo( ev, what, sizeof( t ), &t, nullptr ) == CL_SUCCESS;
            out = static_cast<uint64_t>( t );
            return ok;
        };
        return get( CL_PROFILING_COMMAND_QUEUED, p.queued_ns[cmd] ) && get( CL_PROFILING_COMMAND_SUBMIT, p.submit_ns[cmd] ) &&
               get( CL_PROFILING_COMMAND_START, p.start_ns[cmd] ) && get( CL_PROFILING_COMMAND_END, p.end_ns[cmd] );
    }

    void release_mem_handle( void*& handle ) noexcept
    {
        biocore::ocl::release_mem( handle );
    }

    void release_kernel_handle( void*& handle ) noexcept
    {
        biocore::ocl::release_kernel( handle );
    }

    // Imported retina cl_mem objects pin their dma-buf; they must be released before the context.
    void release_retina_imports( biocore::MaliOclDeviceHandles& h ) noexcept
    {
        for ( biocore::MaliRetinaImportSlot& slot : h.retina_imports )
        {
            release_mem_handle( slot.mem );
            slot = biocore::MaliRetinaImportSlot {};
        }
    }

    void release_all_handles( biocore::MaliOclDeviceHandles& h ) noexcept
    {
        release_retina_imports( h );
        release_mem_handle( h.buf_active_mask );
        release_mem_handle( h.buf_syn_active );
        release_mem_handle( h.buf_syn_tile_ptr );
        release_mem_handle( h.buf_syn_pre_neuron );
        release_mem_handle( h.buf_syn_post_comp );
        release_mem_handle( h.buf_syn_delay_ticks );
        release_mem_handle( h.buf_syn_type );
        release_mem_handle( h.buf_w_curr );
        release_mem_handle( h.buf_w_late );
        release_mem_handle( h.buf_pre_trace );
        release_mem_handle( h.buf_e_ij );
        release_mem_handle( h.buf_parent_local );
        release_mem_handle( h.buf_cm );
        release_mem_handle( h.buf_g_axial );
        release_mem_handle( h.buf_v_m );
        release_mem_handle( h.buf_gate_m );
        release_mem_handle( h.buf_gate_h );
        release_mem_handle( h.buf_gate_n );
        release_mem_handle( h.buf_ion_intra );
        release_mem_handle( h.buf_ion_extra );
        release_mem_handle( h.buf_neuron_ext_current );
        release_mem_handle( h.buf_neuron_prev_v );
        release_mem_handle( h.buf_post_trace );
        release_mem_handle( h.buf_firing_rate_ema );
        release_mem_handle( h.buf_homeo_scale );
        release_mem_handle( h.buf_comp_i_syn );
        release_mem_handle( h.buf_d_ring );
        release_mem_handle( h.buf_readback );

        release_kernel_handle( h.kernel_canary );
        release_kernel_handle( h.kernel_tick );
        release_kernel_handle( h.kernel_slow_stdp );
        release_kernel_handle( h.kernel_retina );
        h.import_memory_fn = nullptr;

        if ( void* const p = std::exchange( h.program, nullptr ); p != nullptr )
        {
            clReleaseProgram( as_program( p ) );
        }
        if ( void* const p = std::exchange( h.queue, nullptr ); p != nullptr )
        {
            clReleaseCommandQueue( as_queue( p ) );
        }
        if ( void* const p = std::exchange( h.context, nullptr ); p != nullptr )
        {
            clReleaseContext( as_context( p ) );
        }
        h.device = nullptr;
        h.single_fp_config = 0uLL;
    }


    // Exact match against one space-separated token of CL_DEVICE_EXTENSIONS (no prefix matches).
    bool has_extension_token( std::string_view extensions, const std::string_view token ) noexcept
    {
        while ( !extensions.empty() )
        {
            const std::size_t next = extensions.find( ' ' );
            if ( extensions.substr( 0u, next ) == token )
            {
                return true;
            }
            extensions.remove_prefix( ( next == std::string_view::npos ) ? extensions.size() : ( next + 1u ) );
        }
        return false;
    }

    Status verify_pr3a_extensions( cl_device_id device )
    {
        std::size_t ext_len = 0u;
        if ( clGetDeviceInfo( device, CL_DEVICE_EXTENSIONS, 0u, nullptr, &ext_len ) != CL_SUCCESS || ext_len == 0u )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: failed to query CL_DEVICE_EXTENSIONS" );
        }
        std::string ext_str( ext_len, '\0' );
        if ( clGetDeviceInfo( device, CL_DEVICE_EXTENSIONS, ext_len, ext_str.data(), nullptr ) != CL_SUCCESS )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: failed to read CL_DEVICE_EXTENSIONS" );
        }
        if ( !ext_str.empty() && ext_str.back() == '\0' )
        {
            ext_str.pop_back();
        }
        const std::string_view ext_view( ext_str );
        const auto present = [ext_view]( const std::string_view req ) noexcept { return has_extension_token( ext_view, req ); };
        if ( !std::all_of( kRequiredExtensions.begin(), kRequiredExtensions.end(), present ) )
        {
            return make_status( Errc::Unsupported, "biocore MaliOpenCl3: missing required OpenCL extension" );
        }
        return {};
    }

    static_assert( biocore::kClFpDenorm == CL_FP_DENORM, "kClFpDenorm must mirror CL_FP_DENORM" );
    static_assert( biocore::kClFpInfNan == CL_FP_INF_NAN, "kClFpInfNan must mirror CL_FP_INF_NAN" );
    static_assert( biocore::kClFpRoundToNearest == CL_FP_ROUND_TO_NEAREST, "kClFpRoundToNearest must mirror CL_FP_ROUND_TO_NEAREST" );
    static_assert( biocore::kClFpFma == CL_FP_FMA, "kClFpFma must mirror CL_FP_FMA" );
    static_assert( biocore::kClFpCorrectlyRoundedDivideSqrt == CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT,
                   "kClFpCorrectlyRoundedDivideSqrt must mirror CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT" );

    // The DD error-free transforms (two_sum / two_prod) are exact only under round-to-nearest, and the NaN/Inf guards in
    // biocore_step.cl need IEEE Inf/NaN: fail closed when CL_DEVICE_SINGLE_FP_CONFIG lacks either. Denormal (FTZ) behaviour
    // is not gated here; it is measured on silicon by biocore_mali_bench --verify-dd-oracle.
    Status verify_single_fp_config( cl_device_id device, uint64_t& out_cfg )
    {
        cl_device_fp_config cfg = 0u;
        if ( clGetDeviceInfo( device, CL_DEVICE_SINGLE_FP_CONFIG, sizeof( cfg ), &cfg, nullptr ) != CL_SUCCESS )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: failed to query CL_DEVICE_SINGLE_FP_CONFIG" );
        }
        constexpr uint64_t required_bits = biocore::kClFpRoundToNearest | biocore::kClFpInfNan;
        out_cfg = static_cast<uint64_t>( cfg );
        if ( ( out_cfg & required_bits ) != required_bits )
        {
            return make_status( Errc::Unsupported, "biocore MaliOpenCl3: device lacks CL_FP_ROUND_TO_NEAREST | CL_FP_INF_NAN" );
        }
        return {};
    }

    Status select_mali_gpu_device( cl_device_id& out_device )
    {
        cl_platform_id plat = nullptr;
        bool found_any_gpu = false;
        if ( biocore::ocl::select_gpu_device_if(
                 plat, out_device, found_any_gpu,
                 []( cl_device_id dev ) { return verify_pr3a_extensions( dev ).ok(); } ) )
        {
            return {};
        }
        if ( found_any_gpu )
        {
            return make_status( Errc::Unsupported, "biocore MaliOpenCl3: no GPU device supports all 4 PR-3A extensions" );
        }
        return make_status( Errc::Failed, "biocore MaliOpenCl3: no OpenCL GPU device found" );
    }

    Status load_precompiled_binary( cl_context ctx,
                                    cl_device_id device,
                                    const std::string& bin_path,
                                    cl_program& out_program )
    {
        std::ifstream ifs( bin_path, std::ios::binary | std::ios::ate );
        if ( !ifs.is_open() )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: cannot open precompiled biocore_step.cl30.bin" );
        }
        const std::streamoff fsize = ifs.tellg();
        if ( fsize <= 0 || static_cast<uint64_t>( fsize ) > kMaxBinaryBytes )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3: invalid precompiled binary size" );
        }
        std::vector<unsigned char> bytes( static_cast<std::size_t>( fsize ), 0u );
        ifs.seekg( 0, std::ios::beg );
        ifs.read( reinterpret_cast<char*>( bytes.data() ), fsize );
        if ( !ifs.good() || ifs.gcount() != fsize )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: failed to read precompiled binary" );
        }
        const std::size_t bin_len = bytes.size();
        const unsigned char* bin_ptr = bytes.data();
        cl_int bin_status = CL_SUCCESS;
        cl_int err = CL_SUCCESS;
        cl_program prog = clCreateProgramWithBinary( ctx, 1u, &device, &bin_len, &bin_ptr, &bin_status, &err );
        if ( err != CL_SUCCESS || bin_status != CL_SUCCESS || prog == nullptr )
        {
            if ( prog != nullptr )
            {
                clReleaseProgram( prog );
            }
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clCreateProgramWithBinary failed" );
        }
        if ( clBuildProgram( prog, 1u, &device, nullptr, nullptr, nullptr ) != CL_SUCCESS )
        {
            clReleaseProgram( prog );
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clBuildProgram(binary) failed" );
        }
        out_program = prog;
        return {};
    }

    Status verify_kernel_num_args( cl_kernel k, const cl_uint expected_args, const char* const err_msg ) noexcept
    {
        cl_uint num_args = 0u;
        if ( clGetKernelInfo( k, CL_KERNEL_NUM_ARGS, sizeof( cl_uint ), &num_args, nullptr ) != CL_SUCCESS ||
             num_args != expected_args )
        {
            return make_status( Errc::Failed, err_msg );
        }
        return {};
    }

    Status create_verified_kernel( cl_program prog,
                                   const char* const name,
                                   const cl_uint expected_args,
                                   const char* const missing_msg,
                                   const char* const abi_msg,
                                   cl_kernel& out_kernel ) noexcept
    {
        cl_int err = CL_SUCCESS;
        cl_kernel k = clCreateKernel( prog, name, &err );
        if ( err != CL_SUCCESS || k == nullptr )
        {
            if ( k != nullptr )
            {
                clReleaseKernel( k );
            }
            return make_status( Errc::Failed, missing_msg );
        }
        const Status st = verify_kernel_num_args( k, expected_args, abi_msg );
        if ( !st.ok() )
        {
            clReleaseKernel( k );
            return st;
        }
        out_kernel = k;
        return {};
    }

    Status create_step_kernels( cl_program prog, biocore::MaliOclDeviceHandles& h ) noexcept
    {
        cl_kernel k_canary = nullptr;
        cl_kernel k_tick = nullptr;
        cl_kernel k_slow_stdp = nullptr;
        cl_kernel k_retina = nullptr;
        Status st = create_verified_kernel( prog, "biocore_dd_canary", biocore::kOclCanaryKernelArgs,
                                            "biocore MaliOpenCl3: missing biocore_dd_canary kernel",
                                            "biocore MaliOpenCl3: biocore_dd_canary ABI arg count mismatch",
                                            k_canary );
        if ( st.ok() )
        {
            st = create_verified_kernel( prog, "biocore_tick_neuron", biocore::kOclTickNeuronKernelArgs,
                                         "biocore MaliOpenCl3: missing biocore_tick_neuron kernel",
                                         "biocore MaliOpenCl3: biocore_tick_neuron ABI arg count mismatch", k_tick );
        }
        if ( st.ok() )
        {
            st = create_verified_kernel( prog, "biocore_slow_stdp", biocore::kOclSlowStdpKernelArgs,
                                         "biocore MaliOpenCl3: missing biocore_slow_stdp kernel",
                                         "biocore MaliOpenCl3: biocore_slow_stdp ABI arg count mismatch",
                                         k_slow_stdp );
        }
        if ( st.ok() )
        {
            st = create_verified_kernel( prog, "biocore_retina_y8_inject", biocore::kOclRetinaY8InjectKernelArgs,
                                         "biocore MaliOpenCl3: missing biocore_retina_y8_inject kernel",
                                         "biocore MaliOpenCl3: biocore_retina_y8_inject ABI arg count mismatch",
                                         k_retina );
        }
        if ( !st.ok() )
        {
            if ( k_retina != nullptr )
            {
                clReleaseKernel( k_retina );
            }
            if ( k_slow_stdp != nullptr )
            {
                clReleaseKernel( k_slow_stdp );
            }
            if ( k_tick != nullptr )
            {
                clReleaseKernel( k_tick );
            }
            if ( k_canary != nullptr )
            {
                clReleaseKernel( k_canary );
            }
            return st;
        }
        h.kernel_canary = k_canary;
        h.kernel_tick = k_tick;
        h.kernel_slow_stdp = k_slow_stdp;
        h.kernel_retina = k_retina;
        return {};
    }

    // clImportMemoryARM is an extension entry point: resolved per platform, never linked directly (the tests binary
    // must not depend on libOpenCL). Fail-closed when the platform does not export it.
    Status resolve_import_memory_fn( cl_device_id dev, void*& out_fn ) noexcept
    {
        cl_platform_id platform = nullptr;
        if ( clGetDeviceInfo( dev, CL_DEVICE_PLATFORM, sizeof( cl_platform_id ), &platform, nullptr ) != CL_SUCCESS ||
             platform == nullptr )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: CL_DEVICE_PLATFORM query failed" );
        }
        out_fn = clGetExtensionFunctionAddressForPlatform( platform, "clImportMemoryARM" );
        if ( out_fn == nullptr )
        {
            return make_status( Errc::Unsupported, "biocore MaliOpenCl3: clImportMemoryARM entry point missing" );
        }
        return {};
    }

    Status init_opencl_runtime( const char* const ocl_cache_dir, const bool profiling, biocore::MaliOclDeviceHandles& h )
    {
        cl_device_id dev = nullptr;
        Status st = select_mali_gpu_device( dev );
        if ( !st.ok() )
        {
            return st;
        }
        st = verify_single_fp_config( dev, h.single_fp_config );
        if ( !st.ok() )
        {
            return st;
        }
        void* import_fn = nullptr;
        st = resolve_import_memory_fn( dev, import_fn );
        if ( !st.ok() )
        {
            return st;
        }
        cl_int err = CL_SUCCESS;
        cl_context ctx = clCreateContext( nullptr, 1u, &dev, nullptr, nullptr, &err );
        if ( err != CL_SUCCESS || ctx == nullptr )
        {
            if ( ctx != nullptr )
            {
                clReleaseContext( ctx );
            }
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clCreateContext failed" );
        }
        h.device = dev;
        h.context = ctx;
        h.import_memory_fn = import_fn;

        // CL_QUEUE_PROPERTIES 0 is the default in-order, non-profiling queue; profiling is a bench-only opt-in.
        const cl_queue_properties queue_flags = profiling ? CL_QUEUE_PROFILING_ENABLE : 0u;
        const std::array<cl_queue_properties, 5> queue_props = {
            CL_QUEUE_PRIORITY_KHR, CL_QUEUE_PRIORITY_LOW_KHR, CL_QUEUE_PROPERTIES, queue_flags, 0u,
        };
        cl_command_queue q = clCreateCommandQueueWithProperties( ctx, dev, queue_props.data(), &err );
        if ( err != CL_SUCCESS || q == nullptr )
        {
            if ( q != nullptr )
            {
                clReleaseCommandQueue( q );
            }
            return make_status( Errc::Failed, "biocore MaliOpenCl3: low-priority queue creation failed" );
        }
        h.queue = q;

        cl_program prog = nullptr;
        const std::string bin_path = std::string( ocl_cache_dir ) + "/biocore_step.cl30.bin";
        st = load_precompiled_binary( ctx, dev, bin_path, prog );
        if ( !st.ok() )
        {
            return st;
        }
        h.program = prog;
        return create_step_kernels( prog, h );
    }

    // Strictly device-only buffer allocation (zero CL_MEM_USE_HOST_PTR / zero host-ptr mapping).
    bool alloc_device_buf( cl_context ctx, const cl_mem_flags flags, const std::size_t bytes, void*& out ) noexcept
    {
        const std::size_t safe_bytes = std::max<std::size_t>( bytes, 16u );
        cl_int err = CL_SUCCESS;
        cl_mem mem = clCreateBuffer( ctx, flags, safe_bytes, nullptr, &err );
        if ( err != CL_SUCCESS || mem == nullptr )
        {
            if ( mem != nullptr )
            {
                clReleaseMemObject( mem );
            }
            return false;
        }
        out = mem;
        return true;
    }

    bool upload_buf( cl_command_queue queue, void* const mem, const void* const data, const std::size_t bytes ) noexcept
    {
        if ( bytes == 0u )
        {
            return true;
        }
        return clEnqueueWriteBuffer( queue, as_mem( mem ), CL_FALSE, 0u, bytes, data, 0u, nullptr, nullptr ) == CL_SUCCESS;
    }

    void split_fp64_to_dd( const double val, float& out_hi, float& out_lo ) noexcept
    {
        out_hi = static_cast<float>( val );
        out_lo = static_cast<float>( val - static_cast<double>( out_hi ) );
    }

    void set_bit_u64( uint64_t* const words, const uint32_t idx ) noexcept
    {
        words[idx >> 6u] |= ( 1uLL << ( idx & 63u ) );
    }

    uint32_t ceil_to_wg64( const uint32_t count ) noexcept
    {
        return ( ( count + kWorkGroupSize - 1u ) / kWorkGroupSize ) * kWorkGroupSize;
    }

    uint32_t ceil_to_tile16( const uint32_t count ) noexcept
    {
        return ( ( count + kTickNeurons - 1u ) / kTickNeurons ) * kTickNeurons;
    }

    std::size_t readback_words( const uint32_t ticks ) noexcept
    {
        return kRbSpkOff + ( static_cast<std::size_t>( ticks ) * kMaxTiles );
    }

    using biocore::ocl::set_arg;
    using biocore::ocl::set_mem_arg;

    Status validate_init_config( const biocore::BioBackendInitConfig& cfg, biocore::MaliOclInitTopology& out_params ) noexcept
    {
        if ( cfg.ocl_cache_dir == nullptr || cfg.ocl_cache_dir[0] == '\0' )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 requires precompiled ocl_cache_dir" );
        }
        if ( cfg.active_neurons == 0u || cfg.active_neurons > bion::kMaxNeuronsPool )
        {
            return make_status( Errc::Invalid, "biocore active_neurons out of bounds" );
        }
        if ( cfg.active_compartments < cfg.active_neurons || cfg.active_compartments > bion::kMaxCompsPool ||
             ( cfg.active_compartments % cfg.active_neurons ) != 0u )
        {
            return make_status( Errc::Invalid, "biocore active_compartments must be a valid multiple of active_neurons" );
        }
        const uint16_t comps_per_n = static_cast<uint16_t>( cfg.active_compartments / cfg.active_neurons );
        if ( comps_per_n == 0u || comps_per_n > kMaxCompsPerNeuron )
        {
            return make_status( Errc::Invalid, "biocore comps_per_neuron exceeds GPU register limit (8)" );
        }
        if ( cfg.active_synapses > bion::kMaxSynapsesPool || cfg.min_axonal_delay_ticks == 0u )
        {
            return make_status( Errc::Invalid, "biocore synapse count or axonal delay invalid" );
        }
        if ( cfg.min_axonal_delay_ticks > biocore::kMaxSynapseDelayTicks - biocore::kSynapseDelaySpreadTicks )
        {
            return make_status( Errc::Invalid, "biocore min_axonal_delay_ticks exceeds the uint16 synapse delay range" );
        }
        const uint32_t ring_depth = biocore::compute_delay_ring_depth(
            biocore::ring_max_axonal_delay_ticks( cfg.min_axonal_delay_ticks ),
            cfg.min_axonal_delay_ticks );
        const uint32_t max_delay_ticks = biocore::actual_max_axonal_delay_ticks( cfg.min_axonal_delay_ticks );
        if ( ring_depth == 0u || ring_depth < max_delay_ticks + cfg.min_axonal_delay_ticks )
        {
            return make_status( Errc::Invalid, "biocore axonal delay too large for the delay ring" );
        }
        const biocore::BucketSpec bucket { cfg.active_neurons, comps_per_n };
        const biocore::LayoutBudgetResult budget = biocore::compute_l2_budget( &bucket, 1u, cfg.active_synapses, ring_depth );
        if ( !budget.within_l2_budget )
        {
            return make_status( Errc::Invalid, "biocore topology exceeds 768 KiB L2 hot budget" );
        }
        out_params.active_neurons = cfg.active_neurons;
        out_params.comps_per_neuron = comps_per_n;
        out_params.active_compartments = cfg.active_compartments;
        out_params.active_synapses = cfg.active_synapses;
        out_params.min_axonal_delay_ticks = cfg.min_axonal_delay_ticks;
        out_params.n_padded = budget.n_padded;
        out_params.c_padded = budget.c_padded;
        out_params.delay_ring_depth = ring_depth;
        out_params.max_fused_ticks = std::max<uint32_t>( 20u, cfg.min_axonal_delay_ticks );
        out_params.w_hot_bytes = budget.w_hot_bytes;
        return {};
    }

    Status allocate_all_buffers( const biocore::MaliOclInitTopology& p,
                                 biocore::MaliOclDeviceHandles& h,
                                 biocore::MaliOclInitStaging& staging )
    {
        cl_context ctx = as_context( h.context );
        const std::size_t syn_cnt = std::max<std::size_t>( p.syn_slots, 1u );
        const std::size_t syn_words = std::max<std::size_t>( ( static_cast<std::size_t>( p.syn_slots ) + 63u ) / 64u, 1u );
        const std::size_t tile_ptr_len = ( static_cast<std::size_t>( p.n_padded ) / kTickNeurons ) + 1u;
        const std::size_t ring_words = static_cast<std::size_t>( p.delay_ring_depth ) * kRingWordsPerSlot;
        const std::size_t rb_len = readback_words( p.max_fused_ticks );
        const std::size_t c_pad = p.c_padded;
        const std::size_t n_pad = p.n_padded;

        const bool alloc_ok =
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, 6u * sizeof( uint64_t ), h.buf_active_mask ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, syn_words * sizeof( uint64_t ), h.buf_syn_active ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, tile_ptr_len * sizeof( uint32_t ), h.buf_syn_tile_ptr ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, syn_cnt * sizeof( uint16_t ), h.buf_syn_pre_neuron ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, syn_cnt * sizeof( uint16_t ), h.buf_syn_post_comp ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, syn_cnt * sizeof( uint16_t ), h.buf_syn_delay_ticks ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, syn_cnt * sizeof( uint8_t ), h.buf_syn_type ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, syn_cnt * sizeof( float ), h.buf_w_curr ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, syn_cnt * sizeof( float ), h.buf_w_late ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, syn_cnt * sizeof( float ), h.buf_pre_trace ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, syn_cnt * sizeof( float ), h.buf_e_ij ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, c_pad * sizeof( int32_t ), h.buf_parent_local ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, c_pad * sizeof( float ), h.buf_cm ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, c_pad * sizeof( float ), h.buf_g_axial ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, c_pad * 2u * sizeof( float ), h.buf_v_m ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, n_pad * sizeof( float ), h.buf_gate_m ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, n_pad * sizeof( float ), h.buf_gate_h ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, n_pad * sizeof( float ), h.buf_gate_n ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, c_pad * biocore::kIonCount * 2u * sizeof( float ), h.buf_ion_intra ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, c_pad * biocore::kIonCount * 2u * sizeof( float ), h.buf_ion_extra ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, n_pad * 2u * sizeof( float ), h.buf_neuron_ext_current ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, n_pad * sizeof( float ), h.buf_neuron_prev_v ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, n_pad * sizeof( float ), h.buf_post_trace ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, n_pad * sizeof( float ), h.buf_firing_rate_ema ) &&
            alloc_device_buf( ctx, CL_MEM_READ_ONLY, n_pad * sizeof( float ), h.buf_homeo_scale ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, c_pad * sizeof( float ), h.buf_comp_i_syn ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, ring_words * sizeof( uint64_t ), h.buf_d_ring ) &&
            alloc_device_buf( ctx, CL_MEM_READ_WRITE, rb_len * sizeof( uint32_t ), h.buf_readback );
        if ( !alloc_ok )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: device buffer allocation failed" );
        }
        staging.host_ext_current.assign( n_pad * 2u, 0.0f );  // float2 hi/lo per neuron
        staging.host_ext_sum.assign( n_pad, 0.0 );
        staging.host_readback.assign( rb_len, 0u );
        staging.host_vm_dd.assign( c_pad * 2u, 0.0f );
        staging.host_prev_v.assign( n_pad, static_cast<float>( kRestVmMv ) );
        staging.grn_matrix.assign(
            static_cast<std::size_t>( biocore::kGrnGeneCount ) * static_cast<std::size_t>( p.active_neurons ), 0.5 );
        staging.homeo_scale.assign( p.active_neurons, 1.0 );
        staging.host_homeo_scale.assign( n_pad, 1.0f );
        return {};
    }

    Status upload_compartment_state( const biocore::MaliOclInitTopology& p,
                                     const biocore::MaliOclDeviceHandles& h,
                                     biocore::MaliOclInitStaging& staging )
    {
        cl_command_queue q = as_queue( h.queue );
        std::array<uint64_t, 6u> active_mask {};
        std::vector<int32_t> parent_local( p.c_padded, -1 );
        std::vector<float> cm( p.c_padded, kCapUfCm2 );
        std::vector<float> g_axial( p.c_padded, 0.0f );
        std::vector<float> ion_intra( static_cast<std::size_t>( p.c_padded ) * biocore::kIonCount * 2u, 0.0f );
        std::vector<float> ion_extra( static_cast<std::size_t>( p.c_padded ) * biocore::kIonCount * 2u, 0.0f );
        staging.m_total_ref_mol.fill( 0.0 );

        for ( uint16_t n = 0u; n < p.active_neurons; ++n )
        {
            set_bit_u64( active_mask.data(), n );
            for ( uint16_t lc = 0u; lc < p.comps_per_neuron; ++lc )
            {
                const std::size_t slot = biocore::aosoa16_offset( n, lc, p.comps_per_neuron );
                parent_local[slot] = static_cast<int32_t>( lc ) - 1;
                cm[slot] = kCapUfCm2;
                g_axial[slot] = ( lc == 0u ) ? 0.0f : kAxialConductance;
                split_fp64_to_dd( kRestVmMv, staging.host_vm_dd[slot * 2u], staging.host_vm_dd[( slot * 2u ) + 1u] );
                for ( uint32_t ion = 0u; ion < biocore::kIonCount; ++ion )
                {
                    const std::size_t io = ( static_cast<std::size_t>( ion ) * p.c_padded ) + slot;
                    split_fp64_to_dd( biocore::kRestIntraMol[ion], ion_intra[io * 2u], ion_intra[( io * 2u ) + 1u] );
                    split_fp64_to_dd( biocore::kRestExtraMol[ion], ion_extra[io * 2u], ion_extra[( io * 2u ) + 1u] );
                    staging.m_total_ref_mol[ion] += biocore::kRestIntraMol[ion] + biocore::kRestExtraMol[ion];
                }
            }
        }
        const std::vector<float> zeros_n( p.n_padded, 0.0f );
        const std::vector<float> zeros_c( p.c_padded, 0.0f );
        const std::vector<float> gm_init( p.n_padded, kInitGateM );
        const std::vector<float> gh_init( p.n_padded, kInitGateH );
        const std::vector<float> gn_init( p.n_padded, kInitGateN );
        const std::vector<uint64_t> d_ring_zero( static_cast<std::size_t>( p.delay_ring_depth ) * kRingWordsPerSlot, 0uLL );

        const bool ok =
            upload_buf( q, h.buf_active_mask, active_mask.data(), active_mask.size() * sizeof( uint64_t ) ) &&
            upload_buf( q, h.buf_parent_local, parent_local.data(), parent_local.size() * sizeof( int32_t ) ) &&
            upload_buf( q, h.buf_cm, cm.data(), cm.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_g_axial, g_axial.data(), g_axial.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_v_m, staging.host_vm_dd.data(), staging.host_vm_dd.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_gate_m, gm_init.data(), gm_init.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_gate_h, gh_init.data(), gh_init.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_gate_n, gn_init.data(), gn_init.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_ion_intra, ion_intra.data(), ion_intra.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_ion_extra, ion_extra.data(), ion_extra.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_neuron_ext_current, staging.host_ext_current.data(),
                        staging.host_ext_current.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_neuron_prev_v, staging.host_prev_v.data(), staging.host_prev_v.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_post_trace, zeros_n.data(), zeros_n.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_firing_rate_ema, zeros_n.data(), zeros_n.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_homeo_scale, staging.host_homeo_scale.data(),
                        staging.host_homeo_scale.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_comp_i_syn, zeros_c.data(), zeros_c.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_d_ring, d_ring_zero.data(), d_ring_zero.size() * sizeof( uint64_t ) ) &&
            upload_buf( q, h.buf_readback, staging.host_readback.data(), staging.host_readback.size() * sizeof( uint32_t ) );
        const cl_int fin = clFinish( q );
        return ( ok && fin == CL_SUCCESS ) ? Status {}
                                           : make_status( Errc::Failed, "biocore MaliOpenCl3: compartment state upload failed" );
    }

    uint32_t synthetic_post_neuron( const uint32_t s, const uint32_t neurons ) noexcept
    {
        const uint32_t pre = s % neurons;
        return ( pre + 1u + ( s / neurons ) ) % neurons;
    }

    // Per-tile slot offsets (tiles + 1 entries); fails closed if the padded synapse slots alone exceed the L2 hot budget.
    Status build_tile_ptr( const biocore::MaliOclInitTopology& p, std::vector<uint32_t>& tile_ptr )
    {
        const uint32_t cpn = p.comps_per_neuron;
        const uint32_t tiles = p.n_padded / kTickNeurons;
        std::vector<uint32_t> degree( p.n_padded, 0u );
        for ( uint32_t s = 0u; s < p.active_synapses; ++s )
        {
            ++degree[synthetic_post_neuron( s, p.active_neurons )];
        }
        tile_ptr.assign( static_cast<std::size_t>( tiles ) + 1u, 0u );
        for ( uint32_t t = 0u; t < tiles; ++t )
        {
            const auto first = degree.begin() + ( static_cast<std::ptrdiff_t>( t ) * static_cast<std::ptrdiff_t>( kTickNeurons ) );
            const uint32_t max_deg = *std::max_element( first, first + static_cast<std::ptrdiff_t>( kTickNeurons ) );
            const uint64_t steps = ( static_cast<uint64_t>( max_deg ) + cpn - 1u ) / cpn;
            const uint64_t next = tile_ptr[t] + ( steps * cpn * kTickNeurons );
            if ( next > ( biocore::kL2HotBudgetBytes / biocore::kBytesPerSynapse ) )
            {
                return make_status( Errc::Invalid, "biocore tile-transposed synapse layout exceeds 768 KiB L2 hot budget" );
            }
            tile_ptr[static_cast<std::size_t>( t ) + 1u] = static_cast<uint32_t>( next );
        }
        return {};
    }

    // Tile-transposed AoSoA-16 CSR: the k-th incoming synapse (ascending canonical id) of tile neuron nl sits at slot
    // tile_ptr[t] + (k / cpn) * cpn * 16 + (k % cpn) * 16 + nl, so sub-group lc = k % cpn owns it (same ownership and
    // per-lane accumulation order as the per-neuron CSR) and each sub-group step reads 16 consecutive slots. Tiles are
    // padded to ceil(max_degree / cpn) steps; padding slots stay inactive (syn_active bit 0, w = 0).
    Status build_synapse_layout( biocore::MaliOclInitTopology& p, biocore::MaliOclInitStaging& staging )
    {
        const uint32_t cpn = p.comps_per_neuron;
        std::vector<uint32_t> tile_ptr {};
        const Status tile_st = build_tile_ptr( p, tile_ptr );
        if ( !tile_st.ok() )
        {
            return tile_st;
        }
        const std::size_t tiles = tile_ptr.size() - 1u;
        const uint32_t slots = tile_ptr[tiles];
        const biocore::BucketSpec bucket { p.active_neurons, p.comps_per_neuron };
        const biocore::LayoutBudgetResult budget = biocore::compute_l2_budget( &bucket, 1u, slots, p.delay_ring_depth );
        // W_hot also covers per-tile CSR offsets, packed readback, DD lo word of ext_current, homeo_scale, comp_i_syn.
        const std::size_t tile_ptr_bytes = tile_ptr.size() * sizeof( uint32_t );
        const std::size_t readback_bytes = readback_words( p.max_fused_ticks ) * sizeof( uint32_t );
        const std::size_t ext_dd_extra_bytes = static_cast<std::size_t>( p.n_padded ) * sizeof( float );
        const std::size_t homeo_scale_bytes = static_cast<std::size_t>( p.n_padded ) * sizeof( float );
        const std::size_t comp_isyn_bytes = static_cast<std::size_t>( p.c_padded ) * sizeof( float );
        const std::size_t w_hot_total = static_cast<std::size_t>( budget.w_hot_bytes ) + tile_ptr_bytes + readback_bytes +
                                        ext_dd_extra_bytes + homeo_scale_bytes + comp_isyn_bytes;
        if ( w_hot_total > biocore::kL2HotBudgetBytes )
        {
            return make_status( Errc::Invalid,
                                "biocore tile-transposed layout + tile_ptr + readback exceeds 768 KiB L2 hot budget" );
        }
        std::vector<uint32_t> rank( p.n_padded, 0u );
        std::vector<uint32_t> canon_to_slot( p.active_synapses, 0u );
        for ( uint32_t s = 0u; s < p.active_synapses; ++s )
        {
            const uint32_t post_n = synthetic_post_neuron( s, p.active_neurons );
            const uint32_t k = rank[post_n]++;
            canon_to_slot[s] = tile_ptr[post_n / kTickNeurons] + ( ( k / cpn ) * cpn * kTickNeurons ) +
                               ( ( k % cpn ) * kTickNeurons ) + ( post_n % kTickNeurons );
        }
        p.syn_slots = slots;
        p.w_hot_bytes = static_cast<uint32_t>( w_hot_total );
        staging.syn_tile_ptr.swap( tile_ptr );
        staging.syn_canonical_to_slot.swap( canon_to_slot );
        return {};
    }

    Status upload_synapse_csr_state( const biocore::MaliOclInitTopology& p,
                                     const biocore::MaliOclDeviceHandles& h,
                                     const biocore::MaliOclInitStaging& staging )
    {
        cl_command_queue q = as_queue( h.queue );
        const std::size_t slot_cnt = std::max<std::size_t>( p.syn_slots, 1u );
        std::vector<uint64_t> syn_active( std::max<std::size_t>( ( slot_cnt + 63u ) / 64u, 1u ), 0uLL );
        std::vector<uint16_t> syn_pre( slot_cnt, 0u );
        std::vector<uint16_t> syn_post( slot_cnt, 0u );
        std::vector<uint16_t> syn_delay( slot_cnt, p.min_axonal_delay_ticks );
        std::vector<uint8_t> syn_type( slot_cnt, 0u );
        std::vector<float> w_init( slot_cnt, 0.0f );

        for ( uint32_t s = 0u; s < p.active_synapses; ++s )
        {
            const uint32_t slot = staging.syn_canonical_to_slot[s];
            set_bit_u64( syn_active.data(), slot );
            const uint32_t post_n = synthetic_post_neuron( s, p.active_neurons );
            syn_pre[slot] = static_cast<uint16_t>( s % p.active_neurons );
            syn_post[slot] = static_cast<uint16_t>(
                ( post_n * p.comps_per_neuron ) +
                ( ( p.comps_per_neuron > 1u ) ? ( 1u + ( s % ( p.comps_per_neuron - 1u ) ) ) : 0u ) );
            syn_delay[slot] = static_cast<uint16_t>( p.min_axonal_delay_ticks + ( s % 4u ) );
            syn_type[slot] = ( ( s % 5u ) == 4u ) ? 1u : 0u;
            w_init[slot] = static_cast<float>( biocore::canonical_synapse_init_weight( s ) );
        }
        const std::vector<float> zeros_syn( slot_cnt, 0.0f );
        const std::vector<uint32_t>& tile_ptr = staging.syn_tile_ptr;

        const bool ok =
            upload_buf( q, h.buf_syn_active, syn_active.data(), syn_active.size() * sizeof( uint64_t ) ) &&
            upload_buf( q, h.buf_syn_tile_ptr, tile_ptr.data(), tile_ptr.size() * sizeof( uint32_t ) ) &&
            upload_buf( q, h.buf_syn_pre_neuron, syn_pre.data(), syn_pre.size() * sizeof( uint16_t ) ) &&
            upload_buf( q, h.buf_syn_post_comp, syn_post.data(), syn_post.size() * sizeof( uint16_t ) ) &&
            upload_buf( q, h.buf_syn_delay_ticks, syn_delay.data(), syn_delay.size() * sizeof( uint16_t ) ) &&
            upload_buf( q, h.buf_syn_type, syn_type.data(), syn_type.size() * sizeof( uint8_t ) ) &&
            upload_buf( q, h.buf_w_curr, w_init.data(), w_init.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_w_late, w_init.data(), w_init.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_pre_trace, zeros_syn.data(), zeros_syn.size() * sizeof( float ) ) &&
            upload_buf( q, h.buf_e_ij, zeros_syn.data(), zeros_syn.size() * sizeof( float ) );
        const cl_int fin = clFinish( q );
        return ( ok && fin == CL_SUCCESS ) ? Status {}
                                           : make_status( Errc::Failed, "biocore MaliOpenCl3: synapse CSR state upload failed" );
    }

    // Dynamic __local block of biocore_tick_neuron (kernel arg 36), comps = cpn * 16 tile compartments:
    // v / rhs / inv_d / factor (4 x comps float2, reused for epilogue ion-total tree reduction)
    // + per-lane synaptic current partials (cpn x comps float, reused for epilogue subgroup invariant partials).
    std::size_t tick_dynamic_local_bytes( const uint32_t cpn ) noexcept
    {
        const std::size_t comps = static_cast<std::size_t>( cpn ) * kTickNeurons;
        return ( 4u * comps * 2u * sizeof( float ) ) + ( cpn * comps * sizeof( float ) );
    }

    // biocore_tick_neuron maps one sub-group per compartment slot of a 16-neuron tile; fail closed unless the driver
    // compiles local size (16, cpn, 1) into exactly cpn sub-groups of 16 lanes (the kernel re-checks this per launch).
    Status verify_tick_subgroup_layout( const biocore::MaliOclDeviceHandles& h, const uint16_t cpn ) noexcept
    {
        const std::array<std::size_t, 3u> lsize{ kTickNeurons, cpn, 1u };
        std::size_t max_sg = 0u;
        std::size_t sg_count = 0u;
        cl_device_id dev = static_cast<cl_device_id>( h.device );
        cl_kernel k = as_kernel( h.kernel_tick );
        const bool q_ok =
            clGetKernelSubGroupInfo( k, dev, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE, sizeof( lsize ), lsize.data(),
                                     sizeof( max_sg ), &max_sg, nullptr ) == CL_SUCCESS &&
            clGetKernelSubGroupInfo( k, dev, CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE, sizeof( lsize ), lsize.data(),
                                     sizeof( sg_count ), &sg_count, nullptr ) == CL_SUCCESS;
        if ( !q_ok || max_sg != kTickNeurons || sg_count != cpn )
        {
            return make_status( Errc::Unsupported, "biocore MaliOpenCl3: tick kernel sub-group layout is not (16 x cpn)" );
        }
        return {};
    }

    // Arguments that never change after init are bound once here (cl_kernel keeps them); step_fused only rebinds the
    // per-step scalars (tick: 5 base_cursor, 6 tick_count, 8 dt_ms, 9 gate; slow STDP: 1 da_delta, 2 gate).
    bool bind_tick_invariant_args( const biocore::MaliOclDeviceHandles& h, const biocore::MaliOclInitTopology& p ) noexcept
    {
        cl_kernel k = as_kernel( h.kernel_tick );
        const uint32_t n_act = p.active_neurons;
        const uint32_t c_per_n = p.comps_per_neuron;
        const uint32_t max_delay = biocore::actual_max_axonal_delay_ticks( p.min_axonal_delay_ticks );
        return set_arg( k, 0u, n_act ) && set_arg( k, 1u, c_per_n ) && set_arg( k, 2u, p.syn_slots ) &&
               set_arg( k, 3u, p.c_padded ) && set_arg( k, 4u, p.delay_ring_depth ) && set_arg( k, 7u, p.max_fused_ticks ) &&
               set_mem_arg( k, 10u, h.buf_active_mask ) && set_mem_arg( k, 11u, h.buf_syn_active ) &&
               set_mem_arg( k, 12u, h.buf_syn_tile_ptr ) && set_mem_arg( k, 13u, h.buf_syn_pre_neuron ) &&
               set_mem_arg( k, 14u, h.buf_syn_post_comp ) && set_mem_arg( k, 15u, h.buf_syn_delay_ticks ) &&
               set_mem_arg( k, 16u, h.buf_syn_type ) && set_mem_arg( k, 17u, h.buf_w_curr ) &&
               set_mem_arg( k, 18u, h.buf_pre_trace ) && set_mem_arg( k, 19u, h.buf_e_ij ) &&
               set_mem_arg( k, 20u, h.buf_parent_local ) && set_mem_arg( k, 21u, h.buf_cm ) &&
               set_mem_arg( k, 22u, h.buf_g_axial ) && set_mem_arg( k, 23u, h.buf_v_m ) &&
               set_mem_arg( k, 24u, h.buf_gate_m ) && set_mem_arg( k, 25u, h.buf_gate_h ) &&
               set_mem_arg( k, 26u, h.buf_gate_n ) && set_mem_arg( k, 27u, h.buf_ion_intra ) &&
               set_mem_arg( k, 28u, h.buf_ion_extra ) && set_mem_arg( k, 29u, h.buf_neuron_ext_current ) &&
               set_mem_arg( k, 30u, h.buf_neuron_prev_v ) && set_mem_arg( k, 31u, h.buf_post_trace ) &&
               set_mem_arg( k, 32u, h.buf_firing_rate_ema ) && set_mem_arg( k, 33u, h.buf_d_ring ) &&
               set_mem_arg( k, 34u, h.buf_readback ) && set_arg( k, 35u, max_delay ) &&
               ( clSetKernelArg( k, 36u, tick_dynamic_local_bytes( c_per_n ), nullptr ) == CL_SUCCESS ) &&
               set_mem_arg( k, 37u, h.buf_homeo_scale ) && set_mem_arg( k, 39u, h.buf_comp_i_syn );
    }

    bool bind_slow_stdp_invariant_args( const biocore::MaliOclDeviceHandles& h, const biocore::MaliOclInitTopology& p ) noexcept
    {
        cl_kernel k = as_kernel( h.kernel_slow_stdp );
        return set_arg( k, 0u, p.syn_slots ) && set_mem_arg( k, 3u, h.buf_syn_active ) &&
               set_mem_arg( k, 4u, h.buf_syn_type ) && set_mem_arg( k, 5u, h.buf_e_ij ) &&
               set_mem_arg( k, 6u, h.buf_w_curr ) && set_mem_arg( k, 7u, h.buf_w_late ) &&
               set_mem_arg( k, 8u, h.buf_readback );
    }

    // Arguments 1..8 of biocore_retina_y8_inject are fixed between init and reset; only the Y8 cl_mem (arg 0) is
    // bound per step.
    bool bind_retina_invariant_args( const biocore::MaliOclDeviceHandles& h,
                                     const biocore::RetinaGeometry& geo,
                                     const uint32_t active_neurons ) noexcept
    {
        cl_kernel k = as_kernel( h.kernel_retina );
        return set_arg( k, 1u, geo.stride_bytes ) && set_arg( k, 2u, geo.cell_w ) && set_arg( k, 3u, geo.cell_h ) &&
               set_arg( k, 4u, geo.off_x ) && set_arg( k, 5u, geo.off_y ) && set_arg( k, 6u, active_neurons ) &&
               set_arg( k, 7u, biocore::kRetinaGainNa ) && set_mem_arg( k, 8u, h.buf_neuron_ext_current );
    }

    // Zero-copy import of a borrowed dma-buf fd (cl_arm_import_memory_dma_buf). The driver takes its own dma-buf
    // reference, so the caller keeps ownership of the fd. Host data consistency is mandatory (fail-closed): no silent
    // fallback to non-coherent import.
    Status import_dma_buf( const biocore::MaliOclDeviceHandles& h, const int fd, const uint64_t size, void*& out_mem ) noexcept
    {
        const auto import_fn = reinterpret_cast<clImportMemoryARM_fn>( h.import_memory_fn );
        int fd_arg = fd;
        const std::array<cl_import_properties_arm, 5u> coherent { CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_DMA_BUF_ARM,
                                                                   CL_IMPORT_DMA_BUF_DATA_CONSISTENCY_WITH_HOST_ARM,
                                                                   CL_TRUE, 0 };
        const std::size_t bytes = static_cast<std::size_t>( size );
        cl_int err = CL_SUCCESS;
        cl_mem mem = import_fn( as_context( h.context ), CL_MEM_READ_ONLY, coherent.data(), &fd_arg, bytes, &err );
        if ( err != CL_SUCCESS || mem == nullptr )
        {
            if ( mem != nullptr )
            {
                clReleaseMemObject( mem );
            }
            return make_status( Errc::Failed, "biocore MaliOpenCl3: coherent clImportMemoryARM(dma-buf) failed" );
        }
        out_mem = mem;
        return {};
    }

    Status run_canary_handles( const biocore::MaliOclDeviceHandles& h ) noexcept
    {
        if ( h.context == nullptr || h.queue == nullptr || h.kernel_canary == nullptr )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 canary requires initialized OpenCL context" );
        }
        cl_context ctx = as_context( h.context );
        cl_command_queue q = as_queue( h.queue );
        cl_kernel k = as_kernel( h.kernel_canary );

        const std::array<float, 4> host_in = {
            1.0f,
            5.9604644775390625e-8f,
            1.0000001192092896f,
            1.0000001192092896f,
        };
        std::array<float, 4> host_out { 0.0f, 0.0f, 0.0f, 0.0f };
        cl_int err = CL_SUCCESS;
        cl_mem buf_in = clCreateBuffer( ctx, CL_MEM_READ_ONLY, sizeof( host_in ), nullptr, &err );
        cl_mem buf_out = ( err == CL_SUCCESS ) ? clCreateBuffer( ctx, CL_MEM_WRITE_ONLY, sizeof( host_out ), nullptr, &err ) : nullptr;
        bool ok = ( err == CL_SUCCESS && buf_in != nullptr && buf_out != nullptr );
        if ( ok )
        {
            ok = ( clEnqueueWriteBuffer( q, buf_in, CL_TRUE, 0u, sizeof( host_in ), host_in.data(), 0u, nullptr, nullptr ) ==
                   CL_SUCCESS ) &&
                 ( clSetKernelArg( k, 0u, sizeof( cl_mem ), &buf_in ) == CL_SUCCESS ) &&
                 ( clSetKernelArg( k, 1u, sizeof( cl_mem ), &buf_out ) == CL_SUCCESS );
        }
        if ( ok )
        {
            const std::size_t gsize = 1u;
            ok = ( clEnqueueNDRangeKernel( q, k, 1u, nullptr, &gsize, nullptr, 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                 ( clEnqueueReadBuffer( q, buf_out, CL_TRUE, 0u, sizeof( host_out ), host_out.data(), 0u, nullptr, nullptr ) ==
                   CL_SUCCESS );
        }
        if ( buf_out != nullptr )
        {
            clReleaseMemObject( buf_out );
        }
        if ( buf_in != nullptr )
        {
            clReleaseMemObject( buf_in );
        }
        if ( !ok )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: DD canary execution failed" );
        }
        const bool ts_ok =
            ( host_out[0] == kExpectedTsHi ) && ( host_out[1] != 0.0f ) && ( std::fabs( host_out[1] - host_in[1] ) <= 1.0e-12f );
        const bool tp_ok = ( host_out[2] == kExpectedTpHi ) && ( host_out[3] == kExpectedTpLo );
        if ( !ts_ok || !tp_ok )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: DD FP_CONTRACT OFF canary mismatch" );
        }
        return {};
    }
    // Bench-only silicon DD oracle (see MaliOpenCl3Backend::run_dd_oracle): biocore_dd_oracle is compiled into the
    // production program from kernels/dd_math.clh, so the same binary and build options are measured.
    Status run_dd_oracle_handles( const biocore::MaliOclDeviceHandles& h,
                                  const uint32_t* ops,
                                  const float* in4,
                                  const std::size_t count,
                                  float* out2 ) noexcept
    {
        if ( h.context == nullptr || h.queue == nullptr || h.program == nullptr || ops == nullptr || in4 == nullptr ||
             out2 == nullptr || count == 0u || count > ( std::numeric_limits<std::size_t>::max() / ( 4u * sizeof( float ) ) ) )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 dd oracle requires init and valid non-empty buffers" );
        }
        cl_context ctx = as_context( h.context );
        cl_command_queue q = as_queue( h.queue );
        cl_int err = CL_SUCCESS;
        cl_kernel k = clCreateKernel( as_program( h.program ), "biocore_dd_oracle", &err );
        const std::size_t ops_bytes = count * sizeof( uint32_t );
        const std::size_t in_bytes = count * 4u * sizeof( float );
        const std::size_t out_bytes = count * 2u * sizeof( float );
        cl_mem b_ops = ( err == CL_SUCCESS ) ? clCreateBuffer( ctx, CL_MEM_READ_ONLY, ops_bytes, nullptr, &err ) : nullptr;
        cl_mem b_in = ( err == CL_SUCCESS ) ? clCreateBuffer( ctx, CL_MEM_READ_ONLY, in_bytes, nullptr, &err ) : nullptr;
        cl_mem b_out = ( err == CL_SUCCESS ) ? clCreateBuffer( ctx, CL_MEM_WRITE_ONLY, out_bytes, nullptr, &err ) : nullptr;
        bool ok = ( err == CL_SUCCESS && k != nullptr && b_ops != nullptr && b_in != nullptr && b_out != nullptr );
        if ( ok )
        {
            ok = ( clEnqueueWriteBuffer( q, b_ops, CL_TRUE, 0u, ops_bytes, ops, 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                 ( clEnqueueWriteBuffer( q, b_in, CL_TRUE, 0u, in_bytes, in4, 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                 ( clSetKernelArg( k, 0u, sizeof( cl_mem ), &b_ops ) == CL_SUCCESS ) &&
                 ( clSetKernelArg( k, 1u, sizeof( cl_mem ), &b_in ) == CL_SUCCESS ) &&
                 ( clSetKernelArg( k, 2u, sizeof( cl_mem ), &b_out ) == CL_SUCCESS );
        }
        if ( ok )
        {
            ok = ( clEnqueueNDRangeKernel( q, k, 1u, nullptr, &count, nullptr, 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                 ( clEnqueueReadBuffer( q, b_out, CL_TRUE, 0u, out_bytes, out2, 0u, nullptr, nullptr ) == CL_SUCCESS );
        }
        const std::array<cl_mem, 3> bufs { b_ops, b_in, b_out };
        for ( cl_mem b : bufs )
        {
            if ( b != nullptr )
            {
                clReleaseMemObject( b );
            }
        }
        if ( k != nullptr )
        {
            clReleaseKernel( k );
        }
        if ( !ok )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: DD oracle execution failed" );
        }
        return {};
    }

    // Blocking readback of `count` floats of `buf` into `scratch` (bench-only parity export; allocates).
    bool read_floats( cl_command_queue q, void* const buf, const std::size_t count, std::vector<float>& scratch )
    {
        scratch.assign( count, 0.0f );
        return ( count == 0u ) ||
               ( clEnqueueReadBuffer( q, as_mem( buf ), CL_TRUE, 0u, count * sizeof( float ), scratch.data(), 0u, nullptr,
                                      nullptr ) == CL_SUCCESS );
    }

    // Builds every OpenCL resource and host staging buffer into the caller's RAII-guarded locals, in dependency order;
    // the first failure short-circuits the rest. Binds the invariant kernel arguments last (buffers are final by then).
    Status build_scoped_resources( const char* const ocl_cache_dir,
                                   const bool profiling,
                                   biocore::MaliOclInitTopology& params,
                                   biocore::MaliOclScopedHandles& scoped,
                                   biocore::MaliOclInitStaging& staging )
    {
        Status st = build_synapse_layout( params, staging );
        if ( st.ok() )
        {
            st = init_opencl_runtime( ocl_cache_dir, profiling, scoped.handles );
        }
        if ( st.ok() )
        {
            st = allocate_all_buffers( params, scoped.handles, staging );
        }
        if ( st.ok() )
        {
            st = upload_compartment_state( params, scoped.handles, staging );
        }
        if ( st.ok() )
        {
            st = upload_synapse_csr_state( params, scoped.handles, staging );
        }
        if ( st.ok() )
        {
            st = verify_tick_subgroup_layout( scoped.handles, params.comps_per_neuron );
        }
        if ( st.ok() )
        {
            st = run_canary_handles( scoped.handles );
        }
        if ( st.ok() && !( bind_tick_invariant_args( scoped.handles, params ) &&
                           bind_slow_stdp_invariant_args( scoped.handles, params ) ) )
        {
            st = make_status( Errc::Failed, "biocore MaliOpenCl3: binding invariant kernel arguments failed" );
        }
        return st;
    }

    bool read_floats_as_double( cl_command_queue q, void* const buf, const std::size_t count, std::vector<float>& scratch,
                                std::vector<double>& out )
    {
        if ( !read_floats( q, buf, count, scratch ) )
        {
            return false;
        }
        out.assign( scratch.begin(), scratch.end() );
        return true;
    }

    // Tile-transposed synapse slots -> canonical synapse order (FP64).
    bool read_slots_as_double( cl_command_queue q, void* const buf, const std::size_t slots,
                               const std::vector<uint32_t>& canonical_to_slot, std::vector<float>& scratch,
                               std::vector<double>& out )
    {
        if ( !read_floats( q, buf, slots, scratch ) )
        {
            return false;
        }
        out.assign( canonical_to_slot.size(), 0.0 );
        for ( std::size_t s = 0u; s < canonical_to_slot.size(); ++s )
        {
            out[s] = scratch[canonical_to_slot[s]];
        }
        return true;
    }

    // DD (hi, lo) membrane voltages in AoSoA-16 order -> canonical [n * cpn + lc] FP64.
    void unpack_vm_dd_to_fp64( const std::vector<float>& vm_dd, const uint16_t neurons, const uint16_t cpn,
                               double* const out ) noexcept
    {
        for ( uint16_t n = 0u; n < neurons; ++n )
        {
            for ( uint16_t lc = 0u; lc < cpn; ++lc )
            {
                const std::size_t flat = ( static_cast<std::size_t>( n ) * cpn ) + lc;
                const std::size_t slot = biocore::aosoa16_offset( n, lc, cpn );
                out[flat] = static_cast<double>( vm_dd[slot * 2u] ) + static_cast<double>( vm_dd[( slot * 2u ) + 1u] );
            }
        }
    }

    // DD (hi, lo) ion pools in AoSoA-16 order -> canonical [comp * kIonCount + ion] FP64.
    void dd_ions_to_canonical( const std::vector<float>& dd, const uint16_t neurons, const uint16_t cpn, const uint32_t c_padded,
                               std::vector<double>& out )
    {
        out.assign( static_cast<std::size_t>( neurons ) * cpn * biocore::kIonCount, 0.0 );
        for ( std::size_t i = 0u; i < out.size(); ++i )
        {
            const std::size_t comp = i / biocore::kIonCount;
            const std::size_t ion = i % biocore::kIonCount;
            const std::size_t slot =
                biocore::aosoa16_offset( static_cast<uint32_t>( comp / cpn ), static_cast<uint32_t>( comp % cpn ), cpn );
            const std::size_t io = ( ion * c_padded ) + slot;
            out[i] = static_cast<double>( dd[io * 2u] ) + static_cast<double>( dd[( io * 2u ) + 1u] );
        }
    }

    bool read_dd_ions( cl_command_queue q, void* const buf, const uint16_t neurons, const uint16_t cpn, const uint32_t c_padded,
                       std::vector<float>& scratch, std::vector<double>& out )
    {
        if ( !read_floats( q, buf, static_cast<std::size_t>( c_padded ) * biocore::kIonCount * 2u, scratch ) )
        {
            return false;
        }
        dd_ions_to_canonical( scratch, neurons, cpn, c_padded, out );
        return true;
    }

    bool read_comp_floats_as_double( cl_command_queue q, void* const buf, const uint16_t neurons, const uint16_t cpn,
                                     const uint32_t c_padded, std::vector<float>& scratch, std::vector<double>& out )
    {
        if ( !read_floats( q, buf, static_cast<std::size_t>( c_padded ), scratch ) )
        {
            return false;
        }
        out.assign( static_cast<std::size_t>( neurons ) * cpn, 0.0 );
        for ( uint16_t n = 0u; n < neurons; ++n )
        {
            for ( uint16_t lc = 0u; lc < cpn; ++lc )
            {
                const std::size_t flat = ( static_cast<std::size_t>( n ) * cpn ) + lc;
                const std::size_t slot = biocore::aosoa16_offset( n, lc, cpn );
                out[flat] = static_cast<double>( scratch[slot] );
            }
        }
        return true;
    }

    // Blocking read-modify-write of one DD float2 (hi, lo) at float index `first`; debug seams only (queue drained).
    bool rmw_device_dd( cl_command_queue q, void* const buf, const std::size_t first, const double add_hi, const double add_lo,
                        const bool replace )
    {
        std::array<float, 2u> dd { 0.0f, 0.0f };
        const std::size_t off = first * sizeof( float );
        if ( !replace && clEnqueueReadBuffer( q, as_mem( buf ), CL_TRUE, off, sizeof( dd ), dd.data(), 0u, nullptr, nullptr ) !=
                             CL_SUCCESS )
        {
            return false;
        }
        // replace: (hi, lo) = split(add_hi); otherwise each component is offset independently (may denormalize on purpose).
        const float split_hi = static_cast<float>( add_hi );
        dd[0] = replace ? split_hi : static_cast<float>( static_cast<double>( dd[0] ) + add_hi );
        dd[1] = replace ? static_cast<float>( add_hi - static_cast<double>( split_hi ) )
                        : static_cast<float>( static_cast<double>( dd[1] ) + add_lo );
        return clEnqueueWriteBuffer( q, as_mem( buf ), CL_TRUE, off, sizeof( dd ), dd.data(), 0u, nullptr, nullptr ) ==
               CL_SUCCESS;
    }
}  // namespace

namespace biocore
{
    MaliOclScopedHandles::~MaliOclScopedHandles() noexcept
    {
        if ( !committed )
        {
            if ( handles.queue != nullptr )
            {
                clFinish( as_queue( handles.queue ) );
            }
            release_all_handles( handles );
        }
    }

    MaliOpenCl3Backend::~MaliOpenCl3Backend() noexcept
    {
        reset();
    }

    void MaliOpenCl3Backend::reset() noexcept
    {
        if ( ocl_.queue != nullptr )
        {
            clFinish( as_queue( ocl_.queue ) );
        }
        release_all_handles( ocl_ );
        initialized_ = false;
        ++init_generation_;
        retina_use_counter_ = 0uLL;
        retina_geo_ = RetinaGeometry {};
        ocl_profiling_ = false;
        last_profile_ = MaliStepProfile {};
        last_telemetry_ = BioInvariantTelemetry {};
        active_neurons_ = 0u;
        comps_per_neuron_ = 0u;
        active_compartments_ = 0u;
        active_synapses_ = 0u;
        min_axonal_delay_ticks_ = 10u;
        syn_slots_ = 0u;
        n_padded_ = 0u;
        c_padded_ = 0u;
        delay_ring_depth_ = 32u;
        delay_ring_cursor_ = 0u;
        max_fused_ticks_ = 20u;
        w_hot_bytes_ = 0u;
        tick_count_ = 0uLL;
        last_dt_ms_ = 0.05;
        last_fused_k_ = 10u;
        tau_syn_ms_ = kDefaultTauSynMs;
        g_axial_scalar_ = kDefaultAxialConductance;
        m_total_ref_mol_.fill( 0.0 );
        mods_ = NeuromodulatorState {};
        bg_state_ = BgState {};
        decltype( grn_matrix_ ) {}.swap( grn_matrix_ );
        decltype( homeo_scale_ ) {}.swap( homeo_scale_ );
        decltype( host_homeo_scale_ ) {}.swap( host_homeo_scale_ );
        grn_flags_ = 0u;
        decltype( host_ext_current_ ) {}.swap( host_ext_current_ );
        decltype( host_ext_sum_ ) {}.swap( host_ext_sum_ );
        decltype( host_readback_ ) {}.swap( host_readback_ );
        decltype( host_vm_dd_ ) {}.swap( host_vm_dd_ );
        decltype( host_prev_v_ ) {}.swap( host_prev_v_ );
        decltype( syn_canonical_to_slot_ ) {}.swap( syn_canonical_to_slot_ );
    }

    MaliOclSharedContext MaliOpenCl3Backend::shared_ocl_context() const noexcept
    {
        if ( !initialized_ )
        {
            return MaliOclSharedContext{};
        }
        return MaliOclSharedContext {
            ocl_.device,
            ocl_.context,
            ocl_.queue,
            ocl_.buf_d_ring,
            delay_ring_depth_,
        };
    }

    bool MaliOpenCl3Backend::holds_production_state() const noexcept
    {
        return initialized_ && active_neurons_ >= kMinProductionConnectomeNeurons;
    }

    Status MaliOpenCl3Backend::init( const BioBackendInitConfig& cfg )
    {
        try
        {
            return init_impl( cfg );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "biocore MaliOpenCl3 init: host allocation failed" );
        }
    }

    Status MaliOpenCl3Backend::init_impl( const BioBackendInitConfig& cfg )
    {
        if ( holds_production_state() )
        {
            return make_status( Errc::Busy, "biocore live GPU connectome; checkpoint and reset() before init" );
        }
        biocore::MaliOclInitTopology params {};
        Status st = validate_init_config( cfg, params );
        if ( !st.ok() )
        {
            return st;
        }
        RetinaGeometry retina_geo {};
        st = make_retina_geometry( cfg.retina_width, cfg.retina_height, cfg.retina_stride_bytes, cfg.active_neurons,
                                   retina_geo );
        if ( !st.ok() )
        {
            return st;
        }

        // Build all OpenCL resources and host staging buffers into RAII-guarded locals first so any failure
        // (including std::bad_alloc) leaks zero GPU handles and leaves any prior non-production state intact.
        biocore::MaliOclScopedHandles scoped {};
        biocore::MaliOclInitStaging staging {};
        st = build_scoped_resources( cfg.ocl_cache_dir, cfg.ocl_profiling, params, scoped, staging );
        if ( !st.ok() )
        {
            return st;
        }
        if ( !bind_retina_invariant_args( scoped.handles, retina_geo, params.active_neurons ) )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clSetKernelArg(biocore_retina_y8_inject) failed" );
        }

        // Commit phase is strictly noexcept.
        commit_init_state( scoped, params, retina_geo, cfg.ocl_profiling, staging );
        return {};
    }

    void MaliOpenCl3Backend::commit_init_state( MaliOclScopedHandles& scoped,
                                                const MaliOclInitTopology& params,
                                                const RetinaGeometry& retina_geo,
                                                const bool ocl_profiling,
                                                MaliOclInitStaging& staging ) noexcept
    {
        reset();
        ocl_ = scoped.handles;
        scoped.committed = true;
        active_neurons_ = params.active_neurons;
        comps_per_neuron_ = params.comps_per_neuron;
        active_compartments_ = params.active_compartments;
        active_synapses_ = params.active_synapses;
        min_axonal_delay_ticks_ = params.min_axonal_delay_ticks;
        syn_slots_ = params.syn_slots;
        n_padded_ = params.n_padded;
        c_padded_ = params.c_padded;
        delay_ring_depth_ = params.delay_ring_depth;
        delay_ring_cursor_ = 0u;
        max_fused_ticks_ = params.max_fused_ticks;
        w_hot_bytes_ = params.w_hot_bytes;
        tick_count_ = 0uLL;
        last_dt_ms_ = 0.05;
        last_fused_k_ = ( params.min_axonal_delay_ticks < 10u ) ? params.min_axonal_delay_ticks : 10u;
        tau_syn_ms_ = kDefaultTauSynMs;
        g_axial_scalar_ = kDefaultAxialConductance;
        retina_geo_ = retina_geo;
        ocl_profiling_ = ocl_profiling;
        last_profile_ = MaliStepProfile {};
        last_telemetry_ = BioInvariantTelemetry {};
        m_total_ref_mol_ = staging.m_total_ref_mol;
        mods_ = NeuromodulatorState {};
        bg_state_ = BgState {};
        grn_matrix_.swap( staging.grn_matrix );
        homeo_scale_.swap( staging.homeo_scale );
        host_homeo_scale_.swap( staging.host_homeo_scale );
        grn_flags_ = grn_invariant_flags( grn_matrix_.data(), grn_matrix_.size() );
        host_ext_current_.swap( staging.host_ext_current );
        host_ext_sum_.swap( staging.host_ext_sum );
        host_readback_.swap( staging.host_readback );
        host_vm_dd_.swap( staging.host_vm_dd );
        host_prev_v_.swap( staging.host_prev_v );
        syn_canonical_to_slot_.swap( staging.syn_canonical_to_slot );
        initialized_ = true;
        ++init_generation_;
    }

    Status MaliOpenCl3Backend::run_canary() noexcept
    {
        return run_canary_handles( ocl_ );
    }

    Status MaliOpenCl3Backend::set_synaptic_decay_tau_ms( const double tau_ms ) noexcept
    {
        if ( !std::isfinite( tau_ms ) || tau_ms < 0.0 )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 invalid tau_syn_ms" );
        }
        tau_syn_ms_ = ( tau_ms == 0.0 ) ? 0.0 : tau_ms;
        return {};
    }

    Status MaliOpenCl3Backend::set_axial_conductance( const double g_axial ) noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 backend not initialized" );
        }
        const float g_f = static_cast<float>( g_axial );
        if ( !std::isfinite( g_axial ) || g_axial <= 0.0 || !std::isfinite( g_f ) || g_f <= 0.0f )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 invalid g_axial" );
        }
        try
        {
            std::vector<float> buf( c_padded_, 0.0f );
            for ( uint16_t n = 0u; n < active_neurons_; ++n )
            {
                for ( uint16_t lc = 1u; lc < comps_per_neuron_; ++lc )
                {
                    buf[aosoa16_offset( n, lc, comps_per_neuron_ )] = g_f;
                }
            }
            cl_command_queue q = as_queue( ocl_.queue );
            if ( !upload_buf( q, ocl_.buf_g_axial, buf.data(), buf.size() * sizeof( float ) ) || clFinish( q ) != CL_SUCCESS )
            {
                return make_status( Errc::Failed, "biocore MaliOpenCl3 g_axial upload failed" );
            }
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "biocore MaliOpenCl3 g_axial staging allocation failed" );
        }
        g_axial_scalar_ = g_axial;
        return {};
    }

    Status MaliOpenCl3Backend::apply_variant_c_synapse_profile() noexcept
    {
        const Status gst = set_axial_conductance( kVariantCAxialConductance );
        if ( !gst.ok() )
        {
            return gst;
        }
        return set_synaptic_decay_tau_ms( kVariantCTauSynMs );
    }

    Status MaliOpenCl3Backend::run_dd_oracle( const uint32_t* const ops,
                                              const float* const in4,
                                              const std::size_t count,
                                              float* const out2 ) const noexcept
    {
        return run_dd_oracle_handles( ocl_, ops, in4, count, out2 );
    }

    Status MaliOpenCl3Backend::enqueue_fused_ticks( const FastStepConfig& cfg,
                                                    const uint32_t base_cursor,
                                                    const uint32_t tick_count,
                                                    void** const prof_event ) const noexcept
    {
        cl_kernel k = as_kernel( ocl_.kernel_tick );
        const float dt_f = static_cast<float>( cfg.dt_ms );
        const uint32_t gate = cfg.da_stdp_gate;
        const float syn_decay = ( tau_syn_ms_ > 0.0 ) ? static_cast<float>( std::exp( -cfg.dt_ms / tau_syn_ms_ ) ) : 0.0f;
        // Invariant arguments were bound once in init (bind_tick_invariant_args).
        const bool args_ok = set_arg( k, 5u, base_cursor ) && set_arg( k, 6u, tick_count ) && set_arg( k, 8u, dt_f ) &&
                             set_arg( k, 9u, gate ) && set_arg( k, 38u, syn_decay );
        if ( !args_ok )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clSetKernelArg(biocore_tick_neuron) failed" );
        }
        // One work-group per 16-neuron tile, one sub-group per compartment slot (geometry checked at init and in-kernel).
        const std::array<std::size_t, 3u> gsize{ ceil_to_tile16( active_neurons_ ), comps_per_neuron_, 1u };
        const std::array<std::size_t, 3u> lsize{ kTickNeurons, comps_per_neuron_, 1u };
        cl_event ev = nullptr;
        if ( clEnqueueNDRangeKernel( as_queue( ocl_.queue ), k, 3u, nullptr, gsize.data(), lsize.data(), 0u, nullptr,
                                     event_arg( prof_event, ev ) ) != CL_SUCCESS )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clEnqueueNDRangeKernel(biocore_tick_neuron) failed" );
        }
        keep_event( prof_event, ev );
        return {};
    }

    Status MaliOpenCl3Backend::enqueue_slow_stdp( const FastStepConfig& cfg, void** const prof_event ) const noexcept
    {
        if ( active_synapses_ == 0u || cfg.run_slow_stdp == 0u || cfg.da_stdp_gate == 0u || !std::isfinite( cfg.da_delta ) )
        {
            return {};
        }
        cl_kernel k = as_kernel( ocl_.kernel_slow_stdp );
        const uint32_t gate = cfg.da_stdp_gate;
        const float clamp_lim = static_cast<float>( kDaDeltaClampAbs );
        const float clamped_da = std::clamp( cfg.da_delta, -clamp_lim, clamp_lim );
        // Invariant arguments were bound once in init (bind_slow_stdp_invariant_args).
        const bool args_ok = set_arg( k, 1u, clamped_da ) && set_arg( k, 2u, gate );
        if ( !args_ok )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clSetKernelArg(biocore_slow_stdp) failed" );
        }
        const std::size_t gsize = ceil_to_wg64( syn_slots_ );
        const std::size_t lsize = kWorkGroupSize;
        cl_event ev = nullptr;
        if ( clEnqueueNDRangeKernel( as_queue( ocl_.queue ), k, 1u, nullptr, &gsize, &lsize, 0u, nullptr,
                                     event_arg( prof_event, ev ) ) != CL_SUCCESS )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clEnqueueNDRangeKernel(biocore_slow_stdp) failed" );
        }
        keep_event( prof_event, ev );
        return {};
    }

    void MaliOpenCl3Backend::update_neuromodulators( const double dt_ms, const uint32_t tick_spikes ) noexcept
    {
        const double dt_s = dt_ms * 1.0e-3;
        const double activity = static_cast<double>( tick_spikes ) / static_cast<double>( active_neurons_ );
        mods_.da = std::clamp( mods_.da + ( dt_s * ( 0.5 - mods_.da ) * 0.2 ), 0.0, 1.0 );
        mods_.ne = std::clamp( mods_.ne + ( dt_s * ( ( 0.4 + activity ) - mods_.ne ) * 0.5 ), 0.0, 1.0 );
        mods_.sht = std::clamp( mods_.sht + ( dt_s * ( 0.5 - mods_.sht ) * 0.1 ), 0.0, 1.0 );
        mods_.ach = std::clamp( mods_.ach + ( dt_s * ( ( 0.35 + ( 0.5 * activity ) ) - mods_.ach ) * 0.3 ), 0.0, 1.0 );
        mods_.adenosine = std::clamp( mods_.adenosine + ( dt_s * ( 1.0e-4 + ( 1.0e-3 * activity ) ) ), 0.0, 1.0 );
    }

    Status MaliOpenCl3Backend::upload_sensory_currents( const SensorySpikeBatch& spikes, void** const prof_event ) noexcept
    {
        // Inputs were checked by validate_step_inputs(): counts match, indices < active_neurons_, currents finite.
        // Summed in double like the CPU reference, then uploaded as a DD float2 (hi, lo) pair per neuron.
        std::fill( host_ext_sum_.begin(), host_ext_sum_.end(), 0.0 );
        for ( std::size_t i = 0u; i < spikes.neuron_count; ++i )
        {
            host_ext_sum_[spikes.neuron_indices[i]] += static_cast<double>( spikes.input_currents_na[i] );
        }
        const auto bad_sum = []( const double c ) { return !std::isfinite( static_cast<float>( c ) ); };
        if ( std::any_of( host_ext_sum_.begin(), host_ext_sum_.end(), bad_sum ) )
        {
            std::fill( host_ext_sum_.begin(), host_ext_sum_.end(), 0.0 );
            return make_status( Errc::Invalid, "biocore accumulated sensory current overflows" );
        }
        for ( std::size_t n = 0u; n < host_ext_sum_.size(); ++n )
        {
            const double sum = host_ext_sum_[n];
            const float hi = static_cast<float>( sum );
            host_ext_current_[2u * n] = hi;
            host_ext_current_[( 2u * n ) + 1u] = static_cast<float>( sum - static_cast<double>( hi ) );
        }
        cl_event ev = nullptr;
        const cl_int rc = clEnqueueWriteBuffer( as_queue( ocl_.queue ), as_mem( ocl_.buf_neuron_ext_current ), CL_FALSE, 0u,
                                                host_ext_current_.size() * sizeof( float ), host_ext_current_.data(), 0u,
                                                nullptr, event_arg( prof_event, ev ) );
        if ( rc != CL_SUCCESS )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: ext current upload failed" );
        }
        keep_event( prof_event, ev );
        return {};
    }

    void MaliOpenCl3Backend::invalidate_retina_imports() noexcept
    {
        if ( ocl_.queue != nullptr )
        {
            clFinish( as_queue( ocl_.queue ) );
        }
        if ( ocl_.kernel_retina != nullptr )
        {
            set_mem_arg( as_kernel( ocl_.kernel_retina ), 0u, nullptr );
        }
        release_retina_imports( ocl_ );
    }

    // Cache lookup by dma-buf identity (st_dev, st_ino, size), never by fd number. A hit is safe against fd reuse:
    // the cached cl_mem holds a reference on its dma-buf, so that inode cannot be recycled while the slot lives.
    // A miss re-validates the fd (dma-buf filesystem, size >= stride * height) and imports into the least recently
    // used slot. step_fused ends with a blocking CL_TRUE readback on the in-order queue (clFinish on error).
    Status MaliOpenCl3Backend::acquire_retina_import( const int retina_y8_dma_fd, void*& y8_mem ) noexcept
    {
        DmaBufId id {};
        Status st = stat_dma_buf( retina_y8_dma_fd, id );
        if ( !st.ok() )
        {
            return st;
        }
        ++retina_use_counter_;
        for ( MaliRetinaImportSlot& slot : ocl_.retina_imports )
        {
            if ( slot.mem != nullptr && slot.dev == id.dev && slot.ino == id.ino && slot.size == id.size )
            {
                slot.last_use = retina_use_counter_;
                y8_mem = slot.mem;
                return {};
            }
        }
        st = query_dma_buf( retina_y8_dma_fd, id );
        if ( !st.ok() )
        {
            return st;
        }
        if ( id.size < retina_geo_.min_bytes )
        {
            return make_status( Errc::Invalid, "biocore retina dma-buf smaller than stride * height" );
        }
        void* fresh = nullptr;
        st = import_dma_buf( ocl_, retina_y8_dma_fd, id.size, fresh );
        if ( !st.ok() )
        {
            return st;
        }
        auto* const victim = std::min_element( ocl_.retina_imports.begin(), ocl_.retina_imports.end(),
                                               []( const MaliRetinaImportSlot& a, const MaliRetinaImportSlot& b ) {
                                                   const uint64_t ka = ( a.mem == nullptr ) ? 0uLL : a.last_use;
                                                   const uint64_t kb = ( b.mem == nullptr ) ? 0uLL : b.last_use;
                                                   return ka < kb;
                                               } );
        release_mem_handle( victim->mem );
        *victim = MaliRetinaImportSlot { fresh, id.dev, id.ino, id.size, retina_use_counter_ };
        y8_mem = fresh;
        return {};
    }

    // Host-side half of the retina input: argument rules, release-fence wait, import. Runs before anything is
    // enqueued, so a failure leaves the network state and the queue untouched. y8_mem stays nullptr when the step
    // carries no retina plane.
    Status MaliOpenCl3Backend::acquire_retina_input( const int retina_y8_dma_fd,
                                                     const int retina_release_fence_fd,
                                                     void*& y8_mem ) noexcept
    {
        y8_mem = nullptr;
        if ( retina_y8_dma_fd < 0 )
        {
            if ( retina_release_fence_fd >= 0 )
            {
                return make_status( Errc::Invalid, "biocore retina fence given without a Y8 dma-buf" );
            }
            return {};
        }
        if ( !retina_geo_.enabled )
        {
            return make_status( Errc::Invalid, "biocore retina Y8 dma-buf given but retina geometry not configured" );
        }
        const Status st = wait_sync_fence( retina_release_fence_fd, kRetinaFenceTimeoutMs );
        if ( !st.ok() )
        {
            return st;
        }
        return acquire_retina_import( retina_y8_dma_fd, y8_mem );
    }

    Status MaliOpenCl3Backend::enqueue_retina_inject( void* const y8_mem, void** const prof_event ) const noexcept
    {
        cl_kernel k = as_kernel( ocl_.kernel_retina );
        if ( !set_mem_arg( k, 0u, y8_mem ) )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clSetKernelArg(biocore_retina_y8_inject) failed" );
        }
        const std::size_t gsize = ceil_to_wg64( active_neurons_ );
        const std::size_t lsize = kWorkGroupSize;
        cl_event ev = nullptr;
        if ( clEnqueueNDRangeKernel( as_queue( ocl_.queue ), k, 1u, nullptr, &gsize, &lsize, 0u, nullptr,
                                     event_arg( prof_event, ev ) ) != CL_SUCCESS )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3: clEnqueueNDRangeKernel(biocore_retina_y8_inject) failed" );
        }
        keep_event( prof_event, ev );
        return {};
    }

    Status MaliOpenCl3Backend::readback_step_outputs( const uint32_t fused_k, void** const prof_event ) noexcept
    {
        cl_command_queue q = as_queue( ocl_.queue );
        const std::size_t rb_bytes = readback_words( fused_k ) * sizeof( uint32_t );
        cl_event ev = nullptr;
        const bool rd_ok = clEnqueueReadBuffer( q, as_mem( ocl_.buf_readback ), CL_TRUE, 0u, rb_bytes, host_readback_.data(), 0u,
                                                nullptr, event_arg( prof_event, ev ) ) == CL_SUCCESS;
        if ( !rd_ok )
        {
            if ( ev != nullptr )
            {
                clReleaseEvent( ev );
            }
            return make_status( Errc::Failed, "biocore MaliOpenCl3: step_fused readback failed" );
        }
        keep_event( prof_event, ev );
        return {};
    }

    void MaliOpenCl3Backend::collect_step_profile( const bool store ) noexcept
    {
        for ( std::size_t cmd = 0u; cmd < kMaliProfCommands; ++cmd )
        {
            cl_event ev = static_cast<cl_event>( prof_events_[cmd] );
            prof_events_[cmd] = nullptr;
            const bool ok = store && ( ev != nullptr ) && read_event_times( ev, cmd, last_profile_ );
            last_profile_.valid[cmd] = ok ? 1u : 0u;
            if ( ev != nullptr )
            {
                clReleaseEvent( ev );
            }
        }
    }

    // One in-order chain with no host synchronization between commands: the retina current is added on top of the
    // uploaded sensory current before the first tick, and only the final blocking readback drains the in-order queue.
    Status MaliOpenCl3Backend::enqueue_step_commands( const FastStepConfig& cfg,
                                                      const uint32_t base_cursor,
                                                      void* const y8_mem ) noexcept
    {
        Status st {};
        if ( y8_mem != nullptr )
        {
            st = enqueue_retina_inject( y8_mem, prof_slot( kMaliProfRetina ) );
        }
        if ( st.ok() )
        {
            st = enqueue_fused_ticks( cfg, base_cursor, cfg.fused_k, prof_slot( kMaliProfTick ) );
        }
        if ( st.ok() )
        {
            st = enqueue_slow_stdp( cfg, prof_slot( kMaliProfSlowStdp ) );
        }
        if ( st.ok() )
        {
            st = readback_step_outputs( cfg.fused_k, prof_slot( kMaliProfReadback ) );
        }
        return st;
    }

    Status MaliOpenCl3Backend::step_fused( const FastStepConfig& cfg,
                                           const SensorySpikeBatch& spikes,
                                           const int retina_y8_dma_fd,
                                           const int retina_release_fence_fd,
                                           FastStepMetrics& out ) noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 backend not initialized" );
        }
        const float dt_f = static_cast<float>( cfg.dt_ms );
        if ( !std::isfinite( cfg.dt_ms ) || cfg.dt_ms <= 0.0 || !std::isfinite( dt_f ) || dt_f <= 0.0f ||
             cfg.fused_k == 0u || cfg.fused_k > min_axonal_delay_ticks_ || cfg.fused_k > max_fused_ticks_ )
        {
            return make_status( Errc::Invalid, "biocore invalid dt_ms or fused_k > min_axonal_delay_ticks" );
        }
        if ( delay_ring_depth_ < biocore::actual_max_axonal_delay_ticks( min_axonal_delay_ticks_ ) + cfg.fused_k )
        {
            return make_status( Errc::Invalid, "biocore delay ring shallower than max delay + fused_k" );
        }

        Status st = biocore::validate_step_inputs( cfg, spikes, active_neurons_ );
        if ( !st.ok() )
        {
            return st;
        }

        const auto t0 = std::chrono::steady_clock::now();
        void* y8_mem = nullptr;
        st = acquire_retina_input( retina_y8_dma_fd, retina_release_fence_fd, y8_mem );
        if ( st.ok() )
        {
            st = upload_sensory_currents( spikes, prof_slot( kMaliProfUpload ) );
        }
        if ( !st.ok() )
        {
            return st;
        }

        const uint32_t base_cursor = delay_ring_cursor_;
        st = enqueue_step_commands( cfg, base_cursor, y8_mem );
        if ( !st.ok() )
        {
            // Drain any in-flight CL_FALSE DMA before returning and mark backend faulted so host/GPU never desync.
            clFinish( as_queue( ocl_.queue ) );
            collect_step_profile( false );
            last_telemetry_ = faulted_invariant_telemetry();
            initialized_ = false;
            return st;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>( t1 - t0 ).count();
        collect_step_profile( true );  // after t1: event queries never count toward the step latency
        return finalize_step_metrics( cfg, base_cursor, elapsed_ms, out );
    }

    double MaliOpenCl3Backend::ion_conservation_rel_err() const noexcept
    {
        // Max relative drift of the DD per-tile ion totals against M_total_ref; NaN when any total is non-finite.
        const uint32_t num_wg = ceil_to_tile16( active_neurons_ ) / kTickNeurons;
        double max_rel_err = 0.0;
        for ( uint32_t ion = 0u; ion < kIonCount; ++ion )
        {
            double total_mol = 0.0;
            for ( uint32_t w = 0u; w < num_wg; ++w )
            {
                const std::size_t off = kRbIonOff + ( ( ( static_cast<std::size_t>( w ) * kIonCount ) + ion ) * 2u );
                float hi = 0.0f;
                float lo = 0.0f;
                std::memcpy( &hi, &host_readback_[off], sizeof( float ) );
                std::memcpy( &lo, &host_readback_[off + 1u], sizeof( float ) );
                total_mol += static_cast<double>( hi ) + static_cast<double>( lo );
            }
            const double ref = m_total_ref_mol_[ion];
            if ( !std::isfinite( ref ) || !( ref > 0.0 ) || !std::isfinite( total_mol ) )
            {
                return std::numeric_limits<double>::quiet_NaN();
            }
            max_rel_err = std::max( max_rel_err, std::fabs( total_mol - ref ) / ref );
        }
        return max_rel_err;
    }

    BioInvariantTelemetry MaliOpenCl3Backend::reduce_invariant_tiles() const noexcept
    {
        // Only the num_wg live tiles: work-group 0 initializes unused slots num_wg..kMaxTiles-1 every dispatch.
        const uint32_t num_wg = std::min( ceil_to_tile16( active_neurons_ ) / kTickNeurons, kMaxTiles );
        BioInvariantTelemetry tel {};
        uint32_t max_vm_bits = 0u;
        uint32_t max_dvdt_bits = 0u;
        uint32_t min_ion_bits = 0x7F7FFFFFu;
        uint32_t first_fault = kNoFaultCompartment;
        for ( uint32_t w = 0u; w < num_wg; ++w )
        {
            tel.flags |= host_readback_[kRbInvOff + w];
            max_vm_bits = std::max( max_vm_bits, host_readback_[kRbInvOff + kMaxTiles + w] );
            tel.fault_count += host_readback_[kRbInvOff + ( 2u * kMaxTiles ) + w];
            max_dvdt_bits = std::max( max_dvdt_bits, host_readback_[kRbInvOff + ( 3u * kMaxTiles ) + w] );
            min_ion_bits = std::min( min_ion_bits, host_readback_[kRbInvOff + ( 4u * kMaxTiles ) + w] );
            first_fault = std::min( first_fault, host_readback_[kRbInvOff + ( 5u * kMaxTiles ) + w] );
        }
        tel.flags |= host_readback_[kRbWeightInvOff];
        tel.max_abs_vm = core::bit_cast<float>( max_vm_bits );
        tel.max_abs_dv_dt = core::bit_cast<float>( max_dvdt_bits );
        tel.min_ion_conc = core::bit_cast<float>( min_ion_bits );
        tel.first_fault_compartment = first_fault;
        return tel;
    }

    Status MaliOpenCl3Backend::finalize_step_metrics( const FastStepConfig& cfg,
                                                      const uint32_t base_cursor,
                                                      const double elapsed_ms,
                                                      FastStepMetrics& out ) noexcept
    {
        // Invariant telemetry and NaN flags first: on a fault (or rejected launch parameters) the ion and spike entries
        // are stale, so tick_count_ / delay_ring_cursor_ / mods_ / `out` stay untouched and only last_telemetry_ moves.
        BioInvariantTelemetry tel = reduce_invariant_tiles();
        tel.flags |= grn_flags_;
        const uint32_t* const nan_flags = host_readback_.data() + kRbNanOff;
        if ( std::any_of( nan_flags, nan_flags + kMaxTiles, []( const uint32_t flag ) noexcept { return flag != 0u; } ) )
        {
            tel.flags |= kInvNonFinite;
        }
        const double max_rel_err = ( tel.flags & kInvNonFinite ) == 0u ? ion_conservation_rel_err() : 0.0;
        tel.flags |= std::isfinite( max_rel_err ) ? 0u : kInvNonFinite;
        if ( ( tel.flags & kInvNonFinite ) != 0u )
        {
            tel.max_abs_vm = 0.0f;
            tel.max_abs_dv_dt = 0.0f;
            last_telemetry_ = tel;
            initialized_ = false;  // device state is poisoned: fail closed until re-init
            return make_status( Errc::Failed, "biocore MaliOpenCl3 NaN/Inf detected" );
        }

        const uint64_t tick_before = tick_count_;
        const NeuromodulatorState mods_before = mods_;
        uint32_t total_spikes = 0u;
        for ( uint32_t k = 0u; k < cfg.fused_k; ++k )
        {
            const uint32_t* const tick_row = host_readback_.data() + kRbSpkOff + ( static_cast<std::size_t>( k ) * kMaxTiles );
            const uint32_t tick_spikes = std::accumulate( tick_row, tick_row + kMaxTiles, uint32_t { 0u } );
            total_spikes += tick_spikes;
            update_neuromodulators( cfg.dt_ms, tick_spikes );
        }

        delay_ring_cursor_ = ( base_cursor + cfg.fused_k ) & ( delay_ring_depth_ - 1u );
        tick_count_ += cfg.fused_k;

        const Status slow_st = advance_slow_grn_and_sync( cfg.dt_ms, tick_before, base_cursor, mods_before, tel );
        if ( !slow_st.ok() )
        {
            return slow_st;
        }
        last_dt_ms_ = cfg.dt_ms;
        last_fused_k_ = cfg.fused_k;

        FastStepMetrics metrics {};
        metrics.ion_drift_max = max_rel_err;
        metrics.wall_time_ms = static_cast<float>( elapsed_ms );
        metrics.spike_count = total_spikes;
        metrics.w_hot_bytes = w_hot_bytes_;
        metrics.nan_inf_detected = 0u;
        out = metrics;
        return {};
    }

    Status MaliOpenCl3Backend::pull_dirty_for_sleep( double* const canonical_fp64_out, const std::size_t count ) const noexcept
    {
        if ( !initialized_ || canonical_fp64_out == nullptr || count < active_compartments_ )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 pull_dirty_for_sleep invalid buffer" );
        }
        const std::size_t bytes = host_vm_dd_.size() * sizeof( float );
        if ( clEnqueueReadBuffer( as_queue( ocl_.queue ), as_mem( ocl_.buf_v_m ), CL_TRUE, 0u, bytes, host_vm_dd_.data(), 0u,
                                  nullptr, nullptr ) != CL_SUCCESS )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3 pull_dirty_for_sleep readback failed" );
        }
        unpack_vm_dd_to_fp64( host_vm_dd_, active_neurons_, comps_per_neuron_, canonical_fp64_out );
        return {};
    }

    Status MaliOpenCl3Backend::debug_set_vm( const std::size_t comp, const double v_mv ) const noexcept
    {
        if ( !initialized_ || comps_per_neuron_ == 0u || comp >= active_compartments_ )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 debug_set_vm out of range or before init" );
        }
        const std::size_t slot = aosoa16_offset( static_cast<uint32_t>( comp / comps_per_neuron_ ),
                                                 static_cast<uint32_t>( comp % comps_per_neuron_ ), comps_per_neuron_ );
        return rmw_device_dd( as_queue( ocl_.queue ), ocl_.buf_v_m, slot * 2u, v_mv, 0.0, true )
                   ? Status {}
                   : make_status( Errc::Failed, "biocore MaliOpenCl3 debug_set_vm transfer failed" );
    }

    Status MaliOpenCl3Backend::debug_perturb_ion_dd( const std::size_t comp,
                                                     const uint32_t ion,
                                                     const double delta_hi,
                                                     const double delta_lo ) const noexcept
    {
        if ( !initialized_ || comps_per_neuron_ == 0u || comp >= active_compartments_ || ion >= kIonCount )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 debug_perturb_ion_dd out of range or before init" );
        }
        const std::size_t slot = aosoa16_offset( static_cast<uint32_t>( comp / comps_per_neuron_ ),
                                                 static_cast<uint32_t>( comp % comps_per_neuron_ ), comps_per_neuron_ );
        const std::size_t io = ( static_cast<std::size_t>( ion ) * c_padded_ ) + slot;
        return rmw_device_dd( as_queue( ocl_.queue ), ocl_.buf_ion_intra, io * 2u, delta_hi, delta_lo, false )
                   ? Status {}
                   : make_status( Errc::Failed, "biocore MaliOpenCl3 debug_perturb_ion_dd transfer failed" );
    }

    Status MaliOpenCl3Backend::debug_set_synapse_weight_raw( const std::size_t syn_slot, const float weight ) const noexcept
    {
        if ( !initialized_ || syn_slot >= syn_slots_ )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 debug_set_synapse_weight_raw out of range or before init" );
        }
        const std::size_t off = syn_slot * sizeof( float );
        const bool ok = clEnqueueWriteBuffer( as_queue( ocl_.queue ), as_mem( ocl_.buf_w_curr ), CL_TRUE, off, sizeof( float ),
                                              &weight, 0u, nullptr, nullptr ) == CL_SUCCESS;
        return ok ? Status {} : make_status( Errc::Failed, "biocore MaliOpenCl3 debug_set_synapse_weight_raw transfer failed" );
    }

    Status MaliOpenCl3Backend::debug_set_gate( const std::size_t neuron, const uint32_t gate_idx, const double value ) noexcept
    {
        if ( !initialized_ || neuron >= active_neurons_ || gate_idx >= 3u )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 debug_set_gate out of range or before init" );
        }
        const std::array<void*, 3u> bufs { ocl_.buf_gate_m, ocl_.buf_gate_h, ocl_.buf_gate_n };
        const float g = static_cast<float>( value );
        const bool ok = clEnqueueWriteBuffer( as_queue( ocl_.queue ), as_mem( bufs[gate_idx] ), CL_TRUE, neuron * sizeof( float ),
                                              sizeof( float ), &g, 0u, nullptr, nullptr ) == CL_SUCCESS;
        return ok ? Status {} : make_status( Errc::Failed, "biocore MaliOpenCl3 debug_set_gate transfer failed" );
    }

    static_assert( kBgMotorSliceBegin == 208u && kBgMotorSliceEnd == 256u,
                   "BIOCORE_BG_SLICE_BEGIN/END in kernels/biocore_step.cl must match basal_ganglia.hpp" );

    Status MaliOpenCl3Backend::sync_homeo_scale_to_device() noexcept
    {
        grn68_compute_homeo_scale_per_neuron( grn_matrix_.data(), active_neurons_, homeo_scale_.data() );
        for ( uint16_t n = 0u; n < active_neurons_; ++n )
        {
            host_homeo_scale_[n] = static_cast<float>( homeo_scale_[n] );
        }
        const bool ok =
            clEnqueueWriteBuffer( as_queue( ocl_.queue ), as_mem( ocl_.buf_homeo_scale ), CL_TRUE, 0u,
                                  host_homeo_scale_.size() * sizeof( float ), host_homeo_scale_.data(), 0u, nullptr,
                                  nullptr ) == CL_SUCCESS;
        if ( !ok )
        {
            return make_status( Errc::Failed, "biocore MaliOpenCl3 homeo_scale upload failed" );
        }
        return {};
    }

    Status MaliOpenCl3Backend::advance_slow_grn_and_sync( const double dt_ms,
                                                          const uint64_t tick_before,
                                                          const uint32_t base_cursor,
                                                          const NeuromodulatorState& mods_before,
                                                          BioInvariantTelemetry& tel ) noexcept
    {
        const uint64_t slow_ticks = ( tick_count_ / kGrnSlowTickPeriodTicks ) - ( tick_before / kGrnSlowTickPeriodTicks );
        if ( slow_ticks != 0uLL )
        {
            const double slow_dt_s = static_cast<double>( slow_ticks * kGrnSlowTickPeriodTicks ) * dt_ms * 1.0e-3;
            grn68_slow_tick_matrix( grn_matrix_.data(), active_neurons_, slow_dt_s, mods_ );
            grn_flags_ = grn_invariant_flags( grn_matrix_.data(), grn_matrix_.size() );
        }
        tel.flags |= grn_flags_;
        if ( ( tel.flags & kInvNonFinite ) != 0u )
        {
            tel.max_abs_vm = 0.0f;
            tel.max_abs_dv_dt = 0.0f;
        }
        last_telemetry_ = tel;
        if ( ( tel.flags & kInvNonFinite ) != 0u )
        {
            tick_count_ = tick_before;
            delay_ring_cursor_ = base_cursor;
            mods_ = mods_before;
            initialized_ = false;
            return make_status( Errc::Failed, "biocore MaliOpenCl3 non-finite GRN state after the slow tick" );
        }
        if ( slow_ticks != 0uLL )
        {
            const Status homeo_st = sync_homeo_scale_to_device();
            if ( !homeo_st.ok() )
            {
                tick_count_ = tick_before;
                delay_ring_cursor_ = base_cursor;
                mods_ = mods_before;
                initialized_ = false;
                return homeo_st;
            }
        }
        return {};
    }

    Status MaliOpenCl3Backend::debug_set_grn( const std::size_t idx, const double value ) noexcept
    {
        if ( !initialized_ || idx >= grn_matrix_.size() )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 debug_set_grn out of range or before init" );
        }
        grn_matrix_[idx] = value;
        grn_flags_ = grn_invariant_flags( grn_matrix_.data(), grn_matrix_.size() );
        const Status st = sync_homeo_scale_to_device();
        if ( !st.ok() )
        {
            initialized_ = false;
        }
        return st;
    }

    Status MaliOpenCl3Backend::export_parity_state( BiocoreParityState& out ) const noexcept
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 export_parity_state before init" );
        }
        // Build into a local snapshot and publish with one move: on any failure `out` is left untouched.
        BiocoreParityState tmp {};
        try
        {
            cl_command_queue q = as_queue( ocl_.queue );
            std::vector<float> f32 {};
            const std::vector<uint32_t>& c2s = syn_canonical_to_slot_;
            const bool ok = read_slots_as_double( q, ocl_.buf_w_curr, syn_slots_, c2s, f32, tmp.w_curr ) &&
                            read_slots_as_double( q, ocl_.buf_w_late, syn_slots_, c2s, f32, tmp.w_late ) &&
                            read_slots_as_double( q, ocl_.buf_e_ij, syn_slots_, c2s, f32, tmp.e_ij ) &&
                            read_slots_as_double( q, ocl_.buf_pre_trace, syn_slots_, c2s, f32, tmp.pre_trace ) &&
                            read_floats_as_double( q, ocl_.buf_post_trace, active_neurons_, f32, tmp.post_trace ) &&
                            read_floats_as_double( q, ocl_.buf_firing_rate_ema, active_neurons_, f32, tmp.firing_rate_ema ) &&
                            read_floats_as_double( q, ocl_.buf_gate_m, active_neurons_, f32, tmp.gate_m ) &&
                            read_floats_as_double( q, ocl_.buf_gate_h, active_neurons_, f32, tmp.gate_h ) &&
                            read_floats_as_double( q, ocl_.buf_gate_n, active_neurons_, f32, tmp.gate_n ) &&
                            read_dd_ions( q, ocl_.buf_ion_intra, active_neurons_, comps_per_neuron_, c_padded_, f32, tmp.ion_intra ) &&
                            read_dd_ions( q, ocl_.buf_ion_extra, active_neurons_, comps_per_neuron_, c_padded_, f32, tmp.ion_extra ) &&
                            read_comp_floats_as_double( q, ocl_.buf_comp_i_syn, active_neurons_, comps_per_neuron_, c_padded_,
                                                        f32, tmp.comp_i_syn );
            if ( !ok )
            {
                return make_status( Errc::Failed, "biocore MaliOpenCl3 export_parity_state readback failed" );
            }
            tmp.d_ring.assign( static_cast<std::size_t>( delay_ring_depth_ ) * kRingWordsPerSlot, 0uLL );
            if ( clEnqueueReadBuffer( q, as_mem( ocl_.buf_d_ring ), CL_TRUE, 0u, tmp.d_ring.size() * sizeof( uint64_t ),
                                      tmp.d_ring.data(), 0u, nullptr, nullptr ) != CL_SUCCESS )
            {
                return make_status( Errc::Failed, "biocore MaliOpenCl3 export_parity_state d_ring readback failed" );
            }
            tmp.w_init.assign( active_synapses_, 0.0 );
            for ( uint32_t syn = 0u; syn < active_synapses_; ++syn )
            {
                tmp.w_init[syn] = canonical_synapse_init_weight( syn );
            }
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "biocore MaliOpenCl3 export_parity_state allocation failed" );
        }
        tmp.mods = mods_;
        tmp.delay_ring_cursor = delay_ring_cursor_;
        tmp.comps_per_neuron = comps_per_neuron_;
        out = std::move( tmp );
        return {};
    }

    Status MaliOpenCl3Backend::export_bion_v15( const uint64_t generation_id,
                                                const uint64_t timestamp_utc_ns,
                                                std::vector<uint8_t>& out_bytes ) const
    {
        if ( !initialized_ )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 cannot export uninitialized state" );
        }
        if ( !invariant_telemetry_clean( last_telemetry_ ) )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 export refused: invariant telemetry flags set" );
        }
        try
        {
            BiocoreParityState parity {};
            const Status pst = export_parity_state( parity );
            if ( !pst.ok() )
            {
                return pst;
            }
            std::vector<float> vm_dd {};
            if ( !read_floats( as_queue( ocl_.queue ), ocl_.buf_v_m, static_cast<std::size_t>( c_padded_ ) * 2u, vm_dd ) )
            {
                return make_status( Errc::Failed, "biocore MaliOpenCl3 export_bion_v15 v_m readback failed" );
            }
            std::vector<double> v_m( active_compartments_, 0.0 );
            unpack_vm_dd_to_fp64( vm_dd, active_neurons_, comps_per_neuron_, v_m.data() );
            const BioBackendInitConfig init_cfg {
                active_neurons_, active_compartments_, active_synapses_, min_axonal_delay_ticks_,
                nullptr,         0u,                   0u,               0u,
                false,
            };
            const CanonicalParitySnapshot snap {
                &parity, &v_m, &grn_matrix_, m_total_ref_mol_, bg_state_, tick_count_, last_dt_ms_, last_fused_k_,
                tau_syn_ms_, g_axial_scalar_,
            };
            return export_bion_v15_from_parity( init_cfg, snap, generation_id, timestamp_utc_ns, out_bytes );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "biocore MaliOpenCl3 export_bion_v15 allocation failed" );
        }
    }

    Status MaliOpenCl3Backend::push_consolidated_topology_sync( const double* const canonical_fp64_in,
                                                                const std::size_t count ) noexcept
    {
        if ( !initialized_ || canonical_fp64_in == nullptr || count < active_compartments_ )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 push_consolidated_topology_sync invalid buffer" );
        }
        const auto finite_as_fp32 = []( const double v ) noexcept {
            return std::isfinite( v ) && std::isfinite( static_cast<float>( v ) );
        };
        if ( !std::all_of( canonical_fp64_in, canonical_fp64_in + active_compartments_, finite_as_fp32 ) )
        {
            return make_status( Errc::Invalid, "biocore MaliOpenCl3 push_consolidated_topology_sync non-finite input" );
        }
        for ( uint16_t n = 0u; n < active_neurons_; ++n )
        {
            for ( uint16_t lc = 0u; lc < comps_per_neuron_; ++lc )
            {
                const std::size_t flat = ( static_cast<std::size_t>( n ) * comps_per_neuron_ ) + lc;
                const std::size_t slot = aosoa16_offset( n, lc, comps_per_neuron_ );
                split_fp64_to_dd( canonical_fp64_in[flat], host_vm_dd_[slot * 2u], host_vm_dd_[( slot * 2u ) + 1u] );
            }
            host_prev_v_[n] = static_cast<float>( canonical_fp64_in[static_cast<std::size_t>( n ) * comps_per_neuron_] );
        }
        cl_command_queue q = as_queue( ocl_.queue );
        const bool vm_ok = upload_buf( q, ocl_.buf_v_m, host_vm_dd_.data(), host_vm_dd_.size() * sizeof( float ) );
        const bool prev_ok =
            vm_ok && upload_buf( q, ocl_.buf_neuron_prev_v, host_prev_v_.data(), host_prev_v_.size() * sizeof( float ) );
        const cl_int fin = clFinish( q );
        if ( !vm_ok || !prev_ok || fin != CL_SUCCESS )
        {
            // A failed async upload or clFinish leaves GPU v_m/prev_v undefined: fault the backend instead of desyncing.
            initialized_ = false;
            return make_status( Errc::Failed, "biocore MaliOpenCl3 push_consolidated_topology_sync upload/clFinish failed" );
        }
        return {};
    }
}  // namespace biocore
