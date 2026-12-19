// SPDX-License-Identifier: MIT
// tools/adex_tier1_bench.cpp -- Standalone Mali-G610 benchmark for 256N Tier 0 + Tier 1 AdEx sweep.
// Measures real 256N Tier 0 baseline via BioBackend, verifies CPU/GPU parity and fixed-point saturation latch,
// and sweeps N1 in {4096, 8192, 15000, 32000, 65000} at {1%, 2%, 5%} spike rates (opt-in cl_khr_command_buffer).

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
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "biocore/bio_backend.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitFail = 1;
    constexpr int kExitBadCli = 2;

    // Tier 0 256N geometry (5 compartments/neuron, 40 synapses/neuron, matching 256N/1280/10240 density).
    constexpr uint16_t kTier0Neurons128 = 128U;
    constexpr uint16_t kTier0Neurons256 = 256U;
    constexpr uint16_t kCompsPerNeuron = 5U;
    constexpr uint16_t kSynsPerNeuron = 40U;
    constexpr uint16_t kMinDelayTicks = 10U;
    constexpr uint32_t kFusedK = 10U;
    constexpr double kTier0DtMs = 0.05;
    constexpr double kIonDriftLimit = 1.0e-9;
    constexpr std::size_t kTier0WarmupMin = 200U;
    constexpr std::size_t kTier0WarmupMax = 4000U;
    constexpr double kTier0WarmupMs = 150.0;
    constexpr std::size_t kTier0MeasureSteps = 200U;
    constexpr std::size_t kSlowStdpPeriod = 40U;

    // Tier 1 AdEx constants (must match kernels/adex_tier1.cl verbatim).
    constexpr float kAdexDtMs = 0.5F;
    constexpr float kAdexInvCm = 1.0F / 200.0F;
    constexpr float kAdexGl = 10.0F;
    constexpr float kAdexElMv = -70.0F;
    constexpr float kAdexVtMv = -50.0F;
    constexpr float kAdexDeltaTMv = 2.0F;
    constexpr float kAdexInvDeltaT = 0.5F;
    constexpr float kAdexANs = 2.0F;
    constexpr float kAdexInvTauW = 1.0F / 120.0F;
    constexpr float kAdexBPa = 60.0F;
    constexpr float kAdexVResetMv = -58.0F;
    constexpr float kAdexVPeakMv = 20.0F;
    constexpr float kAdexVMinMv = -120.0F;
    constexpr float kAdexExpLo = -20.0F;
    constexpr float kAdexExpHi = 10.0F;
    constexpr float kAdexDecayExc = 0.90483743F;
    constexpr float kAdexDecayInh = 0.95122945F;
    constexpr float kAdexQScale = 128.0F;
    constexpr float kAdexInvQScale = 1.0F / 128.0F;
    constexpr float kAdexDaGainPa = 20.0F;

    constexpr uint32_t kSynDstMask = 0xFFFFU;
    constexpr uint32_t kSynWqShift = 16U;
    constexpr uint32_t kSynWqMask = 0x7FFFU;
    constexpr uint32_t kSynInhShift = 31U;

    constexpr uint32_t kTier1Fanout = 40U;
    constexpr std::size_t kLocalSize = 64U;
    constexpr uint32_t kParityNeurons = 4096U;
    constexpr std::size_t kParitySteps = 20U;
    constexpr float kParityVmLimitMv = 1.0e-3F;
    constexpr float kParityWLimitPa = 1.0e-2F;
    constexpr double kStepCapMs = 0.80;

    constexpr std::array<uint32_t, 5> kSweepCounts = { 4096U, 8192U, 15000U, 32000U, 65000U };

    struct RateRegime
    {
        const char* label = "";
        float i_ext_pa = 0.0F;
    };

    // Calibrated tonic drives for ~1%, ~2%, ~5% spikes per 0.5 ms step under E/I-balanced recurrence.
    constexpr std::array<RateRegime, 3> kSweepRates = { {
            { "1%", 400.0F },
            { "2%", 600.0F },
            { "5%", 1270.0F },
    } };

    using Clock = std::chrono::steady_clock;

    enum class ScatterMode : uint8_t
    {
        Uq32 = 0,
        Uq64 = 1,
    };

    struct CliOptions
    {
        std::string cache_dir = "build/ocl_cache";
        std::string kernel_path = "kernels/adex_tier1.cl";
        ScatterMode scatter = ScatterMode::Uq32;
        std::size_t warmup_steps = 100U;
        std::size_t measure_steps = 200U;
        bool skip_tier0 = false;
        bool compare_128 = false;
        bool require_cmdbuf = false;
        bool enable_cmdbuf = false;
        bool help = false;
    };

    struct LatencyStats
    {
        double p50_ms = 0.0;
        double p95_ms = 0.0;
        double p99_ms = 0.0;
        double max_ms = 0.0;
    };

    struct Tier0Result
    {
        bool ok = false;
        LatencyStats no_stdp {};
        LatencyStats with_stdp {};
        double ion_drift_max = 0.0;
        double upload_us = 0.0;
        double tick_us = 0.0;
        double readback_us = 0.0;
    };

    struct CmdBufApi
    {
        bool available = false;
        clCreateCommandBufferKHR_fn create = nullptr;
        clFinalizeCommandBufferKHR_fn finalize = nullptr;
        clReleaseCommandBufferKHR_fn release = nullptr;
        clEnqueueCommandBufferKHR_fn enqueue = nullptr;
        clCommandNDRangeKernelKHR_fn ndrange = nullptr;
    };

    struct OclEnv : private NonMovable<OclEnv>
    {
        cl_platform_id platform = nullptr;
        cl_device_id device = nullptr;
        cl_context context = nullptr;
        cl_command_queue queue = nullptr;
        cl_program program = nullptr;
        cl_kernel k_zero = nullptr;
        cl_kernel k_step = nullptr;
        cl_kernel k_scatter = nullptr;
        CmdBufApi cmdbuf {};
        std::string device_name;
        std::string extensions;

        OclEnv() = default;
        ~OclEnv() noexcept
        {
            if ( k_scatter != nullptr )
            {
                clReleaseKernel( k_scatter );
            }
            if ( k_step != nullptr )
            {
                clReleaseKernel( k_step );
            }
            if ( k_zero != nullptr )
            {
                clReleaseKernel( k_zero );
            }
            if ( program != nullptr )
            {
                clReleaseProgram( program );
            }
            if ( queue != nullptr )
            {
                clFinish( queue );
                clReleaseCommandQueue( queue );
            }
            if ( context != nullptr )
            {
                clReleaseContext( context );
            }
        }
    };

    struct Tier1Buffers : private NonMovable<Tier1Buffers>
    {
        cl_mem v = nullptr;
        cl_mem w = nullptr;
        cl_mem i_exc = nullptr;
        cl_mem i_inh = nullptr;
        cl_mem i_ext = nullptr;
        cl_mem i_exc_q = nullptr;
        cl_mem i_inh_q = nullptr;
        cl_mem da_delta = nullptr;
        cl_mem spike_list = nullptr;
        cl_mem spike_count = nullptr;
        cl_mem sat_flag = nullptr;
        cl_mem csr_row_ptr = nullptr;
        cl_mem csr_syn = nullptr;
        std::size_t total_bytes = 0U;

        Tier1Buffers() = default;
        ~Tier1Buffers() noexcept
        {
            const std::array<cl_mem, 13> handles = {
                v,        w,          i_exc,       i_inh,    i_ext,       i_exc_q, i_inh_q,
                da_delta, spike_list, spike_count, sat_flag, csr_row_ptr, csr_syn,
            };
            for ( cl_mem h : handles )
            {
                if ( h != nullptr )
                {
                    clReleaseMemObject( h );
                }
            }
        }
    };

    struct CmdBufGuard : private NonMovable<CmdBufGuard>
    {
        cl_command_buffer_khr handle = nullptr;
        clReleaseCommandBufferKHR_fn release_fn = nullptr;

        CmdBufGuard() = default;
        ~CmdBufGuard() noexcept
        {
            if ( ( handle != nullptr ) && ( release_fn != nullptr ) )
            {
                release_fn( handle );
            }
        }
    };

    struct Tier1HostState
    {
        uint32_t n_neurons = 0U;
        std::vector<float> v;
        std::vector<float> w;
        std::vector<float> i_exc;
        std::vector<float> i_inh;
        std::vector<float> i_ext;
        std::vector<uint64_t> i_exc_q;
        std::vector<uint64_t> i_inh_q;
        std::vector<uint32_t> csr_row_ptr;
        std::vector<uint32_t> csr_syn;
        uint32_t spike_count = 0U;
        uint32_t sat_flag = 0U;
    };

    struct SweepRow
    {
        bool ok = false;
        double actual_rate_pct = 0.0;
        LatencyStats stats {};
        uint32_t sat_flag = 0U;
        double mem_kib = 0.0;
    };

    void print_usage()
    {
        std::cout
            << "Usage: adex_tier1_bench [options]\n"
            << "  --cache-dir <dir>   OpenCL binary cache dir for 256N Tier 0 (default: build/ocl_cache)\n"
            << "  --kernel <path>     Path to kernels/adex_tier1.cl (default: kernels/adex_tier1.cl)\n"
            << "  --scatter uq32|uq64 Fixed-point scatter accumulator width (default: uq32)\n"
            << "  --steps <N>         Measured steps per sweep point (default: 200)\n"
            << "  --warmup <N>        Warmup steps per sweep point (default: 100)\n"
            << "  --skip-tier0        Skip 256N Tier 0 measurement\n"
            << "  --compare-128       Also measure 128N Tier 0 comparison\n"
            << "  --require-cmdbuf    Fail if cl_khr_command_buffer is unavailable\n"
            << "  --enable-cmdbuf     Enable experimental cl_khr_command_buffer 0.9.0 A/B path\n";
    }

    bool parse_u64_arg( const char* s, const bool allow_zero, std::size_t& out ) noexcept
    {
        if ( ( s == nullptr ) || ( *s == '\0' ) )
        {
            return false;
        }
        std::size_t val = 0U;
        for ( const char* p = s; *p != '\0'; ++p )
        {
            if ( ( *p < '0' ) || ( *p > '9' ) )
            {
                return false;
            }
            const std::size_t digit = static_cast<std::size_t>( *p - '0' );
            if ( val > ( ( std::numeric_limits<std::size_t>::max() - digit ) / 10U ) )
            {
                return false;
            }
            val = ( val * 10U ) + digit;
        }
        if ( !allow_zero && ( val == 0U ) )
        {
            return false;
        }
        out = val;
        return true;
    }

    bool parse_value_option( const std::string& arg, const std::string& val, CliOptions& opt )
    {
        if ( arg == "--cache-dir" )
        {
            opt.cache_dir = val;
            return true;
        }
        if ( arg == "--kernel" )
        {
            opt.kernel_path = val;
            return true;
        }
        if ( arg == "--scatter" )
        {
            if ( val == "uq32" )
            {
                opt.scatter = ScatterMode::Uq32;
                return true;
            }
            if ( val == "uq64" )
            {
                opt.scatter = ScatterMode::Uq64;
                return true;
            }
            std::cerr << "Invalid --scatter mode: " << val << '\n';
            return false;
        }
        if ( arg == "--steps" )
        {
            if ( !parse_u64_arg( val.c_str(), false, opt.measure_steps ) )
            {
                std::cerr << "Invalid --steps value: " << val << '\n';
                return false;
            }
            return true;
        }
        if ( arg == "--warmup" )
        {
            if ( !parse_u64_arg( val.c_str(), true, opt.warmup_steps ) )
            {
                std::cerr << "Invalid --warmup value: " << val << '\n';
                return false;
            }
            return true;
        }
        std::cerr << "Unknown argument: " << arg << '\n';
        return false;
    }

    bool parse_cli( const std::vector<std::string>& args, CliOptions& opt )
    {
        for ( std::size_t i = 1U; i < args.size(); ++i )
        {
            const std::string& arg = args[i];
            if ( ( arg == "-h" ) || ( arg == "--help" ) )
            {
                opt.help = true;
                return true;
            }
            if ( arg == "--skip-tier0" )
            {
                opt.skip_tier0 = true;
                continue;
            }
            if ( arg == "--compare-128" )
            {
                opt.compare_128 = true;
                continue;
            }
            if ( arg == "--require-cmdbuf" )
            {
                opt.require_cmdbuf = true;
                continue;
            }
            if ( arg == "--enable-cmdbuf" )
            {
                opt.enable_cmdbuf = true;
                continue;
            }
            if ( ( i + 1U ) >= args.size() )
            {
                std::cerr << "Missing value for argument: " << arg << '\n';
                return false;
            }
            if ( !parse_value_option( arg, args[++i], opt ) )
            {
                return false;
            }
        }
        if ( opt.skip_tier0 && opt.compare_128 )
        {
            std::cerr << "--skip-tier0 and --compare-128 cannot be combined\n";
            return false;
        }
        return true;
    }

    double max_nan( const double a, const double b ) noexcept
    {
        return ( std::isnan( a ) || std::isnan( b ) ) ? std::numeric_limits<double>::quiet_NaN() : std::max( a, b );
    }

    float max_nan_f( const float a, const float b ) noexcept
    {
        return ( std::isnan( a ) || std::isnan( b ) ) ? std::numeric_limits<float>::quiet_NaN() : std::max( a, b );
    }

    LatencyStats compute_stats( std::vector<double>& samples )
    {
        LatencyStats st {};
        if ( samples.empty() )
        {
            return st;
        }
        std::sort( samples.begin(), samples.end() );
        const std::size_t n = samples.size();
        const auto pick = [&]( const double frac ) {
            const std::size_t idx = std::min( n - 1U, static_cast<std::size_t>( frac * static_cast<double>( n - 1U ) ) );
            return samples[idx];
        };
        st.p50_ms = pick( 0.50 );
        st.p95_ms = pick( 0.95 );
        st.p99_ms = pick( 0.99 );
        st.max_ms = samples.back();
        return st;
    }

    uint64_t xorshift64( uint64_t& state ) noexcept
    {
        uint64_t x = state;
        x ^= x << 13U;
        x ^= x >> 7U;
        x ^= x << 17U;
        state = x;
        return x;
    }

    void init_tier1_topology_and_state( Tier1HostState& st, const uint32_t n_neurons, const float i_ext_pa )
    {
        st.n_neurons = n_neurons;
        st.v.resize( n_neurons );
        st.w.resize( n_neurons );
        st.i_exc.assign( n_neurons, 0.0F );
        st.i_inh.assign( n_neurons, 0.0F );
        st.i_ext.assign( n_neurons, i_ext_pa );
        st.i_exc_q.assign( n_neurons, 0U );
        st.i_inh_q.assign( n_neurons, 0U );
        st.spike_count = 0U;
        st.sat_flag = 0U;

        // Stagger initial phase across the population to prevent artificial step-0 global synchrony.
        for ( uint32_t i = 0U; i < n_neurons; ++i )
        {
            st.v[i] = kAdexElMv + ( static_cast<float>( i % 64U ) * 0.35F );
            st.w[i] = static_cast<float>( i % 32U ) * 3.0F;
        }

        st.csr_row_ptr.resize( static_cast<std::size_t>( n_neurons ) + 1U );
        st.csr_syn.resize( static_cast<std::size_t>( n_neurons ) * kTier1Fanout );

        // E/I-balanced sparse CSR: 80% excitatory (+15 pA), 20% inhibitory (-60 pA), net mean 0 pA.
        const uint32_t w_exc_q = static_cast<uint32_t>( std::lround( 15.0F * kAdexQScale ) );
        const uint32_t w_inh_q = static_cast<uint32_t>( std::lround( 60.0F * kAdexQScale ) );
        uint64_t rng = 0xA05A71E1ULL ^ static_cast<uint64_t>( n_neurons );

        for ( uint32_t src = 0U; src < n_neurons; ++src )
        {
            const uint32_t base = src * kTier1Fanout;
            st.csr_row_ptr[src] = base;
            const bool is_inh_src = ( src % 5U ) == 0U;
            const uint32_t w_q = is_inh_src ? w_inh_q : w_exc_q;
            const uint32_t sign_bit = is_inh_src ? ( 1U << kSynInhShift ) : 0U;
            for ( uint32_t k = 0U; k < kTier1Fanout; ++k )
            {
                uint32_t dst = static_cast<uint32_t>( xorshift64( rng ) % n_neurons );
                if ( dst == src )
                {
                    dst = ( dst + 1U ) % n_neurons;
                }
                st.csr_syn[base + k] = ( dst & kSynDstMask ) | ( ( w_q & kSynWqMask ) << kSynWqShift ) | sign_bit;
            }
        }
        st.csr_row_ptr[n_neurons] = n_neurons * kTier1Fanout;
    }

    void cpu_adex_step_neurons( Tier1HostState& st, const float da_delta, std::vector<uint32_t>& spikes )
    {
        const uint32_t n = st.n_neurons;
        const float da_clamped = std::isfinite( da_delta ) ? std::clamp( da_delta, -1.0F, 1.0F ) : 0.0F;
        spikes.clear();

        for ( uint32_t i = 0U; i < n; ++i )
        {
            const uint64_t q_exc = st.i_exc_q[i];
            const uint64_t q_inh = st.i_inh_q[i];
            st.i_exc_q[i] = 0U;
            st.i_inh_q[i] = 0U;

            const float i_exc = ( st.i_exc[i] * kAdexDecayExc ) + ( static_cast<float>( q_exc ) * kAdexInvQScale );
            const float i_inh = ( st.i_inh[i] * kAdexDecayInh ) + ( static_cast<float>( q_inh ) * kAdexInvQScale );
            const float i_total = st.i_ext[i] + ( da_clamped * kAdexDaGainPa ) + i_exc - i_inh;

            float v = st.v[i];
            float w = st.w[i];
            const float exp_arg = std::clamp( ( v - kAdexVtMv ) * kAdexInvDeltaT, kAdexExpLo, kAdexExpHi );
            const float i_exp = kAdexGl * kAdexDeltaTMv * std::exp( exp_arg );
            const float dv = ( ( -kAdexGl * ( v - kAdexElMv ) ) + i_exp - w + i_total ) * kAdexInvCm;
            const float dw = ( ( kAdexANs * ( v - kAdexElMv ) ) - w ) * kAdexInvTauW;

            v = v + ( kAdexDtMs * dv );
            w = w + ( kAdexDtMs * dw );
            if ( !std::isfinite( v ) || !std::isfinite( w ) )
            {
                st.sat_flag |= 2U;
                v = kAdexElMv;
                w = 0.0F;
            }
            if ( v >= kAdexVPeakMv )
            {
                v = kAdexVResetMv;
                w = w + kAdexBPa;
                spikes.push_back( i );
            }
            if ( v < kAdexVMinMv )
            {
                v = kAdexVMinMv;
            }
            st.v[i] = v;
            st.w[i] = w;
            st.i_exc[i] = i_exc;
            st.i_inh[i] = i_inh;
        }
        st.spike_count = static_cast<uint32_t>( spikes.size() );
    }

    void cpu_adex_scatter_spikes( Tier1HostState& st, const std::vector<uint32_t>& spikes, const ScatterMode mode )
    {
        const uint32_t n = st.n_neurons;
        const uint64_t acc_max = ( mode == ScatterMode::Uq64 ) ? std::numeric_limits<uint64_t>::max()
                                                               : static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
        for ( const uint32_t src : spikes )
        {
            const uint32_t begin = st.csr_row_ptr[src];
            const uint32_t end = st.csr_row_ptr[src + 1U];
            for ( uint32_t e = begin; e < end; ++e )
            {
                const uint32_t packed = st.csr_syn[e];
                const uint32_t dst = packed & kSynDstMask;
                const uint32_t w_q = ( packed >> kSynWqShift ) & kSynWqMask;
                const uint32_t is_inh = ( packed >> kSynInhShift ) & 1U;
                if ( ( dst >= n ) || ( w_q == 0U ) )
                {
                    continue;
                }
                uint64_t& slot = ( is_inh != 0U ) ? st.i_inh_q[dst] : st.i_exc_q[dst];
                if ( slot > ( acc_max - static_cast<uint64_t>( w_q ) ) )
                {
                    st.sat_flag |= 1U;
                }
                slot = ( mode == ScatterMode::Uq64 ) ? ( slot + static_cast<uint64_t>( w_q ) )
                                                     : static_cast<uint64_t>( static_cast<uint32_t>( slot + w_q ) );
            }
        }
    }

    bool read_text_file( const std::string& path, std::string& out )
    {
        std::ifstream ifs( path );
        if ( !ifs.is_open() )
        {
            std::cerr << "Failed to open kernel source: " << path << '\n';
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        out = oss.str();
        return !out.empty();
    }

    bool has_extension( const std::string& ext_list, const char* name )
    {
        std::istringstream iss( ext_list );
        std::string tok;
        while ( iss >> tok )
        {
            if ( tok == name )
            {
                return true;
            }
        }
        return false;
    }

    bool resolve_cmdbuf_api( OclEnv& env )
    {
        if ( !has_extension( env.extensions, "cl_khr_command_buffer" ) )
        {
            env.cmdbuf.available = false;
            return true;
        }
        const auto load = [&]( const char* sym ) -> void* {
            return clGetExtensionFunctionAddressForPlatform( env.platform, sym );
        };
        env.cmdbuf.create = reinterpret_cast<clCreateCommandBufferKHR_fn>( load( "clCreateCommandBufferKHR" ) );
        env.cmdbuf.finalize = reinterpret_cast<clFinalizeCommandBufferKHR_fn>( load( "clFinalizeCommandBufferKHR" ) );
        env.cmdbuf.release = reinterpret_cast<clReleaseCommandBufferKHR_fn>( load( "clReleaseCommandBufferKHR" ) );
        env.cmdbuf.enqueue = reinterpret_cast<clEnqueueCommandBufferKHR_fn>( load( "clEnqueueCommandBufferKHR" ) );
        env.cmdbuf.ndrange = reinterpret_cast<clCommandNDRangeKernelKHR_fn>( load( "clCommandNDRangeKernelKHR" ) );
        env.cmdbuf.available = ( env.cmdbuf.create != nullptr ) && ( env.cmdbuf.finalize != nullptr ) &&
                               ( env.cmdbuf.release != nullptr ) && ( env.cmdbuf.enqueue != nullptr ) &&
                               ( env.cmdbuf.ndrange != nullptr );
        return env.cmdbuf.available;
    }

    bool select_ocl_device( OclEnv& env, const CliOptions& opt )
    {
        cl_uint num_platforms = 0U;
        if ( ( clGetPlatformIDs( 0U, nullptr, &num_platforms ) != CL_SUCCESS ) || ( num_platforms == 0U ) )
        {
            std::cerr << "No OpenCL platforms found\n";
            return false;
        }
        std::vector<cl_platform_id> platforms( num_platforms );
        if ( clGetPlatformIDs( num_platforms, platforms.data(), nullptr ) != CL_SUCCESS )
        {
            return false;
        }
        for ( cl_platform_id p : platforms )
        {
            cl_device_id dev = nullptr;
            if ( clGetDeviceIDs( p, CL_DEVICE_TYPE_GPU, 1U, &dev, nullptr ) == CL_SUCCESS )
            {
                env.platform = p;
                env.device = dev;
                break;
            }
        }
        if ( env.device == nullptr )
        {
            std::cerr << "No OpenCL GPU device found\n";
            return false;
        }

        std::size_t name_sz = 0U;
        clGetDeviceInfo( env.device, CL_DEVICE_NAME, 0U, nullptr, &name_sz );
        env.device_name.assign( name_sz, '\0' );
        clGetDeviceInfo( env.device, CL_DEVICE_NAME, name_sz, env.device_name.data(), nullptr );
        while ( !env.device_name.empty() && ( env.device_name.back() == '\0' ) )
        {
            env.device_name.pop_back();
        }

        std::size_t ext_sz = 0U;
        clGetDeviceInfo( env.device, CL_DEVICE_EXTENSIONS, 0U, nullptr, &ext_sz );
        env.extensions.assign( ext_sz, '\0' );
        clGetDeviceInfo( env.device, CL_DEVICE_EXTENSIONS, ext_sz, env.extensions.data(), nullptr );

        if ( ( opt.scatter == ScatterMode::Uq64 ) && !has_extension( env.extensions, "cl_khr_int64_base_atomics" ) )
        {
            std::cerr << "--scatter uq64 requires cl_khr_int64_base_atomics (not supported by device)\n";
            return false;
        }
        const bool want_cmdbuf = opt.enable_cmdbuf || opt.require_cmdbuf;
        if ( !want_cmdbuf )
        {
            env.cmdbuf.available = false;
        }
        if ( want_cmdbuf && !resolve_cmdbuf_api( env ) )
        {
            std::cerr << "cl_khr_command_buffer advertised but function lookup failed\n";
            return false;
        }
        if ( opt.require_cmdbuf && !env.cmdbuf.available )
        {
            std::cerr << "--require-cmdbuf set but cl_khr_command_buffer is unavailable\n";
            return false;
        }
        return true;
    }

    bool init_ocl_env( OclEnv& env, const CliOptions& opt )
    {
        if ( !select_ocl_device( env, opt ) )
        {
            return false;
        }
        cl_int err = CL_SUCCESS;
        env.context = clCreateContext( nullptr, 1U, &env.device, nullptr, nullptr, &err );
        if ( ( err != CL_SUCCESS ) || ( env.context == nullptr ) )
        {
            std::cerr << "clCreateContext failed: " << err << '\n';
            return false;
        }
        env.queue = clCreateCommandQueueWithProperties( env.context, env.device, nullptr, &err );
        if ( ( err != CL_SUCCESS ) || ( env.queue == nullptr ) )
        {
            std::cerr << "clCreateCommandQueueWithProperties failed: " << err << '\n';
            return false;
        }

        std::string src;
        if ( !read_text_file( opt.kernel_path, src ) )
        {
            return false;
        }
        const char* src_ptr = src.c_str();
        const std::size_t src_len = src.size();
        env.program = clCreateProgramWithSource( env.context, 1U, &src_ptr, &src_len, &err );
        if ( ( err != CL_SUCCESS ) || ( env.program == nullptr ) )
        {
            return false;
        }
        const char* opts = ( opt.scatter == ScatterMode::Uq64 ) ? "-cl-std=CL3.0 -DADEX_USE_UQ64" : "-cl-std=CL3.0";
        err = clBuildProgram( env.program, 1U, &env.device, opts, nullptr, nullptr );
        if ( err != CL_SUCCESS )
        {
            std::size_t log_sz = 0U;
            clGetProgramBuildInfo( env.program, env.device, CL_PROGRAM_BUILD_LOG, 0U, nullptr, &log_sz );
            std::string log_str( log_sz, '\0' );
            clGetProgramBuildInfo( env.program, env.device, CL_PROGRAM_BUILD_LOG, log_sz, log_str.data(), nullptr );
            std::cerr << "clBuildProgram failed (" << err << "):\n" << log_str << '\n';
            return false;
        }

        env.k_zero = clCreateKernel( env.program, "adex_zero_spike_count", &err );
        if ( ( err != CL_SUCCESS ) || ( env.k_zero == nullptr ) )
        {
            return false;
        }
        env.k_step = clCreateKernel( env.program, "adex_tier1_step", &err );
        if ( ( err != CL_SUCCESS ) || ( env.k_step == nullptr ) )
        {
            return false;
        }
        env.k_scatter = clCreateKernel( env.program, "adex_tier1_scatter", &err );
        return ( err == CL_SUCCESS ) && ( env.k_scatter != nullptr );
    }

    bool alloc_and_upload_tier1( const OclEnv& env, const Tier1HostState& st, const ScatterMode mode, Tier1Buffers& bufs )
    {
        const std::size_t n = st.n_neurons;
        const std::size_t acc_elem = ( mode == ScatterMode::Uq64 ) ? sizeof( uint64_t ) : sizeof( uint32_t );
        const auto mk = [&]( const cl_mem_flags flags, const std::size_t bytes, const void* init_ptr, cl_mem& dst ) -> bool {
            cl_int err = CL_SUCCESS;
            dst = clCreateBuffer( env.context, flags, bytes, nullptr, &err );
            if ( ( err != CL_SUCCESS ) || ( dst == nullptr ) )
            {
                return false;
            }
            bufs.total_bytes += bytes;
            if ( init_ptr != nullptr )
            {
                return clEnqueueWriteBuffer( env.queue, dst, CL_TRUE, 0U, bytes, init_ptr, 0U, nullptr, nullptr ) == CL_SUCCESS;
            }
            return true;
        };

        const std::vector<uint8_t> zero_acc( n * acc_elem, 0U );
        const float zero_da = 0.0F;
        const uint32_t zero_u32 = 0U;
        const cl_mem_flags rw_copy = CL_MEM_READ_WRITE;
        const cl_mem_flags ro_copy = CL_MEM_READ_ONLY;

        return mk( rw_copy, n * sizeof( float ), st.v.data(), bufs.v ) &&
               mk( rw_copy, n * sizeof( float ), st.w.data(), bufs.w ) &&
               mk( rw_copy, n * sizeof( float ), st.i_exc.data(), bufs.i_exc ) &&
               mk( rw_copy, n * sizeof( float ), st.i_inh.data(), bufs.i_inh ) &&
               mk( ro_copy, n * sizeof( float ), st.i_ext.data(), bufs.i_ext ) &&
               mk( rw_copy, n * acc_elem, zero_acc.data(), bufs.i_exc_q ) &&
               mk( rw_copy, n * acc_elem, zero_acc.data(), bufs.i_inh_q ) &&
               mk( rw_copy, sizeof( float ), &zero_da, bufs.da_delta ) &&
               mk( CL_MEM_READ_WRITE, n * sizeof( uint32_t ), nullptr, bufs.spike_list ) &&
               mk( rw_copy, sizeof( uint32_t ), &zero_u32, bufs.spike_count ) &&
               mk( rw_copy, sizeof( uint32_t ), &zero_u32, bufs.sat_flag ) &&
               mk( ro_copy, st.csr_row_ptr.size() * sizeof( uint32_t ), st.csr_row_ptr.data(), bufs.csr_row_ptr ) &&
               mk( ro_copy, st.csr_syn.size() * sizeof( uint32_t ), st.csr_syn.data(), bufs.csr_syn );
    }

    bool bind_tier1_kernel_args( const OclEnv& env, const Tier1Buffers& bufs, const uint32_t n_neurons )
    {
        if ( clSetKernelArg( env.k_zero, 0U, sizeof( cl_mem ), &bufs.spike_count ) != CL_SUCCESS )
        {
            return false;
        }
        const std::array<cl_mem, 11> step_mems = {
            bufs.v,       bufs.w,        bufs.i_exc,      bufs.i_inh,       bufs.i_ext,  bufs.i_exc_q,
            bufs.i_inh_q, bufs.da_delta, bufs.spike_list, bufs.spike_count, bufs.sat_flag,
        };
        for ( cl_uint i = 0U; i < static_cast<cl_uint>( step_mems.size() ); ++i )
        {
            if ( clSetKernelArg( env.k_step, i, sizeof( cl_mem ), &step_mems[i] ) != CL_SUCCESS )
            {
                return false;
            }
        }
        if ( clSetKernelArg( env.k_step, 11U, sizeof( cl_uint ), &n_neurons ) != CL_SUCCESS )
        {
            return false;
        }

        const std::array<cl_mem, 7> scat_mems = {
            bufs.spike_list, bufs.spike_count, bufs.csr_row_ptr, bufs.csr_syn,
            bufs.i_exc_q,    bufs.i_inh_q,     bufs.sat_flag,
        };
        for ( cl_uint i = 0U; i < static_cast<cl_uint>( scat_mems.size() ); ++i )
        {
            if ( clSetKernelArg( env.k_scatter, i, sizeof( cl_mem ), &scat_mems[i] ) != CL_SUCCESS )
            {
                return false;
            }
        }
        return clSetKernelArg( env.k_scatter, 7U, sizeof( cl_uint ), &n_neurons ) == CL_SUCCESS;
    }

    std::size_t round_up( const std::size_t val, const std::size_t mult ) noexcept
    {
        return ( ( val + mult - 1U ) / mult ) * mult;
    }

    std::size_t scatter_global_size( const uint32_t n_neurons ) noexcept
    {
        const std::size_t wgs = std::max<std::size_t>( 64U, ( static_cast<std::size_t>( n_neurons ) * 8U ) / 100U );
        return wgs * kLocalSize;
    }

    bool build_tier1_cmdbuf( const OclEnv& env, const uint32_t n_neurons, CmdBufGuard& out )
    {
        cl_int err = CL_SUCCESS;
        out.release_fn = env.cmdbuf.release;
        out.handle = env.cmdbuf.create( 1U, &env.queue, nullptr, &err );
        if ( ( err != CL_SUCCESS ) || ( out.handle == nullptr ) )
        {
            return false;
        }
        const std::size_t gws_zero = 1U;
        const std::size_t lws_zero = 1U;
        const std::size_t gws_step = round_up( n_neurons, kLocalSize );
        const std::size_t gws_scat = scatter_global_size( n_neurons );

        err = env.cmdbuf.ndrange( out.handle, nullptr, nullptr, env.k_zero, 1U, nullptr, &gws_zero, &lws_zero, 0U, nullptr,
                                  nullptr, nullptr );
        if ( err != CL_SUCCESS )
        {
            return false;
        }
        err = env.cmdbuf.ndrange( out.handle, nullptr, nullptr, env.k_step, 1U, nullptr, &gws_step, &kLocalSize, 0U, nullptr,
                                  nullptr, nullptr );
        if ( err != CL_SUCCESS )
        {
            return false;
        }
        err = env.cmdbuf.ndrange( out.handle, nullptr, nullptr, env.k_scatter, 1U, nullptr, &gws_scat, &kLocalSize, 0U, nullptr,
                                  nullptr, nullptr );
        if ( err != CL_SUCCESS )
        {
            return false;
        }
        return env.cmdbuf.finalize( out.handle ) == CL_SUCCESS;
    }

    bool enqueue_tier1_step_plain( const OclEnv& env, const Tier1Buffers& bufs, const uint32_t n_neurons, const float da_delta,
                                   uint32_t& out_spikes )
    {
        if ( clEnqueueWriteBuffer( env.queue, bufs.da_delta, CL_FALSE, 0U, sizeof( float ), &da_delta, 0U, nullptr, nullptr ) !=
             CL_SUCCESS )
        {
            return false;
        }
        const std::size_t gws_zero = 1U;
        const std::size_t lws_zero = 1U;
        const std::size_t gws_step = round_up( n_neurons, kLocalSize );
        const std::size_t gws_scat = scatter_global_size( n_neurons );
        const bool ok_nd =
            ( clEnqueueNDRangeKernel( env.queue, env.k_zero, 1U, nullptr, &gws_zero, &lws_zero, 0U, nullptr, nullptr ) ==
              CL_SUCCESS ) &&
            ( clEnqueueNDRangeKernel( env.queue, env.k_step, 1U, nullptr, &gws_step, &kLocalSize, 0U, nullptr, nullptr ) ==
              CL_SUCCESS ) &&
            ( clEnqueueNDRangeKernel( env.queue, env.k_scatter, 1U, nullptr, &gws_scat, &kLocalSize, 0U, nullptr, nullptr ) ==
              CL_SUCCESS );
        if ( !ok_nd )
        {
            clFinish( env.queue );
            return false;
        }
        return clEnqueueReadBuffer( env.queue, bufs.spike_count, CL_TRUE, 0U, sizeof( uint32_t ), &out_spikes, 0U, nullptr,
                                    nullptr ) == CL_SUCCESS;
    }

    bool enqueue_tier1_step_cmdbuf( const OclEnv& env, const Tier1Buffers& bufs, cl_command_buffer_khr cb, const float da_delta,
                                    uint32_t& out_spikes )
    {
        if ( clEnqueueWriteBuffer( env.queue, bufs.da_delta, CL_FALSE, 0U, sizeof( float ), &da_delta, 0U, nullptr, nullptr ) !=
             CL_SUCCESS )
        {
            return false;
        }
        if ( env.cmdbuf.enqueue( 0U, nullptr, cb, 0U, nullptr, nullptr ) != CL_SUCCESS )
        {
            clFinish( env.queue );
            return false;
        }
        return clEnqueueReadBuffer( env.queue, bufs.spike_count, CL_TRUE, 0U, sizeof( uint32_t ), &out_spikes, 0U, nullptr,
                                    nullptr ) == CL_SUCCESS;
    }

    bool count_acc_mismatches( const OclEnv& env, const Tier1Buffers& bufs, const Tier1HostState& cpu_st, const ScatterMode mode,
                               uint32_t& out_mismatches )
    {
        out_mismatches = 0U;
        const uint32_t n = cpu_st.n_neurons;
        if ( mode == ScatterMode::Uq64 )
        {
            std::vector<uint64_t> ge( n, 0U );
            std::vector<uint64_t> gi( n, 0U );
            if ( ( clEnqueueReadBuffer( env.queue, bufs.i_exc_q, CL_TRUE, 0U, n * sizeof( uint64_t ), ge.data(), 0U, nullptr,
                                        nullptr ) != CL_SUCCESS ) ||
                 ( clEnqueueReadBuffer( env.queue, bufs.i_inh_q, CL_TRUE, 0U, n * sizeof( uint64_t ), gi.data(), 0U, nullptr,
                                        nullptr ) != CL_SUCCESS ) )
            {
                return false;
            }
            for ( uint32_t i = 0U; i < n; ++i )
            {
                if ( ( ge[i] != cpu_st.i_exc_q[i] ) || ( gi[i] != cpu_st.i_inh_q[i] ) )
                {
                    ++out_mismatches;
                }
            }
            return true;
        }
        std::vector<uint32_t> ge( n, 0U );
        std::vector<uint32_t> gi( n, 0U );
        if ( ( clEnqueueReadBuffer( env.queue, bufs.i_exc_q, CL_TRUE, 0U, n * sizeof( uint32_t ), ge.data(), 0U, nullptr,
                                    nullptr ) != CL_SUCCESS ) ||
             ( clEnqueueReadBuffer( env.queue, bufs.i_inh_q, CL_TRUE, 0U, n * sizeof( uint32_t ), gi.data(), 0U, nullptr,
                                    nullptr ) != CL_SUCCESS ) )
        {
            return false;
        }
        for ( uint32_t i = 0U; i < n; ++i )
        {
            if ( ( static_cast<uint64_t>( ge[i] ) != cpu_st.i_exc_q[i] ) ||
                 ( static_cast<uint64_t>( gi[i] ) != cpu_st.i_inh_q[i] ) )
            {
                ++out_mismatches;
            }
        }
        return true;
    }

    bool verify_tier1_parity( const OclEnv& env, const ScatterMode mode, const bool use_cmdbuf )
    {
        Tier1HostState cpu_st {};
        init_tier1_topology_and_state( cpu_st, kParityNeurons, 600.0F );

        Tier1Buffers bufs {};
        if ( !alloc_and_upload_tier1( env, cpu_st, mode, bufs ) || !bind_tier1_kernel_args( env, bufs, kParityNeurons ) )
        {
            return false;
        }
        CmdBufGuard cb {};
        if ( use_cmdbuf && !build_tier1_cmdbuf( env, kParityNeurons, cb ) )
        {
            return false;
        }

        uint32_t spike_mismatches = 0U;
        std::vector<uint32_t> cpu_spikes;
        cpu_spikes.reserve( kParityNeurons / 8U );
        for ( std::size_t step = 0U; step < kParitySteps; ++step )
        {
            const float da = -0.5F + ( 0.05F * static_cast<float>( step ) );
            cpu_adex_step_neurons( cpu_st, da, cpu_spikes );
            cpu_adex_scatter_spikes( cpu_st, cpu_spikes, mode );
            uint32_t gpu_spikes = 0U;
            const bool ok = use_cmdbuf ? enqueue_tier1_step_cmdbuf( env, bufs, cb.handle, da, gpu_spikes )
                                       : enqueue_tier1_step_plain( env, bufs, kParityNeurons, da, gpu_spikes );
            if ( !ok )
            {
                return false;
            }
            if ( gpu_spikes != cpu_st.spike_count )
            {
                ++spike_mismatches;
            }
        }

        std::vector<float> gpu_v( kParityNeurons, 0.0F );
        std::vector<float> gpu_w( kParityNeurons, 0.0F );
        uint32_t gpu_sat = 0U;
        uint32_t acc_mismatches = 0U;
        const bool rd_ok =
            ( clEnqueueReadBuffer( env.queue, bufs.v, CL_TRUE, 0U, kParityNeurons * sizeof( float ), gpu_v.data(), 0U, nullptr,
                                   nullptr ) == CL_SUCCESS ) &&
            ( clEnqueueReadBuffer( env.queue, bufs.w, CL_TRUE, 0U, kParityNeurons * sizeof( float ), gpu_w.data(), 0U, nullptr,
                                   nullptr ) == CL_SUCCESS ) &&
            ( clEnqueueReadBuffer( env.queue, bufs.sat_flag, CL_TRUE, 0U, sizeof( uint32_t ), &gpu_sat, 0U, nullptr, nullptr ) ==
              CL_SUCCESS ) &&
            count_acc_mismatches( env, bufs, cpu_st, mode, acc_mismatches );
        if ( !rd_ok )
        {
            return false;
        }

        float max_v_diff = 0.0F;
        float max_w_diff = 0.0F;
        for ( uint32_t i = 0U; i < kParityNeurons; ++i )
        {
            max_v_diff = max_nan_f( max_v_diff, std::fabs( gpu_v[i] - cpu_st.v[i] ) );
            max_w_diff = max_nan_f( max_w_diff, std::fabs( gpu_w[i] - cpu_st.w[i] ) );
        }

        const bool pass = ( spike_mismatches == 0U ) && ( acc_mismatches == 0U ) && ( gpu_sat == 0U ) &&
                          ( max_v_diff <= kParityVmLimitMv ) && ( max_w_diff <= kParityWLimitPa );
        std::cout << ( pass ? "  PASS " : "  FAIL " ) << "Tier1 CPU/GPU parity (" << ( use_cmdbuf ? "cmdbuf" : "plain" )
                  << "): spike_mismatches=" << spike_mismatches << " acc_mismatches=" << acc_mismatches
                  << " max_v_diff=" << std::scientific << std::setprecision( 3 ) << max_v_diff
                  << " mV max_w_diff=" << max_w_diff << " pA sat_flag=" << gpu_sat << std::fixed << '\n';
        return pass;
    }

    bool verify_sat_latch( const OclEnv& env, const ScatterMode mode )
    {
        Tier1HostState st {};
        init_tier1_topology_and_state( st, 64U, 0.0F );
        const uint32_t w_q = static_cast<uint32_t>( std::lround( 15.0F * kAdexQScale ) );
        const uint32_t edge_val = ( 0U & kSynDstMask ) | ( ( w_q & kSynWqMask ) << kSynWqShift );
        for ( uint32_t e = st.csr_row_ptr[1U]; e < st.csr_row_ptr[2U]; ++e )
        {
            st.csr_syn[e] = edge_val;
        }

        Tier1Buffers bufs {};
        if ( !alloc_and_upload_tier1( env, st, mode, bufs ) || !bind_tier1_kernel_args( env, bufs, 64U ) )
        {
            return false;
        }
        const uint32_t spk_src = 1U;
        const uint32_t spk_cnt = 1U;
        if ( ( clEnqueueWriteBuffer( env.queue, bufs.spike_list, CL_TRUE, 0U, sizeof( uint32_t ), &spk_src, 0U, nullptr,
                                     nullptr ) != CL_SUCCESS ) ||
             ( clEnqueueWriteBuffer( env.queue, bufs.spike_count, CL_TRUE, 0U, sizeof( uint32_t ), &spk_cnt, 0U, nullptr,
                                     nullptr ) != CL_SUCCESS ) )
        {
            return false;
        }
        if ( mode == ScatterMode::Uq64 )
        {
            const uint64_t near_max = std::numeric_limits<uint64_t>::max() - 10U;
            if ( clEnqueueWriteBuffer( env.queue, bufs.i_exc_q, CL_TRUE, 0U, sizeof( uint64_t ), &near_max, 0U, nullptr,
                                       nullptr ) != CL_SUCCESS )
            {
                return false;
            }
        }
        if ( mode == ScatterMode::Uq32 )
        {
            const uint32_t near_max = std::numeric_limits<uint32_t>::max() - 10U;
            if ( clEnqueueWriteBuffer( env.queue, bufs.i_exc_q, CL_TRUE, 0U, sizeof( uint32_t ), &near_max, 0U, nullptr,
                                       nullptr ) != CL_SUCCESS )
            {
                return false;
            }
        }
        const std::size_t gws_scat = kLocalSize;
        if ( clEnqueueNDRangeKernel( env.queue, env.k_scatter, 1U, nullptr, &gws_scat, &kLocalSize, 0U, nullptr, nullptr ) !=
             CL_SUCCESS )
        {
            return false;
        }
        uint32_t sat = 0U;
        if ( clEnqueueReadBuffer( env.queue, bufs.sat_flag, CL_TRUE, 0U, sizeof( uint32_t ), &sat, 0U, nullptr, nullptr ) !=
             CL_SUCCESS )
        {
            return false;
        }
        const bool pass = ( ( sat & 1U ) != 0U );
        std::cout << ( pass ? "  PASS " : "  FAIL " ) << "Fixed-point saturation latch probe ("
                  << ( ( mode == ScatterMode::Uq64 ) ? "uq64" : "uq32" ) << "): sat_flag=" << sat << '\n';
        return pass;
    }

    struct Tier0Stimulus
    {
        std::vector<uint16_t> idx;
        std::vector<float> cur;
        biocore::SensorySpikeBatch batch {};

        void init( const uint16_t neurons )
        {
            const std::size_t n = std::min<std::size_t>( 64U, neurons / 2U );
            idx.resize( n );
            cur.resize( n );
            batch.neuron_indices = idx.data();
            batch.neuron_count = n;
            batch.input_currents_na = cur.data();
            batch.current_count = n;
        }

        void fill( const uint16_t neurons, const uint32_t step ) noexcept
        {
            for ( std::size_t i = 0U; i < idx.size(); ++i )
            {
                idx[i] = static_cast<uint16_t>( ( ( i * 2U ) + step ) % neurons );
                cur[i] = 10.0F + ( 2.0F * static_cast<float>( ( i + step ) % 4U ) );
            }
        }
    };

    bool measure_tier0_loop( biocore::BioBackend& backend, Tier0Stimulus& stim, const uint16_t neurons,
                             const bool periodic_stdp, LatencyStats& out_stats, double& ion_drift_max )
    {
        biocore::FastStepConfig sc {};
        sc.dt_ms = kTier0DtMs;
        sc.fused_k = kFusedK;
        sc.da_delta = 0.25F;
        sc.da_stdp_gate = 1U;
        std::vector<double> samples( kTier0MeasureSteps, 0.0 );
        for ( std::size_t s = 0U; s < kTier0MeasureSteps; ++s )
        {
            stim.fill( neurons, static_cast<uint32_t>( s ) );
            sc.run_slow_stdp = ( periodic_stdp && ( ( s % kSlowStdpPeriod ) == 0U ) ) ? 1U : 0U;
            biocore::FastStepMetrics m {};
            const auto t0 = Clock::now();
            if ( !backend.step_fused( sc, stim.batch, -1, -1, m ).ok() )
            {
                return false;
            }
            samples[s] = std::chrono::duration<double, std::milli>( Clock::now() - t0 ).count();
            ion_drift_max = max_nan( ion_drift_max, m.ion_drift_max );
        }
        out_stats = compute_stats( samples );
        return true;
    }

    void sample_tier0_profile( biocore::BioBackend& backend, biocore::BioBackendInitConfig cfg, Tier0Stimulus& stim,
                               const uint16_t neurons, Tier0Result& res )
    {
        if ( backend.mali_backend() == nullptr )
        {
            return;
        }
        backend.mali_backend()->reset();
        cfg.ocl_profiling = true;
        if ( !backend.init( cfg ).ok() )
        {
            return;
        }
        biocore::FastStepConfig sc {};
        sc.dt_ms = kTier0DtMs;
        sc.fused_k = kFusedK;
        sc.da_delta = 0.25F;
        sc.da_stdp_gate = 1U;
        sc.run_slow_stdp = 0U;
        for ( uint32_t s = 0U; s < 32U; ++s )
        {
            stim.fill( neurons, s );
            biocore::FastStepMetrics m {};
            if ( !backend.step_fused( sc, stim.batch, -1, -1, m ).ok() )
            {
                return;
            }
        }
        std::vector<double> up_s;
        std::vector<double> tk_s;
        std::vector<double> rb_s;
        up_s.reserve( 32U );
        tk_s.reserve( 32U );
        rb_s.reserve( 32U );
        for ( uint32_t s = 0U; s < 32U; ++s )
        {
            stim.fill( neurons, s );
            biocore::FastStepMetrics m {};
            if ( !backend.step_fused( sc, stim.batch, -1, -1, m ).ok() )
            {
                return;
            }
            const biocore::MaliStepProfile& p = backend.mali_backend()->last_step_profile();
            const auto span_us = [&]( const std::size_t slot ) {
                return ( p.valid[slot] != 0U ) ? ( static_cast<double>( p.end_ns[slot] - p.start_ns[slot] ) * 1.0e-3 ) : 0.0;
            };
            up_s.push_back( span_us( biocore::kMaliProfUpload ) );
            tk_s.push_back( span_us( biocore::kMaliProfTick ) );
            rb_s.push_back( span_us( biocore::kMaliProfReadback ) );
        }
        res.upload_us = compute_stats( up_s ).p50_ms;
        res.tick_us = compute_stats( tk_s ).p50_ms;
        res.readback_us = compute_stats( rb_s ).p50_ms;
    }

    Tier0Result run_tier0_bench( const uint16_t neurons, const std::string& cache_dir )
    {
        Tier0Result res {};
        const Log log( std::cout, std::cerr, Log::Level::Warn );
        biocore::BioBackend backend( log, biocore::BioBackendKind::MaliOpenCl3 );

        biocore::BioBackendInitConfig cfg {};
        cfg.active_neurons = neurons;
        cfg.active_compartments = static_cast<uint16_t>( neurons * kCompsPerNeuron );
        cfg.active_synapses = static_cast<uint16_t>( neurons * kSynsPerNeuron );
        cfg.min_axonal_delay_ticks = kMinDelayTicks;
        cfg.ocl_cache_dir = cache_dir.c_str();

        const Status init_st = backend.init( cfg );
        if ( !init_st.ok() )
        {
            std::cerr << "Tier 0 " << neurons << "N init failed: " << init_st.what() << '\n';
            return res;
        }

        Tier0Stimulus stim {};
        stim.init( neurons );

        biocore::FastStepConfig wsc {};
        wsc.dt_ms = kTier0DtMs;
        wsc.fused_k = kFusedK;
        wsc.da_delta = 0.25F;
        wsc.da_stdp_gate = 1U;
        wsc.run_slow_stdp = 0U;

        const auto w0 = Clock::now();
        for ( std::size_t s = 0U; s < kTier0WarmupMax; ++s )
        {
            stim.fill( neurons, static_cast<uint32_t>( s ) );
            biocore::FastStepMetrics m {};
            if ( !backend.step_fused( wsc, stim.batch, -1, -1, m ).ok() )
            {
                return res;
            }
            const double elapsed_ms = std::chrono::duration<double, std::milli>( Clock::now() - w0 ).count();
            if ( ( s >= kTier0WarmupMin ) && ( elapsed_ms >= kTier0WarmupMs ) )
            {
                break;
            }
        }

        if ( !measure_tier0_loop( backend, stim, neurons, false, res.no_stdp, res.ion_drift_max ) ||
             !measure_tier0_loop( backend, stim, neurons, true, res.with_stdp, res.ion_drift_max ) )
        {
            return res;
        }
        sample_tier0_profile( backend, cfg, stim, neurons, res );
        res.ok = ( res.ion_drift_max <= kIonDriftLimit );
        return res;
    }

    SweepRow run_tier1_sweep_point( const OclEnv& env, const uint32_t n_neurons, const float i_ext_pa, const CliOptions& opt,
                                    const bool use_cmdbuf )
    {
        SweepRow row {};
        Tier1HostState st {};
        init_tier1_topology_and_state( st, n_neurons, i_ext_pa );

        Tier1Buffers bufs {};
        if ( !alloc_and_upload_tier1( env, st, opt.scatter, bufs ) || !bind_tier1_kernel_args( env, bufs, n_neurons ) )
        {
            return row;
        }
        row.mem_kib = static_cast<double>( bufs.total_bytes ) / 1024.0;

        CmdBufGuard cb {};
        if ( use_cmdbuf && !build_tier1_cmdbuf( env, n_neurons, cb ) )
        {
            return row;
        }

        for ( std::size_t s = 0U; s < opt.warmup_steps; ++s )
        {
            uint32_t spk = 0U;
            const float da = 0.05F * static_cast<float>( s % 4U );
            const bool ok = use_cmdbuf ? enqueue_tier1_step_cmdbuf( env, bufs, cb.handle, da, spk )
                                       : enqueue_tier1_step_plain( env, bufs, n_neurons, da, spk );
            if ( !ok )
            {
                return row;
            }
        }

        std::vector<double> samples( opt.measure_steps, 0.0 );
        uint64_t total_spikes = 0U;
        for ( std::size_t s = 0U; s < opt.measure_steps; ++s )
        {
            uint32_t spk = 0U;
            const float da = 0.05F * static_cast<float>( s % 4U );
            const auto t0 = Clock::now();
            const bool ok = use_cmdbuf ? enqueue_tier1_step_cmdbuf( env, bufs, cb.handle, da, spk )
                                       : enqueue_tier1_step_plain( env, bufs, n_neurons, da, spk );
            samples[s] = std::chrono::duration<double, std::milli>( Clock::now() - t0 ).count();
            if ( !ok )
            {
                return row;
            }
            total_spikes += spk;
        }
        if ( clEnqueueReadBuffer( env.queue, bufs.sat_flag, CL_TRUE, 0U, sizeof( uint32_t ), &row.sat_flag, 0U, nullptr,
                                  nullptr ) != CL_SUCCESS )
        {
            return row;
        }

        row.stats = compute_stats( samples );
        const double denom = static_cast<double>( opt.measure_steps ) * static_cast<double>( n_neurons );
        row.actual_rate_pct = ( 100.0 * static_cast<double>( total_spikes ) ) / denom;
        row.ok = ( row.sat_flag == 0U );
        return row;
    }

    void print_sweep_row( const uint32_t n_neurons, const char* target_label, const char* mode_label, const SweepRow& row,
                          const double tier0_p50_ms )
    {
        std::cout << std::setw( 6 ) << n_neurons << "  " << std::setw( 4 ) << target_label << "  " << std::setw( 6 )
                  << std::fixed << std::setprecision( 2 ) << row.actual_rate_pct << "%  " << std::setw( 6 ) << mode_label << "  "
                  << std::setw( 7 ) << std::setprecision( 3 ) << row.stats.p50_ms << "  " << std::setw( 7 ) << row.stats.p95_ms
                  << "  " << std::setw( 7 ) << row.stats.p99_ms << "  " << std::setw( 7 ) << row.stats.max_ms << "  ";
        if ( tier0_p50_ms > 0.0 )
        {
            const double e2e_ms = tier0_p50_ms + row.stats.p50_ms;
            const double duty_10hz = ( e2e_ms / 100.0 ) * 100.0;
            const double duty_100hz = ( e2e_ms / 10.0 ) * 100.0;
            const char* cap = !row.ok ? "FAIL" : ( ( e2e_ms <= kStepCapMs ) ? "GO" : "OVER" );
            std::cout << std::setw( 7 ) << std::setprecision( 3 ) << e2e_ms << "  " << std::setw( 4 ) << cap << "  "
                      << std::setw( 6 ) << std::setprecision( 2 ) << duty_10hz << "%  " << std::setw( 6 ) << duty_100hz << "%  ";
        }
        if ( tier0_p50_ms <= 0.0 )
        {
            std::cout << "    N/A   N/A      N/A      N/A  ";
        }
        std::cout << std::setw( 7 ) << std::setprecision( 1 ) << row.mem_kib << "  sat=" << row.sat_flag << '\n';
    }

    void run_section_tier0( const CliOptions& opt, double& tier0_256_p50, int& failures )
    {
        if ( opt.skip_tier0 )
        {
            return;
        }
        std::cout << "=== Section 1: Real 256N Tier 0 Baseline (Mali-G610 BioBackend) ===\n";
        const Tier0Result r256 = run_tier0_bench( kTier0Neurons256, opt.cache_dir );
        if ( !r256.ok )
        {
            std::cout << "  FAIL Tier 0 256N bench (ion_drift_max=" << r256.ion_drift_max << ")\n";
            ++failures;
            return;
        }
        tier0_256_p50 = r256.no_stdp.p50_ms;
        std::cout << std::fixed << std::setprecision( 3 ) << "  PASS Tier 0 256N (run_slow_stdp=0): p50=" << r256.no_stdp.p50_ms
                  << " ms p95=" << r256.no_stdp.p95_ms << " ms p99=" << r256.no_stdp.p99_ms << " ms max=" << r256.no_stdp.max_ms
                  << " ms\n"
                  << "  PASS Tier 0 256N (run_slow_stdp=1 /40): p50=" << r256.with_stdp.p50_ms
                  << " ms p99=" << r256.with_stdp.p99_ms << " ms max=" << r256.with_stdp.max_ms << " ms\n"
                  << "  Profile 256N: upload=" << std::setprecision( 1 ) << r256.upload_us << " us tick=" << r256.tick_us
                  << " us readback=" << r256.readback_us << " us | ion_drift_max=" << std::scientific << std::setprecision( 3 )
                  << r256.ion_drift_max << std::fixed << '\n';
        if ( opt.compare_128 )
        {
            const Tier0Result r128 = run_tier0_bench( kTier0Neurons128, opt.cache_dir );
            if ( !r128.ok )
            {
                std::cout << "  FAIL Tier 0 128N comparison (ion_drift_max=" << r128.ion_drift_max << ")\n";
                ++failures;
                return;
            }
            std::cout << std::fixed << std::setprecision( 3 ) << "  PASS Tier 0 128N comparison (run_slow_stdp=0): p50="
                      << r128.no_stdp.p50_ms << " ms max=" << r128.no_stdp.max_ms << " ms (tick=" << std::setprecision( 1 )
                      << r128.tick_us << " us)\n";
        }
    }

    void run_sweep_pair( const OclEnv& env, const uint32_t n1, const RateRegime& reg, const CliOptions& opt,
                         const double tier0_p50, int& failures )
    {
        const SweepRow plain = run_tier1_sweep_point( env, n1, reg.i_ext_pa, opt, false );
        if ( !plain.ok )
        {
            ++failures;
        }
        print_sweep_row( n1, reg.label, "plain", plain, tier0_p50 );

        if ( !env.cmdbuf.available )
        {
            return;
        }
        const SweepRow cb = run_tier1_sweep_point( env, n1, reg.i_ext_pa, opt, true );
        if ( !cb.ok )
        {
            ++failures;
        }
        print_sweep_row( n1, reg.label, "cmdbuf", cb, tier0_p50 );
        if ( plain.ok && cb.ok )
        {
            const double saved_us = ( plain.stats.p50_ms - cb.stats.p50_ms ) * 1000.0;
            std::cout << "        -> cmdbuf delta vs plain: " << std::fixed << std::setprecision( 1 ) << saved_us
                      << " us (positive = cmdbuf faster)\n";
        }
    }

    void run_section_sweep( const OclEnv& env, const CliOptions& opt, const double tier0_p50, int& failures )
    {
        std::cout << "=== Section 3: Tier 1 AdEx Sweep (N1 x SpikeRate x Plain vs CmdBuf) ===\n";
        std::cout << "    N1  targ   actual   mode   p50_ms   p95_ms   p99_ms   max_ms   e2e_ms   cap   d10Hz   d100Hz  mem_KiB  "
                     "sat\n";
        for ( const uint32_t n1 : kSweepCounts )
        {
            for ( const RateRegime& reg : kSweepRates )
            {
                run_sweep_pair( env, n1, reg, opt, tier0_p50, failures );
            }
        }
    }
}  // namespace

int main( int argc, char** argv )
{
    CliOptions opt {};
    const std::vector<std::string> args( argv, argv + argc );
    if ( !parse_cli( args, opt ) )
    {
        print_usage();
        return kExitBadCli;
    }
    if ( opt.help )
    {
        print_usage();
        return kExitOk;
    }

    int failures = 0;
    double tier0_256_p50 = 0.0;
    run_section_tier0( opt, tier0_256_p50, failures );

    std::cout << "=== Section 2: Tier 1 AdEx OpenCL Init, Parity & Saturation Latch ===\n";
    OclEnv env {};
    if ( !init_ocl_env( env, opt ) )
    {
        std::cout << "RESULT: FAIL failures=1 (OpenCL init failed)\n";
        return kExitFail;
    }
    std::cout << "  Device: " << env.device_name << " | scatter="
              << ( ( opt.scatter == ScatterMode::Uq64 ) ? "uq64" : "uq32" )
              << " | cl_khr_command_buffer=" << ( env.cmdbuf.available ? "YES" : "NO" ) << '\n';

    if ( !verify_tier1_parity( env, opt.scatter, false ) )
    {
        ++failures;
    }
    if ( env.cmdbuf.available && !verify_tier1_parity( env, opt.scatter, true ) )
    {
        ++failures;
    }
    if ( !verify_sat_latch( env, opt.scatter ) )
    {
        ++failures;
    }

    run_section_sweep( env, opt, tier0_256_p50, failures );

    std::cout << "RESULT: " << ( ( failures == 0 ) ? "PASS" : "FAIL" ) << " failures=" << failures << '\n';
    return ( failures == 0 ) ? kExitOk : kExitFail;
}
