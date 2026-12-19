// SPDX-License-Identifier: MIT
// externals/biocore/src/adex_tier1_backend.cpp
// Trainable Tier 1 AdEx backend: deterministic CPU FP32 reference and Mali-G610 OpenCL 3.0 implementation.

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "biocore/adex_tier1_backend.hpp"
#include "biocore/ocl_kernel_abi.hpp"

namespace biocore
{
    void adex_tier1_backend_one_flavour_per_binary() noexcept {}

    namespace
    {
        constexpr float kAdexInvCm = 1.0f / 200.0f;
        constexpr float kAdexGl = 10.0f;
        constexpr float kAdexElMv = -70.0f;
        constexpr float kAdexVtMv = -50.0f;
        constexpr float kAdexDeltaTMv = 2.0f;
        constexpr float kAdexInvDeltaT = 0.5f;
        constexpr float kAdexANs = 2.0f;
        constexpr float kAdexInvTauW = 1.0f / 120.0f;
        constexpr float kAdexBPa = 60.0f;
        constexpr float kAdexVResetMv = -58.0f;
        constexpr float kAdexVPeakMv = 20.0f;
        constexpr float kAdexVMinMv = -120.0f;
        constexpr float kAdexExpLo = -20.0f;
        constexpr float kAdexExpHi = 10.0f;
        constexpr float kAdexDaGainPa = 20.0f;
        constexpr float kAdexTraceMax = 8.0f;
        constexpr float kAdexEligMax = 4.0f;
        constexpr float kAdexPreBaseElig = 0.25f;
        constexpr float kAdexReplayExtK = 0.25f;
        constexpr float kAdexWqMaxF = 32767.0f;

        float sanitize_finite( const float val ) noexcept
        {
            return std::isfinite( val ) ? val : 0.0f;
        }

        bool resolve_dt_constants( const float dt_ms,
                                   float& out_decay_exc,
                                   float& out_decay_inh,
                                   float& out_decay_post,
                                   float& out_decay_elig ) noexcept
        {
            if ( dt_ms == kAdexDt05Ms )
            {
                out_decay_exc = kAdexDecayExc05;
                out_decay_inh = kAdexDecayInh05;
                out_decay_post = kAdexDecayPost05;
                out_decay_elig = kAdexDecayElig05;
                return true;
            }
            if ( dt_ms == kAdexDt10Ms )
            {
                out_decay_exc = kAdexDecayExc10;
                out_decay_inh = kAdexDecayInh10;
                out_decay_post = kAdexDecayPost10;
                out_decay_elig = kAdexDecayElig10;
                return true;
            }
            return false;
        }

        bool validate_topology( const AdexTier1Config& cfg, const AdexTier1Topology& topo ) noexcept
        {
            if ( ( cfg.n_neurons == 0u ) || ( cfg.n_neurons > kAdexMaxNeurons ) || ( topo.n_neurons != cfg.n_neurons ) )
            {
                return false;
            }
            if ( !std::isfinite( cfg.lr_da ) || ( cfg.lr_da < 0.0f ) || !std::isfinite( cfg.w_max_pa ) ||
                 ( cfg.w_max_pa <= 0.0f ) || ( cfg.w_max_pa > kAdexMaxWeightPa ) )
            {
                return false;
            }
            const std::size_t n = cfg.n_neurons;
            if ( ( topo.csr_row_ptr.size() != ( n + 1u ) ) || ( topo.i_ext.size() != n ) ||
                 ( topo.csr_row_ptr[0] != 0u ) )
            {
                return false;
            }
            for ( std::size_t i = 0u; i < n; ++i )
            {
                if ( ( topo.csr_row_ptr[i + 1u] < topo.csr_row_ptr[i] ) || !std::isfinite( topo.i_ext[i] ) )
                {
                    return false;
                }
            }
            const std::size_t n_edges = topo.csr_row_ptr[n];
            if ( ( topo.csr_syn_packed.size() != n_edges ) || ( topo.shadow_w.size() != n_edges ) )
            {
                return false;
            }
            for ( std::size_t e = 0u; e < n_edges; ++e )
            {
                const uint32_t dst = topo.csr_syn_packed[e] & kAdexSynDstMask;
                if ( ( dst >= cfg.n_neurons ) || !std::isfinite( topo.shadow_w[e] ) ||
                     ( topo.shadow_w[e] < 0.0f ) || ( topo.shadow_w[e] > cfg.w_max_pa ) )
                {
                    return false;
                }
                const uint32_t expected_q = quantize_adex_weight_det( topo.shadow_w[e], cfg.w_max_pa );
                if ( unpack_adex_weight_q( topo.csr_syn_packed[e] ) != expected_q )
                {
                    return false;
                }
            }
            return true;
        }

        std::size_t compute_device_bytes( const uint32_t n_neurons, const uint32_t n_edges, const bool use_uq64 ) noexcept
        {
            const std::size_t n = n_neurons;
            const std::size_t e = n_edges;
            const std::size_t acc_bytes = use_uq64 ? sizeof( uint64_t ) : sizeof( uint32_t );
            const std::size_t state_bytes = ( 6u * n * sizeof( float ) ) + ( 2u * n * acc_bytes ) +
                                            ( n * sizeof( uint32_t ) ) + ( ( n + 1u ) * sizeof( uint32_t ) ) +
                                            ( 3u * sizeof( uint32_t ) );
            const std::size_t edge_bytes = e * ( sizeof( uint32_t ) + sizeof( float ) + sizeof( float ) );
            return state_bytes + edge_bytes;
        }

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        uint32_t build_gates_mask( const AdexTier1StepConfig& step_cfg ) noexcept
        {
            uint32_t mask = 0u;
            if ( step_cfg.write_gate )
            {
                mask |= kAdexGateWrite;
            }
            if ( step_cfg.recall_gate )
            {
                mask |= kAdexGateRecall;
            }
            if ( step_cfg.replay_gate )
            {
                mask |= kAdexGateReplay;
            }
            return mask;
        }

        constexpr std::size_t kLocalSize = 64u;
        constexpr uint32_t kScatterWorkgroups = 32u;

        std::size_t round_up_wg( const std::size_t count ) noexcept
        {
            if ( count == 0u )
            {
                return kLocalSize;
            }
            return ( ( count + kLocalSize - 1u ) / kLocalSize ) * kLocalSize;
        }

        bool read_file_bytes( const std::string& path, std::vector<uint8_t>& out_bytes )
        {
            std::ifstream ifs( path, std::ios::binary | std::ios::ate );
            if ( !ifs.is_open() )
            {
                return false;
            }
            const std::streampos end_pos = ifs.tellg();
            if ( end_pos <= 0 )
            {
                return false;
            }
            out_bytes.resize( static_cast<std::size_t>( end_pos ) );
            ifs.seekg( 0, std::ios::beg );
            ifs.read( reinterpret_cast<char*>( out_bytes.data() ), end_pos );
            return ifs.good();
        }

        bool read_file_text( const std::string& path, std::string& out_text )
        {
            std::ifstream ifs( path );
            if ( !ifs.is_open() )
            {
                return false;
            }
            std::ostringstream oss;
            oss << ifs.rdbuf();
            out_text = oss.str();
            return !out_text.empty();
        }

        void read_device_name( cl_device_id dev, std::string& out_name )
        {
            std::size_t sz = 0u;
            if ( ( clGetDeviceInfo( dev, CL_DEVICE_NAME, 0u, nullptr, &sz ) != CL_SUCCESS ) || ( sz == 0u ) )
            {
                return;
            }
            out_name.assign( sz, '\0' );
            if ( clGetDeviceInfo( dev, CL_DEVICE_NAME, sz, out_name.data(), nullptr ) != CL_SUCCESS )
            {
                out_name.clear();
                return;
            }
            const std::size_t nul = out_name.find( '\0' );
            if ( nul != std::string::npos )
            {
                out_name.resize( nul );
            }
        }

        bool select_gpu( cl_platform_id& out_plat, cl_device_id& out_dev, std::string& out_name )
        {
            cl_uint num_plats = 0u;
            if ( ( clGetPlatformIDs( 0u, nullptr, &num_plats ) != CL_SUCCESS ) || ( num_plats == 0u ) )
            {
                return false;
            }
            std::vector<cl_platform_id> plats( num_plats, nullptr );
            if ( clGetPlatformIDs( num_plats, plats.data(), nullptr ) != CL_SUCCESS )
            {
                return false;
            }
            for ( cl_platform_id plat : plats )
            {
                cl_uint num_devs = 0u;
                if ( ( clGetDeviceIDs( plat, CL_DEVICE_TYPE_GPU, 1u, &out_dev, &num_devs ) == CL_SUCCESS ) &&
                     ( num_devs > 0u ) )
                {
                    out_plat = plat;
                    read_device_name( out_dev, out_name );
                    return true;
                }
            }
            return false;
        }

        bool create_checked_kernel( cl_program prog, const char* name, const uint32_t expected_args, void*& out_kernel )
        {
            cl_int err = CL_SUCCESS;
            cl_kernel k = clCreateKernel( prog, name, &err );
            if ( ( err != CL_SUCCESS ) || ( k == nullptr ) )
            {
                return false;
            }
            cl_uint num_args = 0u;
            err = clGetKernelInfo( k, CL_KERNEL_NUM_ARGS, sizeof( cl_uint ), &num_args, nullptr );
            if ( ( err != CL_SUCCESS ) || ( num_args != expected_args ) )
            {
                clReleaseKernel( k );
                return false;
            }
            out_kernel = k;
            return true;
        }

        bool is_cached_binary_fresh( const std::string& bin_path, const char* kernel_path )
        {
            if ( ( kernel_path == nullptr ) || ( kernel_path[0] == '\0' ) )
            {
                return true;
            }
            std::error_code ec_src {};
            std::error_code ec_bin {};
            const std::filesystem::file_time_type src_time = std::filesystem::last_write_time( kernel_path, ec_src );
            const std::filesystem::file_time_type bin_time = std::filesystem::last_write_time( bin_path, ec_bin );
            if ( ec_src || ec_bin )
            {
                return true;
            }
            return bin_time >= src_time;
        }

        cl_program try_load_cached_program( cl_context ctx, cl_device_id dev, const AdexTier1Config& cfg )
        {
            if ( cfg.use_uq64 || ( cfg.ocl_cache_dir == nullptr ) || ( cfg.ocl_cache_dir[0] == '\0' ) )
            {
                return nullptr;
            }
            const std::string bin_path = std::string( cfg.ocl_cache_dir ) + "/adex_tier1.cl30.bin";
            if ( !is_cached_binary_fresh( bin_path, cfg.kernel_path ) )
            {
                return nullptr;
            }
            std::vector<uint8_t> bin;
            if ( !read_file_bytes( bin_path, bin ) )
            {
                return nullptr;
            }
            const unsigned char* bin_ptr = bin.data();
            const std::size_t bin_len = bin.size();
            cl_int bin_status = CL_SUCCESS;
            cl_int err = CL_SUCCESS;
            cl_program prog = clCreateProgramWithBinary( ctx, 1u, &dev, &bin_len, &bin_ptr, &bin_status, &err );
            if ( ( err != CL_SUCCESS ) || ( bin_status != CL_SUCCESS ) || ( prog == nullptr ) )
            {
                if ( prog != nullptr )
                {
                    clReleaseProgram( prog );
                }
                return nullptr;
            }
            if ( clBuildProgram( prog, 1u, &dev, "", nullptr, nullptr ) != CL_SUCCESS )
            {
                clReleaseProgram( prog );
                return nullptr;
            }
            return prog;
        }

        cl_program build_adex_program_from_source( cl_context ctx, cl_device_id dev, const AdexTier1Config& cfg )
        {
            if ( ( cfg.kernel_path == nullptr ) || ( cfg.kernel_path[0] == '\0' ) )
            {
                return nullptr;
            }
            std::string src;
            if ( !read_file_text( cfg.kernel_path, src ) )
            {
                return nullptr;
            }
            const char* src_ptr = src.c_str();
            const std::size_t src_len = src.size();
            cl_int err = CL_SUCCESS;
            cl_program prog = clCreateProgramWithSource( ctx, 1u, &src_ptr, &src_len, &err );
            if ( ( err != CL_SUCCESS ) || ( prog == nullptr ) )
            {
                return nullptr;
            }
            std::string build_opts = "-cl-std=CL3.0";
            const std::filesystem::path kp( cfg.kernel_path );
            if ( kp.has_parent_path() )
            {
                build_opts += " -I " + kp.parent_path().string();
            }
            if ( cfg.use_uq64 )
            {
                build_opts += " -DADEX_USE_UQ64=1";
            }
            if ( clBuildProgram( prog, 1u, &dev, build_opts.c_str(), nullptr, nullptr ) != CL_SUCCESS )
            {
                clReleaseProgram( prog );
                return nullptr;
            }
            return prog;
        }

        bool alloc_cl_buf( cl_context ctx,
                           const cl_mem_flags flags,
                           const std::size_t bytes,
                           const void* init_data,
                           void*& out_buf )
        {
            const std::size_t safe_bytes = ( bytes == 0u ) ? sizeof( uint32_t ) : bytes;
            cl_int err = CL_SUCCESS;
            std::vector<uint8_t> staging;
            void* host_ptr = nullptr;
            if ( init_data != nullptr )
            {
                staging.resize( safe_bytes, 0u );
                if ( bytes > 0u )
                {
                    const auto* src_bytes = static_cast<const uint8_t*>( init_data );
                    std::copy( src_bytes, src_bytes + bytes, staging.begin() );
                }
                host_ptr = staging.data();
            }
            cl_mem mem = clCreateBuffer( ctx, flags, safe_bytes, host_ptr, &err );
            if ( ( err != CL_SUCCESS ) || ( mem == nullptr ) )
            {
                return false;
            }
            out_buf = mem;
            return true;
        }

        template <typename T>
        bool set_arg( void* kernel_ptr, const cl_uint idx, const T& val ) noexcept
        {
            return clSetKernelArg( static_cast<cl_kernel>( kernel_ptr ), idx, sizeof( T ), &val ) == CL_SUCCESS;
        }

        bool set_mem_arg( void* kernel_ptr, const cl_uint idx, void* mem_ptr ) noexcept
        {
            cl_mem mem = static_cast<cl_mem>( mem_ptr );
            return clSetKernelArg( static_cast<cl_kernel>( kernel_ptr ), idx, sizeof( cl_mem ), &mem ) == CL_SUCCESS;
        }
#endif
    }  // namespace

    uint32_t quantize_adex_weight_det( const float weight_pa, const float w_max_pa ) noexcept
    {
        if ( !std::isfinite( weight_pa ) || ( weight_pa <= 0.0f ) )
        {
            return 0u;
        }
        const float max_pa = std::clamp( w_max_pa, 0.0f, kAdexMaxWeightPa );
        const float clamped = std::clamp( weight_pa, 0.0f, max_pa );
        const float q_f = std::clamp( std::floor( ( clamped * kAdexQScale ) + 0.5f ), 0.0f, kAdexWqMaxF );
        return static_cast<uint32_t>( q_f );
    }

    uint32_t pack_adex_synapse( const uint16_t dst,
                                const float weight_pa,
                                const bool is_inh,
                                const float w_max_pa ) noexcept
    {
        const uint32_t w_q = quantize_adex_weight_det( weight_pa, w_max_pa );
        const uint32_t sign_bit = is_inh ? ( 1u << kAdexSynInhShift ) : 0u;
        return static_cast<uint32_t>( dst ) | ( ( w_q & kAdexSynWqMask ) << kAdexSynWqShift ) | sign_bit;
    }

    uint32_t unpack_adex_weight_q( const uint32_t packed ) noexcept
    {
        return ( packed >> kAdexSynWqShift ) & kAdexSynWqMask;
    }

    bool build_balanced_kwta_topology( const uint32_t n_neurons,
                                       const uint32_t fanout,
                                       const float i_ext_pa,
                                       AdexTier1Topology& out )
    {
        if ( ( n_neurons == 0u ) || ( n_neurons > kAdexMaxNeurons ) || ( fanout == 0u ) || !std::isfinite( i_ext_pa ) )
        {
            return false;
        }
        const std::size_t n = n_neurons;
        const uint64_t n_edges_u64 = static_cast<uint64_t>( n ) * static_cast<uint64_t>( fanout );
        if ( n_edges_u64 > 0xFFFFFFFFuLL )
        {
            return false;
        }
        const std::size_t n_edges = static_cast<std::size_t>( n_edges_u64 );
        out.n_neurons = n_neurons;
        out.csr_row_ptr.resize( n + 1u );
        out.csr_syn_packed.resize( n_edges );
        out.shadow_w.resize( n_edges );
        out.i_ext.assign( n, i_ext_pa );

        const uint32_t exc_limit = ( n_neurons * 4u ) / 5u;
        uint32_t rng = 0x51A3C9E1u ^ ( n_neurons * 2654435761u );
        for ( uint32_t src = 0u; src < n_neurons; ++src )
        {
            out.csr_row_ptr[src] = src * fanout;
            const bool is_inh = ( src >= exc_limit );
            const float base_w = is_inh ? 24.0f : 6.0f;
            for ( uint32_t k = 0u; k < fanout; ++k )
            {
                rng ^= rng << 13u;
                rng ^= rng >> 17u;
                rng ^= rng << 5u;
                const uint32_t dst = rng % n_neurons;
                const float jitter = 0.25f * static_cast<float>( ( rng >> 8u ) & 7u );
                const float w_pa = base_w + jitter;
                const std::size_t edge = ( static_cast<std::size_t>( src ) * fanout ) + k;
                out.shadow_w[edge] = w_pa;
                out.csr_syn_packed[edge] =
                    pack_adex_synapse( static_cast<uint16_t>( dst ), w_pa, is_inh, kAdexMaxWeightPa );
            }
        }
        out.csr_row_ptr[n] = static_cast<uint32_t>( n_edges );
        return true;
    }

    inline namespace BIOCORE_FLAVOUR_NS
    {
        AdexTier1Backend::AdexTier1Backend( const AdexBackendKind kind ) : kind_( kind ) {}

        AdexTier1Backend::~AdexTier1Backend() noexcept { reset(); }

        void AdexTier1Backend::reset() noexcept
        {
            release_ocl();
            initialized_ = false;
            ++init_generation_;
            use_uq64_ = false;
            n_neurons_ = 0u;
            n_edges_ = 0u;
            sat_flag_ = 0u;
            last_spike_count_ = 0u;
            total_device_bytes_ = 0u;
            device_name_.clear();
            v_.clear();
            w_.clear();
            i_exc_.clear();
            i_inh_.clear();
            i_ext_.clear();
            post_trace_.clear();
            i_exc_q_.clear();
            i_inh_q_.clear();
            spike_list_.clear();
            csr_row_ptr_.clear();
            csr_syn_packed_.clear();
            e_ij_.clear();
            shadow_w_.clear();
        }

        void AdexTier1Backend::swap_state( AdexTier1Backend& other ) noexcept
        {
            std::swap( initialized_, other.initialized_ );
            std::swap( use_uq64_, other.use_uq64_ );
            std::swap( n_neurons_, other.n_neurons_ );
            std::swap( n_edges_, other.n_edges_ );
            std::swap( dt_ms_, other.dt_ms_ );
            std::swap( decay_exc_, other.decay_exc_ );
            std::swap( decay_inh_, other.decay_inh_ );
            std::swap( decay_post_, other.decay_post_ );
            std::swap( decay_elig_, other.decay_elig_ );
            std::swap( lr_da_, other.lr_da_ );
            std::swap( w_max_pa_, other.w_max_pa_ );
            std::swap( sat_flag_, other.sat_flag_ );
            std::swap( last_spike_count_, other.last_spike_count_ );
            std::swap( total_device_bytes_, other.total_device_bytes_ );
            device_name_.swap( other.device_name_ );
            v_.swap( other.v_ );
            w_.swap( other.w_ );
            i_exc_.swap( other.i_exc_ );
            i_inh_.swap( other.i_inh_ );
            i_ext_.swap( other.i_ext_ );
            post_trace_.swap( other.post_trace_ );
            i_exc_q_.swap( other.i_exc_q_ );
            i_inh_q_.swap( other.i_inh_q_ );
            spike_list_.swap( other.spike_list_ );
            csr_row_ptr_.swap( other.csr_row_ptr_ );
            csr_syn_packed_.swap( other.csr_syn_packed_ );
            e_ij_.swap( other.e_ij_ );
            shadow_w_.swap( other.shadow_w_ );
            std::swap( ocl_, other.ocl_ );
        }

        Status AdexTier1Backend::init_fresh( const AdexTier1Config& cfg, const AdexTier1Topology& topo )
        {
            float d_exc = 0.0f;
            float d_inh = 0.0f;
            float d_post = 0.0f;
            float d_elig = 0.0f;
            if ( !resolve_dt_constants( cfg.dt_ms, d_exc, d_inh, d_post, d_elig ) )
            {
                return make_status( Errc::Invalid, "AdexTier1Backend: dt_ms must be 0.5 or 1.0 (2.0 ms forbidden)" );
            }
            if ( !validate_topology( cfg, topo ) )
            {
                return make_status( Errc::Invalid, "AdexTier1Backend: invalid topology or parameters" );
            }
            const bool any_shared = ( cfg.shared_ocl_device != nullptr ) || ( cfg.shared_ocl_context != nullptr ) ||
                                    ( cfg.shared_ocl_queue != nullptr );
            const bool all_shared = ( cfg.shared_ocl_device != nullptr ) && ( cfg.shared_ocl_context != nullptr ) &&
                                    ( cfg.shared_ocl_queue != nullptr );
            if ( any_shared && ( ( kind_ != AdexBackendKind::MaliOpenCl3 ) || !all_shared ) )
            {
                return make_status( Errc::Invalid, "AdexTier1Backend: invalid shared OpenCL handles" );
            }

            n_neurons_ = cfg.n_neurons;
            n_edges_ = static_cast<uint32_t>( topo.csr_syn_packed.size() );
            use_uq64_ = cfg.use_uq64;
            dt_ms_ = cfg.dt_ms;
            decay_exc_ = d_exc;
            decay_inh_ = d_inh;
            decay_post_ = d_post;
            decay_elig_ = d_elig;
            lr_da_ = cfg.lr_da;
            w_max_pa_ = cfg.w_max_pa;
            sat_flag_ = 0u;
            last_spike_count_ = 0u;
            total_device_bytes_ = compute_device_bytes( n_neurons_, n_edges_, use_uq64_ );

            const std::size_t n = n_neurons_;
            const std::size_t e = n_edges_;
            v_.assign( n, kAdexElMv );
            for ( std::size_t i = 0u; i < n; ++i )
            {
                v_[i] = kAdexElMv + ( 0.05f * static_cast<float>( i % 200u ) );
            }
            w_.assign( n, 0.0f );
            i_exc_.assign( n, 0.0f );
            i_inh_.assign( n, 0.0f );
            i_ext_ = topo.i_ext;
            post_trace_.assign( n, 0.0f );
            i_exc_q_.assign( n, 0uLL );
            i_inh_q_.assign( n, 0uLL );
            spike_list_.assign( n, 0u );
            csr_row_ptr_ = topo.csr_row_ptr;
            csr_syn_packed_ = topo.csr_syn_packed;
            e_ij_.assign( e, 0.0f );
            shadow_w_ = topo.shadow_w;

            if ( kind_ == AdexBackendKind::CpuFp32 )
            {
                device_name_ = "CPU-FP32-Ref";
                initialized_ = true;
                return Status{};
            }

            const Status st = init_ocl( cfg, topo );
            if ( !st.ok() )
            {
                reset();
                return st;
            }
            initialized_ = true;
            return Status{};
        }

        Status AdexTier1Backend::init( const AdexTier1Config& cfg, const AdexTier1Topology& topo )
        {
            AdexTier1Backend staged( kind_ );
            const Status st = staged.init_fresh( cfg, topo );
            if ( !st.ok() )
            {
                return st;
            }
            const uint64_t next_gen = init_generation_ + 1uLL;
            swap_state( staged );
            init_generation_ = next_gen;
            return Status{};
        }

        Status AdexTier1Backend::step( const AdexTier1StepConfig& step_cfg, AdexTier1StepMetrics& out_metrics ) noexcept
        {
            if ( !initialized_ )
            {
                return make_status( Errc::Invalid, "AdexTier1Backend::step called before init" );
            }
            if ( !std::isfinite( step_cfg.da_delta ) )
            {
                return make_status( Errc::Invalid, "AdexTier1Backend::step: non-finite da_delta" );
            }
            if ( kind_ == AdexBackendKind::CpuFp32 )
            {
                return step_cpu( step_cfg, out_metrics );
            }
            return step_ocl( step_cfg, out_metrics );
        }

        uint32_t AdexTier1Backend::step_cpu_neurons( const float da, const bool replay_gate ) noexcept
        {
            const float ext_scale = replay_gate ? kAdexReplayExtK : 1.0f;
            uint32_t spike_count = 0u;
            for ( uint32_t i = 0u; i < n_neurons_; ++i )
            {
                const uint64_t q_exc = i_exc_q_[i];
                const uint64_t q_inh = i_inh_q_[i];
                i_exc_q_[i] = 0uLL;
                i_inh_q_[i] = 0uLL;

                float i_exc = ( i_exc_[i] * decay_exc_ ) + ( static_cast<float>( q_exc ) * kAdexInvQScale );
                float i_inh = ( i_inh_[i] * decay_inh_ ) + ( static_cast<float>( q_inh ) * kAdexInvQScale );
                const float i_total = ( i_ext_[i] * ext_scale ) + ( da * kAdexDaGainPa ) + i_exc - i_inh;

                float v = v_[i];
                float w = w_[i];
                const float exp_arg = std::clamp( ( v - kAdexVtMv ) * kAdexInvDeltaT, kAdexExpLo, kAdexExpHi );
                const float i_exp = kAdexGl * kAdexDeltaTMv * std::exp( exp_arg );
                const float dv = ( ( -kAdexGl * ( v - kAdexElMv ) ) + i_exp - w + i_total ) * kAdexInvCm;
                const float dw = ( ( kAdexANs * ( v - kAdexElMv ) ) - w ) * kAdexInvTauW;

                v = v + ( dt_ms_ * dv );
                w = w + ( dt_ms_ * dw );
                if ( !std::isfinite( v ) || !std::isfinite( w ) )
                {
                    sat_flag_ |= 2u;
                    v = kAdexElMv;
                    w = 0.0f;
                    i_exc = sanitize_finite( i_exc );
                    i_inh = sanitize_finite( i_inh );
                }
                bool spiked = false;
                if ( v >= kAdexVPeakMv )
                {
                    v = kAdexVResetMv;
                    w = w + kAdexBPa;
                    spiked = true;
                    if ( spike_count < n_neurons_ )
                    {
                        spike_list_[spike_count] = i;
                    }
                    ++spike_count;
                }
                if ( v < kAdexVMinMv )
                {
                    v = kAdexVMinMv;
                }
                const float pt_base = std::isfinite( post_trace_[i] ) ? ( post_trace_[i] * decay_post_ ) : 0.0f;
                post_trace_[i] = std::clamp( pt_base + ( spiked ? 1.0f : 0.0f ), 0.0f, kAdexTraceMax );
                v_[i] = v;
                w_[i] = w;
                i_exc_[i] = i_exc;
                i_inh_[i] = i_inh;
            }
            return spike_count;
        }

        void AdexTier1Backend::step_cpu_scatter( const uint32_t active_spikes ) noexcept
        {
            const uint64_t acc_max = use_uq64_ ? std::numeric_limits<uint64_t>::max()
                                               : static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
            for ( uint32_t s = 0u; s < active_spikes; ++s )
            {
                const uint32_t src = spike_list_[s];
                const uint32_t row_begin = csr_row_ptr_[src];
                const uint32_t row_end = csr_row_ptr_[src + 1u];
                for ( uint32_t edge = row_begin; edge < row_end; ++edge )
                {
                    const uint32_t packed = csr_syn_packed_[edge];
                    const uint32_t dst = packed & kAdexSynDstMask;
                    const uint32_t w_q = ( packed >> kAdexSynWqShift ) & kAdexSynWqMask;
                    const uint32_t is_inh = ( packed >> kAdexSynInhShift ) & 1u;
                    if ( ( dst >= n_neurons_ ) || ( w_q == 0u ) )
                    {
                        continue;
                    }
                    uint64_t& acc = ( is_inh != 0u ) ? i_inh_q_[dst] : i_exc_q_[dst];
                    if ( acc > ( acc_max - w_q ) )
                    {
                        sat_flag_ |= 1u;
                    }
                    acc = use_uq64_ ? ( acc + w_q ) : static_cast<uint64_t>( static_cast<uint32_t>( acc + w_q ) );
                }
            }
        }

        void AdexTier1Backend::step_cpu_trace( const uint32_t active_spikes ) noexcept
        {
            for ( uint32_t s = 0u; s < active_spikes; ++s )
            {
                const uint32_t src = spike_list_[s];
                for ( uint32_t edge = csr_row_ptr_[src]; edge < csr_row_ptr_[src + 1u]; ++edge )
                {
                    const uint32_t packed = csr_syn_packed_[edge];
                    const uint32_t dst = packed & kAdexSynDstMask;
                    const uint32_t is_inh = ( packed >> kAdexSynInhShift ) & 1u;
                    if ( ( is_inh != 0u ) || ( dst >= n_neurons_ ) )
                    {
                        continue;
                    }
                    const float inc = kAdexPreBaseElig + ( std::isfinite( post_trace_[dst] ) ? post_trace_[dst] : 0.0f );
                    const float base_e = std::isfinite( e_ij_[edge] ) ? e_ij_[edge] : 0.0f;
                    e_ij_[edge] = std::clamp( base_e + inc, 0.0f, kAdexEligMax );
                }
            }
        }

        void AdexTier1Backend::step_cpu_plasticity( const float da,
                                                    const bool write_gate,
                                                    const bool force_quantize ) noexcept
        {
            for ( uint32_t edge = 0u; edge < n_edges_; ++edge )
            {
                const uint32_t packed = csr_syn_packed_[edge];
                const uint32_t dst = packed & kAdexSynDstMask;
                const uint32_t is_inh = ( packed >> kAdexSynInhShift ) & 1u;
                if ( ( is_inh != 0u ) || ( dst >= n_neurons_ ) )
                {
                    continue;
                }
                float e = std::isfinite( e_ij_[edge] ) ? ( e_ij_[edge] * decay_elig_ ) : 0.0f;
                bool need_q = force_quantize;
                float w = shadow_w_[edge];
                if ( !std::isfinite( w ) )
                {
                    sat_flag_ |= 2u;
                    w = 0.0f;
                    shadow_w_[edge] = 0.0f;
                    need_q = true;
                }
                if ( write_gate && ( da != 0.0f ) && ( e > 0.0f ) )
                {
                    w = std::clamp( w + ( lr_da_ * da * e ), 0.0f, w_max_pa_ );
                    e = 0.0f;
                    shadow_w_[edge] = w;
                    need_q = true;
                }
                if ( need_q )
                {
                    const uint32_t w_q = quantize_adex_weight_det( w, w_max_pa_ );
                    csr_syn_packed_[edge] = dst | ( w_q << kAdexSynWqShift );
                }
                e_ij_[edge] = std::isfinite( e ) ? e : 0.0f;
            }
        }

        Status AdexTier1Backend::step_cpu( const AdexTier1StepConfig& step_cfg, AdexTier1StepMetrics& out_metrics ) noexcept
        {
            const float da = std::clamp( step_cfg.da_delta, -kAdexDaClamp, kAdexDaClamp );
            const uint32_t spike_count = step_cpu_neurons( da, step_cfg.replay_gate );
            const uint32_t active_spikes = std::min( spike_count, n_neurons_ );
            if ( step_cfg.recall_gate )
            {
                step_cpu_scatter( active_spikes );
            }
            if ( step_cfg.write_gate || step_cfg.replay_gate )
            {
                step_cpu_trace( active_spikes );
            }
            if ( step_cfg.run_plasticity || step_cfg.force_quantize )
            {
                step_cpu_plasticity( da, step_cfg.write_gate, step_cfg.force_quantize );
            }
            last_spike_count_ = active_spikes;
            out_metrics.spike_count = spike_count;
            out_metrics.sat_flag = sat_flag_;
            out_metrics.firing_rate_pct =
                ( 100.0 * static_cast<double>( spike_count ) ) / static_cast<double>( n_neurons_ );
            return Status{};
        }

        Status AdexTier1Backend::read_snapshot( AdexTier1StateSnapshot& out_snap ) const
        {
            if ( !initialized_ )
            {
                return make_status( Errc::Invalid, "AdexTier1Backend::read_snapshot called before init" );
            }
            if ( kind_ == AdexBackendKind::CpuFp32 )
            {
                out_snap.v = v_;
                out_snap.w = w_;
                out_snap.i_exc = i_exc_;
                out_snap.i_inh = i_inh_;
                out_snap.post_trace = post_trace_;
                out_snap.e_ij = e_ij_;
                out_snap.shadow_w = shadow_w_;
                out_snap.csr_syn_packed = csr_syn_packed_;
                out_snap.sat_flag = sat_flag_;
                return Status{};
            }
            return read_snapshot_ocl( out_snap );
        }

        AdexOclResidentBuffers AdexTier1Backend::ocl_resident_buffers() const noexcept
        {
            if ( !initialized_ || ( kind_ != AdexBackendKind::MaliOpenCl3 ) )
            {
                return AdexOclResidentBuffers{};
            }
            return AdexOclResidentBuffers {
                ocl_.context,
                ocl_.queue,
                ocl_.program,
                ocl_.b_i_exc_q,
                ocl_.b_spike_list,
                ocl_.b_spike_count,
                ocl_.b_sat_flag,
            };
        }

        Status AdexTier1Backend::inject_cpu_exc_current_q( const uint32_t neuron_idx, const uint64_t delta_q ) noexcept
        {
            if ( !initialized_ || ( kind_ != AdexBackendKind::CpuFp32 ) || ( neuron_idx >= n_neurons_ ) )
            {
                return make_status( Errc::Invalid, "AdexTier1Backend::inject_cpu_exc_current_q invalid state or index" );
            }
            if ( delta_q == 0uLL )
            {
                return Status{};
            }
            const uint64_t max_acc = use_uq64_ ? std::numeric_limits<uint64_t>::max()
                                               : static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
            const uint64_t cur = i_exc_q_[neuron_idx];
            if ( ( delta_q > max_acc ) || ( cur > ( max_acc - delta_q ) ) )
            {
                i_exc_q_[neuron_idx] = max_acc;
                sat_flag_ |= 1u;
                return Status{};
            }
            i_exc_q_[neuron_idx] = cur + delta_q;
            return Status{};
        }

        const uint32_t* AdexTier1Backend::cpu_spike_list() const noexcept
        {
            if ( !initialized_ || ( kind_ != AdexBackendKind::CpuFp32 ) || spike_list_.empty() )
            {
                return nullptr;
            }
            return spike_list_.data();
        }

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
        void AdexTier1Backend::release_ocl() noexcept
        {
            const std::array<void*, 16> mems = {
                ocl_.b_v,        ocl_.b_w,          ocl_.b_i_exc,       ocl_.b_i_inh,
                ocl_.b_i_ext,    ocl_.b_i_exc_q,    ocl_.b_i_inh_q,     ocl_.b_post_trace,
                ocl_.b_da_delta, ocl_.b_spike_list, ocl_.b_spike_count, ocl_.b_sat_flag,
                ocl_.b_csr_row_ptr, ocl_.b_csr_syn, ocl_.b_e_ij,        ocl_.b_shadow_w,
            };
            for ( void* m : mems )
            {
                if ( m != nullptr )
                {
                    clReleaseMemObject( static_cast<cl_mem>( m ) );
                }
            }
            const std::array<void*, 5> kernels = {
                ocl_.k_zero, ocl_.k_step, ocl_.k_scatter, ocl_.k_trace, ocl_.k_plast,
            };
            for ( void* k : kernels )
            {
                if ( k != nullptr )
                {
                    clReleaseKernel( static_cast<cl_kernel>( k ) );
                }
            }
            if ( ocl_.program != nullptr )
            {
                clReleaseProgram( static_cast<cl_program>( ocl_.program ) );
            }
            if ( ocl_.queue != nullptr )
            {
                clFinish( static_cast<cl_command_queue>( ocl_.queue ) );
                clReleaseCommandQueue( static_cast<cl_command_queue>( ocl_.queue ) );
            }
            if ( ocl_.context != nullptr )
            {
                clReleaseContext( static_cast<cl_context>( ocl_.context ) );
            }
            ocl_ = OclHandles {};
        }

        void AdexTier1Backend::release_ocl_kernels() noexcept
        {
            const std::array<void**, 5> kptrs = {
                &ocl_.k_zero, &ocl_.k_step, &ocl_.k_scatter, &ocl_.k_trace, &ocl_.k_plast,
            };
            for ( void** kp : kptrs )
            {
                if ( *kp != nullptr )
                {
                    clReleaseKernel( static_cast<cl_kernel>( *kp ) );
                    *kp = nullptr;
                }
            }
        }

        bool AdexTier1Backend::create_ocl_kernels( void* prog_ptr ) noexcept
        {
            cl_program prog = static_cast<cl_program>( prog_ptr );
            const bool ok =
                create_checked_kernel( prog, "adex_zero_spike_count", kOclAdexZeroSpikeCountArgs, ocl_.k_zero ) &&
                create_checked_kernel( prog, "adex_tier1_step", kOclAdexStepArgs, ocl_.k_step ) &&
                create_checked_kernel( prog, "adex_tier1_scatter", kOclAdexScatterArgs, ocl_.k_scatter ) &&
                create_checked_kernel( prog, "adex_tier1_trace_update", kOclAdexTraceUpdateArgs, ocl_.k_trace ) &&
                create_checked_kernel( prog, "adex_tier1_plasticity_quantize", kOclAdexPlasticityQuantizeArgs,
                                       ocl_.k_plast );
            if ( !ok )
            {
                release_ocl_kernels();
            }
            return ok;
        }

        Status AdexTier1Backend::init_ocl_program_and_kernels( const AdexTier1Config& cfg )
        {
            cl_context ctx = static_cast<cl_context>( ocl_.context );
            cl_device_id dev = static_cast<cl_device_id>( ocl_.device );
            cl_program cached = try_load_cached_program( ctx, dev, cfg );
            if ( cached != nullptr )
            {
                if ( create_ocl_kernels( cached ) )
                {
                    ocl_.program = cached;
                    return Status{};
                }
                clReleaseProgram( cached );
            }
            cl_program src_prog = build_adex_program_from_source( ctx, dev, cfg );
            if ( src_prog == nullptr )
            {
                return make_status( Errc::Failed, "AdexTier1Backend: OpenCL program build failed" );
            }
            if ( !create_ocl_kernels( src_prog ) )
            {
                clReleaseProgram( src_prog );
                return make_status( Errc::Invalid, "AdexTier1Backend: OpenCL kernel ABI mismatch" );
            }
            ocl_.program = src_prog;
            return Status{};
        }

        Status AdexTier1Backend::init_ocl_buffers( const AdexTier1Topology& topo )
        {
            cl_context ctx = static_cast<cl_context>( ocl_.context );
            const std::size_t n = n_neurons_;
            const std::size_t e = n_edges_;
            const std::size_t acc_bytes = use_uq64_ ? ( n * sizeof( uint64_t ) ) : ( n * sizeof( uint32_t ) );
            const std::vector<uint8_t> zeros_acc( acc_bytes, 0u );
            const float zero_f = 0.0f;
            const uint32_t zero_u = 0u;
            const cl_mem_flags rw_copy = CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR;
            const cl_mem_flags ro_copy = CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR;

            const bool b_ok =
                alloc_cl_buf( ctx, rw_copy, n * sizeof( float ), v_.data(), ocl_.b_v ) &&
                alloc_cl_buf( ctx, rw_copy, n * sizeof( float ), w_.data(), ocl_.b_w ) &&
                alloc_cl_buf( ctx, rw_copy, n * sizeof( float ), i_exc_.data(), ocl_.b_i_exc ) &&
                alloc_cl_buf( ctx, rw_copy, n * sizeof( float ), i_inh_.data(), ocl_.b_i_inh ) &&
                alloc_cl_buf( ctx, ro_copy, n * sizeof( float ), topo.i_ext.data(), ocl_.b_i_ext ) &&
                alloc_cl_buf( ctx, rw_copy, acc_bytes, zeros_acc.data(), ocl_.b_i_exc_q ) &&
                alloc_cl_buf( ctx, rw_copy, acc_bytes, zeros_acc.data(), ocl_.b_i_inh_q ) &&
                alloc_cl_buf( ctx, rw_copy, n * sizeof( float ), post_trace_.data(), ocl_.b_post_trace ) &&
                alloc_cl_buf( ctx, rw_copy, sizeof( float ), &zero_f, ocl_.b_da_delta ) &&
                alloc_cl_buf( ctx, rw_copy, n * sizeof( uint32_t ), spike_list_.data(), ocl_.b_spike_list ) &&
                alloc_cl_buf( ctx, rw_copy, sizeof( uint32_t ), &zero_u, ocl_.b_spike_count ) &&
                alloc_cl_buf( ctx, rw_copy, sizeof( uint32_t ), &zero_u, ocl_.b_sat_flag ) &&
                alloc_cl_buf( ctx, ro_copy, ( n + 1u ) * sizeof( uint32_t ), topo.csr_row_ptr.data(),
                              ocl_.b_csr_row_ptr ) &&
                alloc_cl_buf( ctx, rw_copy, e * sizeof( uint32_t ), topo.csr_syn_packed.data(), ocl_.b_csr_syn ) &&
                alloc_cl_buf( ctx, rw_copy, e * sizeof( float ), e_ij_.data(), ocl_.b_e_ij ) &&
                alloc_cl_buf( ctx, rw_copy, e * sizeof( float ), topo.shadow_w.data(), ocl_.b_shadow_w );
            if ( !b_ok )
            {
                return make_status( Errc::NoMemory, "AdexTier1Backend: OpenCL buffer allocation failed" );
            }
            return Status{};
        }

        Status AdexTier1Backend::bind_ocl_static_args() const noexcept
        {
            const bool step_ok =
                set_mem_arg( ocl_.k_zero, 0u, ocl_.b_spike_count ) &&
                set_mem_arg( ocl_.k_step, 0u, ocl_.b_v ) && set_mem_arg( ocl_.k_step, 1u, ocl_.b_w ) &&
                set_mem_arg( ocl_.k_step, 2u, ocl_.b_i_exc ) && set_mem_arg( ocl_.k_step, 3u, ocl_.b_i_inh ) &&
                set_mem_arg( ocl_.k_step, 4u, ocl_.b_i_ext ) && set_mem_arg( ocl_.k_step, 5u, ocl_.b_i_exc_q ) &&
                set_mem_arg( ocl_.k_step, 6u, ocl_.b_i_inh_q ) &&
                set_mem_arg( ocl_.k_step, 7u, ocl_.b_post_trace ) &&
                set_mem_arg( ocl_.k_step, 8u, ocl_.b_da_delta ) &&
                set_mem_arg( ocl_.k_step, 9u, ocl_.b_spike_list ) &&
                set_mem_arg( ocl_.k_step, 10u, ocl_.b_spike_count ) &&
                set_mem_arg( ocl_.k_step, 11u, ocl_.b_sat_flag ) && set_arg( ocl_.k_step, 12u, dt_ms_ ) &&
                set_arg( ocl_.k_step, 13u, decay_exc_ ) && set_arg( ocl_.k_step, 14u, decay_inh_ ) &&
                set_arg( ocl_.k_step, 15u, decay_post_ ) && set_arg( ocl_.k_step, 17u, n_neurons_ );
            const bool syn_ok =
                set_mem_arg( ocl_.k_scatter, 0u, ocl_.b_spike_list ) &&
                set_mem_arg( ocl_.k_scatter, 1u, ocl_.b_spike_count ) &&
                set_mem_arg( ocl_.k_scatter, 2u, ocl_.b_csr_row_ptr ) &&
                set_mem_arg( ocl_.k_scatter, 3u, ocl_.b_csr_syn ) &&
                set_mem_arg( ocl_.k_scatter, 4u, ocl_.b_i_exc_q ) &&
                set_mem_arg( ocl_.k_scatter, 5u, ocl_.b_i_inh_q ) &&
                set_mem_arg( ocl_.k_scatter, 6u, ocl_.b_sat_flag ) && set_arg( ocl_.k_scatter, 7u, n_neurons_ ) &&
                set_mem_arg( ocl_.k_trace, 0u, ocl_.b_spike_list ) &&
                set_mem_arg( ocl_.k_trace, 1u, ocl_.b_spike_count ) &&
                set_mem_arg( ocl_.k_trace, 2u, ocl_.b_csr_row_ptr ) &&
                set_mem_arg( ocl_.k_trace, 3u, ocl_.b_csr_syn ) &&
                set_mem_arg( ocl_.k_trace, 4u, ocl_.b_post_trace ) && set_mem_arg( ocl_.k_trace, 5u, ocl_.b_e_ij ) &&
                set_arg( ocl_.k_trace, 7u, n_neurons_ ) && set_mem_arg( ocl_.k_plast, 0u, ocl_.b_e_ij ) &&
                set_mem_arg( ocl_.k_plast, 1u, ocl_.b_shadow_w ) &&
                set_mem_arg( ocl_.k_plast, 2u, ocl_.b_csr_syn ) &&
                set_mem_arg( ocl_.k_plast, 3u, ocl_.b_da_delta ) &&
                set_mem_arg( ocl_.k_plast, 4u, ocl_.b_sat_flag ) && set_arg( ocl_.k_plast, 5u, decay_elig_ ) &&
                set_arg( ocl_.k_plast, 6u, lr_da_ ) && set_arg( ocl_.k_plast, 7u, w_max_pa_ ) &&
                set_arg( ocl_.k_plast, 9u, n_edges_ ) && set_arg( ocl_.k_plast, 10u, n_neurons_ );
            if ( !step_ok || !syn_ok )
            {
                return make_status( Errc::Failed, "AdexTier1Backend: clSetKernelArg failed" );
            }
            return Status{};
        }

        Status AdexTier1Backend::init_ocl_context_and_queue( const AdexTier1Config& cfg )
        {
            if ( cfg.shared_ocl_context != nullptr )
            {
                cl_device_id dev = static_cast<cl_device_id>( cfg.shared_ocl_device );
                cl_context ctx = static_cast<cl_context>( cfg.shared_ocl_context );
                cl_command_queue q = static_cast<cl_command_queue>( cfg.shared_ocl_queue );
                std::array<char, 256> name_buf {};
                std::size_t name_len = 0u;
                cl_context q_ctx = nullptr;
                cl_device_id q_dev = nullptr;
                cl_command_queue_properties q_props = 0u;
                const bool q_ok =
                    ( clGetCommandQueueInfo( q, CL_QUEUE_CONTEXT, sizeof( void* ), &q_ctx, nullptr ) == CL_SUCCESS ) &&
                    ( clGetCommandQueueInfo( q, CL_QUEUE_DEVICE, sizeof( void* ), &q_dev, nullptr ) == CL_SUCCESS ) &&
                    ( clGetCommandQueueInfo( q, CL_QUEUE_PROPERTIES, sizeof( q_props ), &q_props, nullptr ) ==
                      CL_SUCCESS ) &&
                    ( q_ctx == ctx ) && ( q_dev == dev ) &&
                    ( ( q_props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE ) == 0u );
                if ( !q_ok || ( clGetDeviceInfo( dev, CL_DEVICE_NAME, name_buf.size() - 1u, name_buf.data(),
                                                 &name_len ) != CL_SUCCESS ) )
                {
                    return make_status( Errc::Invalid, "AdexTier1Backend: invalid or out-of-order shared OpenCL handles" );
                }
                if ( clRetainContext( ctx ) != CL_SUCCESS )
                {
                    return make_status( Errc::Failed, "AdexTier1Backend: clRetainContext failed" );
                }
                ocl_.context = ctx;
                if ( clRetainCommandQueue( q ) != CL_SUCCESS )
                {
                    return make_status( Errc::Failed, "AdexTier1Backend: clRetainCommandQueue failed" );
                }
                ocl_.queue = q;
                ocl_.device = dev;
                device_name_ = std::string( name_buf.data() );
                return Status{};
            }

            cl_platform_id plat = nullptr;
            cl_device_id dev = nullptr;
            if ( !select_gpu( plat, dev, device_name_ ) )
            {
                return make_status( Errc::Failed, "AdexTier1Backend: no OpenCL GPU device found" );
            }
            ocl_.platform = plat;
            ocl_.device = dev;

            cl_int err = CL_SUCCESS;
            cl_context ctx = clCreateContext( nullptr, 1u, &dev, nullptr, nullptr, &err );
            if ( ( err != CL_SUCCESS ) || ( ctx == nullptr ) )
            {
                return make_status( Errc::Failed, "AdexTier1Backend: clCreateContext failed" );
            }
            ocl_.context = ctx;

            cl_command_queue q = clCreateCommandQueueWithProperties( ctx, dev, nullptr, &err );
            if ( ( err != CL_SUCCESS ) || ( q == nullptr ) )
            {
                return make_status( Errc::Failed, "AdexTier1Backend: clCreateCommandQueueWithProperties failed" );
            }
            ocl_.queue = q;
            return Status{};
        }

        Status AdexTier1Backend::init_ocl( const AdexTier1Config& cfg, const AdexTier1Topology& topo )
        {
            const Status cq_st = init_ocl_context_and_queue( cfg );
            if ( !cq_st.ok() )
            {
                return cq_st;
            }
            const Status pk_st = init_ocl_program_and_kernels( cfg );
            if ( !pk_st.ok() )
            {
                return pk_st;
            }
            const Status buf_st = init_ocl_buffers( topo );
            if ( !buf_st.ok() )
            {
                return buf_st;
            }
            return bind_ocl_static_args();
        }

        Status AdexTier1Backend::fail_ocl_step( const char* msg ) noexcept
        {
            if ( ocl_.queue != nullptr )
            {
                clFinish( static_cast<cl_command_queue>( ocl_.queue ) );
            }
            initialized_ = false;
            return make_status( Errc::Failed, msg );
        }

        Status AdexTier1Backend::enqueue_ocl_plasticity( const AdexTier1StepConfig& step_cfg,
                                                         const uint32_t gates_mask ) noexcept
        {
            if ( !( step_cfg.run_plasticity || step_cfg.force_quantize ) || ( n_edges_ == 0u ) )
            {
                return Status{};
            }
            cl_command_queue q = static_cast<cl_command_queue>( ocl_.queue );
            const uint32_t force_q = step_cfg.force_quantize ? 1u : 0u;
            const std::size_t gws_edges = round_up_wg( n_edges_ );
            if ( !set_arg( ocl_.k_plast, 8u, gates_mask ) || !set_arg( ocl_.k_plast, 11u, force_q ) ||
                 ( clEnqueueNDRangeKernel( q, static_cast<cl_kernel>( ocl_.k_plast ), 1u, nullptr, &gws_edges,
                                           &kLocalSize, 0u, nullptr, nullptr ) != CL_SUCCESS ) )
            {
                return fail_ocl_step( "AdexTier1Backend: plasticity kernel enqueue failed" );
            }
            return Status{};
        }

        Status AdexTier1Backend::step_ocl( const AdexTier1StepConfig& step_cfg,
                                           AdexTier1StepMetrics& out_metrics ) noexcept
        {
            cl_command_queue q = static_cast<cl_command_queue>( ocl_.queue );
            const uint32_t gates_mask = build_gates_mask( step_cfg );
            const float da = std::clamp( step_cfg.da_delta, -kAdexDaClamp, kAdexDaClamp );

            if ( clEnqueueWriteBuffer( q, static_cast<cl_mem>( ocl_.b_da_delta ), CL_TRUE, 0u, sizeof( float ), &da, 0u,
                                       nullptr, nullptr ) != CL_SUCCESS )
            {
                return make_status( Errc::Failed, "AdexTier1Backend: da_delta upload failed" );
            }
            if ( !set_arg( ocl_.k_step, 16u, gates_mask ) )
            {
                return make_status( Errc::Failed, "AdexTier1Backend: step gates_mask arg failed" );
            }

            const std::size_t gws_zero = 1u;
            const std::size_t lws_zero = 1u;
            const std::size_t gws_step = round_up_wg( n_neurons_ );
            const std::size_t gws_scatter = static_cast<std::size_t>( kScatterWorkgroups ) * kLocalSize;

            if ( ( clEnqueueNDRangeKernel( q, static_cast<cl_kernel>( ocl_.k_zero ), 1u, nullptr, &gws_zero, &lws_zero,
                                           0u, nullptr, nullptr ) != CL_SUCCESS ) ||
                 ( clEnqueueNDRangeKernel( q, static_cast<cl_kernel>( ocl_.k_step ), 1u, nullptr, &gws_step,
                                           &kLocalSize, 0u, nullptr, nullptr ) != CL_SUCCESS ) )
            {
                return fail_ocl_step( "AdexTier1Backend: core kernel enqueue failed" );
            }
            if ( ( ( gates_mask & kAdexGateRecall ) != 0u ) &&
                 ( clEnqueueNDRangeKernel( q, static_cast<cl_kernel>( ocl_.k_scatter ), 1u, nullptr, &gws_scatter,
                                           &kLocalSize, 0u, nullptr, nullptr ) != CL_SUCCESS ) )
            {
                return fail_ocl_step( "AdexTier1Backend: scatter kernel enqueue failed" );
            }
            if ( ( ( gates_mask & ( kAdexGateWrite | kAdexGateReplay ) ) != 0u ) &&
                 ( !set_arg( ocl_.k_trace, 6u, gates_mask ) ||
                   ( clEnqueueNDRangeKernel( q, static_cast<cl_kernel>( ocl_.k_trace ), 1u, nullptr, &gws_scatter,
                                             &kLocalSize, 0u, nullptr, nullptr ) != CL_SUCCESS ) ) )
            {
                return fail_ocl_step( "AdexTier1Backend: trace kernel enqueue failed" );
            }
            const Status plast_st = enqueue_ocl_plasticity( step_cfg, gates_mask );
            if ( !plast_st.ok() )
            {
                return plast_st;
            }

            uint32_t spk = 0u;
            uint32_t sat = 0u;
            if ( ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_spike_count ), CL_FALSE, 0u, sizeof( uint32_t ),
                                        &spk, 0u, nullptr, nullptr ) != CL_SUCCESS ) ||
                 ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_sat_flag ), CL_TRUE, 0u, sizeof( uint32_t ),
                                        &sat, 0u, nullptr, nullptr ) != CL_SUCCESS ) )
            {
                return fail_ocl_step( "AdexTier1Backend: readback failed" );
            }

            sat_flag_ = sat;
            last_spike_count_ = std::min( spk, n_neurons_ );
            out_metrics.spike_count = spk;
            out_metrics.sat_flag = sat;
            out_metrics.firing_rate_pct = ( 100.0 * static_cast<double>( spk ) ) / static_cast<double>( n_neurons_ );
            return Status{};
        }

        Status AdexTier1Backend::read_snapshot_ocl( AdexTier1StateSnapshot& out_snap ) const
        {
            cl_command_queue q = static_cast<cl_command_queue>( ocl_.queue );
            const std::size_t n = n_neurons_;
            const std::size_t e = n_edges_;
            AdexTier1StateSnapshot tmp {};
            tmp.v.resize( n );
            tmp.w.resize( n );
            tmp.i_exc.resize( n );
            tmp.i_inh.resize( n );
            tmp.post_trace.resize( n );
            tmp.e_ij.resize( e );
            tmp.shadow_w.resize( e );
            tmp.csr_syn_packed.resize( e );

            const bool ok =
                ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_v ), CL_FALSE, 0u, n * sizeof( float ),
                                       tmp.v.data(), 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_w ), CL_FALSE, 0u, n * sizeof( float ),
                                       tmp.w.data(), 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_i_exc ), CL_FALSE, 0u, n * sizeof( float ),
                                       tmp.i_exc.data(), 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_i_inh ), CL_FALSE, 0u, n * sizeof( float ),
                                       tmp.i_inh.data(), 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_post_trace ), CL_FALSE, 0u, n * sizeof( float ),
                                       tmp.post_trace.data(), 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                ( ( e == 0u ) ||
                  ( ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_e_ij ), CL_FALSE, 0u, e * sizeof( float ),
                                           tmp.e_ij.data(), 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                    ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_shadow_w ), CL_FALSE, 0u, e * sizeof( float ),
                                           tmp.shadow_w.data(), 0u, nullptr, nullptr ) == CL_SUCCESS ) &&
                    ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_csr_syn ), CL_FALSE, 0u,
                                           e * sizeof( uint32_t ), tmp.csr_syn_packed.data(), 0u, nullptr,
                                           nullptr ) == CL_SUCCESS ) ) ) &&
                ( clEnqueueReadBuffer( q, static_cast<cl_mem>( ocl_.b_sat_flag ), CL_TRUE, 0u, sizeof( uint32_t ),
                                       &tmp.sat_flag, 0u, nullptr, nullptr ) == CL_SUCCESS );
            if ( !ok )
            {
                clFinish( q );
                return make_status( Errc::Failed, "AdexTier1Backend: OpenCL snapshot readback failed" );
            }
            out_snap = std::move( tmp );
            return Status{};
        }
#else
        void AdexTier1Backend::release_ocl_kernels() noexcept {}

        bool AdexTier1Backend::create_ocl_kernels( void* /*prog_ptr*/ ) noexcept { return false; }

        void AdexTier1Backend::release_ocl() noexcept { ocl_ = OclHandles {}; }

        Status AdexTier1Backend::init_ocl_context_and_queue( const AdexTier1Config& /*cfg*/ )
        {
            return make_status( Errc::Invalid, "AdexTier1Backend: OpenCL unavailable in CPU build" );
        }

        Status AdexTier1Backend::init_ocl( const AdexTier1Config& /*cfg*/, const AdexTier1Topology& /*topo*/ )
        {
            return make_status( Errc::Unsupported, "AdexTier1Backend: OpenCL disabled in biocore_cpu build" );
        }

        Status AdexTier1Backend::init_ocl_program_and_kernels( const AdexTier1Config& /*cfg*/ )
        {
            return make_status( Errc::Unsupported, "AdexTier1Backend: OpenCL disabled in biocore_cpu build" );
        }

        Status AdexTier1Backend::init_ocl_buffers( const AdexTier1Topology& /*topo*/ )
        {
            return make_status( Errc::Unsupported, "AdexTier1Backend: OpenCL disabled in biocore_cpu build" );
        }

        Status AdexTier1Backend::bind_ocl_static_args() const noexcept
        {
            return make_status( Errc::Unsupported, "AdexTier1Backend: OpenCL disabled in biocore_cpu build" );
        }

        Status AdexTier1Backend::fail_ocl_step( const char* msg ) noexcept
        {
            initialized_ = false;
            return make_status( Errc::Failed, msg );
        }

        Status AdexTier1Backend::enqueue_ocl_plasticity( const AdexTier1StepConfig& /*step_cfg*/,
                                                         const uint32_t /*gates_mask*/ ) noexcept
        {
            return make_status( Errc::Unsupported, "AdexTier1Backend: OpenCL disabled in biocore_cpu build" );
        }

        Status AdexTier1Backend::step_ocl( const AdexTier1StepConfig& /*step_cfg*/,
                                           AdexTier1StepMetrics& /*out*/ ) noexcept
        {
            return make_status( Errc::Unsupported, "AdexTier1Backend: OpenCL disabled in biocore_cpu build" );
        }

        Status AdexTier1Backend::read_snapshot_ocl( AdexTier1StateSnapshot& /*out_snap*/ ) const
        {
            return make_status( Errc::Unsupported, "AdexTier1Backend: OpenCL disabled in biocore_cpu build" );
        }
#endif
    }  // namespace BIOCORE_FLAVOUR_NS
}  // namespace biocore
