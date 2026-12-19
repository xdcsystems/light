// SPDX-License-Identifier: MIT
// tools/ocl_precompile.cpp -- verify Mali OpenCL 3.0 extensions, precompile kernels, and run DD canary.

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "biocore/ocl_kernel_abi.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitError = 1;
    constexpr int kExitBadCli = 2;
    constexpr uint32_t kMaxEintrRetries = 64U;

    constexpr std::array<const char*, 4> kRequiredExtensions = {
        "cl_arm_import_memory_dma_buf",
        "cl_khr_external_semaphore_sync_fd",
        "cl_khr_priority_hints",
        "cl_khr_subgroups",
    };

    struct StepKernelSpec
    {
        const char* name = nullptr;
        cl_uint expected_args = 0U;
    };

    constexpr cl_uint kCanaryKernelArgs = biocore::kOclCanaryKernelArgs;
    constexpr std::array<StepKernelSpec, 3> kStepKernels = { {
            { "biocore_tick_neuron", biocore::kOclTickNeuronKernelArgs },
            { "biocore_slow_stdp", biocore::kOclSlowStdpKernelArgs },
            { "biocore_retina_y8_inject", biocore::kOclRetinaY8InjectKernelArgs },
    } };

    constexpr std::array<StepKernelSpec, 7> kAdexKernels = { {
            { "adex_zero_spike_count", biocore::kOclAdexZeroSpikeCountArgs },
            { "adex_tier1_step", biocore::kOclAdexStepArgs },
            { "adex_tier1_scatter", biocore::kOclAdexScatterArgs },
            { "adex_tier1_trace_update", biocore::kOclAdexTraceUpdateArgs },
            { "adex_tier1_plasticity_quantize", biocore::kOclAdexPlasticityQuantizeArgs },
            { "adex_bridge_t0_to_t1", biocore::kOclAdexBridgeT0ToT1Args },
            { "adex_bridge_t1_to_t0", biocore::kOclAdexBridgeT1ToT0Args },
    } };

    void print_usage()
    {
        std::cerr << "Usage: ocl_precompile [--canary-only] [--kernel-dir <dir>] [--cache-dir <dir>]\n";
    }

    bool parse_args( const std::vector<std::string_view>& args,
                     bool& out_canary_only,
                     std::string& out_kernel_dir,
                     std::string& out_cache_dir )
    {
        out_canary_only = false;
        out_kernel_dir = "kernels";
        out_cache_dir.clear();

        for ( size_t i = 1U; i < args.size(); ++i )
        {
            const std::string_view arg = args[i];
            if ( arg == "--canary-only" )
            {
                out_canary_only = true;
                continue;
            }
            if ( arg == "--kernel-dir" && i + 1U < args.size() )
            {
                ++i;
                out_kernel_dir = args[i];
                continue;
            }
            if ( arg == "--cache-dir" && i + 1U < args.size() )
            {
                ++i;
                out_cache_dir = args[i];
                continue;
            }
            return false;
        }
        return out_canary_only || !out_cache_dir.empty();
    }

    std::string read_device_string( cl_device_id device, const cl_device_info param )
    {
        size_t sz = 0U;
        if ( clGetDeviceInfo( device, param, 0U, nullptr, &sz ) != CL_SUCCESS || sz == 0U )
        {
            return {};
        }
        std::string buf( sz, '\0' );
        if ( clGetDeviceInfo( device, param, sz, buf.data(), nullptr ) != CL_SUCCESS )
        {
            return {};
        }
        const size_t nul_pos = buf.find( '\0' );
        if ( nul_pos != std::string::npos )
        {
            buf.resize( nul_pos );
        }
        return buf;
    }

    bool has_extension_token( const std::string& extensions, const std::string& required )
    {
        std::istringstream iss( extensions );
        std::string token;
        while ( iss >> token )
        {
            if ( token == required )
            {
                return true;
            }
        }
        return false;
    }

    bool select_gpu_device( cl_device_id& out_device )
    {
        cl_uint num_platforms = 0U;
        if ( clGetPlatformIDs( 0U, nullptr, &num_platforms ) != CL_SUCCESS || num_platforms == 0U )
        {
            std::cerr << "Error: no OpenCL platforms found\n";
            return false;
        }
        std::vector<cl_platform_id> platforms( num_platforms );
        if ( clGetPlatformIDs( num_platforms, platforms.data(), nullptr ) != CL_SUCCESS )
        {
            std::cerr << "Error: clGetPlatformIDs failed\n";
            return false;
        }
        for ( cl_platform_id platform : platforms )
        {
            cl_uint num_devices = 0U;
            const cl_int rc = clGetDeviceIDs( platform, CL_DEVICE_TYPE_GPU, 1U, &out_device, &num_devices );
            if ( rc == CL_SUCCESS && num_devices > 0U )
            {
                return true;
            }
        }
        std::cerr << "Error: no OpenCL GPU device found\n";
        return false;
    }

    bool verify_required_extensions( cl_device_id device )
    {
        const std::string dev_name = read_device_string( device, CL_DEVICE_NAME );
        const std::string dev_ver = read_device_string( device, CL_DEVICE_VERSION );
        const std::string ext_str = read_device_string( device, CL_DEVICE_EXTENSIONS );
        if ( ext_str.empty() )
        {
            std::cerr << "Error: failed to read CL_DEVICE_EXTENSIONS\n";
            return false;
        }
        bool all_present = true;
        for ( const char* const ext_name : kRequiredExtensions )
        {
            if ( !has_extension_token( ext_str, ext_name ) )
            {
                std::cerr << "Error: missing extension " << ext_name << "\n";
                all_present = false;
            }
        }
        if ( all_present )
        {
            std::cout << "OpenCL GPU: " << dev_name << " (" << dev_ver << ") [4/4 PR-3A extensions OK]\n";
        }
        return all_present;
    }

    bool read_text_file( const std::string& path, std::string& out_source )
    {
        std::ifstream ifs( path );
        if ( !ifs.is_open() )
        {
            std::cerr << "Error: cannot open kernel source: " << path << "\n";
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        out_source = oss.str();
        if ( out_source.empty() )
        {
            std::cerr << "Error: empty kernel source: " << path << "\n";
            return false;
        }
        return true;
    }

    void print_build_log( cl_program program, cl_device_id device )
    {
        size_t log_size = 0U;
        if ( clGetProgramBuildInfo( program, device, CL_PROGRAM_BUILD_LOG, 0U, nullptr, &log_size ) != CL_SUCCESS ||
             log_size == 0U )
        {
            return;
        }
        std::string log_buf( log_size, '\0' );
        if ( clGetProgramBuildInfo( program, device, CL_PROGRAM_BUILD_LOG, log_size, log_buf.data(), nullptr ) ==
             CL_SUCCESS )
        {
            std::cerr << "OpenCL build log:\n" << log_buf << "\n";
        }
    }

    bool fsync_fd_retry( const int fd )
    {
        for ( uint32_t attempt = 0U; attempt < kMaxEintrRetries; ++attempt )
        {
            if ( ::fsync( fd ) == 0 )
            {
                return true;
            }
            if ( errno != EINTR )
            {
                return false;
            }
        }
        return false;
    }

    bool fsync_directory( const std::string& dir_path )
    {
        int dir_fd = -1;
        for ( uint32_t attempt = 0U; attempt < kMaxEintrRetries; ++attempt )
        {
            dir_fd = ::open( dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC );
            if ( dir_fd >= 0 || errno != EINTR )
            {
                break;
            }
        }
        if ( dir_fd < 0 )
        {
            const int open_err = errno;
            std::cerr << "Error: cannot open cache dir for fsync " << dir_path << " (errno=" << open_err << ")\n";
            return false;
        }
        const bool synced = fsync_fd_retry( dir_fd );
        const int sync_err = synced ? 0 : errno;
        const int close_rc = ::close( dir_fd );
        const int close_err = ( close_rc != 0 ) ? errno : 0;
        if ( !synced )
        {
            std::cerr << "Error: fsync cache dir failed " << dir_path << " (errno=" << sync_err << ")\n";
            return false;
        }
        if ( close_rc != 0 && close_err != EINTR )
        {
            std::cerr << "Error: close cache dir failed " << dir_path << " (errno=" << close_err << ")\n";
            return false;
        }
        return true;
    }

    bool write_and_fsync_fd( const int fd, const std::vector<uint8_t>& data, const std::string& tmp_path )
    {
        size_t offset = 0U;
        uint32_t eintr_retries = 0U;
        while ( offset < data.size() && eintr_retries < kMaxEintrRetries )
        {
            const ssize_t n = ::write( fd, data.data() + offset, data.size() - offset );
            if ( n > 0 )
            {
                offset += static_cast<size_t>( n );
                continue;
            }
            if ( n < 0 && errno == EINTR )
            {
                ++eintr_retries;
                continue;
            }
            const int err = ( n == 0 ) ? EIO : errno;
            std::cerr << "Error: write failed for " << tmp_path << " (errno=" << err << ")\n";
            return false;
        }
        if ( offset != data.size() )
        {
            std::cerr << "Error: short write to binary cache: " << tmp_path << "\n";
            return false;
        }
        if ( !fsync_fd_retry( fd ) )
        {
            const int err = errno;
            std::cerr << "Error: fsync failed for " << tmp_path << " (errno=" << err << ")\n";
            return false;
        }
        return true;
    }

    bool save_program_binary( cl_program program, const std::string& cache_dir, const std::string& binary_name )
    {
        size_t bin_size = 0U;
        if ( clGetProgramInfo( program, CL_PROGRAM_BINARY_SIZES, sizeof( size_t ), &bin_size, nullptr ) != CL_SUCCESS ||
             bin_size == 0U )
        {
            std::cerr << "Error: clGetProgramInfo(CL_PROGRAM_BINARY_SIZES) failed\n";
            return false;
        }
        std::vector<uint8_t> bin( bin_size );
        unsigned char* bin_ptr = bin.data();
        if ( clGetProgramInfo( program, CL_PROGRAM_BINARIES, sizeof( unsigned char* ), &bin_ptr, nullptr ) != CL_SUCCESS )
        {
            std::cerr << "Error: clGetProgramInfo(CL_PROGRAM_BINARIES) failed\n";
            return false;
        }
        std::error_code ec;
        std::filesystem::create_directories( cache_dir, ec );
        if ( ec )
        {
            std::cerr << "Error: cannot create cache dir " << cache_dir << ": " << ec.message() << "\n";
            return false;
        }
        const std::string out_path = cache_dir + "/" + binary_name;
        const std::string tmpl_str = out_path + ".tmp.XXXXXX";
        std::vector<char> tmpl_buf( tmpl_str.begin(), tmpl_str.end() );
        tmpl_buf.push_back( '\0' );

        const int fd = ::mkostemp( tmpl_buf.data(), O_CLOEXEC );
        if ( fd < 0 )
        {
            const int err = errno;
            std::cerr << "Error: mkostemp failed for " << tmpl_str << " (errno=" << err << ")\n";
            return false;
        }
        const std::string tmp_path( tmpl_buf.data() );
        const bool wrote = write_and_fsync_fd( fd, bin, tmp_path );
        const int close_rc = ::close( fd );
        const int close_err = ( close_rc != 0 ) ? errno : 0;
        if ( !wrote || ( close_rc != 0 && close_err != EINTR ) )
        {
            if ( wrote )
            {
                std::cerr << "Error: close failed for " << tmp_path << " (errno=" << close_err << ")\n";
            }
            ::unlink( tmp_path.c_str() );
            return false;
        }
        if ( ::rename( tmp_path.c_str(), out_path.c_str() ) != 0 )
        {
            const int err = errno;
            std::cerr << "Error: cannot finalize binary cache " << out_path << " (errno=" << err << ")\n";
            ::unlink( tmp_path.c_str() );
            return false;
        }
        if ( !fsync_directory( cache_dir ) )
        {
            return false;
        }
        std::cout << "Cached OpenCL binary: " << out_path << " (" << bin_size << " bytes)\n";
        return true;
    }

    void release_ocl_resources( cl_mem buf_in,
                                cl_mem buf_out,
                                cl_kernel kernel,
                                cl_program program,
                                cl_command_queue queue,
                                cl_context ctx )
    {
        if ( buf_out != nullptr )
        {
            clReleaseMemObject( buf_out );
        }
        if ( buf_in != nullptr )
        {
            clReleaseMemObject( buf_in );
        }
        if ( kernel != nullptr )
        {
            clReleaseKernel( kernel );
        }
        if ( program != nullptr )
        {
            clReleaseProgram( program );
        }
        if ( queue != nullptr )
        {
            clReleaseCommandQueue( queue );
        }
        if ( ctx != nullptr )
        {
            clReleaseContext( ctx );
        }
    }

    bool verify_canary_outputs( const std::array<float, 4>& host_in, const std::array<float, 4>& host_out )
    {
        for ( const float val : host_out )
        {
            if ( !std::isfinite( val ) )
            {
                std::cerr << "Error: DD canary produced non-finite output\n";
                return false;
            }
        }
        const float expected_tp_lo = std::fma( host_in[2], host_in[3], -( host_in[2] * host_in[3] ) );
        const bool ts_ok = ( host_out[0] == 1.0f ) && ( host_out[1] == host_in[1] );
        const bool tp_ok = ( host_out[2] == 0x1.000004p+0f ) && ( host_out[3] == expected_tp_lo );
        if ( !ts_ok || !tp_ok )
        {
            std::cerr << "Error: DD canary failed (ts.hi=" << host_out[0] << ", ts.lo=" << host_out[1]
                      << ", tp.hi=" << host_out[2] << ", tp.lo=" << host_out[3]
                      << ", expected_tp_lo=" << expected_tp_lo << ")\n";
            return false;
        }
        std::cout << "DD canary PASS: ts.lo=" << host_out[1] << " tp.lo=" << host_out[3] << "\n";
        return true;
    }

    bool execute_and_verify_canary( cl_context ctx,
                                    cl_command_queue queue,
                                    cl_kernel kernel,
                                    cl_mem& buf_in,
                                    cl_mem& buf_out )
    {
        const std::array<float, 4> host_in = {
            1.0f,
            std::ldexp( 1.0f, -24 ),
            1.0f + std::ldexp( 1.0f, -23 ),
            1.0f + std::ldexp( 1.0f, -23 )
        };
        std::array<float, 4> host_out = { 0.0f, 0.0f, 0.0f, 0.0f };
        const size_t buf_bytes = host_in.size() * sizeof( float );

        cl_int err = CL_SUCCESS;
        buf_in = clCreateBuffer( ctx, CL_MEM_READ_ONLY, buf_bytes, nullptr, &err );
        if ( err != CL_SUCCESS || buf_in == nullptr )
        {
            std::cerr << "Error: clCreateBuffer(in) failed: " << err << "\n";
            return false;
        }
        if ( clEnqueueWriteBuffer(
                 queue, buf_in, CL_TRUE, 0U, buf_bytes, host_in.data(), 0U, nullptr, nullptr ) != CL_SUCCESS )
        {
            std::cerr << "Error: clEnqueueWriteBuffer failed\n";
            return false;
        }
        buf_out = clCreateBuffer( ctx, CL_MEM_WRITE_ONLY, buf_bytes, nullptr, &err );
        if ( err != CL_SUCCESS || buf_out == nullptr )
        {
            std::cerr << "Error: clCreateBuffer(out) failed: " << err << "\n";
            return false;
        }
        if ( clSetKernelArg( kernel, 0U, sizeof( cl_mem ), &buf_in ) != CL_SUCCESS ||
             clSetKernelArg( kernel, 1U, sizeof( cl_mem ), &buf_out ) != CL_SUCCESS )
        {
            std::cerr << "Error: clSetKernelArg failed\n";
            return false;
        }
        const size_t global_size = 1U;
        if ( clEnqueueNDRangeKernel( queue, kernel, 1U, nullptr, &global_size, nullptr, 0U, nullptr, nullptr ) !=
             CL_SUCCESS )
        {
            std::cerr << "Error: clEnqueueNDRangeKernel failed\n";
            return false;
        }
        if ( clEnqueueReadBuffer(
                 queue, buf_out, CL_TRUE, 0U, buf_bytes, host_out.data(), 0U, nullptr, nullptr ) != CL_SUCCESS )
        {
            std::cerr << "Error: clEnqueueReadBuffer failed\n";
            return false;
        }

        return verify_canary_outputs( host_in, host_out );
    }

    cl_program build_cl30_program( cl_context ctx,
                                   cl_device_id device,
                                   const std::string& source,
                                   const std::string& kernel_dir )
    {
        if ( kernel_dir.empty() || kernel_dir.find_first_of( " \t\r\n\"'" ) != std::string::npos )
        {
            std::cerr << "Error: --kernel-dir must not contain spaces or quotes: " << kernel_dir << "\n";
            return nullptr;
        }
        cl_int err = CL_SUCCESS;
        const char* src_ptr = source.c_str();
        const size_t src_len = source.size();
        cl_program program = clCreateProgramWithSource( ctx, 1U, &src_ptr, &src_len, &err );
        if ( err != CL_SUCCESS || program == nullptr )
        {
            std::cerr << "Error: clCreateProgramWithSource failed (cl_int=" << err << ")\n";
            return nullptr;
        }
        const std::string opts = "-cl-std=CL3.0 -I " + kernel_dir;
        err = clBuildProgram( program, 1U, &device, opts.c_str(), nullptr, nullptr );
        if ( err != CL_SUCCESS )
        {
            print_build_log( program, device );
            clReleaseProgram( program );
            return nullptr;
        }
        return program;
    }

    void log_kernel_wg_info( cl_kernel kernel, cl_device_id device, const char* const name )
    {
        size_t max_wg = 0U;
        cl_ulong local_mem = 0U;
        cl_ulong private_mem = 0U;
        const cl_int rc_wg =
            clGetKernelWorkGroupInfo( kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof( max_wg ), &max_wg, nullptr );
        const cl_int rc_loc =
            clGetKernelWorkGroupInfo( kernel, device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof( local_mem ), &local_mem, nullptr );
        const cl_int rc_priv = clGetKernelWorkGroupInfo(
            kernel, device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof( private_mem ), &private_mem, nullptr );
        if ( rc_wg != CL_SUCCESS || rc_loc != CL_SUCCESS || rc_priv != CL_SUCCESS )
        {
            std::cerr << "Warning: clGetKernelWorkGroupInfo failed for '" << name << "' (rc_wg=" << rc_wg
                      << ", rc_loc=" << rc_loc << ", rc_priv=" << rc_priv << ")\n";
            return;
        }
        std::cout << "Kernel '" << name << "': max_wg=" << max_wg << " static_local_b=" << local_mem
                  << " private_mem_b=" << private_mem << "\n";
    }

    bool verify_kernel_num_args( cl_kernel k, const char* const name, const cl_uint expected_args )
    {
        cl_uint num_args = 0U;
        const cl_int err = clGetKernelInfo( k, CL_KERNEL_NUM_ARGS, sizeof( cl_uint ), &num_args, nullptr );
        if ( err != CL_SUCCESS || num_args != expected_args )
        {
            std::cerr << "Error: kernel '" << name << "' ABI arg count mismatch (got=" << num_args
                      << ", expected=" << expected_args << ", cl_int=" << err << ")\n";
            return false;
        }
        return true;
    }

    template <std::size_t N>
    bool verify_kernel_specs( cl_program prog, cl_device_id device, const std::array<StepKernelSpec, N>& specs )
    {
        for ( const StepKernelSpec& spec : specs )
        {
            cl_int err = CL_SUCCESS;
            cl_kernel k = clCreateKernel( prog, spec.name, &err );
            if ( err != CL_SUCCESS || k == nullptr )
            {
                std::cerr << "Error: missing required kernel '" << spec.name << "' (cl_int=" << err << ")\n";
                return false;
            }
            const bool args_ok = verify_kernel_num_args( k, spec.name, spec.expected_args );
            if ( args_ok )
            {
                log_kernel_wg_info( k, device, spec.name );
            }
            clReleaseKernel( k );
            if ( !args_ok )
            {
                return false;
            }
        }
        return true;
    }

    bool save_all_program_binaries( cl_context ctx,
                                    cl_device_id device,
                                    cl_program dd_prog,
                                    const std::string& kernel_dir,
                                    const std::string& cache_dir )
    {
        std::string step_src;
        if ( !read_text_file( kernel_dir + "/biocore_step.cl", step_src ) )
        {
            return false;
        }
        cl_program step_prog = build_cl30_program( ctx, device, step_src, kernel_dir );
        if ( step_prog == nullptr )
        {
            return false;
        }
        bool ok = verify_kernel_specs( step_prog, device, kStepKernels ) &&
                  save_program_binary( dd_prog, cache_dir, "dd_math.cl30.bin" ) &&
                  save_program_binary( step_prog, cache_dir, "biocore_step.cl30.bin" );
        clReleaseProgram( step_prog );
        if ( !ok )
        {
            return false;
        }

        std::string adex_src;
        if ( !read_text_file( kernel_dir + "/adex_tier1.cl", adex_src ) )
        {
            return false;
        }
        cl_program adex_prog = build_cl30_program( ctx, device, adex_src, kernel_dir );
        if ( adex_prog == nullptr )
        {
            return false;
        }
        ok = verify_kernel_specs( adex_prog, device, kAdexKernels ) &&
             save_program_binary( adex_prog, cache_dir, "adex_tier1.cl30.bin" );
        clReleaseProgram( adex_prog );
        return ok;
    }

    int run_ocl( const std::string& kernel_dir, const std::string& cache_dir, const bool canary_only )
    {
        cl_device_id device = nullptr;
        std::string source;
        if ( !select_gpu_device( device ) || !verify_required_extensions( device ) ||
             !read_text_file( kernel_dir + "/dd_math.clh", source ) )
        {
            return kExitError;
        }

        cl_int err = CL_SUCCESS;
        cl_context ctx = clCreateContext( nullptr, 1U, &device, nullptr, nullptr, &err );
        if ( err != CL_SUCCESS || ctx == nullptr )
        {
            std::cerr << "Error: clCreateContext failed (cl_int=" << err << ")\n";
            return kExitError;
        }
        const std::array<cl_queue_properties, 3> queue_props = {
            CL_QUEUE_PRIORITY_KHR,
            CL_QUEUE_PRIORITY_LOW_KHR,
            0U,
        };
        cl_command_queue queue = clCreateCommandQueueWithProperties( ctx, device, queue_props.data(), &err );
        if ( err != CL_SUCCESS || queue == nullptr )
        {
            std::cerr << "Error: clCreateCommandQueueWithProperties(LOW) failed (cl_int=" << err << ")\n";
            clReleaseContext( ctx );
            return kExitError;
        }
        cl_program program = build_cl30_program( ctx, device, source, kernel_dir );
        cl_kernel kernel = nullptr;
        cl_mem buf_in = nullptr;
        cl_mem buf_out = nullptr;
        bool ok = ( program != nullptr );

        if ( ok )
        {
            kernel = clCreateKernel( program, "biocore_dd_canary", &err );
            if ( err != CL_SUCCESS || kernel == nullptr )
            {
                std::cerr << "Error: clCreateKernel(biocore_dd_canary) failed (cl_int=" << err << ")\n";
                ok = false;
            }
            if ( ok )
            {
                ok = verify_kernel_num_args( kernel, "biocore_dd_canary", kCanaryKernelArgs ) &&
                     execute_and_verify_canary( ctx, queue, kernel, buf_in, buf_out );
            }
        }
        if ( ok && !canary_only && !cache_dir.empty() )
        {
            ok = save_all_program_binaries( ctx, device, program, kernel_dir, cache_dir );
        }

        release_ocl_resources( buf_in, buf_out, kernel, program, queue, ctx );
        return ok ? kExitOk : kExitError;
    }
}  // namespace

int main( int argc, char** argv )
{
    bool canary_only = false;
    std::string kernel_dir;
    std::string cache_dir;

    if ( !parse_args( std::vector<std::string_view>( argv, argv + argc ), canary_only, kernel_dir, cache_dir ) )
    {
        print_usage();
        return kExitBadCli;
    }
    return run_ocl( kernel_dir, cache_dir, canary_only );
}
