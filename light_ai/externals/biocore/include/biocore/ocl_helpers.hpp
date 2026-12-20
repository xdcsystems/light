// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/ocl_helpers.hpp
// Shared OpenCL 3.0 resource, kernel-arg, workgroup, and GPU selection helpers
// reused across MaliOpenCl3Backend, AdexTier1Backend, HybridBridge, and ocl_precompile.
#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#if ( defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 ) ) || defined( CL_TARGET_OPENCL_VERSION ) || \
    defined( CL_VERSION_1_0 )
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 300
#endif
#include <CL/cl.h>
#define BIOCORE_OCL_HELPERS_AVAILABLE 1
#endif

namespace biocore::ocl
{
    inline constexpr std::size_t round_up_wg( const std::size_t count, const std::size_t local_size ) noexcept
    {
        if ( local_size == 0u )
        {
            return count;
        }
        if ( count == 0u )
        {
            return local_size;
        }
        const std::size_t rem = count % local_size;
        return ( rem == 0u ) ? count : ( count + ( local_size - rem ) );
    }

#if defined( BIOCORE_OCL_HELPERS_AVAILABLE )
    inline void release_mem( void*& handle ) noexcept
    {
        if ( void* const p = std::exchange( handle, nullptr ); p != nullptr )
        {
            clReleaseMemObject( static_cast<cl_mem>( p ) );
        }
    }

    inline void release_kernel( void*& handle ) noexcept
    {
        if ( void* const p = std::exchange( handle, nullptr ); p != nullptr )
        {
            clReleaseKernel( static_cast<cl_kernel>( p ) );
        }
    }

    inline void release_program( void*& handle ) noexcept
    {
        if ( void* const p = std::exchange( handle, nullptr ); p != nullptr )
        {
            clReleaseProgram( static_cast<cl_program>( p ) );
        }
    }

    inline void release_queue( void*& handle, const bool finish_first = false ) noexcept
    {
        if ( void* const p = std::exchange( handle, nullptr ); p != nullptr )
        {
            auto* const q = static_cast<cl_command_queue>( p );
            if ( finish_first )
            {
                clFinish( q );
            }
            clReleaseCommandQueue( q );
        }
    }

    inline void release_context( void*& handle ) noexcept
    {
        if ( void* const p = std::exchange( handle, nullptr ); p != nullptr )
        {
            clReleaseContext( static_cast<cl_context>( p ) );
        }
    }

    template <typename T>
    inline bool set_arg( cl_kernel k, const cl_uint idx, const T& val ) noexcept
    {
        return clSetKernelArg( k, idx, sizeof( T ), &val ) == CL_SUCCESS;
    }

    template <typename T>
    inline bool set_arg( void* const k_ptr, const cl_uint idx, const T& val ) noexcept
    {
        return set_arg( static_cast<cl_kernel>( k_ptr ), idx, val );
    }

    inline bool set_mem_arg( cl_kernel k, const cl_uint idx, void* const mem_ptr ) noexcept
    {
        cl_mem mem = static_cast<cl_mem>( mem_ptr );
        return clSetKernelArg( k, idx, sizeof( cl_mem ), &mem ) == CL_SUCCESS;
    }

    inline bool set_mem_arg( void* const k_ptr, const cl_uint idx, void* const mem_ptr ) noexcept
    {
        return set_mem_arg( static_cast<cl_kernel>( k_ptr ), idx, mem_ptr );
    }

    inline bool verify_kernel_args( cl_kernel k, const cl_uint expected_args ) noexcept
    {
        cl_uint num_args = 0u;
        const cl_int err = clGetKernelInfo( k, CL_KERNEL_NUM_ARGS, sizeof( num_args ), &num_args, nullptr );
        return ( err == CL_SUCCESS ) && ( num_args == expected_args );
    }

    inline bool create_checked_kernel( cl_program prog,
                                       const char* const name,
                                       const cl_uint expected_args,
                                       void*& out_kernel ) noexcept
    {
        cl_int err = CL_SUCCESS;
        cl_kernel k = clCreateKernel( prog, name, &err );
        if ( ( err != CL_SUCCESS ) || ( k == nullptr ) )
        {
            return false;
        }
        if ( !verify_kernel_args( k, expected_args ) )
        {
            clReleaseKernel( k );
            return false;
        }
        out_kernel = k;
        return true;
    }

    // Selects the first OpenCL GPU device satisfying pred(dev). Sets out_found_any_gpu when at least one GPU exists.
    template <typename Pred>
    inline bool select_gpu_device_if( cl_platform_id& out_plat,
                                      cl_device_id& out_dev,
                                      bool& out_found_any_gpu,
                                      Pred&& pred )
    {
        out_found_any_gpu = false;
        cl_uint num_platforms = 0u;
        if ( ( clGetPlatformIDs( 0u, nullptr, &num_platforms ) != CL_SUCCESS ) || ( num_platforms == 0u ) )
        {
            return false;
        }
        std::vector<cl_platform_id> platforms( num_platforms, nullptr );
        if ( clGetPlatformIDs( num_platforms, platforms.data(), nullptr ) != CL_SUCCESS )
        {
            return false;
        }
        for ( cl_platform_id plat : platforms )
        {
            cl_uint num_devs = 0u;
            if ( ( clGetDeviceIDs( plat, CL_DEVICE_TYPE_GPU, 0u, nullptr, &num_devs ) != CL_SUCCESS ) || ( num_devs == 0u ) )
            {
                continue;
            }
            std::vector<cl_device_id> devs( num_devs, nullptr );
            if ( clGetDeviceIDs( plat, CL_DEVICE_TYPE_GPU, num_devs, devs.data(), nullptr ) != CL_SUCCESS )
            {
                continue;
            }
            for ( cl_device_id dev : devs )
            {
                if ( dev == nullptr )
                {
                    continue;
                }
                out_found_any_gpu = true;
                if ( pred( dev ) )
                {
                    out_plat = plat;
                    out_dev = dev;
                    return true;
                }
            }
        }
        return false;
    }

    inline bool select_first_gpu_device( cl_platform_id& out_plat, cl_device_id& out_dev )
    {
        bool found_any = false;
        return select_gpu_device_if( out_plat, out_dev, found_any, []( cl_device_id ) noexcept { return true; } );
    }
#endif
}  // namespace biocore::ocl
