// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/flavour.hpp
// The second line of the ODR guard between light_ai::biocore (OpenCL) and light_ai::biocore_cpu. CMake rejects both in
// one link line (COMPATIBLE_INTERFACE_STRING), but it does not see a flavour that arrives through a PRIVATE static
// library. So the classes whose definition depends on BIOCORE_ENABLE_OPENCL live in an inline namespace named after the
// flavour: their symbols differ, the linker pulls the same object file from both archives, and the marker function each
// of these files defines under one common name fails the link with "multiple definition of ...one_flavour_per_binary".
#pragma once

#if defined( BIOCORE_ENABLE_OPENCL ) && ( BIOCORE_ENABLE_OPENCL != 0 )
#define BIOCORE_FLAVOUR_NS flavour_ocl
#else
#define BIOCORE_FLAVOUR_NS flavour_cpu
#endif

namespace biocore
{
    void bio_backend_one_flavour_per_binary() noexcept;
    void bion_ab_writer_one_flavour_per_binary() noexcept;
    void adex_tier1_backend_one_flavour_per_binary() noexcept;
    void hybrid_bridge_one_flavour_per_binary() noexcept;
}  // namespace biocore
