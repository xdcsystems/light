// SPDX-License-Identifier: MIT
// ODR guard probe (CMakeLists.txt next to it): uses BioBackend of the CPU flavour; the OpenCL one comes from the library.
#include <iostream>

#include "biocore/bio_backend.hpp"

#ifdef PROBE_MIDDLE
const char* middle_backend_name();
#endif

int main()
{
    const Log log( std::cout, std::cerr, Log::Level::Info );
    const biocore::BioBackend backend( log, biocore::BioBackendKind::CpuNeonFp64 );
#ifdef PROBE_MIDDLE
    std::cout << middle_backend_name() << '\n';
#endif
    std::cout << backend.name() << '\n';
    return 0;
}
