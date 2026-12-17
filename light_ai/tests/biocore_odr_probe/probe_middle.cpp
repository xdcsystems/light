// SPDX-License-Identifier: MIT
// ODR guard probe: a library that uses BioBackend of the OpenCL flavour behind its own interface.
#include <iostream>

#include "biocore/bio_backend.hpp"

const char* middle_backend_name()
{
    const Log log( std::cout, std::cerr, Log::Level::Info );
    const biocore::BioBackend backend( log, biocore::BioBackendKind::MaliOpenCl3 );
    return backend.name();
}
