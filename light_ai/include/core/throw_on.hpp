// throw_on: the one bridge from a Status to an exception, for the startup path
// only (README, "Rules of the project", Errors: exceptions only at startup).
// The text is "<context>: <status>"; main() prints it as "Fatal: <text>".
// Startup-only bridge in core/: frame-path core/ code never throws.

#pragma once

#include <sstream>
#include <stdexcept>
#include <string>

#include "core/status.hpp"

inline void throw_on( const Status& st, const std::string& context )
{
    if ( st.ok() )
        return;
    std::ostringstream os;
    os << context << ": " << st;
    throw std::runtime_error( os.str() );
}
