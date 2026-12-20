// SPDX-License-Identifier: MIT
// include/core/file_io.hpp
// Shared bounded binary file reader reused across tools and BioCore loaders.
#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/status.hpp"

namespace core
{
    // Reads a binary file into out_bytes if its size is within [min_bytes, max_bytes].
    // Fails closed without mutating out_bytes on open/size/range errors.
    inline Status read_file_bytes( const std::string& path,
                                   std::vector<uint8_t>& out_bytes,
                                   const std::size_t min_bytes = 1u,
                                   const std::size_t max_bytes = std::numeric_limits<std::size_t>::max() )
    {
        std::ifstream ifs( path, std::ios::binary | std::ios::ate );
        if ( !ifs.is_open() )
        {
            return make_status( Errc::Failed, "cannot open file" );
        }
        const std::streampos end_pos = ifs.tellg();
        if ( end_pos < 0 )
        {
            return make_status( Errc::Failed, "failed to determine file size" );
        }
        const auto file_size = static_cast<uint64_t>( end_pos );
        if ( ( file_size < static_cast<uint64_t>( min_bytes ) ) ||
             ( file_size > static_cast<uint64_t>( max_bytes ) ) )
        {
            return make_status( Errc::Invalid, "file size out of range" );
        }
        std::vector<uint8_t> buf( static_cast<std::size_t>( file_size ) );
        ifs.seekg( 0, std::ios::beg );
        const auto byte_count = static_cast<std::streamsize>( buf.size() );
        if ( byte_count > 0 )
        {
            ifs.read( reinterpret_cast<char*>( buf.data() ), byte_count );
            if ( ifs.gcount() != byte_count )
            {
                return make_status( Errc::Failed, "short read on file" );
            }
        }
        out_bytes = std::move( buf );
        return {};
    }
}  // namespace core
