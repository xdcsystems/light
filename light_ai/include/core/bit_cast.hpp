// SPDX-License-Identifier: MIT
// include/core/bit_cast.hpp
// C++17 strict-aliasing-clean bit_cast (GCC 10.2.1 compatible; used for uint64_t <-> int64_t SQLite keys).
#pragma once

#include <cstring>
#include <type_traits>

namespace core
{
    template <typename To, typename From>
    inline To bit_cast( const From& src ) noexcept
    {
        static_assert( sizeof( To ) == sizeof( From ), "bit_cast requires identical sizes" );
        static_assert( std::is_trivially_copyable_v<From>, "bit_cast source must be trivially copyable" );
        static_assert( std::is_trivially_copyable_v<To>, "bit_cast destination must be trivially copyable" );
        static_assert( std::is_trivially_default_constructible_v<To>,
                       "bit_cast destination must be trivially default-constructible" );

        To dst{};
        std::memcpy( &dst, &src, sizeof( To ) );
        return dst;
    }
}  // namespace core
