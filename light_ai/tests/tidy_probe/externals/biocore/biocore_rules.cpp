// tidy_probe/externals/biocore/biocore_rules.cpp: rules-pass self-test fixture for BioCore/module-scoped checks:
// custom-no-throw-biocore (no throw/rethrow/throw_on/std::sto* in externals/biocore or first-party modules) and
// custom-no-c-parse (no strtol/strtoul/strtoll/strtoull/strtoimax/strtoumax in externals/biocore or modules).
// Near misses below must stay silent.
#include <charconv>
#include <cinttypes>
#include <cstdlib>
#include <exception>
#include <string>

#include "core/throw_on.hpp"

int biocore_bad_throw( int v )
{
    if ( v < 0 )
    {
        throw v;  // custom-no-throw-biocore
    }
    try
    {
        const Status st {};
        throw_on( st, "probe" );  // custom-no-throw-biocore (throw_on bridge)
        return v + 1;
    }
    catch ( const int )
    {
        throw;  // custom-no-throw-biocore (rethrow)
    }
}

void biocore_bad_exception_helpers( const std::exception_ptr& ep, int v )
{
    if ( ep )
    {
        std::rethrow_exception( ep );  // custom-no-throw-biocore
    }
    if ( v == 1 )
    {
        std::throw_with_nested( v );  // custom-no-throw-biocore
    }
    std::rethrow_if_nested( v );  // custom-no-throw-biocore
}

int biocore_bad_sto( const std::string& s )
{
    const int a = std::stoi( s );     // custom-no-throw-biocore
    const double b = std::stod( s );  // custom-no-throw-biocore
    return a + static_cast<int>( b );
}

long long biocore_bad_parse( const char* s )
{
    char* end = nullptr;
    const long a = std::strtol( s, &end, 10 );                 // custom-no-c-parse
    const unsigned long b = std::strtoul( s, &end, 10 );       // custom-no-c-parse
    const long long c = std::strtoll( s, &end, 10 );           // custom-no-c-parse
    const unsigned long long d = std::strtoull( s, &end, 10 ); // custom-no-c-parse
    const std::intmax_t e = std::strtoimax( s, &end, 10 );     // custom-no-c-parse
    const std::uintmax_t f = std::strtoumax( s, &end, 10 );    // custom-no-c-parse
    return static_cast<long long>( a ) + static_cast<long long>( b ) + c + static_cast<long long>( d )
           + static_cast<long long>( e ) + static_cast<long long>( f );
}

// Near misses: none of the lines below may hit.
int biocore_good( const char* s, const char* last )
{
    int parsed = 0;
    const auto res = std::from_chars( s, last, parsed );
    char* end = nullptr;
    const float fp = std::strtof( s, &end );
    const double dp = std::strtod( s, &end );
    return parsed + static_cast<int>( res.ec == std::errc {} ) + static_cast<int>( fp + dp );
}
