#include <charconv>
#include <cstddef>
#include <string>
#include <string_view>

#include "core/http_url.hpp"

namespace
{
    constexpr Status invalid( const char* text )
    {
        return make_status( Errc::Invalid, text );
    }
}  // namespace

Status parse_http_url( const std::string& url, HttpUrl& out )
{
    const std::string_view sv( url );
    if ( sv.size() < 7 || sv.substr( 0, 7 ) != "http://" )
        return invalid( "url must start with http://" );
    const std::string_view body = sv.substr( 7 );
    const std::size_t slash = body.find( '/' );
    const std::string_view hp = ( slash == std::string_view::npos ) ? body : body.substr( 0, slash );
    out.path = ( slash == std::string_view::npos ) ? std::string_view( "/" ) : body.substr( slash );
    const std::size_t colon = hp.rfind( ':' );
    if ( colon == std::string_view::npos )
    {
        out.host = hp;
        out.port = 80;
    }
    else
    {
        out.host = hp.substr( 0, colon );
        const std::string_view port_sv = hp.substr( colon + 1 );
        int pv = 0;
        const auto [ptr, ec] = std::from_chars( port_sv.data(), port_sv.data() + port_sv.size(), pv );
        if ( ec != std::errc {} || ptr != port_sv.data() + port_sv.size() || pv < 1 || pv > 65535 )
            return invalid( "bad port in url" );
        out.port = pv;
    }
    if ( out.host.empty() )
        return invalid( "empty host in url" );
    return {};
}
