#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>

#include "check.hpp"
#include "core/status.hpp"
#include "core/throw_on.hpp"
#include "suites.hpp"

// Status construction is noexcept: hot-path and thread code may build/return a Status without risking std::terminate().
static_assert( noexcept( Status{} ) && noexcept( make_status( Errc::Ok, "ok" ) ) && noexcept( errno_status( Errc::Failed, "e", 0 ) ) );

namespace
{
    std::string text( const Status& s )
    {
        std::ostringstream os;
        os << s;
        return os.str();
    }

    // what() of the std::runtime_error that throw_on() raises, or "(no throw)".
    std::string thrown_text( const Status& st, const std::string& context )
    {
        try
        {
            throw_on( st, context );
        }
        catch ( const std::runtime_error& e )
        {
            return e.what();
        }
        return "(no throw)";
    }

    // throw_on: ok passes, every kind of failure throws "<context>: <status>".
    void check_throw_on( TestRun& t )
    {
        CHECK_EQ( t, thrown_text( Status {}, "ctx" ), std::string( "(no throw)" ) );
        CHECK_STR_EQ( t, thrown_text( make_status( Errc::Invalid, "bad arg" ), "init" ), "init: bad arg" );
        CHECK_STR_EQ( t, thrown_text( errno_status( Errc::Busy, "bind", EADDRINUSE ), "net" ),
                      std::string( "net: bind: " ) + std::strerror( EADDRINUSE ) );
        CHECK_STR_EQ( t, thrown_text( sdk_status( Errc::Failed, "rknn_run", -5 ), "npu" ), "npu: rknn_run (rc -5)" );
    }
}  // namespace

void test_status( TestRun& t )
{
    constexpr Status ok {};
    CHECK( t, ok.ok() && ok.code() == Errc::Ok && ok.kind() == Status::Sys::None && ok.sys() == 0 );
    CHECK_EQ( t, text( ok ), std::string( "ok" ) );

    const Status plain = make_status( Errc::Absent, "no usable USB capture node found" );
    CHECK( t, !plain.ok() && plain.code() == Errc::Absent && plain.kind() == Status::Sys::None );
    CHECK_EQ( t, text( plain ), std::string( "no usable USB capture node found" ) );

    const Status en = errno_status( Errc::Busy, "bind", EADDRINUSE );
    CHECK( t, !en.ok() && en.code() == Errc::Busy && en.kind() == Status::Sys::Errno && en.sys() == EADDRINUSE );
    CHECK_EQ( t, text( en ), std::string( "bind: " ) + std::strerror( EADDRINUSE ) );

    const Status sdk = sdk_status( Errc::Failed, "rknn_run", -5 );
    CHECK( t, !sdk.ok() && sdk.kind() == Status::Sys::Sdk && sdk.sys() == -5 );
    CHECK_EQ( t, text( sdk ), std::string( "rknn_run (rc -5)" ) );

    // ErrnoText alone: the same text as strerror, an unknown value included.
    std::ostringstream os;
    os << ErrnoText { ENODEV } << '|' << ErrnoText { 9999 };
    CHECK_EQ( t, os.str(), std::string( std::strerror( ENODEV ) ) + '|' + std::strerror( 9999 ) );

    check_throw_on( t );
}
