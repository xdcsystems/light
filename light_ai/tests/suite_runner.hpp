// Suite table runner shared by light_ai_tests (test_main.cpp) and light_ai_tests_tsan (tsan_main.cpp).
//   <prog> [substr...] [--exclude substr] [--repeat N]
// - substr: run only the suites whose name contains one of the substrings (no substring: every suite);
//   a substring that matches no suite is an error;
// - --exclude substr (or --exclude=substr): drop matching suites from the selection;
//   a pattern that matches no suite or leaves no suite selected is an error;
// - --repeat N (or --repeat=N), N >= 1: run the selection N times, each run on a fresh TestRun.
// Per run: one "ok    <suite> (N checks)" / "FAIL  <suite> ..." line per suite and the summary
// "<prog>: N checks, F failed"; with N > 1 a final "<prog>: total over R runs: ..." sums the runs.
// Exit: 0 no failure, 1 a failure in any run, 2 a bad argument (nothing runs).
// Each main file keeps its table as a constant array (no statics); plan_runs is pure, the harness self-test covers it.

#pragma once

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <ostream>
#include <string>
#include <string_view>

#include "check.hpp"

struct Suite
{
    const char* name;
    void ( *run )( TestRun& );
};

template <std::size_t N>
struct RunPlan
{
    int repeat = 1;
    std::string dump_hash_path;
    std::array<bool, N> selected {};
    std::string error;  // non-empty: a bad argument, exit 2
};

namespace suite_runner_detail
{
    constexpr long kMaxRepeat = 1000000;

    // The count of --repeat: a whole decimal number in 1..kMaxRepeat.
    inline bool parse_repeat( const char* s, int& out )
    {
        if ( s == nullptr || *s == '\0' )
            return false;
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol( s, &end, 10 );
        if ( errno != 0 || *end != '\0' || v < 1 || v > kMaxRepeat )
            return false;
        out = static_cast<int>( v );
        return true;
    }

    // Marks every suite whose name contains `sub` in `flags`; false when none does.
    template <std::size_t N>
    bool mark_matches( const Suite ( &suites )[N], std::string_view sub, std::array<bool, N>& flags )
    {
        bool hit = false;
        for ( std::size_t k = 0; k < N; ++k )
        {
            if ( std::string_view( suites[k].name ).find( sub ) == std::string_view::npos )
                continue;
            flags[k] = true;
            hit = true;
        }
        return hit;
    }

    template <std::size_t N>
    std::string take_exclude(
            const Suite ( &suites )[N], int argc, const char* const* argv, int& i, std::array<bool, N>& excluded )
    {
        const std::string_view arg = argv[i];
        const char* pat = nullptr;
        if ( arg == "--exclude" )
        {
            if ( i + 1 >= argc )
                return "--exclude needs a pattern";
            pat = argv[++i];
        }
        else
            pat = argv[i] + std::string_view( "--exclude=" ).size();
        if ( pat == nullptr || *pat == '\0' )
            return "--exclude pattern must not be empty";
        if ( !mark_matches( suites, pat, excluded ) )
            return "no suite matches --exclude '" + std::string( pat ) + "'";
        return {};
    }

    template <std::size_t N>
    void apply_exclusions( const std::array<bool, N>& excluded, bool filtered, RunPlan<N>& plan )
    {
        if ( !plan.error.empty() )
            return;
        if ( !filtered )
            plan.selected.fill( true );
        bool any = false;
        for ( std::size_t k = 0; k < N; ++k )
        {
            if ( excluded[k] )
                plan.selected[k] = false;
            if ( plan.selected[k] )
                any = true;
        }
        if ( !any )
            plan.error = "all suites excluded";
    }

    // --repeat at argv[i] (its count in argv[i + 1], consumed) or --repeat=N; returns the error text, empty if fine.
    inline std::string take_repeat( int argc, const char* const* argv, int& i, int& repeat )
    {
        const std::string_view arg = argv[i];
        const char* count = nullptr;
        if ( arg == "--repeat" )
        {
            if ( i + 1 >= argc )
                return "--repeat needs a count";
            count = argv[++i];
        }
        else
            count = argv[i] + std::string_view( "--repeat=" ).size();
        if ( !parse_repeat( count, repeat ) )
            return "invalid count for --repeat: '" + std::string( count ) + "' (expected 1.." + std::to_string( kMaxRepeat ) + ")";
        return {};
    }

    inline std::string take_dump_hash( int argc, const char* const* argv, int& i, std::string& out_path )
    {
        const std::string_view arg = argv[i];
        const char* val = nullptr;
        if ( arg == "--dump-hash" )
        {
            if ( i + 1 >= argc )
                return "--dump-hash needs a file path";
            val = argv[++i];
        }
        else
            val = argv[i] + std::string_view( "--dump-hash=" ).size();
        if ( val == nullptr || *val == '\0' )
            return "--dump-hash path must not be empty";
        out_path = val;
        return {};
    }
}  // namespace suite_runner_detail

template <std::size_t N>
RunPlan<N> plan_runs( const Suite ( &suites )[N], int argc, const char* const* argv )
{
    RunPlan<N> plan;
    std::array<bool, N> excluded {};
    bool filtered = false;
    for ( int i = 1; i < argc && plan.error.empty(); ++i )
    {
        const std::string_view arg = argv[i];
        if ( arg == "--repeat" || arg.substr( 0, 9 ) == "--repeat=" )
        {
            plan.error = suite_runner_detail::take_repeat( argc, argv, i, plan.repeat );
            continue;
        }
        if ( arg == "--exclude" || arg.substr( 0, 10 ) == "--exclude=" )
        {
            plan.error = suite_runner_detail::take_exclude( suites, argc, argv, i, excluded );
            continue;
        }
        if ( arg == "--dump-hash" || arg.substr( 0, 12 ) == "--dump-hash=" )
        {
            plan.error = suite_runner_detail::take_dump_hash( argc, argv, i, plan.dump_hash_path );
            continue;
        }
        if ( arg.substr( 0, 1 ) == "-" )
        {
            plan.error = "unknown option '" + std::string( arg ) + "'";
            continue;
        }
        if ( !suite_runner_detail::mark_matches( suites, arg, plan.selected ) )
        {
            plan.error = "no suite matches '" + std::string( arg ) + "'";
            continue;
        }
        filtered = true;
    }
    suite_runner_detail::apply_exclusions( excluded, filtered, plan );
    return plan;
}

// Runs the plan: suite lines and summaries to `out`, failed checks to `err`. Returns the exit code.
template <std::size_t N>
int run_suites( const char* prog, const Suite ( &suites )[N], int argc, const char* const* argv, std::ostream& out,
        std::ostream& err )
{
    const RunPlan<N> plan = plan_runs( suites, argc, argv );
    if ( !plan.error.empty() )
    {
        err << prog << ": " << plan.error << '\n' << "usage: " << prog << " [substr...] [--exclude substr] [--repeat N]\n";
        return 2;
    }
    long total_checks = 0;
    long total_failures = 0;
    int failed_runs = 0;
    for ( int r = 0; r < plan.repeat; ++r )
    {
        TestRun t( err );
        t.set_dump_hash_path( plan.dump_hash_path );
        for ( std::size_t k = 0; k < N; ++k )
        {
            if ( !plan.selected[k] )
                continue;
            const int checks0 = t.checks();
            const int fails0 = t.failures();
            suites[k].run( t );
            out << ( t.failures() == fails0 ? "ok    " : "FAIL  " )
                << suites[k].name << " (" << t.checks() - checks0
                << " checks)\n"
                << std::flush;
        }
        out << prog << ": " << t.checks() << " checks, " << t.failures() << " failed\n";
        total_checks += t.checks();
        total_failures += t.failures();
        failed_runs += t.failures() != 0 ? 1 : 0;
    }
    if ( plan.repeat > 1 )
        out << prog << ": total over " << plan.repeat << " runs: " << total_checks << " checks, " << total_failures << " failed, "
            << failed_runs << " runs failed\n";
    return total_failures == 0 ? 0 : 1;
}
