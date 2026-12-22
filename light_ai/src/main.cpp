#include <cstddef>
#include <exception>
#include <iostream>

#include "app/pipeline.hpp"
#include "config/cli.hpp"  // CliOptions: argv + config-file reading/validation
#include "core/log.hpp"
#include "core/stop_flag.hpp"
#include "core/throw_on.hpp"
#include "platform/log_sink.hpp"
#include "sys/cpu_affinity.hpp"
#include "sys/meminfo_preflight.hpp"
#include "sys/process_env.hpp"
#include "sys/rpath_verify.hpp"
#include "sys/signal_waiter.hpp"

namespace
{
    // The Pipeline lives on the stack of main() (no heap), bounded well below
    // half of the default 8 MiB main-thread
    // stack (ulimit -s 8192). The bound is half of that limit: a member that grows the
    // Pipeline past it has to be weighed against the stack, not slip in. A lower
    // ulimit -s at run time is not checked.
    constexpr std::size_t kPipelineStackMaxBytes = std::size_t { 4 } * 1024u * 1024u;
    static_assert( sizeof( Pipeline ) <= kPipelineStackMaxBytes, "Pipeline outgrew half of the 8 MiB main stack" );
}  // namespace

// Graceful shutdown without globals: ProcessEnv blocks SIGINT/SIGTERM
// before any thread exists; SignalWaiter takes them on its own thread.
// While Pipeline::run() is in progress (Armed scope) a signal sets the
// StopFlag, wakes this thread out of a blocking poll(), and run() exits
// through the normal path (ring drain, TOTAL summary, encoder flush,
// camera STREAMOFF/teardown). Outside that scope
// -- model loading in the ctor, teardown in the dtor -- a signal keeps its
// default action and ends the process at once.
//
// Declaration order is the lifetime contract (destruction runs in reverse):
// the Log first (the parse already reports through it), then the parsed
// options, then -- inside the try block -- env (before any thread), the
// async sink and its Log, the flag, the waiter and the Pipeline; the Armed
// scope ends before the Pipeline is destroyed. A throw unwinds all of them
// (the sink drains) before the handler reports through the synchronous log.
int main( int argc, char** argv )
{
    // Diagnostics: info/debug -> stdout, warnings/errors -> stderr.
    // Declared first, outside the try block: CliOptions uses Info threshold
    // (so option/INI errors on stderr and "config: loaded" print before
    // --log-level is known); afterwards log applies cfg.log_level.
    const Log cli_log( std::cout, std::cerr );

    CliOptions cli( cli_log );
    switch ( cli.parse( argc, argv ) )
    {
        case CliOptions::ParseStatus::Help:
            cli.print_usage( std::cout );  // the usage is the program's output, not a diagnostic
            return 0;
        case CliOptions::ParseStatus::Error:
            return 2;
        case CliOptions::ParseStatus::Run:
            break;
    }

    try
    {
        const ProcessEnv env;
        configure_rt_allocator( cli_log );  // mallopt is MT-Unsafe: before the first thread (the sink's drainer)
        light_ai::platform::AsyncLogSink async_sink( std::cout, std::cerr );
        const Log log( async_sink.sink_fn(), cli.config().log_level );
#ifdef LIGHT_AI_DEPS_LIB_PREFIX
        constexpr std::string_view deps_prefix = LIGHT_AI_DEPS_LIB_PREFIX;
#else
        constexpr std::string_view deps_prefix = light_ai::sys::kDefaultDepsLibPrefix;
#endif
        throw_on( light_ai::sys::verify_ffmpeg_rpath( deps_prefix, log, true ), "rpath_verify" );
        light_ai::sys::MeminfoThresholds mem_thr {};
        mem_thr.require_cma = !cli.config().allow_unlocked_mem;
        throw_on( light_ai::sys::preflight_meminfo( log, light_ai::sys::kDefaultMeminfoPath, mem_thr ), "meminfo_preflight" );
        StopFlag stop;
        SignalWaiter waiter( env, stop );
        Pipeline p( cli.config(), stop, log );
        if ( !lock_process_memory( log, cli.config().allow_unlocked_mem ) )
            return 3;  // fail-closed RT memory lock unless --allow-unlocked-mem
        const SignalWaiter::Armed armed( waiter );
        const Status rst = p.run();
        return rst.ok() ? 0 : 1;  // a runtime fatal -> 1; a clean end (even zero frames) -> 0
    }
    catch ( const std::exception& e )
    {
        cli_log.error() << "Fatal: " << e.what() << '\n';
        return 3;  // startup failure; the CLI rejections above keep their 2
    }
}
