// The parameter layer. The option registry
// (names, ranges, error texts) lives in config/option_registry.{h,cpp};
// the INI config-file layer lives in config/config_file.{h,cpp}
// (externals/inih r62, BSD-3-Clause); this file owns the CliOptions
// orchestration (pre-pass, argv loop, cross-field checks).
// Precedence: defaults < config file < CLI.

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "config/cli.hpp"
#include "config/config_file.hpp"

namespace
{
    bool ensure_writable_dir( const std::string& dir, const Log& log )
    {
        std::error_code ec;
        std::filesystem::create_directories( dir, ec );
        if ( ec )
        {
            log.error() << "invalid value for --cal-dir: '" << dir << "' (" << ec.message() << ")\n";
            return false;
        }
        // Per process: parallel runs on one directory must not remove each other's probe.
        const std::string probe = dir + "/.light_ai_write_test." + std::to_string( ::getpid() );
        bool ok = false;
        {
            const std::ofstream f( probe );
            ok = f.good();
        }
        std::filesystem::remove( probe, ec );
        if ( !ok )
        {
            log.error() << "invalid value for --cal-dir: '" << dir << "' (not writable)\n";
            return false;
        }
        return true;
    }

    std::filesystem::path normalize_dir_path( const std::string& raw )
    {
        std::filesystem::path p = std::filesystem::path( raw ).lexically_normal();
        while ( p.has_relative_path() && p.filename().empty() )
            p = p.parent_path();
        return p;
    }

    bool is_same_or_prefix( const std::filesystem::path& a, const std::filesystem::path& b )
    {
        auto ia = a.begin();
        auto ib = b.begin();
        while ( ia != a.end() && ib != b.end() )
        {
            if ( *ia != *ib )
                return false;
            ++ia;
            ++ib;
        }
        return ia == a.end();
    }

    bool dirs_overlap( const std::string& a, const std::string& b )
    {
        const std::filesystem::path pa = normalize_dir_path( a );
        const std::filesystem::path pb = normalize_dir_path( b );
        return is_same_or_prefix( pa, pb ) || is_same_or_prefix( pb, pa );
    }

}  // namespace

// ---- CliOptions implementation ----

CliOptions::CliOptions( const Log& log ) : reg_( log ), log_( log ) {}

// Cross-field checks: post-parse, because argv order is arbitrary.
int CliOptions::validate() const
{
    // --net-h264 is a variant of the preview subsystem, not an independent
    // switch: the whole preview setup (encoder, gpu drawer, diagnostics)
    // lives under cfg_.stream.enabled, so --net-h264 without --net silently runs a
    // stream-less pipeline. Fail loudly instead (checked here,
    // post-parse, because --net may come after --net-h264 on the
    // command line).
    if ( cfg_.stream.h264 && !cfg_.stream.enabled )
    {
        log_.error() << "--net-h264: preview is off, nothing to stream.\n"
                        "  --net-h264 selects the transport of the --net "
                        "preview subsystem (MPEG-TS over TCP pull, or UDP\n"
                        "  push with --net-host); add --net to enable the "
                        "preview itself, e.g.:\n"
                        "    light_ai --net --net-h264\n";
        return 2;
    }

    // --cal-dir only makes sense with something to write into it: the --cal
    // series or the single-shot --dump-cal (<cal-dir>/cal.ppm). Post-parse for
    // the same reason as --net-h264: order of argv is arbitrary.
    if ( !cfg_.cal.dir.empty() && cfg_.cal.frames == 0 && !cfg_.cal.dump_one )
    {
        log_.error() << "--cal-dir: no --cal series or --dump-cal requested, nothing to write.\n"
                        "  --cal-dir sets the directory for the --cal N --cal-interval K\n"
                        "  frame series (default dataset/) and for the single-shot\n"
                        "  --dump-cal (default build/cal.ppm), e.g.:\n"
                        "    light_ai --cal 5 --cal-interval 60 --cal-dir dataset_calrun\n";
        return 2;
    }
    // --box-log-ts is a sidecar of the --box-log CSV and takes its name from it.
    // Post-parse for the same reason as --net-h264.
    if ( cfg_.box_log_ts && cfg_.box_log.empty() )
    {
        log_.error() << "--box-log-ts: --box-log is not set, there is no CSV to add a sidecar to.\n"
                        "  --box-log-ts writes <box-log>.ts next to the --box-log CSV, e.g.:\n"
                        "    light_ai --box-log build/boxes.csv --box-log-ts\n";
        return 2;
    }
    if ( cfg_.sources.size() > 4 )
    {
        log_.error() << "too many video sources (" << cfg_.sources.size()
                     << "): at most 4 sources are supported (2x2 grid max)\n";
        return 2;
    }
    if ( !cfg_.bio.sidecar_dir.empty() && !cfg_.bio.emmc_backup_dir.empty() &&
         dirs_overlap( cfg_.bio.sidecar_dir, cfg_.bio.emmc_backup_dir ) )
    {
        log_.error() << "--bio-sidecar-dir ('" << cfg_.bio.sidecar_dir
                     << "') must not overlap or nest with --bio-backup-dir ('" << cfg_.bio.emmc_backup_dir << "')\n";
        return 2;
    }

    // Last: it creates the directory, so a rejected command line leaves the file system alone.
    if ( !cfg_.cal.dir.empty() && !ensure_writable_dir( cfg_.cal.dir, log_ ) )
        return 2;

    return 0;
}

// Pre-pass: locate --config and --help before anything else. The file
// layer applies BEFORE the CLI loop, so later CLI flags override it
// (defaults < config file < CLI). --help skips the load: help must never
// depend on a file. A --config without its value, or with an empty one, is
// an error even after --help (the scan stops there).
CliOptions::ParseStatus CliOptions::prepass( int argc, char** argv, std::string& config_path ) const
{
    bool want_help = false;
    for ( int i = 1; i < argc; ++i )
    {
        if ( !std::strcmp( argv[i], "--config" ) )
        {
            if ( i + 1 >= argc )
            {
                log_.error() << "missing value for option: --config\n";
                return ParseStatus::Error;
            }
            if ( argv[i + 1][0] == '\0' )
            {
                log_.error() << "empty value for option: --config\n";
                return ParseStatus::Error;
            }
            config_path = argv[++i];
            continue;
        }
        if ( !std::strcmp( argv[i], "-h" ) || !std::strcmp( argv[i], "--help" ) )
            want_help = true;
    }
    return want_help ? ParseStatus::Help : ParseStatus::Run;
}

bool CliOptions::apply_argv( int argc, char** argv )
{
    bool saw_cli_src = false;
    for ( int i = 1; i < argc; ++i )
    {
        const char* opt = argv[i];
        const OptionRegistry::Entry* e = reg_.find( opt );
        if ( e == nullptr )
        {
            log_.error() << "unknown option: " << opt << '\n';
            return false;
        }
        const char* val = nullptr;
        if ( e->opt.needs_value )
        {
            if ( i + 1 >= argc )
            {
                log_.error() << "missing value for option: " << opt << '\n';
                return false;
            }
            val = argv[++i];
        }
        if ( !saw_cli_src && ( std::strcmp( opt, "--device" ) == 0 || std::strcmp( opt, "--net-src" ) == 0 ) )
        {
            cfg_.sources.clear();
            saw_cli_src = true;
        }
        if ( !reg_.apply( *e, cfg_, val ) )
            return false;
    }
    return true;
}

CliOptions::ParseStatus CliOptions::parse( int argc, char** argv )
{
    std::string config_path;
    const ParseStatus pre = prepass( argc, argv, config_path );
    if ( pre != ParseStatus::Run )
        return pre;
    if ( !config_path.empty() )
    {
        const ConfigFileLoader loader( reg_, log_ );
        if ( !loader.load( config_path.c_str(), cfg_ ) )
            return ParseStatus::Error;
    }
    if ( !apply_argv( argc, argv ) )
        return ParseStatus::Error;
    if ( cfg_.sources.empty() )
        cfg_.sources.push_back( { SourceKind::V4L2, "/dev/video20" } );
    if ( validate() != 0 )
        return ParseStatus::Error;
    // After both layers: the sources may come from either one, in any order with the options.
    // After validate(): a rejected configuration gets no notice.
    const bool has_rtsp = std::any_of( cfg_.sources.begin(), cfg_.sources.end(),
                                       []( const SourceEndpoint& ep ) { return ep.kind == SourceKind::NetRtsp; } );
    if ( has_rtsp && !cfg_.rtsp_jitter_set )
    {
        cfg_.rtsp_jitter_ms = Config::kDefaultRtspJitterMs;
        log_.warn() << "config: rtsp:// source configured without --rtsp-jitter-ms: enabling " << cfg_.rtsp_jitter_ms
                    << " ms jitter buffer (pass --rtsp-jitter-ms 0 or rtsp_jitter_ms = 0 to override)\n";
    }
    for ( SourceEndpoint& ep : cfg_.sources )
    {
        ep.rtsp_transport = cfg_.rtsp_transport;
        ep.rtsp_jitter_ms = cfg_.rtsp_jitter_ms;
    }
    return ParseStatus::Run;
}
