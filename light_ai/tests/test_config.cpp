#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>
#include <vector>

#include "check.hpp"
#include "config/cli.hpp"
#include "config/option_registry.hpp"
#include "core/log.hpp"

namespace
{
    using Args = std::initializer_list<const char*>;

    // CliOptions over its own Log: both streams are strings the test reads.
    struct Cli
    {
        std::ostringstream out;
        std::ostringstream err;
        Log log { out, err };
        CliOptions opts { log };

        const Config& config() const { return opts.config(); }
    };

    // Runs CliOptions::parse over a copy of the arguments (argv is char**,
    // the copy keeps the literals const).
    CliOptions::ParseStatus parse( Cli& cli, Args args )
    {
        std::vector<std::string> store { "light_ai" };
        store.insert( store.end(), args.begin(), args.end() );
        std::vector<char*> argv;
        argv.reserve( store.size() );
        for ( std::string& s : store )
            argv.push_back( s.data() );
        return cli.opts.parse( static_cast<int>( argv.size() ), argv.data() );
    }

    bool rejected( Args args )
    {
        Cli cli;
        return parse( cli, args ) == CliOptions::ParseStatus::Error;
    }

    // One parse with its two Log streams: what the user sees on stdout / stderr.
    struct Run
    {
        CliOptions::ParseStatus st;
        std::string out;
        std::string err;
    };

    Run run( Args args )
    {
        Cli cli;
        const CliOptions::ParseStatus st = parse( cli, args );
        return { st, cli.out.str(), cli.err.str() };
    }

    bool error_text( Args args, const std::string& err )
    {
        const Run r = run( args );
        return r.st == CliOptions::ParseStatus::Error && r.out.empty() && r.err == err;
    }

    // Config file in the working directory, removed on scope exit.
    class TempIni
    {
    public:
        explicit TempIni( const char* text )
        {
            std::ofstream f( path() );
            f << text;
        }
        ~TempIni() { std::remove( path() ); }
        TempIni( const TempIni& ) = delete;
        TempIni& operator=( const TempIni& ) = delete;

        const char* path() const { return "light_ai_tests_tmp.ini"; }
    };
}  // namespace

namespace
{
    // The exact texts of every rejection, pinned before the stage-6e move to Log (#39).
    void texts( TestRun& t )
    {
        CHECK( t, error_text( { "--no-such-option" }, "unknown option: --no-such-option\n" ) );
        CHECK( t, error_text( { "--frames" }, "missing value for option: --frames\n" ) );
        CHECK( t, error_text( { "--config" }, "missing value for option: --config\n" ) );
        // An empty value is an error, not a skipped file layer; --help on either side does not excuse it.
        CHECK( t, error_text( { "--config", "" }, "empty value for option: --config\n" ) );
        CHECK( t, error_text( { "--config", "", "--help" }, "empty value for option: --config\n" ) );
        CHECK( t, error_text( { "--help", "--config", "" }, "empty value for option: --config\n" ) );
        CHECK( t, error_text( { "--frames", "0" }, "invalid value for --frames: '0' (expected >= 1)\n" ) );
        CHECK( t, error_text( { "--cal", "0" }, "invalid value for --cal: '0' (expected 1..10000)\n" ) );
        CHECK( t, error_text( { "--cal-interval", "x" }, "invalid value for --cal-interval: 'x' (expected 1..10000)\n" ) );
        CHECK( t, error_text( { "--conf", "1.5" }, "invalid value for --conf: '1.5' (expected 0.0..1.0)\n" ) );
        CHECK( t, error_text( { "--iou", "-0.1" }, "invalid value for --iou: '-0.1' (expected 0.0..1.0)\n" ) );
        CHECK( t, error_text( { "--pool", "4" }, "invalid value for --pool: '4' (expected 0|1|2|3)\n" ) );
        CHECK( t, error_text( { "--core", "5" }, "invalid value for --core: '5' (expected 1|2|3|4|7)\n" ) );
        CHECK( t, error_text( { "--core", "0" }, "invalid value for --core: '0' (expected 1|2|3|4|7)\n" ) );
        CHECK( t, error_text( { "--net-port", "0" }, "invalid value for --net-port: '0' (expected 1..65535)\n" ) );
        CHECK( t, error_text( { "--net-fps", "121" }, "invalid value for --net-fps: '121' (expected 0..120)\n" ) );
        CHECK( t, error_text( { "--net-bitrate", "999" }, "invalid value for --net-bitrate: '999' (expected 1000..100000 kbps)\n" ) );
        CHECK( t, error_text( { "--net-src", "ftp://c/s" },
                              "invalid value for --net-src: 'ftp://c/s' (expected http://host:port/path or rtsp://host[:port]/path)\n" ) );
        CHECK( t, rejected( { "--net-src", "rtsps://c/s" } ) );
        CHECK( t, rejected( { "--net-src", "rtsp:/c/s" } ) );
        CHECK( t, rejected( { "--net-src", "rtsp://" } ) );
        CHECK( t, rejected( { "--net-src", "rtsp:///s" } ) );
        CHECK( t, rejected( { "--net-src", "RTSP://c/s" } ) );
        CHECK( t, rejected( { "--net-src", "rtsp://c/s", "--src-rot", "45" } ) );
        CHECK( t, error_text( { "--device", "" }, "invalid value for --device: '' (expected /dev/videoN)\n" ) );
        CHECK( t, error_text( { "--cal-dir", "" }, "invalid value for --cal-dir: '' (expected non-empty path)\n" ) );
        CHECK( t, error_text( { "--net-h264" },
                              "--net-h264: preview is off, nothing to stream.\n"
                              "  --net-h264 selects the transport of the --net preview subsystem (MPEG-TS over TCP pull, or UDP\n"
                              "  push with --net-host); add --net to enable the preview itself, e.g.:\n"
                              "    light_ai --net --net-h264\n" ) );
        CHECK( t, error_text( { "--cal-dir", "light_ai_tests_cal" },
                              "--cal-dir: no --cal series or --dump-cal requested, nothing to write.\n"
                              "  --cal-dir sets the directory for the --cal N --cal-interval K\n"
                              "  frame series (default dataset/) and for the single-shot\n"
                              "  --dump-cal (default build/cal.ppm), e.g.:\n"
                              "    light_ai --cal 5 --cal-interval 60 --cal-dir dataset_calrun\n" ) );
        CHECK( t, error_text( { "--device", "a", "--device", "b", "--device", "c", "--device", "d", "--device", "e" },
                              "too many video sources (5): at most 4 sources are supported (2x2 grid max)\n" ) );

        // --help: parse() prints nothing; main() prints the usage on stdout through print_usage.
        {
            const Run r = run( { "--help" } );
            CHECK( t, r.st == CliOptions::ParseStatus::Help && r.out.empty() && r.err.empty() );
            const Cli cli;
            std::ostringstream usage;
            cli.opts.print_usage( usage );
            CHECK( t, usage.str().rfind( "usage: light_ai [options]\noptions:\n", 0 ) == 0 );
        }

        // The config file: its own texts, then the line of the first error.
        {
            const TempIni ok( "frames = 5\n" );
            const Run r = run( { "--config", ok.path() } );
            CHECK( t, r.st == CliOptions::ParseStatus::Run && r.err.empty() );
            CHECK( t, r.out == std::string( "config: loaded " ) + ok.path() + "\n" );
        }
        const std::string rejected_line = "config: rejected: light_ai_tests_tmp.ini (line 1)\n";
        {
            const TempIni ini( "no_such_key = 1\n" );
            CHECK( t, error_text( { "--config", ini.path() },
                                  "config: unknown key: 'no_such_key'; valid names: 'light_ai --help'\n" + rejected_line ) );
        }
        {
            const TempIni ini( "[net]\n" );
            CHECK( t, error_text( { "--config", ini.path() },
                                  "config: sections are not supported: [net]; flat key = value only\n" + rejected_line ) );
        }
        {
            const TempIni ini( "net = false\n" );
            CHECK( t, error_text( { "--config", ini.path() }, "config: flag 'net' takes only true/yes/on/1; "
                                                              "a file cannot turn a flag off -- remove the line\n" + rejected_line ) );
        }
        {
            const TempIni ini( "pool = 4\n" );
            CHECK( t, error_text( { "--config", ini.path() }, "invalid value for --pool: '4' (expected 0|1|2|3)\n"
                                                              "config: rejected value (key 'pool')\n" + rejected_line ) );
        }
        {
            const TempIni ini( "config = other.ini\n" );
            CHECK( t, error_text( { "--config", ini.path() },
                                  "config: nested --config in a config file is not supported\n" + rejected_line ) );
        }
        CHECK( t, error_text( { "--config", "light_ai_tests_missing.ini" }, "config: cannot open file: light_ai_tests_missing.ini\n" ) );
    }
    void check_stage6_options( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        Cli four;
        CHECK( t, parse( four, { "--device", "/dev/video0", "--device", "/dev/video1", "--net-src", "http://c/s",
                                 "--src-rot", "90", "--net-src", "http://d/s", "--src-rot", "270" } )
                  == Status::Run );
        CHECK( t, four.config().sources.size() == 4 );
        CHECK( t, four.config().sources[0].rot_auto && four.config().sources[1].rot_auto );
        CHECK( t, !four.config().sources[2].rot_auto && !four.config().sources[3].rot_auto );
        CHECK( t, four.config().sources[2].rot_deg == 90 && four.config().sources[3].rot_deg == 270 );
        CHECK( t, rejected( { "--src-rot", "90" } ) );
        CHECK( t, rejected( { "--net-src", "http://c/s", "--src-rot", "45" } ) );

        Cli def_cli;
        CHECK( t, parse( def_cli, {} ) == Status::Run );
        CHECK( t, def_cli.config().sources[0].rot_auto && def_cli.config().sources[0].rot_deg == 0 );


        Cli man0_cli;
        CHECK( t, parse( man0_cli, { "--device", "/dev/video0", "--src-rot", "0" } ) == Status::Run );
        CHECK( t, !man0_cli.config().sources[0].rot_auto && man0_cli.config().sources[0].rot_deg == 0 );
    }

    void check_log_level( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        Cli def;
        CHECK( t, parse( def, {} ) == Status::Run && def.config().log_level == Log::Level::Info );
        struct Case
        {
            const char* arg;
            Log::Level level;
        };
        constexpr Case cases[5] = {
            { "debug", Log::Level::Debug },
            { "info", Log::Level::Info },
            { "warn", Log::Level::Warn },
            { "error", Log::Level::Error },
            { "off", Log::Level::Off },
        };
        for ( const Case& c : cases )
        {
            Cli cli;
            CHECK( t, parse( cli, { "--log-level", c.arg } ) == Status::Run && cli.config().log_level == c.level );
        }
        const TempIni ini( "log_level = warn\n" );
        Cli ini_cli;
        CHECK( t, parse( ini_cli, { "--config", ini.path() } ) == Status::Run
                  && ini_cli.config().log_level == Log::Level::Warn );
        Cli over_cli;
        CHECK( t, parse( over_cli, { "--config", ini.path(), "--log-level", "error" } ) == Status::Run
                  && over_cli.config().log_level == Log::Level::Error );
        CHECK( t, error_text( { "--log-level", "trace" },
                              "invalid value for --log-level: 'trace' (expected debug|info|warn|error|off)\n" ) );
        Cli rep_cli;
        CHECK( t, parse( rep_cli, { "--log-level", "debug", "--log-level", "off" } ) == Status::Run
                  && rep_cli.config().log_level == Log::Level::Off );
        CHECK( t, rejected( { "--log-level" } ) );
        CHECK( t, rejected( { "--log-level", "" } ) );
        CHECK( t, rejected( { "--log-level", "INFO" } ) );
    }

    void check_ini_src_rot( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        const TempIni ini( "device = /dev/video5\n" );

        Cli ini_rot;
        CHECK( t, parse( ini_rot, { "--config", ini.path(), "--src-rot", "90" } ) == Status::Run );
        CHECK( t, ini_rot.config().sources.size() == 1 && ini_rot.config().sources[0].uri == "/dev/video5" );
        CHECK( t, !ini_rot.config().sources[0].rot_auto && ini_rot.config().sources[0].rot_deg == 90 );

        Cli over_rot;
        CHECK( t, parse( over_rot, { "--config", ini.path(), "--device", "/dev/video9", "--src-rot", "180" } ) == Status::Run );
        CHECK( t, over_rot.config().sources.size() == 1 && over_rot.config().sources[0].uri == "/dev/video9" );
        CHECK( t, !over_rot.config().sources[0].rot_auto && over_rot.config().sources[0].rot_deg == 180 );

        CHECK( t, error_text( { "--src-rot", "90" },
                              "--src-rot requires a preceding --device or --net-src (or --config source)\n" ) );
    }

    // Integer front-end: leading whitespace and an explicit '+' are accepted; after the '+' only a digit may follow.
    void check_int_front_end( TestRun& t )
    {
        Cli plus;
        CHECK( t, parse( plus, { "--frames", "+10" } ) == CliOptions::ParseStatus::Run && plus.config().frames == 10 );
        Cli space;
        CHECK( t, parse( space, { "--frames", " 10" } ) == CliOptions::ParseStatus::Run && space.config().frames == 10 );
        CHECK( t, rejected( { "--frames", "+-5" } ) );
        CHECK( t, rejected( { "--frames", "+ 5" } ) );
        CHECK( t, rejected( { "--frames", "++5" } ) );
    }

    // A command line rejected for its source count leaves the file system alone: --cal-dir is created last.
    void check_cal_dir_order( TestRun& t )
    {
        const char* dir = "light_ai_tests_cal_rejected";
        std::error_code ec;
        std::filesystem::remove( dir, ec );
        CHECK( t, error_text( { "--dump-cal", "--cal-dir", dir, "--device", "a", "--device", "b", "--device", "c", "--device", "d",
                                "--device", "e" },
                              "too many video sources (5): at most 4 sources are supported (2x2 grid max)\n" ) );
        CHECK( t, !std::filesystem::exists( dir ) );
    }

    void check_net_gop( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        Cli def_cli;
        CHECK( t, parse( def_cli, {} ) == Status::Run && def_cli.config().stream.gop == 0 );

        Cli gop_cli;
        CHECK( t, parse( gop_cli, { "--net-gop", "50" } ) == Status::Run && gop_cli.config().stream.gop == 50 );
        CHECK( t, rejected( { "--net-gop", "301" } ) );
        CHECK( t, rejected( { "--net-gop", "-1" } ) );

        const TempIni gop_ini( "net_gop = 50\n" );
        Cli ini_cli;
        CHECK( t, parse( ini_cli, { "--config", gop_ini.path() } ) == Status::Run && ini_cli.config().stream.gop == 50 );
    }

    // --box-log-ts: a flag of the CLI and the INI file; rejected without a --box-log CSV.
    void check_box_log_ts( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        Cli plain;
        CHECK( t, parse( plain, { "--box-log", "b.csv" } ) == Status::Run && !plain.config().box_log_ts );
        Cli on;  // the argv order is free: the check runs after the loop
        CHECK( t, parse( on, { "--box-log-ts", "--box-log", "b.csv" } ) == Status::Run );
        CHECK( t, on.config().box_log_ts && on.config().box_log == "b.csv" );

        const TempIni ini( "box_log = b.csv\nbox_log_ts = true\n" );
        Cli ini_cli;
        CHECK( t, parse( ini_cli, { "--config", ini.path() } ) == Status::Run );
        CHECK( t, ini_cli.config().box_log_ts && ini_cli.config().box_log == "b.csv" );

        CHECK( t, error_text( { "--box-log-ts" },
                              "--box-log-ts: --box-log is not set, there is no CSV to add a sidecar to.\n"
                              "  --box-log-ts writes <box-log>.ts next to the --box-log CSV, e.g.:\n"
                              "    light_ai --box-log build/boxes.csv --box-log-ts\n" ) );
        CHECK( t, rejected( { "--box-log", "", "--box-log-ts" } ) );
    }

    void check_label_lang( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        Cli en;
        CHECK( t, parse( en, {} ) == Status::Run && en.config().stream.label_lang == LabelLang::En );
        Cli ru;
        CHECK( t, parse( ru, { "--label-lang", "ru" } ) == Status::Run && ru.config().stream.label_lang == LabelLang::Ru );
        CHECK( t, rejected( { "--label-lang", "fr" } ) );
        const TempIni ru_ini( "label_lang = ru\n" );
        Cli ini_cli;
        CHECK( t, parse( ini_cli, { "--config", ru_ini.path() } ) == Status::Run && ini_cli.config().stream.label_lang == LabelLang::Ru );
    }


    // True when every source and the config itself carry transport.
    bool transport_is( const Config& c, RtspTransport transport )
    {
        const auto same = [transport]( const SourceEndpoint& ep ) { return ep.rtsp_transport == transport; };
        return c.rtsp_transport == transport && std::all_of( c.sources.begin(), c.sources.end(), same );
    }

    // --rtsp-transport / rtsp_transport: one value copied into every source, in any order with them; CLI over INI.
    void check_rtsp_transport( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        Cli plain;
        CHECK( t, parse( plain, {} ) == Status::Run && transport_is( plain.config(), RtspTransport::Tcp ) );

        struct Case
        {
            const char* text;
            RtspTransport transport;
        };
        const std::initializer_list<Case> cases { { "auto", RtspTransport::Auto }, { "tcp", RtspTransport::Tcp },
                                                  { "udp", RtspTransport::Udp } };
        for ( const Case& k : cases )
        {
            Cli before;
            CHECK( t, parse( before, { "--rtsp-transport", k.text, "--net-src", "rtsp://a/s", "--net-src", "rtsp://b/s" } )
                          == Status::Run );
            CHECK( t, before.config().sources.size() == 2 && transport_is( before.config(), k.transport ) );
            Cli after;
            CHECK( t, parse( after, { "--net-src", "rtsp://a/s", "--rtsp-transport", k.text } ) == Status::Run );
            CHECK( t, transport_is( after.config(), k.transport ) );
            const std::string line = std::string( "net_src = rtsp://a/s\nrtsp_transport = " ) + k.text + "\n";
            const TempIni ini( line.c_str() );
            Cli ini_cli;
            CHECK( t, parse( ini_cli, { "--config", ini.path() } ) == Status::Run );
            CHECK( t, ini_cli.config().sources.size() == 1 && transport_is( ini_cli.config(), k.transport ) );
        }

        // The default source gets the value too.
        Cli fallback;
        CHECK( t, parse( fallback, { "--rtsp-transport", "udp" } ) == Status::Run );
        CHECK( t, transport_is( fallback.config(), RtspTransport::Udp ) );

        const TempIni udp_ini( "net_src = rtsp://a/s\nrtsp_transport = udp\n" );
        Cli over;
        CHECK( t, parse( over, { "--rtsp-transport", "auto", "--config", udp_ini.path() } ) == Status::Run );
        CHECK( t, transport_is( over.config(), RtspTransport::Auto ) );
        // CLI sources replace the file's list; the file's transport still applies to them.
        Cli replaced;
        CHECK( t, parse( replaced, { "--config", udp_ini.path(), "--net-src", "rtsp://b/s" } ) == Status::Run );
        CHECK( t, replaced.config().sources.size() == 1 && transport_is( replaced.config(), RtspTransport::Udp ) );

        CHECK( t, error_text( { "--rtsp-transport", "http" },
                              "invalid value for --rtsp-transport: 'http' (expected auto|tcp|udp)\n" ) );
        CHECK( t, rejected( { "--rtsp-transport", "TCP" } ) );
        CHECK( t, rejected( { "--rtsp-transport", "" } ) );
        CHECK( t, rejected( { "--rtsp-transport" } ) );
        const TempIni bad_ini( "rtsp_transport = http\n" );
        CHECK( t, rejected( { "--config", bad_ini.path() } ) );
    }

    // True when every source and the config itself carry ms.
    bool jitter_is( const Config& c, int ms )
    {
        const auto same = [ms]( const SourceEndpoint& ep ) { return ep.rtsp_jitter_ms == ms; };
        return c.rtsp_jitter_ms == ms && std::all_of( c.sources.begin(), c.sources.end(), same );
    }

    // The whole stderr of an accepted run that got the default jitter buffer.
    const char* const kAutoJitterNotice = "config: rtsp:// source configured without --rtsp-jitter-ms: enabling 150 ms "
                                          "jitter buffer (pass --rtsp-jitter-ms 0 or rtsp_jitter_ms = 0 to override)\n";

    // The parse runs, every source carries ms and stderr is exactly err.
    bool jitter_run( Args args, int ms, const char* err )
    {
        Cli cli;
        return parse( cli, args ) == CliOptions::ParseStatus::Run && jitter_is( cli.config(), ms ) && cli.err.str() == err;
    }

    // No value from either layer: 150 ms and a notice with an rtsp:// source, 0 and silence without one.
    void check_rtsp_jitter_default( TestRun& t )
    {
        CHECK( t, jitter_run( {}, 0, "" ) );
        CHECK( t, jitter_run( { "--net-src", "http://a/s" }, 0, "" ) );
        CHECK( t, jitter_run( { "--net-src", "rtsp://a/s" }, 150, kAutoJitterNotice ) );
        // One notice for any number of rtsp:// sources; every source gets the value.
        CHECK( t, jitter_run( { "--net-src", "rtsp://a/s", "--net-src", "rtsp://b/s" }, 150, kAutoJitterNotice ) );
        CHECK( t, jitter_run( { "--device", "/dev/video0", "--net-src", "rtsp://a/s" }, 150, kAutoJitterNotice ) );

        const TempIni rtsp_ini( "net_src = rtsp://a/s\n" );
        CHECK( t, jitter_run( { "--config", rtsp_ini.path() }, 150, kAutoJitterNotice ) );
        // The final source list decides: CLI sources replace the file's rtsp:// one.
        CHECK( t, jitter_run( { "--config", rtsp_ini.path(), "--device", "/dev/video0" }, 0, "" ) );

        CHECK( t, jitter_run( { "--net-src", "rtsp://a/s", "--rtsp-jitter-ms", "0" }, 0, "" ) );
        const TempIni off_ini( "net_src = rtsp://a/s\nrtsp_jitter_ms = 0\n" );
        CHECK( t, jitter_run( { "--config", off_ini.path() }, 0, "" ) );

        // A rejected configuration gets its own error only.
        const Run bad = run( { "--net-src", "rtsp://a/s", "--net-h264" } );
        CHECK( t, bad.st == CliOptions::ParseStatus::Error && bad.err.find( "--net-h264" ) != std::string::npos );
        CHECK( t, bad.err.find( "jitter" ) == std::string::npos );
    }

    // --rtsp-jitter-ms / rtsp_jitter_ms: 0..500, one value copied into every source; CLI over INI.
    void check_rtsp_jitter( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        check_rtsp_jitter_default( t );

        for ( const int ms : { 0, 120, 150, 500 } )
        {
            const std::string text = std::to_string( ms );
            Cli cli;
            CHECK( t, parse( cli, { "--rtsp-jitter-ms", text.c_str(), "--net-src", "rtsp://a/s", "--net-src", "rtsp://b/s" } )
                          == Status::Run );
            CHECK( t, cli.config().sources.size() == 2 && jitter_is( cli.config(), ms ) && cli.err.str().empty() );
            const std::string line = "net_src = rtsp://a/s\nrtsp_jitter_ms = " + text + "\n";
            const TempIni ini( line.c_str() );
            Cli ini_cli;
            CHECK( t, parse( ini_cli, { "--config", ini.path() } ) == Status::Run );
            CHECK( t, ini_cli.config().sources.size() == 1 && jitter_is( ini_cli.config(), ms ) && ini_cli.err.str().empty() );
        }

        const TempIni file( "net_src = rtsp://a/s\nrtsp_jitter_ms = 120\n" );
        Cli over;
        CHECK( t, parse( over, { "--rtsp-jitter-ms", "150", "--config", file.path() } ) == Status::Run );
        CHECK( t, jitter_is( over.config(), 150 ) && over.err.str().empty() );
        Cli off;
        CHECK( t, parse( off, { "--config", file.path(), "--rtsp-jitter-ms", "0" } ) == Status::Run );
        CHECK( t, jitter_is( off.config(), 0 ) && off.err.str().empty() );

        CHECK( t, error_text( { "--rtsp-jitter-ms", "501" },
                              "invalid value for --rtsp-jitter-ms: '501' (expected 0..500)\n" ) );
        CHECK( t, rejected( { "--rtsp-jitter-ms", "-1" } ) );
        CHECK( t, rejected( { "--rtsp-jitter-ms", "abc" } ) );
        CHECK( t, rejected( { "--rtsp-jitter-ms", "" } ) );
        CHECK( t, rejected( { "--rtsp-jitter-ms" } ) );
        const TempIni bad_ini( "rtsp_jitter_ms = 501\n" );
        CHECK( t, rejected( { "--config", bad_ini.path() } ) );
    }

    // rtsp:// selects the RTSP source; --src-rot binds to it like to any other source.
    void check_rtsp_source( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        Cli cli;
        CHECK( t, parse( cli, { "--net-src", "rtsp://cam:8080/h264.sdp", "--src-rot", "90", "--net-src", "http://cam/s" } )
                      == Status::Run );
        const Config& c = cli.config();
        CHECK( t, c.sources.size() == 2 );
        CHECK( t, c.sources[0].kind == SourceKind::NetRtsp && c.sources[0].uri == "rtsp://cam:8080/h264.sdp" );
        CHECK( t, c.sources[0].rot_deg == 90 && !c.sources[0].rot_auto );
        CHECK( t, c.sources[1].kind == SourceKind::NetMjpeg && c.sources[1].rot_auto );
    }

    void check_parse_enum( TestRun& t )
    {
        constexpr std::array<EnumEntry<LabelLang>, 2> langs { {
            { "en", LabelLang::En },
            { "ru", LabelLang::Ru },
        } };
        LabelLang parsed = LabelLang::En;
        CHECK( t, parse_enum( langs, "ru", parsed ) && parsed == LabelLang::Ru );
        CHECK( t, !parse_enum( langs, "de", parsed ) && parsed == LabelLang::Ru );
        CHECK( t, !parse_enum( langs, "", parsed ) );

        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const OptionRegistry reg( log );
        Config cfg {};
        const OptionRegistry::Entry* e_lang = reg.find( "--label-lang" );
        const OptionRegistry::Entry* e_log = reg.find( "--log-level" );
        const OptionRegistry::Entry* e_rtsp = reg.find( "--rtsp-transport" );
        CHECK( t, e_lang != nullptr && !reg.apply( *e_lang, cfg, nullptr ) );
        CHECK( t, e_log != nullptr && !reg.apply( *e_log, cfg, nullptr ) );
        CHECK( t, e_rtsp != nullptr && !reg.apply( *e_rtsp, cfg, nullptr ) );
    }
}  // namespace

namespace
{
    void test_pool_two_options( TestRun& t )
    {
        Cli cli_flag;
        CHECK( t, parse( cli_flag, { "--pool", "2" } ) == CliOptions::ParseStatus::Run );
        CHECK( t, cli_flag.config().infer.pool == 2 && cli_flag.config().infer.core == 1 );
        const TempIni ini( "pool = 2\n" );
        Cli cli_ini;
        CHECK( t, parse( cli_ini, { "--config", ini.path() } ) == CliOptions::ParseStatus::Run );
        CHECK( t, cli_ini.config().infer.pool == 2 && cli_ini.config().infer.core == 1 );
    }

    // PR-W5-01: BioRuntimeStage and --allow-unlocked-mem CLI parsing and validation.
    void check_bio_runtime_options( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        Cli cli;
        CHECK( t, parse( cli, { "--bio", "--allow-unlocked-mem", "--bio-cpu", "6", "--bio-rt-prio", "70",
                                "--bio-step-ms", "10", "--bio-neurons", "32", "--bio-shm-name", "/bio_test_shm",
                                "--bio-state-dir", "/tmp/bio_test_state" } ) == Status::Run );
        const Config& c = cli.config();
        CHECK( t, c.bio.enabled && c.allow_unlocked_mem );
        CHECK_EQ( t, c.bio.cpu, 6 );
        CHECK_EQ( t, c.bio.rt_prio, 70 );
        CHECK_EQ( t, c.bio.step_ms, 10 );
        CHECK_EQ( t, c.bio.neurons, 32 );
        CHECK( t, c.bio.shm_name == "/bio_test_shm" );
        CHECK( t, c.bio.state_dir == "/tmp/bio_test_state" );
        CHECK( t, rejected( { "--bio-cpu", "3" } ) );
        CHECK( t, rejected( { "--bio-cpu", "8" } ) );
        CHECK( t, rejected( { "--bio-rt-prio", "100" } ) );
        CHECK( t, rejected( { "--bio-step-ms", "0" } ) );
        CHECK( t, rejected( { "--bio-neurons", "385" } ) );
        CHECK( t, rejected( { "--bio-shm-name", "missing_slash" } ) );
        CHECK( t, rejected( { "--bio-shm-name", "/bad/nested" } ) );

        // PR-FIX-04a: nocturnal sleep scheduler and periodic checkpoint CLI + INI options.
        Cli sleep_cli;
        CHECK( t, parse( sleep_cli, { "--bio-sleep-scheduler", "--bio-sleep-window-start-hour-utc", "23",
                                      "--bio-sleep-window-end-hour-utc", "4", "--bio-sleep-min-inactivity-sec", "900",
                                      "--bio-checkpoint-interval-sec", "3600" } ) == Status::Run );
        const Config& sc = sleep_cli.config();
        CHECK( t, sc.bio.sleep_scheduler_enabled );
        CHECK_EQ( t, sc.bio.sleep_window_start_hour_utc, 23 );
        CHECK_EQ( t, sc.bio.sleep_window_end_hour_utc, 4 );
        CHECK_EQ( t, sc.bio.sleep_min_inactivity_sec, 900u );
        CHECK_EQ( t, sc.bio.checkpoint_interval_sec, 3600u );

        const TempIni sleep_ini(
            "bio-sleep-scheduler = true\n"
            "bio-sleep-window-start-hour-utc = 1\n"
            "bio-sleep-window-end-hour-utc = 6\n"
            "bio-sleep-min-inactivity-sec = 1200\n"
            "bio-checkpoint-interval-sec = 7200\n" );
        Cli ini_cli;
        CHECK( t, parse( ini_cli, { "--config", sleep_ini.path() } ) == Status::Run );
        const Config& ic = ini_cli.config();
        CHECK( t, ic.bio.sleep_scheduler_enabled );
        CHECK_EQ( t, ic.bio.sleep_window_start_hour_utc, 1 );
        CHECK_EQ( t, ic.bio.sleep_window_end_hour_utc, 6 );
        CHECK_EQ( t, ic.bio.sleep_min_inactivity_sec, 1200u );
        CHECK_EQ( t, ic.bio.checkpoint_interval_sec, 7200u );

        CHECK( t, rejected( { "--bio-sleep-window-start-hour-utc", "-1" } ) );
        CHECK( t, rejected( { "--bio-sleep-window-start-hour-utc", "24" } ) );
        CHECK( t, rejected( { "--bio-sleep-window-end-hour-utc", "-1" } ) );
        CHECK( t, rejected( { "--bio-sleep-window-end-hour-utc", "24" } ) );
        CHECK( t, rejected( { "--bio-sleep-min-inactivity-sec", "-1" } ) );
        CHECK( t, rejected( { "--bio-sleep-min-inactivity-sec", "abc" } ) );
        CHECK( t, rejected( { "--bio-checkpoint-interval-sec", "-1" } ) );
        CHECK( t, rejected( { "--bio-checkpoint-interval-sec", "abc" } ) );
        CHECK( t, rejected( { "--bio-checkpoint-interval-sec", "4294967296" } ) );
        CHECK( t, rejected( { "--bio-sleep-min-inactivity-sec", "+" } ) );
    }

    // The registry: lookup by full name, usage lists every option once.
    void check_option_registry( TestRun& t )
    {
        std::ostringstream out;
        std::ostringstream err;
        const Log log( out, err );
        const OptionRegistry reg( log );
        CHECK( t, reg.find( "--pool" ) != nullptr && reg.find( "--pool" )->opt.needs_value );
        CHECK( t, reg.find( "--net" ) != nullptr && !reg.find( "--net" )->opt.needs_value );
        CHECK( t, reg.find( "--poo" ) == nullptr && reg.find( "pool" ) == nullptr && reg.find( "" ) == nullptr );
        std::ostringstream usage;
        reg.print_usage( usage );
        const std::string text = usage.str();
        int lines = 0;
        for ( const char ch : text )
            lines += ( ch == '\n' ) ? 1 : 0;
        CHECK( t, lines == 2 + OptionRegistry::kOptionCount );
        CHECK( t, text.find( "  --net-src <value> - " ) != std::string::npos );
        CHECK( t, text.find( "  --cpu-draw - " ) != std::string::npos );
        CHECK( t, text.find( "  --label-lang <value> - " ) != std::string::npos );
        CHECK( t, text.find( "  --log-level <value> - " ) != std::string::npos );
        CHECK( t, text.find( "  --rtsp-jitter-ms <value> - " ) != std::string::npos );
        CHECK( t, text.find( "  --rtsp-transport <value> - " ) != std::string::npos );
    }

    // Config file: flat key = value through the same registry; '_' and '-' are equivalent.
    void check_config_file( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        {
            const TempIni ini( "frames = 50\nnet = true\nnet_port = 4321\n--conf = 0.6\ndevice = /dev/video5\n" );
            Cli cli;
            CHECK( t, parse( cli, { "--config", ini.path() } ) == Status::Run );
            const Config& c = cli.config();
            CHECK( t, c.frames == 50 && c.stream.enabled && c.stream.port == 4321 );
            CHECK_NEAR( t, c.infer.conf_thr, 0.6f, 1e-6f );
            CHECK( t, c.sources.size() == 1 && c.sources[0].uri == "/dev/video5" );

            // Precedence: defaults < config file < CLI; CLI sources replace the file's sources.
            Cli over;
            CHECK( t, parse( over, { "--frames", "7", "--config", ini.path(), "--device", "/dev/video9" } ) == Status::Run );
            CHECK( t, over.config().frames == 7 && over.config().stream.port == 4321 );
            CHECK( t, over.config().sources.size() == 1 && over.config().sources[0].uri == "/dev/video9" );
        }
        // PR-FIX-06c: underscore INI forms for bio_sleep_scheduler and bio_checkpoint_interval_sec.
        {
            Cli def_bio;
            CHECK( t, parse( def_bio, {} ) == Status::Run );
            CHECK( t, !def_bio.config().bio.sleep_scheduler_enabled );
            CHECK_EQ( t, def_bio.config().bio.checkpoint_interval_sec, 0u );

            const TempIni bio_ini( "bio_sleep_scheduler = true\nbio_checkpoint_interval_sec = 3600\n" );
            Cli bio_cli;
            CHECK( t, parse( bio_cli, { "--config", bio_ini.path() } ) == Status::Run );
            CHECK( t, bio_cli.config().bio.sleep_scheduler_enabled );
            CHECK_EQ( t, bio_cli.config().bio.checkpoint_interval_sec, 3600u );
        }
        check_ini_src_rot( t );
        {
            const TempIni unknown_key( "no_such_key = 1\n" );
            CHECK( t, rejected( { "--config", unknown_key.path() } ) );
        }
        {
            const TempIni section( "[net]\nport = 1\n" );
            CHECK( t, rejected( { "--config", section.path() } ) );
        }
        {
            const TempIni flag_off( "net = false\n" );  // a file can only turn a flag on
            CHECK( t, rejected( { "--config", flag_off.path() } ) );
        }
        {
            const TempIni bad_value( "pool = 4\n" );
            CHECK( t, rejected( { "--config", bad_value.path() } ) );
        }
        {
            const TempIni nested( "config = other.ini\n" );
            CHECK( t, rejected( { "--config", nested.path() } ) );
        }
        CHECK( t, rejected( { "--config", "light_ai_tests_missing.ini" } ) );
    }

    void check_bio_modular_options( TestRun& t )
    {
        using Status = CliOptions::ParseStatus;
        // Defaults match BioConfig (373).
        {
            Cli cli;
            CHECK( t, parse( cli, {} ) == Status::Run );
            const BioConfig& b = cli.config().bio;
            CHECK( t, !b.modular_cortex_enabled && !b.modular_use_opencl );
            CHECK_EQ( t, b.modular_scale_divisor, 1u );
            CHECK( t, b.modular_enable_int16_delta && b.modular_require_cma );
            CHECK_EQ( t, static_cast<unsigned>( b.modular_trace_mode ), 1u );
            CHECK_EQ( t, b.modular_trace_sr_seed, 0x9E3779B97F4A7C15uLL );
            CHECK_EQ( t, b.modular_trainable_synapses, 0uLL );
            CHECK( t, b.sidecar_dir.empty() );
        }
        // CLI wiring for all 9 fields including Q2.13 SR mode=3u and hex seed.
        {
            Cli cli;
            CHECK( t, parse( cli,
                             { "--bio-modular-cortex", "1", "--bio-modular-use-opencl", "true",
                               "--bio-modular-scale-divisor", "10", "--bio-modular-enable-int16-delta", "0",
                               "--bio-modular-trace-mode", "3", "--bio-modular-trace-sr-seed", "0x123456789ABCDEF0",
                               "--bio-modular-trainable-synapses", "21000000", "--bio-sidecar-dir",
                               "/var/lib/light_ai/sidecar", "--bio-backup-dir", "/var/lib/light_ai/backup",
                               "--bio-modular-require-cma", "false" } ) == Status::Run );
            const BioConfig& b = cli.config().bio;
            CHECK( t, b.modular_cortex_enabled && b.modular_use_opencl );
            CHECK_EQ( t, b.modular_scale_divisor, 10u );
            CHECK( t, !b.modular_enable_int16_delta && !b.modular_require_cma );
            CHECK_EQ( t, static_cast<unsigned>( b.modular_trace_mode ), 3u );
            CHECK_EQ( t, b.modular_trace_sr_seed, 0x123456789ABCDEF0uLL );
            CHECK_EQ( t, b.modular_trainable_synapses, 21000000uLL );
            CHECK_EQ( t, b.sidecar_dir, std::string( "/var/lib/light_ai/sidecar" ) );
        }
        // INI wiring (underscore keys) + decimal seed + CLI override precedence.
        {
            const TempIni ini(
                "bio_modular_cortex = true\n"
                "bio_modular_use_opencl = 1\n"
                "bio_modular_scale_divisor = 4\n"
                "bio_modular_enable_int16_delta = false\n"
                "bio_modular_trace_mode = 3\n"
                "bio_modular_trace_sr_seed = 424242\n"
                "bio_modular_trainable_synapses = 500000\n"
                "bio_sidecar_dir = /tmp/aurora_sidecar\n"
                "bio_modular_require_cma = 0\n" );
            Cli cli;
            CHECK( t, parse( cli, { "--config", ini.path() } ) == Status::Run );
            const BioConfig& b = cli.config().bio;
            CHECK( t, b.modular_cortex_enabled && b.modular_use_opencl );
            CHECK_EQ( t, b.modular_scale_divisor, 4u );
            CHECK( t, !b.modular_enable_int16_delta && !b.modular_require_cma );
            CHECK_EQ( t, static_cast<unsigned>( b.modular_trace_mode ), 3u );
            CHECK_EQ( t, b.modular_trace_sr_seed, 424242uLL );
            CHECK_EQ( t, b.modular_trainable_synapses, 500000uLL );
            CHECK_EQ( t, b.sidecar_dir, std::string( "/tmp/aurora_sidecar" ) );

            Cli over;
            CHECK( t, parse( over, { "--config", ini.path(), "--bio-modular-trace-mode", "2" } ) == Status::Run );
            CHECK_EQ( t, static_cast<unsigned>( over.config().bio.modular_trace_mode ), 2u );
        }
        // Negative validation tests (range, type, traversal, length, cross-field overlap).
        CHECK( t, rejected( { "--bio-modular-cortex", "2" } ) );
        CHECK( t, rejected( { "--bio-modular-use-opencl", "yes" } ) );
        CHECK( t, rejected( { "--bio-modular-enable-int16-delta", "maybe" } ) );
        CHECK( t, rejected( { "--bio-modular-require-cma", "2" } ) );
        CHECK( t, rejected( { "--bio-modular-scale-divisor", "0" } ) );
        CHECK( t, rejected( { "--bio-modular-scale-divisor", "-1" } ) );
        CHECK( t, rejected( { "--bio-modular-trace-mode", "4" } ) );
        CHECK( t, rejected( { "--bio-modular-trace-mode", "-1" } ) );
        CHECK( t, rejected( { "--bio-modular-trace-sr-seed", "0x" } ) );
        CHECK( t, rejected( { "--bio-modular-trace-sr-seed", "-5" } ) );
        CHECK( t, rejected( { "--bio-modular-trace-sr-seed", "0x10000000000000000" } ) );
        CHECK( t, rejected( { "--bio-modular-trainable-synapses", "21000001" } ) );
        CHECK( t, rejected( { "--bio-modular-trainable-synapses", "abc" } ) );
        CHECK( t, rejected( { "--bio-sidecar-dir", "" } ) );
        CHECK( t, rejected( { "--bio-sidecar-dir", "/var/lib/../etc" } ) );
        CHECK( t, rejected( { "--bio-sidecar-dir", ".." } ) );
        const std::string long_path( 1008u, 'a' );
        CHECK( t, rejected( { "--bio-sidecar-dir", long_path.c_str() } ) );
        // Cross-field overlap/nesting with --bio-backup-dir must fail.
        CHECK( t, rejected( { "--bio-sidecar-dir", "/var/lib/light_ai/bion",
                              "--bio-backup-dir", "/var/lib/light_ai/bion/" } ) );
        CHECK( t, rejected( { "--bio-sidecar-dir", "/var/lib/light_ai/bion/sub",
                              "--bio-backup-dir", "/var/lib/light_ai/bion" } ) );
        CHECK( t, rejected( { "--bio-sidecar-dir", "/var/lib/light_ai/bion",
                              "--bio-backup-dir", "/var/lib/light_ai/bion/bak" } ) );
        // INI negative test.
        const TempIni bad_mode( "bio_modular_trace_mode = 4\n" );
        CHECK( t, rejected( { "--config", bad_mode.path() } ) );
    }

}  // namespace

void test_config( TestRun& t )
{
    test_pool_two_options( t );
    check_bio_runtime_options( t );
    check_parse_enum( t );
    check_log_level( t );
    check_stage6_options( t );
    check_net_gop( t );
    check_box_log_ts( t );
    check_label_lang( t );
    check_rtsp_source( t );
    check_rtsp_transport( t );
    check_rtsp_jitter( t );
    check_int_front_end( t );
    check_cal_dir_order( t );
    texts( t );

    using Status = CliOptions::ParseStatus;

    // Defaults: one V4L2 source on /dev/video20, everything optional is off.
    {
        Cli cli;
        CHECK( t, parse( cli, {} ) == Status::Run );
        const Config& c = cli.config();
        CHECK( t, c.sources.size() == 1 && c.sources[0].kind == SourceKind::V4L2 && c.sources[0].uri == "/dev/video20" );
        CHECK( t, c.frames == 0 && c.infer.pool == 0 && c.infer.core == 1 );
        CHECK( t, !c.stream.enabled && !c.stream.h264 && !c.stream.cpu_draw && !c.cal.dump_one );
        CHECK( t, c.stream.port == 1234 && c.stream.fps == 25 && c.stream.bitrate_kbps == 12000 );
        CHECK_NEAR( t, c.infer.conf_thr, 0.25f, 1e-6f );
        CHECK_NEAR( t, c.infer.iou_thr, 0.45f, 1e-6f );
        CHECK( t, c.cal.frames == 0 && c.cal.interval == 15 && c.cal.dir.empty() && c.box_log.empty() && !c.box_log_ts );
    }
    // Values land in their fields.
    {
        Cli cli;
        CHECK( t, parse( cli, { "--frames", "100", "--conf", "0.5", "--iou", "0.3", "--pool", "3", "--core", "7", "--net",
                               "--net-h264", "--net-port", "5000", "--net-fps", "0", "--net-bitrate", "8000", "--cpu-draw",
                               "--model", "m.rknn", "--box-log", "b.csv", "--net-host", "10.0.0.1", "--dump-cal",
                               "--cal", "20", "--cal-interval", "5" } ) == Status::Run );
        const Config& c = cli.config();
        CHECK( t, c.frames == 100 && c.infer.pool == 3 && c.infer.core == 7 );
        CHECK( t, c.stream.enabled && c.stream.h264 && c.stream.cpu_draw );
        CHECK( t, c.stream.port == 5000 && c.stream.fps == 0 && c.stream.bitrate_kbps == 8000 );
        CHECK( t, c.infer.model == "m.rknn" && c.box_log == "b.csv" && c.stream.host == "10.0.0.1" );
        CHECK_NEAR( t, c.infer.conf_thr, 0.5f, 1e-6f );
        CHECK_NEAR( t, c.infer.iou_thr, 0.3f, 1e-6f );
        CHECK( t, c.cal.dump_one && c.cal.frames == 20 && c.cal.interval == 5 );
    }
    // Repeatable sources keep the command-line order.
    {
        Cli cli;
        CHECK( t, parse( cli, { "--net-src", "http://cam:8080/stream", "--device", "/dev/video1" } ) == Status::Run );
        const Config& c = cli.config();
        CHECK( t, c.sources.size() == 2 );
        CHECK( t, c.sources[0].kind == SourceKind::NetMjpeg && c.sources[0].uri == "http://cam:8080/stream" );
        CHECK( t, c.sources[1].kind == SourceKind::V4L2 && c.sources[1].uri == "/dev/video1" );
    }
    // Loud rejections: unknown names, missing values, out-of-range and malformed values.
    CHECK( t, rejected( { "--no-such-option" } ) );
    CHECK( t, rejected( { "--frames" } ) );
    CHECK( t, rejected( { "--config" } ) );
    CHECK( t, rejected( { "--frames", "0" } ) );
    CHECK( t, rejected( { "--frames", "10x" } ) );
    CHECK( t, rejected( { "--frames", "+" } ) );
    CHECK( t, rejected( { "--frames", "99999999999" } ) );
    CHECK( t, rejected( { "--conf", "1.5" } ) );
    CHECK( t, rejected( { "--conf", "abc" } ) );
    CHECK( t, rejected( { "--conf", "nan" } ) );
    CHECK( t, rejected( { "--iou", "-0.1" } ) );
    CHECK( t, rejected( { "--pool", "4" } ) );
    CHECK( t, rejected( { "--core", "0" } ) );
    CHECK( t, rejected( { "--core", "5" } ) );
    CHECK( t, rejected( { "--net-port", "70000" } ) );
    CHECK( t, rejected( { "--net-fps", "121" } ) );
    CHECK( t, rejected( { "--net-bitrate", "999" } ) );
    CHECK( t, rejected( { "--net-src", "ftp://cam/stream" } ) );
    CHECK( t, rejected( { "--device", "" } ) );
    // Cross-field checks run after the argv loop.
    CHECK( t, rejected( { "--net-h264" } ) );                   // transport without the preview
    CHECK( t, rejected( { "--cal-dir", "light_ai_tests_cal" } ) );  // directory without the series or --dump-cal
    CHECK( t, rejected( { "--device", "/dev/video0", "--device", "/dev/video1", "--device", "/dev/video2", "--device",
                          "/dev/video3", "--device", "/dev/video4" } ) );  // at most 4 sources
    {
        Cli cli;
        CHECK( t, parse( cli, { "--net", "--net-h264" } ) == Status::Run );
    }
    // --cal-dir with the single-shot --dump-cal alone: accepted, the directory
    // is created and write-probed at startup (relative to the test cwd, build/tests).
    {
        const char* dir = "light_ai_tests_cal_dump";
        Cli cli;
        CHECK( t, parse( cli, { "--dump-cal", "--cal-dir", dir } ) == Status::Run );
        CHECK( t, cli.config().cal.dump_one && cli.config().cal.dir == dir && cli.config().cal.frames == 0 );
        CHECK( t, std::filesystem::is_directory( dir ) );
        std::error_code ec;
        std::filesystem::remove( dir, ec );
    }
    // --help wins over everything else and never reads a config file.
    {
        Cli cli;
        CHECK( t, parse( cli, { "--no-such-option", "--config", "missing.ini", "--help" } ) == Status::Help );
    }

    {
        Cli cli;
        CHECK( t, parse( cli, { "--bio-guard-required", "1", "--bio-guard-shm-name", "/light_ai_guard_test",
                                "--bio-expected-genome-crc32c", "0xA1B2C3D4" } ) == Status::Run );
        CHECK( t, cli.config().bio.guard_required );
        CHECK_EQ( t, cli.config().bio.guard_shm_name, std::string( "/light_ai_guard_test" ) );
        CHECK_EQ( t, cli.config().bio.expected_genome_crc32c, 0xA1B2C3D4u );
    }
    {
        Cli cli;
        CHECK( t, parse( cli, { "--bio-guard-required", "0" } ) == Status::Run );
        CHECK( t, !cli.config().bio.guard_required );
    }
    {
        const TempIni ini0( "bio_guard_required = 0\n" );
        Cli cli0;
        CHECK( t, parse( cli0, { "--config", ini0.path() } ) == Status::Run );
        CHECK( t, !cli0.config().bio.guard_required );

        const TempIni ini1( "bio_guard_required = 1\nbio_guard_shm_name = /light_ai_guard_ini\n"
                            "bio_expected_genome_crc32c = 0x12345678\n" );
        Cli cli1;
        CHECK( t, parse( cli1, { "--config", ini1.path() } ) == Status::Run );
        CHECK( t, cli1.config().bio.guard_required );
        CHECK_EQ( t, cli1.config().bio.guard_shm_name, std::string( "/light_ai_guard_ini" ) );
        CHECK_EQ( t, cli1.config().bio.expected_genome_crc32c, 0x12345678u );

        const TempIni ini_bad( "bio_guard_required = 2\n" );
        CHECK( t, rejected( { "--config", ini_bad.path() } ) );
    }
    CHECK( t, rejected( { "--bio-guard-required", "2" } ) );
    CHECK( t, rejected( { "--bio-guard-shm-name", "no_leading_slash" } ) );
    CHECK( t, rejected( { "--bio-guard-shm-name", "/bad/slash" } ) );
    CHECK( t, rejected( { "--bio-expected-genome-crc32c", "not_hex" } ) );
    CHECK( t, rejected( { "--bio-expected-genome-crc32c", "0x" } ) );

    check_bio_modular_options( t );
    check_option_registry( t );
    check_config_file( t );
}
