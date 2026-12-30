// The option table, extracted from cli.cpp.
// One registry of names, ranges and error texts; both the
// argv loop (CliOptions::parse) and the INI config-file handler
// validate through it, so both sources reject identically.
// The rejection text is built in one place, OptionRegistry::apply, from the
// row's name and `expected`.

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

#include "config/option_registry.hpp"
#include "config/config.hpp"

namespace
{
    bool parse_int( const char* s, int* out )
    {
        if ( !s || !*s )
            return false;
        // strtol front-end kept over from_chars: from_chars rejects what
        // strtol accepted (leading whitespace, an explicit '+'), and
        // silently narrowing acceptance would change what "  10" / "+10"
        // mean. Overflow is caught by from_chars (result_out_of_range) --
        // no errno, no INT_MIN/INT_MAX compare. One deliberate edge: a
        // bare "+" was strtol-accepted as 0, it is rejected now.
        const char* ptr = s;
        while ( std::isspace( static_cast<unsigned char>( *ptr ) ) )
            ++ptr;
        // After an explicit '+' only a digit: from_chars alone would take "+-5" as -5.
        if ( *ptr == '+' )
        {
            ++ptr;
            if ( !std::isdigit( static_cast<unsigned char>( *ptr ) ) )
                return false;
        }
        const char* const last = s + std::strlen( s );
        int v = 0;
        const auto res = std::from_chars( ptr, last, v );
        if ( res.ec != std::errc{} || res.ptr != last )
            return false;
        *out = v;
        return true;
    }

    bool parse_float( const char* s, float* out )
    {
        if ( !s || !*s )
            return false;
        errno = 0;
        char* end = nullptr;
        const float v = std::strtof( s, &end );
        if ( errno == ERANGE || end == s || *end != '\0' || !std::isfinite( v ) )
            return false;
        *out = v;
        return true;
    }

    bool set_flag( bool& dst )
    {
        dst = true;
        return true;
    }

    bool set_str( const char* v, std::string& dst )
    {
        if ( v == nullptr )
            return false;
        dst = v;
        return true;
    }

    bool set_int( const char* v, int lo, int hi, int& dst )
    {
        int n = 0;
        if ( !parse_int( v, &n ) || n < lo || n > hi )
            return false;
        dst = n;
        return true;
    }

    bool parse_uint32( const char* s, uint32_t* out )
    {
        if ( !s || !*s )
            return false;
        const char* ptr = s;
        while ( std::isspace( static_cast<unsigned char>( *ptr ) ) )
            ++ptr;
        if ( *ptr == '+' )
        {
            ++ptr;
            if ( !std::isdigit( static_cast<unsigned char>( *ptr ) ) )
                return false;
        }
        const char* const last = s + std::strlen( s );
        uint32_t v = 0u;
        const auto res = std::from_chars( ptr, last, v );
        if ( res.ec != std::errc{} || res.ptr != last )
            return false;
        *out = v;
        return true;
    }

    bool set_uint32( const char* v, uint32_t lo, uint32_t hi, uint32_t& dst )
    {
        uint32_t n = 0u;
        if ( !parse_uint32( v, &n ) || n < lo || n > hi )
            return false;
        dst = n;
        return true;
    }

    bool set_float_01( const char* v, float& dst )
    {
        float f = NAN;
        if ( !parse_float( v, &f ) || f < 0.0f || f > 1.0f )
            return false;
        dst = f;
        return true;
    }

    bool apply_nonempty_str( const char* v, std::string& dst )
    {
        if ( !v || !*v )
            return false;
        dst = v;
        return true;
    }

    bool apply_cal_dir( Config& c, const char* v )
    {
        return apply_nonempty_str( v, c.cal.dir );
    }

    bool apply_shm_name_to( const char* const v, std::string& dst )
    {
        if ( v == nullptr || v[0] != '/' || v[1] == '\0' )
            return false;
        if ( std::strchr( v + 1, '/' ) != nullptr )
            return false;
        dst = v;
        return true;
    }

    bool apply_bio_shm_name( Config& c, const char* const v )
    {
        return apply_shm_name_to( v, c.bio.shm_name );
    }

    bool apply_bio_bool( const char* const v, bool& dst )
    {
        if ( v == nullptr )
            return false;
        constexpr std::array<EnumEntry<bool>, 4> vals { {
            { "0", false },
            { "1", true },
            { "false", false },
            { "true", true },
        } };
        return parse_enum( vals, std::string_view( v ), dst );
    }

    bool parse_uint64( const char* s, uint64_t* out )
    {
        if ( !s || !*s )
            return false;
        const char* ptr = s;
        while ( std::isspace( static_cast<unsigned char>( *ptr ) ) )
            ++ptr;
        int base = 10;
        if ( *ptr == '+' )
        {
            ++ptr;
            if ( !std::isdigit( static_cast<unsigned char>( *ptr ) ) )
                return false;
        }
        if ( ptr[0] == '0' && ( ptr[1] == 'x' || ptr[1] == 'X' ) )
        {
            base = 16;
            ptr += 2;
            if ( *ptr == '\0' )
                return false;
        }
        const char* const last = ptr + std::strlen( ptr );
        uint64_t v = 0uLL;
        const auto res = std::from_chars( ptr, last, v, base );
        if ( res.ec != std::errc {} || res.ptr != last )
            return false;
        *out = v;
        return true;
    }

    bool set_uint64( const char* v, uint64_t lo, uint64_t hi, uint64_t& dst )
    {
        uint64_t n = 0uLL;
        if ( !parse_uint64( v, &n ) || n < lo || n > hi )
            return false;
        dst = n;
        return true;
    }

    bool has_parent_traversal( std::string_view path )
    {
        std::size_t pos = 0u;
        while ( pos < path.size() )
        {
            const std::size_t sep = path.find_first_of( "/\\", pos );
            const std::size_t end = ( sep == std::string_view::npos ) ? path.size() : sep;
            if ( path.substr( pos, end - pos ) == ".." )
                return true;
            pos = ( sep == std::string_view::npos ) ? path.size() : ( sep + 1u );
        }
        return false;
    }

    bool apply_bio_guard_required( Config& c, const char* const v )
    {
        return apply_bio_bool( v, c.bio.guard_required );
    }

    bool apply_bio_modular_trace_mode( Config& c, const char* const v )
    {
        uint32_t m = 0u;
        if ( !set_uint32( v, 0u, 3u, m ) )
            return false;
        c.bio.modular_trace_mode = static_cast<uint8_t>( m );
        return true;
    }

    bool apply_bio_sidecar_dir( Config& c, const char* const v )
    {
        if ( !v || !*v )
            return false;
        const std::size_t len = std::strlen( v );
        if ( len > 1007u || has_parent_traversal( std::string_view( v, len ) ) )
            return false;
        c.bio.sidecar_dir = v;
        return true;
    }

    bool apply_bio_guard_shm_name( Config& c, const char* const v )
    {
        return apply_shm_name_to( v, c.bio.guard_shm_name );
    }

    bool apply_bio_expected_genome_crc32c( Config& c, const char* const v )
    {
        if ( v == nullptr || v[0] == '\0' )
            return false;
        const char* p = v;
        if ( p[0] == '0' && ( p[1] == 'x' || p[1] == 'X' ) )
            p += 2;
        if ( *p == '\0' )
            return false;
        const char* const end = p + std::strlen( p );
        uint32_t out = 0u;
        const auto res = std::from_chars( p, end, out, 16 );
        if ( res.ec != std::errc {} || res.ptr != end )
            return false;
        c.bio.expected_genome_crc32c = out;
        return true;
    }

    bool apply_bio_state_dir( Config& c, const char* v )
    {
        if ( !v || !*v )
            return false;
        if ( std::strlen( v ) > 1007u )
            return false;
        c.bio.state_dir = v;
        return true;
    }

    bool apply_device( Config& c, const char* v )
    {
        if ( !v || !*v )
            return false;
        c.sources.push_back( { SourceKind::V4L2, v } );
        return true;
    }

    // --config is read by CliOptions::prepass before any option; its table entry only accepts the key. The
    // parameters stay unnamed: the Entry::apply signature is fixed and this one reads neither.
    bool apply_config( Config&, const char* )
    {
        return true;
    }

    bool apply_core( Config& c, const char* v )
    {
        int n = 0;
        if ( !parse_int( v, &n ) || ( n != 1 && n != 2 && n != 3 && n != 4 && n != 7 ) )
            return false;
        c.infer.core = n;
        return true;
    }

    bool apply_label_lang( Config& c, const char* v )
    {
        if ( v == nullptr )
            return false;
        constexpr std::array<EnumEntry<LabelLang>, 2> langs { {
            { "en", LabelLang::En },
            { "ru", LabelLang::Ru },
        } };
        return parse_enum( langs, std::string_view( v ), c.stream.label_lang );
    }

    bool apply_log_level( Config& c, const char* v )
    {
        if ( v == nullptr )
            return false;
        constexpr std::array<EnumEntry<Log::Level>, 5> levels { {
            { "debug", Log::Level::Debug },
            { "info", Log::Level::Info },
            { "warn", Log::Level::Warn },
            { "error", Log::Level::Error },
            { "off", Log::Level::Off },
        } };
        return parse_enum( levels, std::string_view( v ), c.log_level );
    }


    // rtsp_jitter_set: an explicit value, 0 included, keeps CliOptions::parse() from choosing one.
    bool apply_rtsp_jitter_ms( Config& c, const char* v )
    {
        if ( !set_int( v, 0, 500, c.rtsp_jitter_ms ) )
            return false;
        c.rtsp_jitter_set = true;
        return true;
    }

    bool apply_rtsp_transport( Config& c, const char* v )
    {
        if ( v == nullptr )
            return false;
        constexpr std::array<EnumEntry<RtspTransport>, 3> transports { {
            { "auto", RtspTransport::Auto },
            { "tcp", RtspTransport::Tcp },
            { "udp", RtspTransport::Udp },
        } };
        return parse_enum( transports, std::string_view( v ), c.rtsp_transport );
    }

    bool parse_src_rot( const char* v, int& deg )
    {
        return set_int( v, 0, 270, deg ) && ( deg == 0 || deg == 90 || deg == 180 || deg == 270 );
    }

    bool apply_src_rot( Config& c, const char* v )
    {
        int deg = -1;
        if ( !parse_src_rot( v, deg ) )
            return false;
        if ( c.sources.empty() )
            return false;
        c.sources.back().rot_deg = deg;
        c.sources.back().rot_auto = false;
        return true;
    }

    bool apply_net_src( Config& c, const char* v )
    {
        if ( !v )
            return false;
        const bool http = std::strncmp( v, "http://", 7 ) == 0;
        const bool rtsp = std::strncmp( v, "rtsp://", 7 ) == 0 && v[7] != '\0' && v[7] != '/';  // a host
        if ( !http && !rtsp )
            return false;
        c.sources.push_back( { http ? SourceKind::NetMjpeg : SourceKind::NetRtsp, v } );
        return true;
    }

    bool apply_pool( Config& c, const char* v )
    {
        int n = 0;
        if ( !parse_int( v, &n ) || ( n != 0 && n != 1 && n != 2 && n != 3 ) )
            return false;
        c.infer.pool = n;
        return true;
    }
    constexpr std::array<OptionRegistry::Entry, OptionRegistry::kOptionCount> kOptions = { {
        { "--allow-unlocked-mem",
                            { false, "allow startup without mlockall(MCL_CURRENT) (tests / non-CAP_IPC_LOCK)", nullptr,
                              +[]( Config& c, const char* ) { return set_flag( c.allow_unlocked_mem ); } } },
        { "--bio",          { false, "enable BioEngine A76 RT runtime stage, SHM telemetry, and .bion A/B checkpoints", nullptr,
                              +[]( Config& c, const char* ) { return set_flag( c.bio.enabled ); } } },
        { "--bio-backup-dir",
                            { true, "optional eMMC backup directory for .bion recovery ladder", "non-empty path",
                              +[]( Config& c, const char* v ) { return apply_nonempty_str( v, c.bio.emmc_backup_dir ); } } },
        { "--bio-checkpoint-interval-sec",
                            { true, "periodic .bion checkpoint interval in seconds (0 = disabled)", "0..4294967295",
                              +[]( Config& c, const char* v ) {
                                  return set_uint32( v, 0u, std::numeric_limits<uint32_t>::max(),
                                                     c.bio.checkpoint_interval_sec );
                              } } },
        { "--bio-cpu",      { true, "A76 CPU core for BioEngine RT thread (4..7; default 5)", "4..7",
                              +[]( Config& c, const char* v ) { return set_int( v, 4, 7, c.bio.cpu ); } } },
        { "--bio-expected-genome-crc32c",
          { true, "expected CRC32C hex of loaded .bion genome when --bio-guard-required is set (default 0)",
            "0x00000000..0xffffffff", &apply_bio_expected_genome_crc32c } },
        { "--bio-guard-required",
          { true, "require aurora-guard SHM, lock slot A/B writes, forbid fresh state (default 0)", "0|1|false|true",
            &apply_bio_guard_required } },
        { "--bio-guard-shm-name",
          { true, "POSIX SHM name for GuardControlShm (default /light_ai_guard_v1)", "/name",
            &apply_bio_guard_shm_name } },
        { "--bio-modular-cortex",
          { true, "enable 300K modular cortex runtime in BioRuntimeStage (default 0)", "0|1|false|true",
            +[]( Config& c, const char* v ) { return apply_bio_bool( v, c.bio.modular_cortex_enabled ); } } },
        { "--bio-modular-enable-int16-delta",
          { true, "enable int16 modular delta weights buffer (default 1)", "0|1|false|true",
            +[]( Config& c, const char* v ) { return apply_bio_bool( v, c.bio.modular_enable_int16_delta ); } } },
        { "--bio-modular-require-cma",
          { true, "require CMA / coherent backing for modular cortex buffers (default 1)", "0|1|false|true",
            +[]( Config& c, const char* v ) { return apply_bio_bool( v, c.bio.modular_require_cma ); } } },
        { "--bio-modular-scale-divisor",
          { true, "modular cortex scale divisor (1 = 300K full, >1 = scaled; default 1)", "1..4294967295",
            +[]( Config& c, const char* v ) {
                return set_uint32( v, 1u, std::numeric_limits<uint32_t>::max(), c.bio.modular_scale_divisor );
            } } },
        { "--bio-modular-trace-mode",
          { true, "eligibility trace mode: 0=off, 1=Q1.14 RTN, 2=fp32, 3=Q2.13 SR (default 1)", "0..3",
            &apply_bio_modular_trace_mode } },
        { "--bio-modular-trace-sr-seed",
          { true, "PRNG seed for Q2.13 stochastic rounding traces (dec or 0x hex; default 0x9E3779B97F4A7C15)",
            "0..18446744073709551615 or 0x...",
            +[]( Config& c, const char* v ) {
                return set_uint64( v, 0uLL, std::numeric_limits<uint64_t>::max(), c.bio.modular_trace_sr_seed );
            } } },
        { "--bio-modular-trainable-synapses",
          { true, "explicit trainable synapse count override (0 = auto from divisor; max 21000000)", "0..21000000",
            +[]( Config& c, const char* v ) {
                return set_uint64( v, 0uLL, 21000000uLL, c.bio.modular_trainable_synapses );
            } } },
        { "--bio-modular-use-opencl",
          { true, "use OpenCL Mali GPU path for modular cortex step (default 0)", "0|1|false|true",
            +[]( Config& c, const char* v ) { return apply_bio_bool( v, c.bio.modular_use_opencl ); } } },
        { "--bio-neurons",  { true, "fresh BioEngine neuron count 1..384 (default 16)", "1..384",
                              +[]( Config& c, const char* v ) { return set_int( v, 1, 384, c.bio.neurons ); } } },
        { "--bio-rt-prio",  { true, "SCHED_FIFO priority for BioEngine RT thread (0..99, 0 = SCHED_OTHER; default 75)", "0..99",
                              +[]( Config& c, const char* v ) { return set_int( v, 0, 99, c.bio.rt_prio ); } } },
        { "--bio-seed-genome",
                            { true, "optional read-only Gen-0 seed .bion path for recovery ladder", "non-empty path",
                              +[]( Config& c, const char* v ) { return apply_nonempty_str( v, c.bio.seed_genome_path ); } } },
        { "--bio-shm-name", { true, "POSIX SHM name for TelemetrySnapshotShm (default /light_ai_telemetry_v1)", "/name",
                              &apply_bio_shm_name } },
        { "--bio-sidecar-dir",
          { true, "directory for modular .bion sidecar files (empty = disabled, <= 1007 B, no ..)",
            "non-empty path <= 1007 B without '..'", &apply_bio_sidecar_dir } },
        { "--bio-sleep-min-inactivity-sec",
                            { true, "min idle seconds before nocturnal sleep (default 1800)", "0..4294967295",
                              +[]( Config& c, const char* v ) {
                                  return set_uint32( v, 0u, std::numeric_limits<uint32_t>::max(),
                                                     c.bio.sleep_min_inactivity_sec );
                              } } },
        { "--bio-sleep-scheduler",
                            { false, "enable opt-in nocturnal sleep scheduler (requires RTC >= 2026)", nullptr,
                              +[]( Config& c, const char* ) { return set_flag( c.bio.sleep_scheduler_enabled ); } } },
        { "--bio-sleep-window-end-hour-utc",
                            { true, "nocturnal sleep window end hour UTC 0..23 (default 5)", "0..23",
                              +[]( Config& c, const char* v ) {
                                  return set_int( v, 0, 23, c.bio.sleep_window_end_hour_utc );
                              } } },
        { "--bio-sleep-window-start-hour-utc",
                            { true, "nocturnal sleep window start hour UTC 0..23 (default 2)", "0..23",
                              +[]( Config& c, const char* v ) {
                                  return set_int( v, 0, 23, c.bio.sleep_window_start_hour_utc );
                              } } },
        { "--bio-state-dir",
                            { true, "directory for .bion A/B slots and post-mortems (default /var/lib/light_ai/bion)",
                              "non-empty path <= 1007 B", &apply_bio_state_dir } },
        { "--bio-step-ms",  { true, "BioEngine RT tick period 1..1000 ms (default 20)", "1..1000",
                              +[]( Config& c, const char* v ) { return set_int( v, 1, 1000, c.bio.step_ms ); } } },
        { "--box-log",      { true, "per-frame box CSV for jitter A/B (raw vs smoothed)", nullptr,
                              +[]( Config& c, const char* v ) { return set_str( v, c.box_log ); } } },
        { "--box-log-ts",   { false, "write <box-log>.ts sidecar (frame,ts_us,src_w,src_h) alongside --box-log", nullptr,
                              +[]( Config& c, const char* ) { return set_flag( c.box_log_ts ); } } },
        { "--cal",          { true, "calibration frames 1..10000", "1..10000",
                              +[]( Config& c, const char* v ) { return set_int( v, 1, 10000, c.cal.frames ); } } },
        { "--cal-dir",      { true, "directory for the --cal series and --dump-cal (default: dataset/, build/)", "non-empty path",
                              &apply_cal_dir } },
        { "--cal-interval", { true, "calibration sampling stride 1..10000", "1..10000",
                              +[]( Config& c, const char* v ) { return set_int( v, 1, 10000, c.cal.interval ); } } },
        { "--conf",         { true, "confidence threshold 0.0..1.0", "0.0..1.0",
                              +[]( Config& c, const char* v ) { return set_float_01( v, c.infer.conf_thr ); } } },
        { "--config",       { true, "INI config file (key = value); applied BEFORE the CLI options", nullptr, &apply_config } },
        { "--core",         { true, "NPU cores: 1/2/4 = core 0/1/2, 3 (0+1), 7 (0+1+2); ignored with --pool > 1", "1|2|3|4|7",
                              &apply_core } },
        { "--cpu-draw",     { false, "draw boxes on CPU (A/B vs GPU drawer)", nullptr,
                              +[]( Config& c, const char* ) { return set_flag( c.stream.cpu_draw ); } } },
        { "--device",       { true, "camera device path (repeatable; default /dev/video20)", "/dev/videoN", &apply_device } },
        { "--dump-cal",     { false, "dump one model-input frame to build/cal.ppm (or <cal-dir>/cal.ppm)", nullptr,
                              +[]( Config& c, const char* ) { return set_flag( c.cal.dump_one ); } } },
        { "--frames",       { true, "stop after N frames (>= 1; default: run until Ctrl-C)", ">= 1",
                              +[]( Config& c, const char* v ) { return set_int( v, 1, INT_MAX, c.frames ); } } },
        { "--iou",          { true, "NMS IoU threshold 0.0..1.0", "0.0..1.0",
                              +[]( Config& c, const char* v ) { return set_float_01( v, c.infer.iou_thr ); } } },
        { "--label-lang",   { true, "callout label language (en|ru; default en)", "en|ru",
                              &apply_label_lang } },
        { "--label-scale",  { true, "callout text size 1..4, 11 px steps on the output tile (default 1)", "1..4",
                              +[]( Config& c, const char* v ) { return set_int( v, 1, 4, c.stream.label_scale ); } } },
        { "--log-level",    { true, "diagnostic verbosity: debug|info|warn|error|off (default info)",
                              "debug|info|warn|error|off", &apply_log_level } },
        { "--model",        { true, "RKNN model path", nullptr,
                              +[]( Config& c, const char* v ) { return set_str( v, c.infer.model ); } } },
        { "--net",          { false, "network preview (raw rgb24 or --net-h264)", nullptr,
                              +[]( Config& c, const char* ) { return set_flag( c.stream.enabled ); } } },
        { "--net-bitrate",  { true, "preview bitrate 1000..100000 kbps", "1000..100000 kbps",
                              +[]( Config& c, const char* v ) { return set_int( v, 1000, 100000, c.stream.bitrate_kbps ); } } },
        { "--net-fps",      { true, "preview stream fps 1..120, 0 = follow the source (VFR pts from publish times)", "0..120",
                              +[]( Config& c, const char* v ) { return set_int( v, 0, 120, c.stream.fps ); } } },
        { "--net-gop",      { true, "H.264 GOP size 1..300 frames, 0 = auto 1s (default 0)", "0..300",
                              +[]( Config& c, const char* v ) { return set_int( v, 0, 300, c.stream.gop ); } } },
        { "--net-h264",     { false, "H.264/MPEG-TS preview instead of raw rgb24", nullptr,
                              +[]( Config& c, const char* ) { return set_flag( c.stream.h264 ); } } },
        { "--net-host",     { true, "optional UDP destination (h264 push); unset = TCP pull", nullptr,
                              +[]( Config& c, const char* v ) { return set_str( v, c.stream.host ); } } },
        { "--net-port",     { true, "preview port 1..65535", "1..65535",
                              +[]( Config& c, const char* v ) { return set_int( v, 1, 65535, c.stream.port ); } } },
        { "--net-src",      { true, "network pull source: http:// MJPEG or rtsp:// H.264 (repeatable)",
                              "http://host:port/path or rtsp://host[:port]/path", &apply_net_src } },
        { "--pool",         { true, "NPU context pool: 0|1 = single context, 2 = cores 0+1 (core 2 free), 3 = cores 0+1+2", "0|1|2|3",
                              &apply_pool } },
        { "--rtsp-jitter-ms", { true, "rtsp:// jitter buffer, 0..500 ms; auto 150 ms when rtsp:// is configured, pass 0 to disable",
                              "0..500", &apply_rtsp_jitter_ms } },
        { "--rtsp-transport", { true, "RTP transport of the rtsp:// sources: auto (udp, then tcp) | tcp | udp (default tcp)",
                              "auto|tcp|udp", &apply_rtsp_transport } },
        { "--src-rot",      { true, "override auto rotation for preceding source via RGA: 0|90|180|270 degrees",
                              "0|90|180|270", &apply_src_rot } },
    } };
}  // namespace

OptionRegistry::OptionRegistry( const Log& log ) : log_( log ) {}

const OptionRegistry::Entry* OptionRegistry::find( std::string_view name ) const
{
    // view compare, not strcmp: a string_view is not NUL-terminated
    // in general; the table names are literals, so == is exact.
    const auto* const it = std::find_if( kOptions.cbegin(), kOptions.cend(),
                                         [name]( const Entry& e ) { return e.name == name; } );
    return it != kOptions.cend() ? &*it : nullptr;
}

bool OptionRegistry::apply( const Entry& e, Config& cfg, const char* val ) const
{
    if ( e.opt.apply( cfg, val ) )
        return true;
    int deg = -1;
    if ( std::strcmp( e.name, "--src-rot" ) == 0 && cfg.sources.empty() && parse_src_rot( val, deg ) )
    {
        log_.error() << "--src-rot requires a preceding --device or --net-src (or --config source)\n";
        return false;
    }
    Log::Line line = log_.error();
    line << "invalid value for " << e.name << ": '" << ( val ? val : "" ) << '\'';
    if ( e.opt.expected )
        line << " (expected " << e.opt.expected << ')';
    line << '\n';
    return false;
}

void OptionRegistry::print_usage( std::ostream& os ) const
{
    os << "usage: light_ai [options]\noptions:\n";
    for ( const auto& e : kOptions )
    {
        const Option& o = e.opt;
        os << "  " << e.name << ( o.needs_value ? " <value>" : "" ) << " - " << o.desc << '\n';
    }
}
