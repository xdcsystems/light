// Zero-heap POD telemetry windows for 5-second live-stream [perf] summaries
// (--net active only). SDK/GL/OS-free.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// The latency samples of one window, ms: sum, maximum and count.
struct LatencyStat
{
    void add( double ms ) noexcept
    {
        sum += ms;
        max = std::max( max, ms );
        ++cnt;
    }

    // 0.0 for a window without samples.
    double avg() const noexcept { return cnt > 0 ? sum / static_cast<double>( cnt ) : 0.0; }

    void merge( const LatencyStat& o ) noexcept
    {
        sum += o.sum;
        max = std::max( max, o.max );
        cnt += o.cnt;
    }

public:
    double sum = 0.0;
    double max = 0.0;
    uint32_t cnt = 0;
};

// A canvas cell whose picture is older than this has no part in the skew of the composite.
constexpr int64_t kTileSkewStaleUs = 2000000;

// The capture-time spread of a composite canvas, ms: newest - oldest of the cells with a capture time (>= 0)
// that is neither ahead of now_us nor older than kTileSkewStaleUs. false (out_ms untouched): fewer than two.
template <size_t N>
bool tile_skew_ms( const std::array<int64_t, N>& cap_us, int64_t now_us, double& out_ms ) noexcept
{
    int64_t lo = 0;
    int64_t hi = 0;
    int fresh = 0;
    for ( const int64_t cap : cap_us )
    {
        if ( cap < 0 || cap > now_us || now_us - cap > kTileSkewStaleUs )
            continue;
        lo = fresh == 0 ? cap : std::min( lo, cap );
        hi = fresh == 0 ? cap : std::max( hi, cap );
        ++fresh;
    }
    if ( fresh < 2 )
        return false;
    out_ms = static_cast<double>( hi - lo ) / 1000.0;
    return true;
}

struct SourcePerfWindow
{
    void reset() noexcept { *this = SourcePerfWindow {}; }

public:
    double max_dq_gap_ms = 0.0;
    double dec_ms_max = 0.0;
    double orient_probe_ms_max = 0.0;
    uint32_t eagain_cnt = 0;
    uint32_t orient_probe_cnt = 0;
    uint32_t skip_parts_cnt = 0;
    uint32_t frames = 0;
    LatencyStat pub {};  // dequeue -> publish
};

struct EncPerfWindow
{
    // Buckets: <10, 10-30, 30-50, 50-100, 100-250, >=250 ms.
    void add_dt_enc( double ms ) noexcept
    {
        max_dt_enc_ms = std::max( max_dt_enc_ms, ms );
        constexpr std::array<double, 5> edges { 10.0, 30.0, 50.0, 100.0, 250.0 };
        size_t idx = 0;  // the edges ms is not below (NaN is below none: the last bucket)
        for ( const double edge : edges )
            idx += static_cast<size_t>( !( ms < edge ) );
        ++dt_enc_hist[idx];
    }

    void merge( const EncPerfWindow& o ) noexcept
    {
        enc_admit += o.enc_admit;
        enc_skip += o.enc_skip;
        idle_admit += o.idle_admit;
        idle_skip += o.idle_skip;
        for ( size_t i = 0; i < dt_enc_hist.size(); ++i )
            dt_enc_hist[i] += o.dt_enc_hist[i];
        max_dt_enc_ms = std::max( max_dt_enc_ms, o.max_dt_enc_ms );
        h264_ms_max = std::max( h264_ms_max, o.h264_ms_max );
        compose_ms_max = std::max( compose_ms_max, o.compose_ms_max );
        eagain_cnt += o.eagain_cnt;
        pts_clamp_cnt += o.pts_clamp_cnt;
        q_flush_cnt += o.q_flush_cnt;
        lat.merge( o.lat );
        dirty_lat.merge( o.dirty_lat );
        aoi.merge( o.aoi );
        skew.merge( o.skew );
        pacer_step.merge( o.pacer_step );
    }

    // Age of image of one encode; no sample without a capture time or for one ahead of now_us.
    void add_aoi( int64_t now_us, int64_t cap_us ) noexcept
    {
        if ( cap_us >= 0 && now_us >= cap_us )
            aoi.add( static_cast<double>( now_us - cap_us ) / 1000.0 );
    }

    // The pacing step of one live encode; no sample for an unpaced one (step_us 0).
    void add_pacer_step( int64_t step_us ) noexcept
    {
        if ( step_us > 0 )
            pacer_step.add( static_cast<double>( step_us ) / 1000.0 );
    }

    void reset() noexcept { *this = EncPerfWindow {}; }

public:
    uint32_t enc_admit = 0;
    uint32_t enc_skip = 0;
    uint32_t idle_admit = 0;
    uint32_t idle_skip = 0;
    std::array<uint32_t, 6> dt_enc_hist {};
    double max_dt_enc_ms = 0.0;
    double h264_ms_max = 0.0;
    double compose_ms_max = 0.0;
    uint32_t eagain_cnt = 0;
    uint32_t pts_clamp_cnt = 0;
    uint32_t q_flush_cnt = 0;
    LatencyStat lat {};         // dequeue -> encode entry (publish)
    LatencyStat dirty_lat {};   // dequeue -> encode entry (flush_dirty)
    LatencyStat aoi {};         // capture -> encode entry (publish and flush_dirty)
    LatencyStat skew {};        // multi-view: capture spread of the encoded canvas (tile_skew_ms)
    LatencyStat pacer_step {};  // active pacing step (ms) on paced encodes
};

struct OverlayPerfWindow
{
    void merge( const OverlayPerfWindow& o ) noexcept
    {
        gpu_draw_ms_max = std::max( gpu_draw_ms_max, o.gpu_draw_ms_max );
        sync_cpu_ms_max = std::max( sync_cpu_ms_max, o.sync_cpu_ms_max );
        fence_tmo_cnt += o.fence_tmo_cnt;
    }

    void reset() noexcept { *this = OverlayPerfWindow {}; }

public:
    double gpu_draw_ms_max = 0.0;
    double sync_cpu_ms_max = 0.0;
    uint32_t fence_tmo_cnt = 0;
};

struct MuxPerfWindow
{
    // Buckets: <=5, 5-20, 20-100, >100 ms.
    void add_mux_write( double ms ) noexcept
    {
        constexpr std::array<double, 3> edges { 5.0, 20.0, 100.0 };
        size_t idx = 0;  // the edges ms is above (NaN is at none: the last bucket)
        for ( const double edge : edges )
            idx += static_cast<size_t>( !( ms <= edge ) );
        ++mux_write_hist[idx];
    }

    void reset() noexcept { *this = MuxPerfWindow {}; }

public:
    double pop_wait_ms_max = 0.0;
    std::array<uint32_t, 4> mux_write_hist {};
    uint32_t wait_writable_cnt = 0;
    uint32_t pkt_q_max_depth = 0;
    uint32_t pkts = 0;
};

struct ReidPerfWindow
{
    void merge( const ReidPerfWindow& o ) noexcept
    {
        crops += o.crops;
        drops += o.drops;
        matches += o.matches;
        ms_max = std::max( ms_max, o.ms_max );
    }

    void reset() noexcept { *this = ReidPerfWindow {}; }

public:
    uint32_t crops = 0;
    uint32_t drops = 0;
    uint32_t matches = 0;
    double ms_max = 0.0;
};
