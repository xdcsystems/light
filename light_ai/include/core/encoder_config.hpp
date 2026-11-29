// EncoderConfig + StreamLayout: everything NetEncoder needs to know before
// it opens the codec, as one named object instead of an 8-parameter ctor
// (five ints in a row: fps and port could be swapped without a compiler error).
//
// StreamLayout is the stream geometry, pure integer math (host-tested):
//   single view (nsrc 1): the stream is the visible letterbox band of the
//     tensor at its native size, the width 16-aligned and height 2-aligned;
//   multi-view (nsrc 2..4): one tile_w x tile_h cell per source, 4:3 of the
//     model input, in a Side-by-Side (2x1) or Grid (2x2) canvas.
// SDK-free: the RGA calls take these numbers, nothing here knows RGA.

#pragma once

#include <cstdint>
#include <string>

#include "core/geometry.hpp"

struct StreamLayout
{
    enum
    {
        kMaxTiles = 4  // 2x2 grid max: the canvas and the per-tile bands are sized for 4
    };

public:
    int w = 0;  // stream (encoder) size
    int h = 0;
    int tile_w = 0;  // one cell; single view: the band, width 16-aligned and height 2-aligned
    int tile_h = 0;
    int nsrc = 1;     // tiles in the canvas, 1..kMaxTiles
    int vstride = 0;  // NV12 vertical stride: h 64-aligned (matches MPP prep_cfg ver_stride)
    LbGeom band {};   // visible letterbox band of the tensor, clamped into it
};

// Initial letterbox band for StreamLayout before the first frame arrives:
// uses the real source aspect (src_w x src_h) when live, or falls back to
// 4:3 for multi-view (nsrc > 1), offline startup (src_w <= 0 || src_h <= 0),
// or portrait sources with AutoOrient enabled (rot_auto && src_h > src_w),
// where AutoOrient may rotate the frame to landscape after stream setup.
// A degenerate source aspect whose band has a side under the RGA3 minimum
// (rga_limits::kMinPx) also falls back to 4:3.
LbGeom initial_enc_band( int src_w, int src_h, int model_w, int model_h, bool rot_auto = false ) noexcept;

// nsrc <= 1: single view; nsrc > kMaxTiles is clamped to kMaxTiles
// (the caller logs the clamp).
StreamLayout make_stream_layout( int model_w, int model_h, const LbGeom& band, int nsrc );

// Cell s of the 2x1 / 2x2 grid, in stream pixels.
LbGeom cell_rect( const StreamLayout& layout, int s );

// Where one source frame goes: the tensor crop and the canvas rectangle,
// both even-aligned for NV12 (the former prep_frame math).
struct TilePlacement
{
    int cell = 0;  // grid cell (0 in single view; an out-of-range src_idx falls back to 0)
    LbGeom src {};  // crop of the tensor
    LbGeom dst {};  // rectangle in the stream frame / composite canvas
};

// band: the frame's letterbox band in the tensor; w or h == 0 -> layout.band.
// The band is scaled into its cell with band_geom() unless it already fits exactly.
TilePlacement place_tile( const StreamLayout& layout, const LbGeom& band, int src_idx );

// Scene -> overlay target projection for one frame:
//   tiled == true  (H.264 stream): tp.dst inside the StreamLayout canvas (1:1 stream px);
//   tiled == false (raw NUT preview): frame_lb inside the NPU tensor (1:1 tensor px).
struct OverlayTarget
{
    LbGeom band {};
    float sx = 0.0f;
    float sy = 0.0f;
};

OverlayTarget make_overlay_target( const StreamLayout& layout,
                                   bool tiled,
                                   const LbGeom& frame_lb,
                                   int src_idx,
                                   int src_w,
                                   int src_h ) noexcept;

// The NO SIGNAL mask of an idle publish: tile s is absent when absent[s] is
// set; absent == nullptr or s >= nabs counts as absent too.
bool tile_absent( const bool* absent, int nabs, int s );

struct EncoderConfig
{
    bool vfr() const { return fps <= 0; }  // --net-fps 0: follow the source, pts from publish times
    // Rate-control fps: VFR still needs a number (0/1 reaches MPP as the auto marker and the
    // CBR per-frame budget collapses): nominal 30, the multi-view pacing cap (h264_rkmpp CBR budgets
    // bit_rate / 30 per frame, so output scales with the paced rate, e.g. ~2/3 of bit_rate at 20 fps).
    int nominal_fps() const { return vfr() ? 30 : fps; }
    // GOP size in frames: gop_override > 0 uses the configured value; 0 = auto 1 s.
    int gop() const { return gop_override > 0 ? gop_override : ( vfr() ? nominal_fps() : fps ); }
    // The bitrate the encoder and the stream header use: bitrate_kbps <= 0
    // (not validated by the caller) falls back to 12000 kbps, never 0 to MPP.
    int kbps() const { return bitrate_kbps > 0 ? bitrate_kbps : 12000; }
    int64_t bit_rate() const { return static_cast<int64_t>( kbps() ) * 1000; }  // bits/s

public:
    StreamLayout layout {};
    int model_w = 0;  // NPU tensor geometry (RGB888)
    int model_h = 0;
    int model_stride_px = 0;  // tensor row stride in pixels (TensorRef::stride_bytes / 3); 0 = model_w
    int fps = 25;            // stream fps; <= 0 = VFR
    int port = 1234;         // TCP pull listen port / UDP destination port
    std::string host;        // UDP push destination; empty = TCP pull
    int bitrate_kbps = 12000;  // as configured; read it through kbps() / bit_rate()
    int gop_override = 0;      // --net-gop: 0 = auto (1 s at nominal/configured fps)
};
