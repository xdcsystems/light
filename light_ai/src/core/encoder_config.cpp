#include <algorithm>

#include "core/encoder_config.hpp"
#include "core/rga_limits.hpp"

namespace
{
    int align2( int v )
    {
        return std::max( 2, ( v + 1 ) & ~1 );
    }

    int align16( int v )
    {
        return ( v + 15 ) & ~15;
    }

    int align64( int v )
    {
        return ( v + 63 ) & ~63;
    }
}  // namespace

LbGeom initial_enc_band( int src_w, int src_h, int model_w, int model_h, bool rot_auto ) noexcept
{
    if ( src_w > 0 && src_h > 0 && !( rot_auto && src_h > src_w ) )
    {
        // An extreme source aspect leaves a band side under the RGA3 minimum (or 0).
        const LbGeom g = band_geom( src_w, src_h, model_w, model_h );
        if ( rga_limits::rga3_size_ok( g.w, g.h ) )
            return g;
    }
    return band_geom( model_w, model_h * 3 / 4, model_w, model_h );
}

StreamLayout make_stream_layout( int model_w, int model_h, const LbGeom& band, int nsrc )
{
    StreamLayout l;
    l.nsrc = nsrc > 1 ? std::min( nsrc, static_cast<int>( StreamLayout::kMaxTiles ) ) : 1;
    // Single view: the band at its native size (width 16-aligned, height
    // 2-aligned >= 2 for NV12/h264_rkmpp); multi-view: a 4:3 cell of the model input.
    l.tile_w = l.nsrc > 1 ? align16( model_w ) : align16( band.w );
    l.tile_h = l.nsrc > 1 ? align16( model_h * 3 / 4 ) : align2( band.h );
    l.w = l.nsrc > 1 ? l.tile_w * 2 : l.tile_w;
    l.h = l.nsrc > 2 ? l.tile_h * 2 : l.tile_h;
    l.vstride = align64( l.h );
    l.band.left = std::max( band.left, 0 );
    l.band.w = std::min( band.w, model_w );
    l.band.top = std::max( band.top, 0 );
    l.band.h = std::min( band.h, model_h );
    return l;
}

LbGeom cell_rect( const StreamLayout& layout, int s )
{
    return LbGeom { ( s % 2 ) * layout.tile_w, layout.tile_w, ( s / 2 ) * layout.tile_h, layout.tile_h };
}

TilePlacement place_tile( const StreamLayout& layout, const LbGeom& band, int src_idx )
{
    TilePlacement p;
    const bool multi = layout.nsrc > 1;
    p.cell = ( multi && src_idx >= 0 && src_idx < layout.nsrc ) ? src_idx : 0;
    const LbGeom src = ( band.w > 0 && band.h > 0 ) ? band : layout.band;
    const int tw = multi ? layout.tile_w : layout.band.w;
    const int th = multi ? layout.tile_h : layout.band.h;
    LbGeom dst = ( src.w == tw && src.h == th ) ? LbGeom { 0, tw, 0, th } : band_geom( src.w, src.h, tw, th );
    dst.left = ( ( p.cell % 2 ) * layout.tile_w + dst.left ) & ~1;
    dst.top = ( ( p.cell / 2 ) * layout.tile_h + dst.top ) & ~1;
    dst.w &= ~1;
    dst.h &= ~1;
    p.src = LbGeom { src.left & ~1, src.w & ~1, src.top & ~1, src.h & ~1 };
    p.dst = dst;
    return p;
}

OverlayTarget make_overlay_target( const StreamLayout& layout,
                                   bool tiled,
                                   const LbGeom& frame_lb,
                                   int src_idx,
                                   int src_w,
                                   int src_h ) noexcept
{
    OverlayTarget out {};
    out.band = tiled ? place_tile( layout, frame_lb, src_idx ).dst : frame_lb;
    if ( src_w > 0 && src_h > 0 )
    {
        out.sx = static_cast<float>( out.band.w ) / static_cast<float>( src_w );
        out.sy = static_cast<float>( out.band.h ) / static_cast<float>( src_h );
    }
    return out;
}

bool tile_absent( const bool* absent, int nabs, int s )
{
    return absent == nullptr || s >= nabs || absent[s];
}
