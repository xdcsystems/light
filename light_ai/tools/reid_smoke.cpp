// tools/reid_smoke.cpp -- a 5-second on-board hardware smoke of the Re-ID input path:
// RGA crop_resize -> DMA sync -> RknnEngine on one input slot, on the real NPU + RGA.
//
// Two synthetic 640x640 RGB888 frames (A, B) with maximally different, vertically asymmetric halves (split at
// y = 256, the middle of the crop ROI y in [128, 384)) are cropped into the SAME input slot 0 of the Re-ID engine in
// the order A1 -> B1 -> A2 -> B2. Each run yields an L2-normalized embedding. The gate:
//   - sim(A1, A2) > 0.99 and sim(B1, B2) > 0.99: the slot is deterministic after another pattern overwrote it
//     (a stale CPU cache line or a lost DMA sync is meant to break it);
//   - sim(A1, B1) < 0.70 and sim(A2, B2) < 0.70: no collapse of different inputs to one embedding (the field symptom
//     of a stale input or a wrong tensor stride was cos 0.96-0.988);
//   - every element is finite and the pre-normalization norm is > 1e-3 (NaN / Inf / all-zero output).
// One result line goes to stdout, diagnostics (Log, Warn and above) to stderr.
// Exit codes: 0 PASS, 1 FAIL, 2 bad command line, 3 startup failure (model, engine, core mask, DMA heap).
//
// Never run it while light_ai or a light_ai*.service runs: both would submit to NPU core 2 (rknpu v0.9.8 Oops).
// Board only (RKNN + RGA); the gate builds it with -Werror but neither runs nor tidies it. Disposable probe: tools/
// is exempt from the statics rule and owns its std::cout.
//
// Build and run (from light_ai/): ./scripts/build.sh, then
//   ./build/reid_smoke [--model <path>] [--core <rknn core mask>]
// (default: ./misc/osnet_x1_0_msmt17_bnneck_fused.rknn, core 4 = RKNN_NPU_CORE_2).

#include <sys/mman.h>
#include <unistd.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <rknn_api.h>

#include "core/fp16.hpp"
#include "core/frame_view.hpp"
#include "core/geometry.hpp"
#include "core/log.hpp"
#include "core/non_copyable.hpp"
#include "core/rga_limits.hpp"
#include "core/status.hpp"
#include "media/dma_heap.hpp"
#include "media/dma_sync.hpp"
#include "media/rga_resizer.hpp"
#include "npu/rknn_engine.hpp"

namespace
{
    constexpr int kSrcSide = 640;
    constexpr size_t kSrcBytes = static_cast<size_t>( kSrcSide ) * kSrcSide * 3U;
    constexpr int kSplitY = 256;
    constexpr float kSameMin = 0.99f;
    constexpr float kDiffMax = 0.70f;
    constexpr float kNormMin = 1e-3f;
    constexpr const char* kHeap = "/dev/dma_heap/system-dma32";
    constexpr const char* kDefaultModel = "./misc/osnet_x1_0_msmt17_bnneck_fused.rknn";

    // A dma-buf fd with its CPU mapping.
    struct DmaBuf : private NonCopyable<DmaBuf>
    {
        int fd = -1;
        uint8_t* ptr = nullptr;
        size_t bytes = 0;

        DmaBuf() = default;
        ~DmaBuf()
        {
            if ( ptr != nullptr )
                ::munmap( ptr, bytes );
            if ( fd >= 0 )
                ::close( fd );
        }

        bool alloc( size_t n )
        {
            fd = dma::alloc_dma_heap_fd( kHeap, n );
            if ( fd < 0 )
                return false;
            void* m = ::mmap( nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0 );
            if ( m == MAP_FAILED )
                return false;
            ptr = static_cast<uint8_t*>( m );
            bytes = n;
            return true;
        }
    };

    void put( uint8_t* px, int r, int g, int b ) noexcept
    {
        px[0] = static_cast<uint8_t>( r );
        px[1] = static_cast<uint8_t>( g );
        px[2] = static_cast<uint8_t>( b );
    }

    // Pattern A: top = dark blue with vertical white stripes, bottom = bright red with a diagonal gradient.
    void pixel_a( uint8_t* px, int x, int y ) noexcept
    {
        if ( y < kSplitY )
        {
            const bool stripe = ( ( x / 8 ) & 1 ) != 0;
            put( px, stripe ? 255 : 0, stripe ? 255 : 0, stripe ? 255 : 90 );
            return;
        }
        const int g = ( ( x + y ) % 256 ) / 2;
        put( px, 255, g, g );
    }

    // Pattern B: top = green / black 16x16 checkerboard, bottom = horizontal yellow / purple stripes.
    void pixel_b( uint8_t* px, int x, int y ) noexcept
    {
        if ( y < kSplitY )
        {
            const bool cell = ( ( ( x / 16 ) + ( y / 16 ) ) & 1 ) != 0;
            put( px, 0, cell ? 255 : 0, 0 );
            return;
        }
        const bool band = ( ( y / 8 ) & 1 ) != 0;
        if ( band )
            put( px, 255, 255, 0 );
        else
            put( px, 128, 0, 128 );
    }

    void fill_pattern( uint8_t* base, bool pattern_a ) noexcept
    {
        for ( int y = 0; y < kSrcSide; ++y )
            for ( int x = 0; x < kSrcSide; ++x )
            {
                uint8_t* px = base + ( static_cast<size_t>( y ) * kSrcSide + x ) * 3U;
                if ( pattern_a )
                    pixel_a( px, x, y );
                else
                    pixel_b( px, x, y );
            }
    }

    struct Args
    {
        std::string model = kDefaultModel;
        unsigned core = RKNN_NPU_CORE_2;
    };

    bool parse_core( const char* s, unsigned& out ) noexcept
    {
        char* end = nullptr;
        const unsigned long v = std::strtoul( s, &end, 0 );
        if ( end == s || *end != '\0' || v > 7UL )
            return false;
        out = static_cast<unsigned>( v );
        return true;
    }

    // false = bad command line.
    bool parse_args( int argc, char** argv, Args& a )
    {
        for ( int i = 1; i < argc; ++i )
        {
            const std::string key = argv[i];
            if ( i + 1 >= argc )
                return false;
            const char* val = argv[++i];
            if ( key == "--model" )
                a.model = val;
            else if ( key == "--core" )
            {
                if ( !parse_core( val, a.core ) )
                    return false;
            }
            else
                return false;
        }
        return true;
    }

    int fail_line( const std::string& why )
    {
        std::cout << "reid_smoke: FAIL: " << why << '\n';
        return 1;
    }

    // The engine's output 0 as L2-normalized floats; an empty string on success, else the reason.
    std::string read_embedding( const RknnEngine& eng, std::vector<float>& emb, float& pre_norm )
    {
        const rknn_tensor_attr& attr = eng.output_attrs()[0];
        const int8_t* raw = eng.output_data( 0 );
        if ( raw == nullptr )
            return "no output buffer";
        const size_t dim = attr.n_elems;
        emb.assign( dim, 0.0f );
        for ( size_t i = 0; i < dim; ++i )
        {
            switch ( attr.type )
            {
                case RKNN_TENSOR_FLOAT16: {
                    uint16_t h = 0;
                    std::memcpy( &h, raw + i * sizeof( h ), sizeof( h ) );
                    emb[i] = fp16_to_float( h );
                    break;
                }
                case RKNN_TENSOR_FLOAT32:
                    std::memcpy( &emb[i], raw + i * sizeof( float ), sizeof( float ) );
                    break;
                case RKNN_TENSOR_INT8:
                    emb[i] = static_cast<float>( static_cast<int>( raw[i] ) - attr.zp ) * attr.scale;
                    break;
                case RKNN_TENSOR_UINT8:
                    emb[i] = static_cast<float>( static_cast<int>( static_cast<uint8_t>( raw[i] ) ) - attr.zp ) * attr.scale;
                    break;
                default:
                    return "unsupported output tensor type";
            }
            if ( !std::isfinite( emb[i] ) )
                return "non-finite embedding element " + std::to_string( i );
        }
        double sq = 0.0;
        for ( const float v : emb )
            sq += static_cast<double>( v ) * v;
        pre_norm = static_cast<float>( std::sqrt( sq ) );
        if ( !( pre_norm > kNormMin ) )
            return "embedding norm too small";
        for ( float& v : emb )
            v /= pre_norm;
        return {};
    }

    float dot( const std::vector<float>& a, const std::vector<float>& b ) noexcept
    {
        double s = 0.0;
        for ( size_t i = 0; i < a.size() && i < b.size(); ++i )
            s += static_cast<double>( a[i] ) * b[i];
        return static_cast<float>( s );
    }

    // One crop of `src` into input slot 0 and one inference; an empty string on success, else the reason.
    std::string run_once( RknnEngine& eng, const RgaResizer& rga, const RgaResizer::CropImage& src,
                          const RgaResizer::CropImage& dst, std::vector<float>& emb, float& pre_norm )
    {
        const Status crop = rga.crop_resize( src, LbGeom { /*left=*/160, /*w=*/128, /*top=*/128, /*h=*/256 }, dst,
                                             RgaResizer::AuxImage {} );
        if ( !crop.ok() )
            return std::string( "crop_resize: " ) + crop.what();
        eng.sync_input_from_device( 0 );
        const Status bind = eng.bind_input_slot( 0 );
        if ( !bind.ok() )
            return std::string( "bind_input_slot: " ) + bind.what();
        const Status run = eng.run();
        if ( !run.ok() )
            return std::string( "run: " ) + run.what();
        const Status sync_st = eng.sync_output( 0 );
        if ( !sync_st.ok() )
            return std::string( "sync_output: " ) + sync_st.what();
        return read_embedding( eng, emb, pre_norm );
    }

    struct Embeddings
    {
        std::vector<float> a1, b1, a2, b2;
        float norm_a = 0.0f;
        float norm_b = 0.0f;
    };

    // Sets up both frames and runs A1 -> B1 -> A2 -> B2 on slot 0. Throws std::runtime_error on startup failure;
    // returns the reason of a run failure (empty = ok).
    std::string run_all( const Args& args, const Log& log, Embeddings& e )
    {
        RknnEngine eng( args.model.c_str(), log );
        const Status io = eng.setup_io( true, 4 );
        if ( !io.ok() )
            throw std::runtime_error( std::string( "setup_io: " ) + io.what() );
        const Status mask = eng.set_core_mask( args.core );
        if ( !mask.ok() )
            throw std::runtime_error( std::string( "set_core_mask: " ) + mask.what() );
        if ( eng.output_attrs().size() != 1 || eng.output_attrs()[0].n_elems == 0 )
            throw std::runtime_error( "unsupported output tensor count or dimension" );
        const RgaResizer rga( log );

        DmaBuf frame_a;
        DmaBuf frame_b;
        if ( !frame_a.alloc( kSrcBytes ) || !frame_b.alloc( kSrcBytes ) )
            throw std::runtime_error( std::string( "cannot allocate DMA buffers from " ) + kHeap );
        {
            const dma::DmaSync sync( frame_a.fd, true );
            fill_pattern( frame_a.ptr, true );
            dma::cache_clean( frame_a.ptr, frame_a.bytes );
        }
        {
            const dma::DmaSync sync( frame_b.fd, true );
            fill_pattern( frame_b.ptr, false );
            dma::cache_clean( frame_b.ptr, frame_b.bytes );
        }

        const RgaResizer::CropImage src_a { frame_a.fd, kSrcSide, kSrcSide, kSrcSide, true };
        const RgaResizer::CropImage src_b { frame_b.fd, kSrcSide, kSrcSide, kSrcSide, true };
        const TensorRef t = eng.input_tensor( 0 );
        const RgaResizer::CropImage dst_slot0 { t.fd, eng.input_width(), eng.input_height(),
                                                rga_limits::rgb888_stride_px( t.stride_bytes, eng.input_width() ), t.dma32 };

        float n = 0.0f;
        std::string why = run_once( eng, rga, src_a, dst_slot0, e.a1, n );
        e.norm_a = n;
        if ( why.empty() )
            why = run_once( eng, rga, src_b, dst_slot0, e.b1, e.norm_b );
        if ( why.empty() )
            why = run_once( eng, rga, src_a, dst_slot0, e.a2, n );
        if ( why.empty() )
            why = run_once( eng, rga, src_b, dst_slot0, e.b2, n );
        return why;
    }
}  // namespace

int main( int argc, char** argv )
{
    Args args;
    if ( !parse_args( argc, argv, args ) )
    {
        std::cerr << "usage: reid_smoke [--model <path>] [--core <rknn core mask 0..7>]\n";
        return 2;
    }

    const Log log( std::cerr, std::cerr, Log::Level::Warn );
    Embeddings e;
    std::string why;
    try
    {
        why = run_all( args, log, e );
    }
    catch ( const std::exception& ex )
    {
        std::cerr << "reid_smoke: startup failed: " << ex.what() << '\n';
        return 3;
    }
    if ( !why.empty() )
        return fail_line( why );

    const float sim_aa = dot( e.a1, e.a2 );
    const float sim_bb = dot( e.b1, e.b2 );
    const float sim_ab1 = dot( e.a1, e.b1 );
    const float sim_ab2 = dot( e.a2, e.b2 );
    const bool pass = sim_aa > kSameMin && sim_bb > kSameMin && sim_ab1 < kDiffMax && sim_ab2 < kDiffMax;

    std::cout << "reid_smoke: model=" << args.model << " core=" << args.core << " dim=" << e.a1.size() << std::fixed
              << std::setprecision( 4 ) << " norm_a=" << e.norm_a << " norm_b=" << e.norm_b << " sim_aa=" << sim_aa
              << " sim_bb=" << sim_bb << " sim_ab1=" << sim_ab1 << " sim_ab2=" << sim_ab2 << ' '
              << ( pass ? "PASS" : "FAIL" ) << '\n';
    return pass ? 0 : 1;
}
