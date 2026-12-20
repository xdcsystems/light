// SPDX-License-Identifier: MIT
// src/media/mpp_clip_encoder.cpp
// Dedicated Rockchip MPP H.265/H.264 episodic clip encoder implementation.
#define MODULE_TAG "light_ai"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <sys/statvfs.h>
#include <type_traits>
#include <unistd.h>
#include <utility>

#if defined( LIGHT_AI_HAS_RKMPP )
#include <rockchip/mpp_log.h>
#include <rockchip/rk_venc_cfg.h>
#endif

#include "media/mpp_clip_encoder.hpp"
#if defined( LIGHT_AI_HAS_RKMPP )
#include "media/dma_sync.hpp"
#endif

namespace light_ai::media
{

namespace
{

constexpr int kMaxEintrRetries = 16;

bool is_clip_id_char( char ch ) noexcept
{
    const bool is_lower = ( ch >= 'a' && ch <= 'z' );
    const bool is_upper = ( ch >= 'A' && ch <= 'Z' );
    const bool is_digit = ( ch >= '0' && ch <= '9' );
    return is_lower || is_upper || is_digit || ch == '_' || ch == '-';
}

Status posix_query_free_bytes( const void* /*ctx*/, const char* dir_path, uint64_t& out_free_bytes ) noexcept
{
    if ( dir_path == nullptr || dir_path[0] == '\0' )
        return make_status( Errc::Invalid, "clip disk: empty directory path" );
    struct statvfs st {};
    if ( ::statvfs( dir_path, &st ) != 0 )
        return errno_status( Errc::Absent, "clip disk: statvfs failed", errno );
    const uint64_t block_size =
            ( st.f_frsize > 0U ) ? static_cast<uint64_t>( st.f_frsize ) : static_cast<uint64_t>( st.f_bsize );
    const uint64_t avail = static_cast<uint64_t>( st.f_bavail );
    if ( block_size > 0U && avail > std::numeric_limits<uint64_t>::max() / block_size )
    {
        out_free_bytes = std::numeric_limits<uint64_t>::max();
        return {};
    }
    out_free_bytes = avail * block_size;
    return {};
}

Status posix_open_file( const void* /*ctx*/, const char* file_path, int& out_fd ) noexcept
{
    if ( file_path == nullptr || file_path[0] == '\0' )
        return make_status( Errc::Invalid, "clip disk: empty file path" );
    const int fd = ::open( file_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644 );
    if ( fd < 0 )
    {
        const int err = errno;
        const Errc code = ( err == ENOSPC || err == EDQUOT ) ? Errc::NoMemory : Errc::Failed;
        return errno_status( code, "clip disk: open failed", err );
    }
    out_fd = fd;
    return {};
}

Status posix_write_all( const void* /*ctx*/, int fd, const uint8_t* data, size_t size ) noexcept
{
    if ( fd < 0 || ( size > 0U && data == nullptr ) )
        return make_status( Errc::Invalid, "clip disk: bad write args" );
    int eintr_count = 0;
    for ( size_t written = 0; written < size; )
    {
        const ssize_t rc = ::write( fd, data + written, size - written );
        if ( rc > 0 )
        {
            written += static_cast<size_t>( rc );
            continue;
        }
        const int err = ( rc == 0 ) ? EIO : errno;
        if ( rc < 0 && err == EINTR && eintr_count < kMaxEintrRetries )
        {
            ++eintr_count;
            continue;
        }
        const Errc code = ( err == ENOSPC || err == EDQUOT ) ? Errc::NoMemory : Errc::Lost;
        return errno_status( code, "clip disk: write failed", err );
    }
    return {};
}

Status posix_fsync_and_close( const void* /*ctx*/, int fd ) noexcept
{
    if ( fd < 0 )
        return {};
    const int sync_rc = ::fsync( fd );
    const int sync_err = ( sync_rc != 0 ) ? errno : 0;
    const int close_rc = ::close( fd );
    const int close_err = ( close_rc != 0 ) ? errno : 0;
    if ( sync_rc != 0 )
    {
        const Errc code = ( sync_err == ENOSPC || sync_err == EDQUOT ) ? Errc::NoMemory : Errc::Lost;
        return errno_status( code, "clip disk: fsync failed", sync_err );
    }
    if ( close_rc != 0 )
        return errno_status( Errc::Lost, "clip disk: close failed", close_err );
    return {};
}

void posix_unlink_file( const void* /*ctx*/, const char* file_path ) noexcept
{
    if ( file_path != nullptr && file_path[0] != '\0' )
        static_cast<void>( ::unlink( file_path ) );
}

#if defined( LIGHT_AI_HAS_RKMPP )

void release_rkmpp_state( RkmppClipBackendState& st ) noexcept
{
    if ( st.active_pkt != nullptr )
    {
        mpp_packet_deinit( &st.active_pkt );
        st.active_pkt = nullptr;
    }
    if ( st.ctx != nullptr )
    {
        mpp_destroy( st.ctx );
        st.ctx = nullptr;
        st.mpi = nullptr;
    }
    st.input_pool.release();
    st.pool_bytes = 0U;
    st.next_slot = 0U;
    st.open = false;
    st.eos_sent = false;
}

Status configure_rkmpp_enc_cfg( const RkmppClipBackendState& st, const ClipEncoderConfig& cfg ) noexcept
{
    MppEncCfg enc_cfg = nullptr;
    if ( const MPP_RET rc = mpp_enc_cfg_init( &enc_cfg ); rc != MPP_OK )
        return sdk_status( Errc::NoMemory, "mpp_enc_cfg_init failed", rc );
    if ( const MPP_RET rc = st.mpi->control( st.ctx, MPP_ENC_GET_CFG, enc_cfg ); rc != MPP_OK )
    {
        mpp_enc_cfg_deinit( enc_cfg );
        return sdk_status( Errc::Failed, "MPP_ENC_GET_CFG failed", rc );
    }
    const int eff_fps = cfg.effective_fps();
    const int eff_gop = cfg.effective_gop();
    const int64_t bps64 = static_cast<int64_t>( cfg.bitrate_kbps ) * 1000LL;
    const auto bps = static_cast<RK_S32>( bps64 );
    const auto bps_max = static_cast<RK_S32>( ( bps64 * 17LL ) / 16LL );
    const auto bps_min = static_cast<RK_S32>( ( bps64 * 15LL ) / 16LL );
    mpp_enc_cfg_set_s32( enc_cfg, "prep:width", cfg.width );
    mpp_enc_cfg_set_s32( enc_cfg, "prep:height", cfg.height );
    mpp_enc_cfg_set_s32( enc_cfg, "prep:hor_stride", static_cast<int>( cfg.hor_stride() ) );
    mpp_enc_cfg_set_s32( enc_cfg, "prep:ver_stride", static_cast<int>( cfg.ver_stride() ) );
    mpp_enc_cfg_set_s32( enc_cfg, "prep:format", MPP_FMT_YUV420SP );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:mode", MPP_ENC_RC_MODE_CBR );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:bps_target", bps );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:bps_max", bps_max );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:bps_min", bps_min );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:fps_in_flex", 0 );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:fps_in_num", eff_fps );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:fps_in_denorm", 1 );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:fps_out_flex", 0 );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:fps_out_num", eff_fps );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:fps_out_denorm", 1 );
    mpp_enc_cfg_set_s32( enc_cfg, "rc:gop", eff_gop );
    const MPP_RET set_rc = st.mpi->control( st.ctx, MPP_ENC_SET_CFG, enc_cfg );
    mpp_enc_cfg_deinit( enc_cfg );
    if ( set_rc != MPP_OK )
        return sdk_status( Errc::Failed, "MPP_ENC_SET_CFG failed", set_rc );
    MppEncHeaderMode hdr_mode = MPP_ENC_HEADER_MODE_EACH_IDR;
    if ( const MPP_RET rc = st.mpi->control( st.ctx, MPP_ENC_SET_HEADER_MODE, &hdr_mode ); rc != MPP_OK )
        return sdk_status( Errc::Failed, "MPP_ENC_SET_HEADER_MODE failed", rc );
    return {};
}

Status rkmpp_open_encoder( const void* ctx, const ClipEncoderConfig& cfg, uintptr_t& out_handle ) noexcept
{
    const auto* cstate = static_cast<const RkmppClipBackendState*>( ctx );
    if ( cstate == nullptr || cstate->self == nullptr )
        return make_status( Errc::Invalid, "rkmpp clip enc: missing backend state" );
    RkmppClipBackendState* const st = cstate->self;
    release_rkmpp_state( *st );
    mpp_set_log_level( MPP_LOG_WARN );
    if ( st->input_pool.group != nullptr && cfg.nv12_frame_bytes() > st->pool_bytes )
        return make_status( Errc::Invalid, "rkmpp clip enc: frame exceeds existing CMA pool size" );
    if ( const MPP_RET rc = mpp_create( &st->ctx, &st->mpi ); rc != MPP_OK )
    {
        release_rkmpp_state( *st );
        return sdk_status( Errc::Failed, "rkmpp clip enc: mpp_create failed", rc );
    }
    const MppCodingType coding = ( cfg.codec == ClipCodec::H265 ) ? MPP_VIDEO_CodingHEVC : MPP_VIDEO_CodingAVC;
    if ( const MPP_RET rc = mpp_init( st->ctx, MPP_CTX_ENC, coding ); rc != MPP_OK )
    {
        release_rkmpp_state( *st );
        return sdk_status( Errc::Failed, "rkmpp clip enc: mpp_init failed", rc );
    }
    RK_S64 timeout_ms = RkmppClipBackendState::kPollTimeoutMs;
    if ( const MPP_RET rc = st->mpi->control( st->ctx, MPP_SET_OUTPUT_TIMEOUT, &timeout_ms ); rc != MPP_OK )
    {
        release_rkmpp_state( *st );
        return sdk_status( Errc::Failed, "rkmpp clip enc: MPP_SET_OUTPUT_TIMEOUT failed", rc );
    }
    if ( const Status cfg_st = configure_rkmpp_enc_cfg( *st, cfg ); !cfg_st.ok() )
    {
        release_rkmpp_state( *st );
        return cfg_st;
    }
    st->cfg = cfg;
    st->open = true;
    st->eos_sent = false;
    out_handle = reinterpret_cast<uintptr_t>( st );
    return {};
}

Status rkmpp_pull_packet( RkmppClipBackendState& st, ClipEncodedPacket& out_pkt ) noexcept
{
    if ( st.active_pkt != nullptr )
    {
        mpp_packet_deinit( &st.active_pkt );
        st.active_pkt = nullptr;
    }
    MppPacket pkt = nullptr;
    const MPP_RET rc = st.mpi->encode_get_packet( st.ctx, &pkt );
    if ( rc == MPP_ERR_TIMEOUT || ( rc == MPP_OK && pkt == nullptr ) )
    {
        if ( pkt != nullptr )
            mpp_packet_deinit( &pkt );
        return make_status( Errc::Timeout, "rkmpp clip enc: packet timeout" );
    }
    if ( rc != MPP_OK )
    {
        if ( pkt != nullptr )
            mpp_packet_deinit( &pkt );
        return sdk_status( Errc::Failed, "rkmpp clip enc: encode_get_packet failed", rc );
    }
    st.active_pkt = pkt;
    out_pkt.data = static_cast<const uint8_t*>( mpp_packet_get_pos( pkt ) );
    out_pkt.size = mpp_packet_get_length( pkt );
    out_pkt.pts_us = mpp_packet_get_pts( pkt );
    out_pkt.is_eos = ( mpp_packet_get_eos( pkt ) != 0 );
    out_pkt.is_keyframe = false;
    MppMeta meta = mpp_packet_get_meta( pkt );
    if ( meta != nullptr )
    {
        RK_S32 is_intra = 0;
        if ( mpp_meta_get_s32( meta, KEY_OUTPUT_INTRA, &is_intra ) == MPP_OK )
            out_pkt.is_keyframe = ( is_intra != 0 );
    }
    return {};
}

Status rkmpp_prepare_input_buffer( RkmppClipBackendState& st,
                                   const ClipFrameView& frame,
                                   MppBuffer& out_buf,
                                   bool& out_imported ) noexcept
{
    out_buf = nullptr;
    out_imported = false;
    const size_t copy_bytes = st.cfg.nv12_frame_bytes();
    if ( frame.dmabuf_fd >= 0 )
    {
        MppBufferInfo info {};
        info.type = MPP_BUFFER_TYPE_EXT_DMA;
        info.fd = frame.dmabuf_fd;
        info.size = copy_bytes;
        if ( const MPP_RET rc = mpp_buffer_import( &out_buf, &info ); rc != MPP_OK )
            return sdk_status( Errc::Failed, "rkmpp clip enc: mpp_buffer_import failed", rc );
        out_imported = true;
        return {};
    }
    if ( frame.nv12_data == nullptr || frame.nv12_bytes < copy_bytes )
        return make_status( Errc::Invalid, "rkmpp clip enc: invalid CPU NV12 buffer" );
    if ( st.input_pool.group == nullptr )
    {
        const Status pool_st = st.input_pool.alloc( copy_bytes, MODULE_TAG, __FUNCTION__, st.cfg.enable_rkmpp_dma32 );
        if ( !pool_st.ok() )
            return pool_st;
        st.pool_bytes = copy_bytes;
    }
    const uint32_t slot = st.next_slot % static_cast<uint32_t>( RkmppClipBackendState::kInputPoolSlots );
    st.next_slot = slot + 1U;
    out_buf = st.input_pool.buf[slot];
    void* const dst = mpp_buffer_get_ptr( out_buf );
    if ( dst == nullptr )
        return make_status( Errc::Failed, "rkmpp clip enc: pool buffer map missing" );
    const dma::DmaSync sync( mpp_buffer_get_fd( out_buf ), true );
    std::copy_n( frame.nv12_data, copy_bytes, static_cast<uint8_t*>( dst ) );
    dma::cache_clean( dst, copy_bytes );
    return {};
}

Status rkmpp_encode_frame( const void* /*ctx*/,
                           uintptr_t handle,
                           const ClipFrameView& frame,
                           ClipEncodedPacket& out_pkt ) noexcept
{
    auto* const st = reinterpret_cast<RkmppClipBackendState*>( handle );
    if ( st == nullptr || !st->open )
        return make_status( Errc::Failed, "rkmpp clip enc: encoder not open" );
    if ( st->eos_sent )
    {
        if ( const MPP_RET rc = st->mpi->reset( st->ctx ); rc != MPP_OK )
            return sdk_status( Errc::Failed, "rkmpp clip enc: mpi reset after EOS failed", rc );
        st->eos_sent = false;
    }
    if ( frame.force_idr )
    {
        if ( const MPP_RET rc = st->mpi->control( st->ctx, MPP_ENC_SET_IDR_FRAME, nullptr ); rc != MPP_OK )
            return sdk_status( Errc::Failed, "rkmpp clip enc: MPP_ENC_SET_IDR_FRAME failed", rc );
    }

    MppBuffer in_buf = nullptr;
    bool imported = false;
    if ( const Status buf_st = rkmpp_prepare_input_buffer( *st, frame, in_buf, imported ); !buf_st.ok() )
        return buf_st;

    MppFrame mpp_fr = nullptr;
    if ( const MPP_RET rc = mpp_frame_init( &mpp_fr ); rc != MPP_OK )
    {
        if ( imported )
            mpp_buffer_put( in_buf );
        return sdk_status( Errc::NoMemory, "rkmpp clip enc: mpp_frame_init failed", rc );
    }
    mpp_frame_set_width( mpp_fr, static_cast<RK_U32>( st->cfg.width ) );
    mpp_frame_set_height( mpp_fr, static_cast<RK_U32>( st->cfg.height ) );
    mpp_frame_set_hor_stride( mpp_fr, st->cfg.hor_stride() );
    mpp_frame_set_ver_stride( mpp_fr, st->cfg.ver_stride() );
    mpp_frame_set_fmt( mpp_fr, MPP_FMT_YUV420SP );
    mpp_frame_set_pts( mpp_fr, frame.pts_us );
    mpp_frame_set_buffer( mpp_fr, in_buf );
    const MPP_RET put_rc = st->mpi->encode_put_frame( st->ctx, mpp_fr );
    mpp_frame_deinit( &mpp_fr );
    if ( imported )
        mpp_buffer_put( in_buf );
    if ( put_rc != MPP_OK )
        return sdk_status( Errc::Failed, "rkmpp clip enc: encode_put_frame failed", put_rc );
    return rkmpp_pull_packet( *st, out_pkt );
}

Status rkmpp_flush_eos( const void* /*ctx*/, uintptr_t handle, ClipEncodedPacket& out_pkt ) noexcept
{
    auto* const st = reinterpret_cast<RkmppClipBackendState*>( handle );
    if ( st == nullptr || !st->open )
        return make_status( Errc::Failed, "rkmpp clip enc: encoder not open" );
    if ( !st->eos_sent )
    {
        MppFrame eos_fr = nullptr;
        if ( const MPP_RET rc = mpp_frame_init( &eos_fr ); rc != MPP_OK )
            return sdk_status( Errc::NoMemory, "rkmpp clip enc: eos mpp_frame_init failed", rc );
        mpp_frame_set_eos( eos_fr, 1 );
        const MPP_RET put_rc = st->mpi->encode_put_frame( st->ctx, eos_fr );
        mpp_frame_deinit( &eos_fr );
        if ( put_rc != MPP_OK )
            return sdk_status( Errc::Failed, "rkmpp clip enc: eos put_frame failed", put_rc );
        st->eos_sent = true;
    }
    return rkmpp_pull_packet( *st, out_pkt );
}

void rkmpp_release_packet( const void* /*ctx*/, uintptr_t handle, ClipEncodedPacket& pkt ) noexcept
{
    auto* const st = reinterpret_cast<RkmppClipBackendState*>( handle );
    if ( st != nullptr && st->active_pkt != nullptr )
    {
        mpp_packet_deinit( &st->active_pkt );
        st->active_pkt = nullptr;
    }
    pkt = ClipEncodedPacket {};
}

void rkmpp_close_encoder( const void* /*ctx*/, uintptr_t handle ) noexcept
{
    auto* const st = reinterpret_cast<RkmppClipBackendState*>( handle );
    if ( st != nullptr )
        release_rkmpp_state( *st );
}

#else

Status host_unavailable_open( const void* /*ctx*/, const ClipEncoderConfig& /*cfg*/, uintptr_t& /*out_handle*/ ) noexcept
{
    return make_status( Errc::Unsupported, "rkmpp clip enc: RKMPP backend unavailable on host build" );
}

Status host_unavailable_encode( const void* /*ctx*/,
                                uintptr_t /*handle*/,
                                const ClipFrameView& /*frame*/,
                                ClipEncodedPacket& /*out_pkt*/ ) noexcept
{
    return make_status( Errc::Unsupported, "rkmpp clip enc: RKMPP backend unavailable on host build" );
}

Status host_unavailable_flush( const void* /*ctx*/, uintptr_t /*handle*/, ClipEncodedPacket& /*out_pkt*/ ) noexcept
{
    return make_status( Errc::Unsupported, "rkmpp clip enc: RKMPP backend unavailable on host build" );
}

void host_unavailable_release( const void* /*ctx*/, uintptr_t /*handle*/, ClipEncodedPacket& pkt ) noexcept
{
    pkt = ClipEncodedPacket {};
}

void host_unavailable_close( const void* /*ctx*/, uintptr_t /*handle*/ ) noexcept {}

#endif

}  // namespace

Status ClipEncoderConfig::validate() const noexcept
{
    if ( output_dir.empty() || output_dir.size() > kMaxOutputDirLen )
        return make_status( Errc::Invalid, "clip enc cfg: output_dir empty or exceeds max length" );
    const bool bad_w = ( width < kMinWidth || width > kMaxWidth || ( width % 2 ) != 0 );
    const bool bad_h = ( height < kMinHeight || height > kMaxHeight || ( height % 2 ) != 0 );
    if ( bad_w || bad_h )
        return make_status( Errc::Invalid, "clip enc cfg: width/height must be even and in bounds" );
    if ( fps < 0 || fps > kMaxFps )
        return make_status( Errc::Invalid, "clip enc cfg: fps must be in [0, 120]" );
    if ( gop_frames < 0 )
        return make_status( Errc::Invalid, "clip enc cfg: gop_frames must be >= 0" );
    if ( bitrate_kbps < kMinBitrateKbps || bitrate_kbps > kMaxBitrateKbps )
        return make_status( Errc::Invalid, "clip enc cfg: CBR bitrate must be in [1000, 50000] kbps" );
    if ( max_clip_duration_ms < kMinClipDurationMs || max_clip_duration_ms > kMaxClipDurationMs )
        return make_status( Errc::Invalid, "clip enc cfg: clip duration must be in [5000, 10000] ms" );
    if ( min_free_bytes < kMinAllowedFreeBytes )
        return make_status( Errc::Invalid, "clip enc cfg: min_free_bytes below 1 MiB floor" );
    return {};
}

ClipDiskOps default_posix_disk_ops() noexcept
{
    ClipDiskOps ops {};
    ops.query_free_bytes = &posix_query_free_bytes;
    ops.open_file = &posix_open_file;
    ops.write_all = &posix_write_all;
    ops.fsync_and_close = &posix_fsync_and_close;
    ops.unlink_file = &posix_unlink_file;
    ops.ctx = nullptr;
    return ops;
}

ClipEncoderOps default_clip_encoder_ops() noexcept
{
    ClipEncoderOps ops {};
#if defined( LIGHT_AI_HAS_RKMPP )
    ops.open_encoder = &rkmpp_open_encoder;
    ops.encode_frame = &rkmpp_encode_frame;
    ops.flush_eos = &rkmpp_flush_eos;
    ops.release_packet = &rkmpp_release_packet;
    ops.close_encoder = &rkmpp_close_encoder;
#else
    ops.open_encoder = &host_unavailable_open;
    ops.encode_frame = &host_unavailable_encode;
    ops.flush_eos = &host_unavailable_flush;
    ops.release_packet = &host_unavailable_release;
    ops.close_encoder = &host_unavailable_close;
#endif
    ops.ctx = nullptr;
    return ops;
}

bool is_valid_clip_id( std::string_view clip_id ) noexcept
{
    constexpr size_t k_max_clip_id_len = MppClipEncoder::kMaxClipIdLen;
    if ( clip_id.empty() || clip_id.size() > k_max_clip_id_len )
        return false;
    return std::all_of( clip_id.begin(), clip_id.end(), is_clip_id_char );
}

std::string build_clip_path( std::string_view output_dir, std::string_view clip_id, ClipCodec codec )
{
    std::string path( output_dir );
    for ( ; path.size() > 1U && path.back() == '/'; )
        path.pop_back();
    if ( !path.empty() && path.back() != '/' )
        path.push_back( '/' );
    path.append( clip_id.data(), clip_id.size() );
    path.append( ( codec == ClipCodec::H265 ) ? ".h265" : ".h264" );
    return path;
}

MppClipEncoder::MppClipEncoder( ClipEncoderConfig cfg, ClipDiskOps disk_ops, ClipEncoderOps enc_ops ) noexcept
    : cfg_( std::move( cfg ) ), disk_ops_( disk_ops ), enc_ops_( enc_ops )
{
#if defined( LIGHT_AI_HAS_RKMPP )
    rkmpp_state_.self = &rkmpp_state_;
    if ( enc_ops_.open_encoder == &rkmpp_open_encoder && enc_ops_.ctx == nullptr )
        enc_ops_.ctx = &rkmpp_state_;
#endif
}

bool MppClipEncoder::ops_complete() const noexcept
{
    const bool disk_ok = disk_ops_.query_free_bytes != nullptr && disk_ops_.open_file != nullptr &&
                         disk_ops_.write_all != nullptr && disk_ops_.fsync_and_close != nullptr &&
                         disk_ops_.unlink_file != nullptr;
    const bool enc_ok = enc_ops_.open_encoder != nullptr && enc_ops_.encode_frame != nullptr &&
                        enc_ops_.flush_eos != nullptr && enc_ops_.release_packet != nullptr &&
                        enc_ops_.close_encoder != nullptr;
    return disk_ok && enc_ok;
}

size_t MppClipEncoder::build_clip_path_into( std::string_view clip_id,
                                             std::array<char, ClipMetadata::kMaxFilePathBytes>& out_buf ) const noexcept
{
    size_t dir_len = cfg_.output_dir.size();
    for ( ; dir_len > 1U && cfg_.output_dir[dir_len - 1U] == '/'; )
        --dir_len;
    const bool need_slash = ( dir_len > 0U && cfg_.output_dir[dir_len - 1U] != '/' );
    const char* const ext = ( cfg_.codec == ClipCodec::H265 ) ? ".h265" : ".h264";
    constexpr size_t k_ext_len = 5U;
    const size_t total = dir_len + ( need_slash ? 1U : 0U ) + clip_id.size() + k_ext_len;
    if ( total >= out_buf.size() )
    {
        out_buf[0] = '\0';
        return 0U;
    }
    char* dst = std::copy_n( cfg_.output_dir.data(), dir_len, out_buf.data() );
    if ( need_slash )
    {
        *dst = '/';
        ++dst;
    }
    dst = std::copy_n( clip_id.data(), clip_id.size(), dst );
    dst = std::copy_n( ext, k_ext_len, dst );
    *dst = '\0';
    return total;
}

void MppClipEncoder::copy_active_to_last_and_reset( bool disk_error ) noexcept
{
    last_meta_ = active_meta_;
    last_meta_.aborted_disk_error = disk_error;
    active_meta_ = ClipMetadata {};
    clip_active_ = false;
}

Status MppClipEncoder::init() noexcept
{
    if ( initialized_ )
        return make_status( Errc::Busy, "clip encoder: already initialized" );
    if ( !ops_complete() )
        return make_status( Errc::Invalid, "clip encoder: incomplete ops table" );
    if ( const Status st = cfg_.validate(); !st.ok() )
        return st;

    uintptr_t handle = 0U;
    if ( const Status st = enc_ops_.open_encoder( enc_ops_.ctx, cfg_, handle ); !st.ok() )
        return st;
    if ( handle == 0U )
        return make_status( Errc::Failed, "clip encoder: open_encoder returned null handle" );
    enc_handle_ = handle;
    initialized_ = true;
    return {};
}

void MppClipEncoder::teardown() noexcept
{
    if ( clip_active_ )
        abort_active_clip_locked( false );
    if ( enc_handle_ != 0U && enc_ops_.close_encoder != nullptr )
    {
        enc_ops_.close_encoder( enc_ops_.ctx, enc_handle_ );
        enc_handle_ = 0U;
    }
    initialized_ = false;
}

Status MppClipEncoder::start_clip( std::string_view clip_id, int64_t start_pts_us ) noexcept
{
    if ( !initialized_ )
        return make_status( Errc::Failed, "clip encoder: not initialized" );
    if ( clip_active_ )
        return make_status( Errc::Busy, "clip encoder: clip already active" );
    if ( !is_valid_clip_id( clip_id ) )
        return make_status( Errc::Invalid, "clip encoder: invalid clip_id" );

    uint64_t free_bytes = 0U;
    if ( const Status st = disk_ops_.query_free_bytes( disk_ops_.ctx, cfg_.output_dir.c_str(), free_bytes ); !st.ok() )
        return st;
    stats_.last_free_bytes = free_bytes;
    if ( free_bytes < cfg_.min_free_bytes )
        return make_status( Errc::NoMemory, "clip encoder: insufficient free disk space" );

    const size_t path_len = build_clip_path_into( clip_id, scratch_path_ );
    if ( path_len == 0U )
        return make_status( Errc::Invalid, "clip encoder: clip path exceeds fixed buffer" );
    int fd = -1;
    if ( const Status st = disk_ops_.open_file( disk_ops_.ctx, scratch_path_.data(), fd ); !st.ok() )
        return st;
    if ( fd < 0 )
        return make_status( Errc::Failed, "clip encoder: open_file returned invalid fd" );

    active_fd_ = fd;
    active_meta_ = ClipMetadata {};
    std::copy_n( scratch_path_.data(), path_len + 1U, active_meta_.file_path_buf.data() );
    active_meta_.file_path_len = static_cast<uint16_t>( path_len );
    std::copy_n( clip_id.data(), clip_id.size(), active_meta_.clip_id_buf.data() );
    active_meta_.clip_id_buf[clip_id.size()] = '\0';
    active_meta_.clip_id_len = static_cast<uint16_t>( clip_id.size() );
    active_meta_.codec = cfg_.codec;
    active_meta_.width = cfg_.width;
    active_meta_.height = cfg_.height;
    active_meta_.fps = cfg_.effective_fps();
    active_meta_.bitrate_kbps = cfg_.bitrate_kbps;
    active_meta_.start_pts_us = start_pts_us;
    active_meta_.end_pts_us = start_pts_us;
    clip_active_ = true;
    ++stats_.clips_started;
    return {};
}

Status MppClipEncoder::write_packet_or_abort( const ClipEncodedPacket& pkt ) noexcept
{
    if ( pkt.size == 0U )
        return {};
    if ( pkt.data == nullptr )
    {
        abort_active_clip_locked( false );
        return make_status( Errc::Invalid, "clip encoder: null packet data with non-zero size" );
    }
    const Status wst = disk_ops_.write_all( disk_ops_.ctx, active_fd_, pkt.data, pkt.size );
    if ( !wst.ok() )
    {
        abort_active_clip_locked( true );
        return wst;
    }
    active_meta_.bytes_written += pkt.size;
    ++stats_.packets_written;
    stats_.total_bytes_written += pkt.size;
    return {};
}

Status MppClipEncoder::push_frame( const ClipFrameView& frame, bool& out_auto_finalized ) noexcept
{
    out_auto_finalized = false;
    if ( !initialized_ )
        return make_status( Errc::Failed, "clip encoder: not initialized" );
    if ( !clip_active_ )
    {
        ++stats_.frames_dropped_inactive;
        return make_status( Errc::Failed, "clip encoder: no active clip" );
    }
    const bool has_dmabuf = ( frame.dmabuf_fd >= 0 );
    const bool has_cpu_nv12 = ( frame.nv12_data != nullptr && frame.nv12_bytes >= cfg_.nv12_frame_bytes() );
    if ( !has_dmabuf && !has_cpu_nv12 )
        return make_status( Errc::Invalid, "clip encoder: frame missing valid dmabuf_fd or NV12 buffer" );

    ClipFrameView submitted = frame;
    if ( active_meta_.frames_encoded == 0U )
        submitted.force_idr = true;

    ClipEncodedPacket pkt {};
    const Status enc_st = enc_ops_.encode_frame( enc_ops_.ctx, enc_handle_, submitted, pkt );
    if ( !enc_st.ok() )
    {
        enc_ops_.release_packet( enc_ops_.ctx, enc_handle_, pkt );
        return enc_st;
    }
    const Status write_st = write_packet_or_abort( pkt );
    enc_ops_.release_packet( enc_ops_.ctx, enc_handle_, pkt );
    if ( !write_st.ok() )
        return write_st;

    ++active_meta_.frames_encoded;
    ++stats_.frames_submitted;
    if ( frame.pts_us >= active_meta_.end_pts_us )
        active_meta_.end_pts_us = frame.pts_us;

    const bool hit_frame_cap = ( active_meta_.frames_encoded >= cfg_.max_frames_per_clip() );
    const uint64_t elapsed_us = ( frame.pts_us >= active_meta_.start_pts_us )
                                        ? ( static_cast<uint64_t>( frame.pts_us ) -
                                            static_cast<uint64_t>( active_meta_.start_pts_us ) )
                                        : 0ULL;
    const uint64_t max_duration_us = static_cast<uint64_t>( cfg_.max_clip_duration_ms ) * 1000ULL;
    if ( hit_frame_cap || ( elapsed_us >= max_duration_us ) )
    {
        active_meta_.hit_duration_limit = true;
        const Status fin_st = finish_active_clip();
        out_auto_finalized = fin_st.ok();
        return fin_st;
    }
    return {};
}

Status MppClipEncoder::finish_active_clip() noexcept
{
    for ( uint32_t step = 0U; step < kMaxFlushDrainSteps; ++step )
    {
        ClipEncodedPacket pkt {};
        const Status fl_st = enc_ops_.flush_eos( enc_ops_.ctx, enc_handle_, pkt );
        if ( fl_st.code() == Errc::Timeout )
        {
            enc_ops_.release_packet( enc_ops_.ctx, enc_handle_, pkt );
            break;
        }
        if ( !fl_st.ok() )
        {
            enc_ops_.release_packet( enc_ops_.ctx, enc_handle_, pkt );
            abort_active_clip_locked( false );
            return fl_st;
        }
        const bool is_eos = pkt.is_eos;
        const Status wst = write_packet_or_abort( pkt );
        enc_ops_.release_packet( enc_ops_.ctx, enc_handle_, pkt );
        if ( !wst.ok() )
            return wst;
        if ( is_eos )
            break;
    }

    const int fd = active_fd_;
    active_fd_ = -1;
    const Status close_st = disk_ops_.fsync_and_close( disk_ops_.ctx, fd );
    if ( !close_st.ok() )
    {
        disk_ops_.unlink_file( disk_ops_.ctx, active_meta_.file_path_cstr() );
        copy_active_to_last_and_reset( true );
        ++stats_.clips_aborted_disk;
        return close_st;
    }
    copy_active_to_last_and_reset( false );
    ++stats_.clips_finalized;
    return {};
}

Status MppClipEncoder::finish_clip( ClipMetadata& out_meta ) noexcept
{
    static_assert( std::is_trivially_copyable_v<ClipMetadata>,
                   "ClipMetadata must be trivially copyable for zero-allocation commit" );
    static_assert( std::is_nothrow_copy_assignable_v<ClipMetadata>,
                   "ClipMetadata copy-assignment must be noexcept" );
    if ( !initialized_ || !clip_active_ )
        return make_status( Errc::Failed, "clip encoder: no active clip to finish" );
    const Status st = finish_active_clip();
    if ( !st.ok() )
        return st;
    out_meta = last_meta_;
    return {};
}

void MppClipEncoder::abort_clip() noexcept
{
    if ( clip_active_ )
        abort_active_clip_locked( false );
}

void MppClipEncoder::abort_active_clip_locked( bool disk_error ) noexcept
{
    if ( active_fd_ >= 0 && disk_ops_.fsync_and_close != nullptr )
        static_cast<void>( disk_ops_.fsync_and_close( disk_ops_.ctx, active_fd_ ) );
    active_fd_ = -1;
    if ( active_meta_.file_path_len > 0U && disk_ops_.unlink_file != nullptr )
        disk_ops_.unlink_file( disk_ops_.ctx, active_meta_.file_path_cstr() );
    copy_active_to_last_and_reset( disk_error );
    if ( disk_error )
        ++stats_.clips_aborted_disk;
}

}  // namespace light_ai::media
