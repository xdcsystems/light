// SPDX-License-Identifier: MIT
#define MODULE_TAG "light_ai"

#include <algorithm>
#include <new>
#include <rockchip/mpp_log.h>

#include "media/mpp_h264_decoder.hpp"
#include "core/log.hpp"

Status MppH264Decoder::init( bool split_mode, Codec codec ) noexcept
{
    teardown();
    // As in MppDecoder::init: MPP's info-level banner and dumps stay off.
    mpp_set_log_level( MPP_LOG_WARN );
    try
    {
        pkt_data_.resize( kMaxPacketBytes );
    }
    catch ( const std::bad_alloc& )
    {
        log_.error() << "mpp dec: input buffer alloc failed\n";
        return make_status( Errc::NoMemory, "mpp dec input buffer alloc failed" );
    }
    const Status st = create_context( split_mode, codec );
    if ( !st.ok() )
    {
        log_.error() << "mpp dec: " << st << '\n';
        teardown();
        return st;
    }
    codec_ = codec;
    ready_ = true;
    return {};
}

Status MppH264Decoder::create_context( bool split_mode, Codec codec ) noexcept
{
    if ( const MPP_RET rc = mpp_create( &ctx_, &mpi_ ); rc != MPP_OK )
        return sdk_status( Errc::Failed, "mpp_create failed", rc );
    // Before mpp_init(): rk_mpi_cmd.h asks it for the split mode; both land in
    // the config the decoder is created with (mpp.c, mpp_control_dec).
    RK_U32 split = split_mode ? 1U : 0U;
    if ( const MPP_RET rc = mpi_->control( ctx_, MPP_DEC_SET_PARSER_SPLIT_MODE, &split ); rc != MPP_OK )
        return sdk_status( Errc::Failed, "MPP_DEC_SET_PARSER_SPLIT_MODE failed", rc );
    RK_U32 on = 1;
    if ( const MPP_RET rc = mpi_->control( ctx_, MPP_DEC_SET_IMMEDIATE_OUT, &on ); rc != MPP_OK )
        return sdk_status( Errc::Failed, "MPP_DEC_SET_IMMEDIATE_OUT failed", rc );
    const MppCodingType coding = ( codec == Codec::H265 ) ? MPP_VIDEO_CodingHEVC : MPP_VIDEO_CodingAVC;
    const char* init_err = ( codec == Codec::H265 ) ? "mpp_init(HEVC) failed" : "mpp_init(AVC) failed";
    if ( const MPP_RET rc = mpp_init( ctx_, MPP_CTX_DEC, coding ); rc != MPP_OK )
        return sdk_status( Errc::Failed, init_err, rc );
    // After mpp_init(). The parameter is 64-bit by rk_mpi_cmd.h ("RK_S64");
    // mpp.c of this build reads it as the 32-bit enum MppPollType. A 64-bit
    // object holds the value under both readings (little-endian).
    RK_S64 timeout_ms = kPollTimeoutMs;
    if ( const MPP_RET rc = mpi_->control( ctx_, MPP_SET_OUTPUT_TIMEOUT, &timeout_ms ); rc != MPP_OK )
        return sdk_status( Errc::Failed, "MPP_SET_OUTPUT_TIMEOUT failed", rc );
    return {};
}

void MppH264Decoder::teardown() noexcept
{
    // The context first: it holds references into the DPB group.
    if ( ctx_ != nullptr )
    {
        mpp_destroy( ctx_ );
        ctx_ = nullptr;
        mpi_ = nullptr;
    }
    if ( buf_group_ != nullptr )
    {
        mpp_buffer_group_put( buf_group_ );
        buf_group_ = nullptr;
    }
    dropped_ = 0;
    codec_ = Codec::H264;
    ready_ = false;
    eos_sent_ = false;
}

Status MppH264Decoder::put_packet( const uint8_t* data, size_t size, int64_t pts_us, bool eos ) noexcept
{
    if ( !ready_ )
        return make_status( Errc::Failed, "h264 put_packet: not initialized" );
    // After an eos packet MPP's next put reserves a new eos task with
    // mpp_poll( MPP_POLL_BLOCK ) (mpp.c, mpp_put_packet): reset() comes first.
    if ( eos_sent_ )
        return make_status( Errc::Invalid, "h264 put_packet: eos sent, reset() first" );
    if ( ( size == 0 && !eos ) || ( size > 0 && data == nullptr ) || size > pkt_data_.size() )
        return make_status( Errc::Invalid, "h264 put_packet: bad data or size" );
    if ( size > 0 )
        std::copy_n( data, size, pkt_data_.data() );

    MppPacket pkt = nullptr;
    if ( const MPP_RET rc = mpp_packet_init( &pkt, pkt_data_.data(), size ); rc != MPP_OK )
        return sdk_status( Errc::NoMemory, "mpp_packet_init failed", rc );
    mpp_packet_set_pts( pkt, pts_us );
    if ( eos )
        mpp_packet_set_eos( pkt );
    const MPP_RET rc = mpi_->decode_put_packet( ctx_, pkt );
    // The copy path: MPP queued its own copy (or nothing), pkt is ours on every outcome.
    mpp_packet_deinit( &pkt );
    if ( rc == MPP_ERR_BUFFER_FULL )
        return sdk_status( Errc::Timeout, "h264 input queue full", rc );
    if ( rc != MPP_OK )
        return sdk_status( Errc::Failed, "decode_put_packet failed", rc );
    eos_sent_ = eos;
    return {};
}

Status MppH264Decoder::get_frame( DecodedFrame& out ) noexcept
{
    out.release();
    if ( !ready_ )
        return make_status( Errc::Failed, "h264 get_frame: not initialized" );
    for ( int step = 0; step < kMaxGetSteps; ++step )
    {
        MppFrame frame = nullptr;
        const MPP_RET rc = mpi_->decode_get_frame( ctx_, &frame );
        if ( rc != MPP_OK && rc != MPP_ERR_TIMEOUT )
        {
            if ( frame != nullptr )
                mpp_frame_deinit( &frame );
            return sdk_status( Errc::Failed, "decode_get_frame failed", rc );
        }
        if ( frame == nullptr )
            return make_status( Errc::Timeout, "h264: no frame ready" );
        if ( mpp_frame_get_info_change( frame ) != 0 )
        {
            const Status st = apply_info_change( frame );
            mpp_frame_deinit( &frame );
            if ( !st.ok() )
            {
                log_.error() << "h264 dec: info_change: " << st << '\n';
                return st;
            }
            continue;
        }
        bool done = false;
        const Status st = accept_frame( frame, out, done );
        if ( done )
            return st;
    }
    return make_status( Errc::Timeout, "h264: only skipped frames" );
}

Status MppH264Decoder::apply_info_change( MppFrame f ) noexcept
{
    const size_t buf_size = mpp_frame_get_buf_size( f );
    log_.info() << "h264 dec: info_change " << mpp_frame_get_width( f ) << 'x' << mpp_frame_get_height( f )
                << " stride=" << mpp_frame_get_hor_stride( f ) << 'x' << mpp_frame_get_ver_stride( f )
                << " fmt=" << static_cast<int>( mpp_frame_get_fmt( f ) ) << " buf_size=" << static_cast<uint64_t>( buf_size )
                << '\n';

    if ( const Status st = prepare_dpb_group(); !st.ok() )
        return st;
    if ( const MPP_RET rc = mpp_buffer_group_limit_config( buf_group_, buf_size, kMaxDpbSlots ); rc != MPP_OK )
        return sdk_status( Errc::Failed, "mpp_buffer_group_limit_config failed", rc );
    if ( const MPP_RET rc = mpi_->control( ctx_, MPP_DEC_SET_INFO_CHANGE_READY, nullptr ); rc != MPP_OK )
        return sdk_status( Errc::Failed, "MPP_DEC_SET_INFO_CHANGE_READY failed", rc );
    return {};
}

Status MppH264Decoder::prepare_dpb_group() noexcept
{
    if ( buf_group_ != nullptr )
    {
        // A new geometry: the old buffers go; one the caller still holds is freed at its release.
        if ( const MPP_RET rc = mpp_buffer_group_clear( buf_group_ ); rc != MPP_OK )
            return sdk_status( Errc::Failed, "mpp_buffer_group_clear failed", rc );
        return {};
    }
    MppBufferGroup group = nullptr;
    if ( const MPP_RET rc = mpp_buffer_group_get( &group, MPP_BUFFER_TYPE_DRM, MPP_BUFFER_INTERNAL, MODULE_TAG, __FUNCTION__ );
         rc != MPP_OK )
        return sdk_status( Errc::NoMemory, "mpp_buffer_group_get failed", rc );
    if ( const MPP_RET rc = mpi_->control( ctx_, MPP_DEC_SET_EXT_BUF_GROUP, group ); rc != MPP_OK )
    {
        mpp_buffer_group_put( group );
        return sdk_status( Errc::Failed, "MPP_DEC_SET_EXT_BUF_GROUP failed", rc );
    }
    buf_group_ = group;
    return {};
}

Status MppH264Decoder::accept_frame( MppFrame f, DecodedFrame& out, bool& done ) noexcept
{
    const bool is_eos = mpp_frame_get_eos( f ) != 0;
    MppBuffer buf = mpp_frame_get_buffer( f );
    const bool marker = is_eos && buf == nullptr;  // the bare end-of-stream frame: not a drop
    const bool bad = !marker && ( mpp_frame_get_errinfo( f ) != 0 || mpp_frame_get_discard( f ) != 0 || buf == nullptr );
    if ( bad )
    {
        ++dropped_;
        if ( dropped_ == 1U || ( dropped_ & 63U ) == 0U )
            log_.warn() << "h264 dec: frame dropped: errinfo=" << mpp_frame_get_errinfo( f )
                        << " discard=" << mpp_frame_get_discard( f ) << " buffer=" << ( buf != nullptr ? 1 : 0 )
                        << " dropped=" << dropped_ << '\n';
    }
    if ( marker || bad )
    {
        mpp_frame_deinit( &f );
        // The end of the stream is reported even when its picture is dropped.
        out.eos = is_eos;
        done = is_eos;
        return {};
    }

    done = true;
    const auto raw_fmt = static_cast<uint32_t>( mpp_frame_get_fmt( f ) );
    // The FBC and tile flags live above MPP_FRAME_FMT_MASK: RGA reads linear NV12 only here.
    if ( ( raw_fmt & MPP_FRAME_FMT_MASK ) != static_cast<uint32_t>( MPP_FMT_YUV420SP ) ||
         ( raw_fmt & ( MPP_FRAME_FBC_MASK | MPP_FRAME_TILE_FLAG ) ) != 0U )
    {
        log_.warn() << "h264 dec: unsupported frame format " << raw_fmt << '\n';
        mpp_frame_deinit( &f );
        return make_status( Errc::Unsupported, "h264: frame is not linear NV12" );
    }
    const int fd = mpp_buffer_get_fd( buf );
    if ( fd < 0 )
    {
        mpp_frame_deinit( &f );
        return make_status( Errc::Failed, "h264: frame buffer without a dma-buf fd" );
    }
    out.frame = f;
    out.fd = fd;
    out.w = static_cast<int>( mpp_frame_get_width( f ) );
    out.h = static_cast<int>( mpp_frame_get_height( f ) );
    out.hor_stride = static_cast<int>( mpp_frame_get_hor_stride( f ) );
    out.ver_stride = static_cast<int>( mpp_frame_get_ver_stride( f ) );
    out.color_range = mpp_frame_get_color_range( f );
    out.color_space = mpp_frame_get_colorspace( f );
    out.pts_us = mpp_frame_get_pts( f );
    out.eos = is_eos;
    return {};
}

Status MppH264Decoder::reset() noexcept
{
    if ( !ready_ )
        return make_status( Errc::Failed, "h264 reset: not initialized" );
    if ( const MPP_RET rc = mpi_->reset( ctx_ ); rc != MPP_OK )
        return sdk_status( Errc::Failed, "mpi reset failed", rc );
    eos_sent_ = false;
    return {};
}
