// SPDX-License-Identifier: MIT
// tests/test_mpp_clip_encoder.cpp
// Host unit tests for MppClipEncoder: config/stride math, clip_id sanitization,
// real POSIX temp-dir Annex-B write/flush, fail-closed < 64 MiB disk preflight,
// mid-clip ENOSPC recovery, fsync failure, transient timeout, CPU NV12 path,
// and 5-10 s PTS + frame-count auto-finalization.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <string>
#include <string_view>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "media/mpp_clip_encoder.hpp"
#include "check.hpp"
#include "core/file_io.hpp"
#include "suites.hpp"

namespace
{

using light_ai::media::ClipCodec;
using light_ai::media::ClipDiskOps;
using light_ai::media::ClipEncodedPacket;
using light_ai::media::ClipEncoderConfig;
using light_ai::media::ClipEncoderOps;
using light_ai::media::ClipFrameView;
using light_ai::media::ClipMetadata;
using light_ai::media::MppClipEncoder;

static_assert( MppClipEncoder::kInputPoolSlots == 3U, "dedicated clip encoder pool must hold 3 slots" );
static_assert( MppClipEncoder::kMaxInputPoolSlots == 4U, "dedicated clip encoder pool cap must be 4 slots" );
static_assert( MppClipEncoder::kInputPoolSlots <= MppClipEncoder::kMaxInputPoolSlots,
               "clip encoder CMA pool slots must not exceed 4" );
static_assert( std::is_trivially_copyable_v<ClipMetadata>,
               "ClipMetadata must be trivially copyable for zero post-init heap allocation" );
static_assert( std::is_nothrow_copy_assignable_v<ClipMetadata>,
               "ClipMetadata copy-assignment must be noexcept" );

struct MockEncState
{
    MockEncState* self = nullptr;
    int open_calls = 0;
    int close_calls = 0;
    int encode_calls = 0;
    int flush_calls = 0;
    int flush_packets_before_eos = 0;
    int release_calls = 0;
    bool saw_first_force_idr = false;
    bool open_fail = false;
    bool encode_timeout_once = false;
    std::array<uint8_t, 8> idr_bytes { 0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x01 };
    std::array<uint8_t, 6> p_bytes { 0x00, 0x00, 0x00, 0x01, 0x02, 0x01 };
    std::array<uint8_t, 5> eos_bytes { 0x00, 0x00, 0x00, 0x01, 0x48 };
};

Status mock_open_enc( const void* ctx, const ClipEncoderConfig& /*cfg*/, uintptr_t& out_handle ) noexcept
{
    const auto* cstate = static_cast<const MockEncState*>( ctx );
    if ( cstate == nullptr || cstate->self == nullptr )
        return make_status( Errc::Invalid, "mock enc: null ctx" );
    MockEncState* st = cstate->self;
    ++st->open_calls;
    if ( st->open_fail )
        return make_status( Errc::Failed, "mock enc: open failed" );
    out_handle = reinterpret_cast<uintptr_t>( st );
    return {};
}

Status mock_encode_frame( const void* ctx,
                          uintptr_t handle,
                          const ClipFrameView& frame,
                          ClipEncodedPacket& out_pkt ) noexcept
{
    const auto* cstate = static_cast<const MockEncState*>( ctx );
    if ( cstate == nullptr || cstate->self == nullptr || handle == 0U )
        return make_status( Errc::Invalid, "mock enc: null handle" );
    MockEncState* st = cstate->self;
    if ( st->encode_timeout_once )
    {
        st->encode_timeout_once = false;
        return make_status( Errc::Timeout, "mock enc: transient timeout" );
    }
    if ( st->encode_calls == 0 )
        st->saw_first_force_idr = frame.force_idr;
    ++st->encode_calls;
    out_pkt.data = frame.force_idr ? st->idr_bytes.data() : st->p_bytes.data();
    out_pkt.size = frame.force_idr ? st->idr_bytes.size() : st->p_bytes.size();
    out_pkt.pts_us = frame.pts_us;
    out_pkt.is_keyframe = frame.force_idr;
    out_pkt.is_eos = false;
    return {};
}

Status mock_flush_eos( const void* ctx, uintptr_t handle, ClipEncodedPacket& out_pkt ) noexcept
{
    const auto* cstate = static_cast<const MockEncState*>( ctx );
    if ( cstate == nullptr || cstate->self == nullptr || handle == 0U )
        return make_status( Errc::Invalid, "mock enc: null handle" );
    MockEncState* st = cstate->self;
    ++st->flush_calls;
    if ( st->flush_packets_before_eos > 0 )
    {
        --st->flush_packets_before_eos;
        out_pkt.data = st->p_bytes.data();
        out_pkt.size = st->p_bytes.size();
        out_pkt.is_eos = false;
        return {};
    }
    out_pkt.data = st->eos_bytes.data();
    out_pkt.size = st->eos_bytes.size();
    out_pkt.pts_us = 0;
    out_pkt.is_keyframe = false;
    out_pkt.is_eos = true;
    return {};
}

void mock_release_pkt( const void* ctx, uintptr_t /*handle*/, ClipEncodedPacket& pkt ) noexcept
{
    const auto* cstate = static_cast<const MockEncState*>( ctx );
    if ( cstate != nullptr && cstate->self != nullptr )
        ++cstate->self->release_calls;
    pkt = ClipEncodedPacket {};
}

void mock_close_enc( const void* ctx, uintptr_t /*handle*/ ) noexcept
{
    const auto* cstate = static_cast<const MockEncState*>( ctx );
    if ( cstate != nullptr && cstate->self != nullptr )
        ++cstate->self->close_calls;
}

ClipEncoderOps make_mock_enc_ops( MockEncState& st ) noexcept
{
    st.self = &st;
    ClipEncoderOps ops {};
    ops.open_encoder = &mock_open_enc;
    ops.encode_frame = &mock_encode_frame;
    ops.flush_eos = &mock_flush_eos;
    ops.release_packet = &mock_release_pkt;
    ops.close_encoder = &mock_close_enc;
    ops.ctx = &st;
    return ops;
}

struct MockDiskState
{
    MockDiskState* self = nullptr;
    uint64_t free_bytes = 256ULL * 1024ULL * 1024ULL;
    int open_calls = 0;
    int write_calls = 0;
    int fail_write_on_call = -1;
    int close_calls = 0;
    bool fail_fsync = false;
    int unlink_calls = 0;
    std::string last_opened_path;
    std::string last_unlinked_path;
    uint64_t bytes_written = 0;
};

Status mock_query_free( const void* ctx, const char* /*dir_path*/, uint64_t& out_free ) noexcept
{
    const auto* cstate = static_cast<const MockDiskState*>( ctx );
    if ( cstate == nullptr || cstate->self == nullptr )
        return make_status( Errc::Invalid, "mock disk: null ctx" );
    out_free = cstate->self->free_bytes;
    return {};
}

Status mock_open_file( const void* ctx, const char* file_path, int& out_fd ) noexcept
{
    const auto* cstate = static_cast<const MockDiskState*>( ctx );
    if ( cstate == nullptr || cstate->self == nullptr )
        return make_status( Errc::Invalid, "mock disk: null ctx" );
    MockDiskState* st = cstate->self;
    ++st->open_calls;
    st->last_opened_path = ( file_path != nullptr ) ? file_path : "";
    out_fd = 42;
    return {};
}

Status mock_write_all( const void* ctx, int /*fd*/, const uint8_t* /*data*/, size_t size ) noexcept
{
    const auto* cstate = static_cast<const MockDiskState*>( ctx );
    if ( cstate == nullptr || cstate->self == nullptr )
        return make_status( Errc::Invalid, "mock disk: null ctx" );
    MockDiskState* st = cstate->self;
    ++st->write_calls;
    if ( st->fail_write_on_call == st->write_calls )
        return errno_status( Errc::NoMemory, "mock disk: ENOSPC", ENOSPC );
    st->bytes_written += size;
    return {};
}

Status mock_fsync_close( const void* ctx, int /*fd*/ ) noexcept
{
    const auto* cstate = static_cast<const MockDiskState*>( ctx );
    if ( cstate == nullptr || cstate->self == nullptr )
        return make_status( Errc::Invalid, "mock disk: null ctx" );
    ++cstate->self->close_calls;
    if ( cstate->self->fail_fsync )
        return errno_status( Errc::Lost, "mock disk: fsync EIO", EIO );
    return {};
}

void mock_unlink( const void* ctx, const char* file_path ) noexcept
{
    const auto* cstate = static_cast<const MockDiskState*>( ctx );
    if ( cstate != nullptr && cstate->self != nullptr )
    {
        ++cstate->self->unlink_calls;
        cstate->self->last_unlinked_path = ( file_path != nullptr ) ? file_path : "";
    }
}

ClipDiskOps make_mock_disk_ops( MockDiskState& st ) noexcept
{
    st.self = &st;
    ClipDiskOps ops {};
    ops.query_free_bytes = &mock_query_free;
    ops.open_file = &mock_open_file;
    ops.write_all = &mock_write_all;
    ops.fsync_and_close = &mock_fsync_close;
    ops.unlink_file = &mock_unlink;
    ops.ctx = &st;
    return ops;
}

ClipEncoderConfig make_valid_config( const std::string& dir )
{
    ClipEncoderConfig cfg {};
    cfg.output_dir = dir;
    cfg.width = 1280;
    cfg.height = 720;
    cfg.fps = 30;
    cfg.bitrate_kbps = 2000;
    cfg.max_clip_duration_ms = 5000U;
    cfg.min_free_bytes = ClipEncoderConfig::kDefaultMinFreeBytes;
    cfg.codec = ClipCodec::H265;
    return cfg;
}

void test_config_and_strides( TestRun& t )
{
    ClipEncoderConfig cfg = make_valid_config( "/tmp" );
    CHECK( t, cfg.validate().ok() );
    CHECK_EQ( t, cfg.hor_stride(), 1280U );
    CHECK_EQ( t, cfg.ver_stride(), 768U );
    CHECK_EQ( t, cfg.nv12_frame_bytes(), static_cast<size_t>( 1280U * 768U * 3U / 2U ) );
    CHECK_EQ( t, cfg.max_frames_per_clip(), 150U );

    cfg.fps = 0;
    CHECK_EQ( t, cfg.effective_fps(), 30 );
    CHECK_EQ( t, cfg.effective_gop(), 30 );

    cfg.width = 1920;
    cfg.height = 1080;
    CHECK_EQ( t, cfg.hor_stride(), 1920U );
    CHECK_EQ( t, cfg.ver_stride(), 1088U );

    ClipEncoderConfig bad = make_valid_config( "" );
    CHECK( t, bad.validate().code() == Errc::Invalid );
    bad = make_valid_config( "/tmp" );
    bad.width = 1281;
    CHECK( t, bad.validate().code() == Errc::Invalid );
    bad = make_valid_config( "/tmp" );
    bad.bitrate_kbps = 999;
    CHECK( t, bad.validate().code() == Errc::Invalid );
    bad = make_valid_config( "/tmp" );
    bad.max_clip_duration_ms = 4999U;
    CHECK( t, bad.validate().code() == Errc::Invalid );
    bad.max_clip_duration_ms = 10001U;
    CHECK( t, bad.validate().code() == Errc::Invalid );
    bad = make_valid_config( "/tmp" );
    bad.fps = -1;
    CHECK( t, bad.validate().code() == Errc::Invalid );
    bad = make_valid_config( "/tmp" );
    bad.fps = ClipEncoderConfig::kMaxFps + 1;
    CHECK( t, bad.validate().code() == Errc::Invalid );
    bad = make_valid_config( "/tmp" );
    bad.gop_frames = -1;
    CHECK( t, bad.validate().code() == Errc::Invalid );
    bad = make_valid_config( "/tmp" );
    bad.min_free_bytes = ClipEncoderConfig::kMinAllowedFreeBytes - 1ULL;
    CHECK( t, bad.validate().code() == Errc::Invalid );
    bad = make_valid_config( std::string( ClipEncoderConfig::kMaxOutputDirLen + 1U, 'a' ) );
    CHECK( t, bad.validate().code() == Errc::Invalid );
}

void test_clip_id_and_paths( TestRun& t )
{
    CHECK( t, light_ai::media::is_valid_clip_id( "ep_20261220-001" ) );
    CHECK( t, !light_ai::media::is_valid_clip_id( "" ) );
    CHECK( t, !light_ai::media::is_valid_clip_id( "../escape" ) );
    CHECK( t, !light_ai::media::is_valid_clip_id( "a/b" ) );
    CHECK( t, !light_ai::media::is_valid_clip_id( "clip 1" ) );
    CHECK( t, !light_ai::media::is_valid_clip_id( std::string( 97U, 'a' ) ) );

    const std::string p1 = light_ai::media::build_clip_path( "/tmp/clips///", "ep_01", ClipCodec::H265 );
    const std::string p2 = light_ai::media::build_clip_path( "/tmp/clips", "ep_02", ClipCodec::H264 );
    CHECK_EQ( t, p1, std::string( "/tmp/clips/ep_01.h265" ) );
    CHECK_EQ( t, p2, std::string( "/tmp/clips/ep_02.h264" ) );
}

void test_host_default_ops_fail_closed( TestRun& t )
{
    const ClipEncoderConfig cfg = make_valid_config( "/tmp" );
    MppClipEncoder enc( cfg );
    const Status st = enc.init();
    CHECK( t, st.code() == Errc::Unsupported );
    CHECK( t, !enc.is_initialized() );
}

void test_posix_happy_path_roundtrip( TestRun& t )
{
    std::string tmpl = "/tmp/aurora_clip_test_XXXXXX";
    const char* const created = ::mkdtemp( tmpl.data() );
    CHECK( t, created != nullptr );
    if ( created == nullptr )
        return;

    MockEncState enc_st {};
    enc_st.flush_packets_before_eos = 1;
    ClipEncoderConfig cfg = make_valid_config( created );
    cfg.min_free_bytes = 1024ULL * 1024ULL;
    MppClipEncoder enc( cfg, light_ai::media::default_posix_disk_ops(), make_mock_enc_ops( enc_st ) );
    CHECK( t, enc.init().ok() );
    CHECK( t, enc.start_clip( "ep_001", 1000000LL ).ok() );

    ClipFrameView fr {};
    fr.dmabuf_fd = 7;
    fr.pts_us = 1000000LL;
    bool auto_fin = false;
    CHECK( t, enc.push_frame( fr, auto_fin ).ok() );
    CHECK( t, !auto_fin );
    CHECK( t, enc_st.saw_first_force_idr );

    fr.pts_us = 1033333LL;
    CHECK( t, enc.push_frame( fr, auto_fin ).ok() );

    ClipMetadata meta {};
    CHECK( t, enc.finish_clip( meta ).ok() );
    CHECK_EQ( t, meta.frames_encoded, 2U );
    CHECK_EQ( t, meta.bytes_written, static_cast<uint64_t>( 8U + 6U + 6U + 5U ) );
    CHECK_EQ( t, enc_st.flush_calls, 2 );
    CHECK( t, !meta.hit_duration_limit );

    CHECK_EQ( t, meta.clip_id(), std::string_view( "ep_001" ) );
    std::vector<uint8_t> disk_bytes;
    CHECK( t, core::read_file_bytes( std::string( meta.file_path() ), disk_bytes ).ok() );
    const std::array<uint8_t, 25> expected_annexb {
        0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x01,
        0x00, 0x00, 0x00, 0x01, 0x02, 0x01,
        0x00, 0x00, 0x00, 0x01, 0x02, 0x01,
        0x00, 0x00, 0x00, 0x01, 0x48
    };
    CHECK_EQ( t, disk_bytes.size(), expected_annexb.size() );
    if ( disk_bytes.size() == expected_annexb.size() )
        CHECK( t, std::equal( disk_bytes.begin(), disk_bytes.end(), expected_annexb.begin() ) );

    static_cast<void>( ::unlink( meta.file_path_cstr() ) );
    static_cast<void>( ::rmdir( created ) );
}

void test_disk_preflight_and_mid_clip_enospc( TestRun& t )
{
    MockEncState enc_st {};
    MockDiskState disk_st {};
    disk_st.free_bytes = ClipEncoderConfig::kDefaultMinFreeBytes - 1ULL;

    MppClipEncoder enc( make_valid_config( "/tmp" ), make_mock_disk_ops( disk_st ), make_mock_enc_ops( enc_st ) );
    CHECK( t, enc.init().ok() );
    const Status low_st = enc.start_clip( "low_space", 0LL );
    CHECK( t, low_st.code() == Errc::NoMemory );
    CHECK( t, !enc.is_clip_active() );
    CHECK_EQ( t, disk_st.open_calls, 0 );

    disk_st.free_bytes = 256ULL * 1024ULL * 1024ULL;
    disk_st.fail_write_on_call = 2;
    CHECK( t, enc.start_clip( "enospc_clip", 100LL ).ok() );

    ClipFrameView fr {};
    fr.dmabuf_fd = 3;
    fr.pts_us = 100LL;
    bool auto_fin = false;
    CHECK( t, enc.push_frame( fr, auto_fin ).ok() );
    fr.pts_us = 33433LL;
    const Status err_st = enc.push_frame( fr, auto_fin );
    CHECK( t, err_st.code() == Errc::NoMemory );
    CHECK( t, !enc.is_clip_active() );
    CHECK_EQ( t, disk_st.unlink_calls, 1 );
    CHECK_EQ( t, enc.stats().clips_aborted_disk, 1ULL );
    CHECK( t, enc.last_metadata().aborted_disk_error );

    disk_st.fail_write_on_call = -1;
    CHECK( t, enc.start_clip( "recovery_clip", 500000LL ).ok() );
    enc.abort_clip();
    CHECK( t, !enc.is_clip_active() );
}

void test_duration_cap_and_error_guards( TestRun& t )
{
    MockEncState enc_st {};
    MockDiskState disk_st {};
    MppClipEncoder enc( make_valid_config( "/tmp" ), make_mock_disk_ops( disk_st ), make_mock_enc_ops( enc_st ) );
    CHECK( t, enc.init().ok() );

    ClipFrameView fr {};
    fr.dmabuf_fd = 9;
    bool auto_fin = false;
    CHECK( t, enc.push_frame( fr, auto_fin ).code() == Errc::Failed );
    CHECK_EQ( t, enc.stats().frames_dropped_inactive, 1ULL );

    CHECK( t, enc.start_clip( "pts_cap", 1000000LL ).ok() );
    CHECK( t, enc.start_clip( "dup", 1000000LL ).code() == Errc::Busy );

    const uint64_t sub_before_invalid = enc.stats().frames_submitted;
    const uint64_t pkt_before_invalid = enc.stats().packets_written;
    const uint64_t bytes_before_invalid = enc.stats().total_bytes_written;
    const ClipFrameView bad_fr {};
    CHECK( t, enc.push_frame( bad_fr, auto_fin ).code() == Errc::Invalid );
    CHECK( t, enc.is_clip_active() );
    CHECK_EQ( t, enc.stats().frames_submitted, sub_before_invalid );
    CHECK_EQ( t, enc.stats().packets_written, pkt_before_invalid );
    CHECK_EQ( t, enc.stats().total_bytes_written, bytes_before_invalid );

    enc_st.encode_timeout_once = true;
    fr.pts_us = 1000000LL;
    CHECK( t, enc.push_frame( fr, auto_fin ).code() == Errc::Timeout );
    CHECK( t, enc.is_clip_active() );
    CHECK_EQ( t, enc.stats().frames_submitted, sub_before_invalid );
    CHECK_EQ( t, enc.stats().packets_written, pkt_before_invalid );
    CHECK_EQ( t, enc.stats().total_bytes_written, bytes_before_invalid );

    CHECK( t, enc.push_frame( fr, auto_fin ).ok() );
    CHECK( t, !auto_fin );
    fr.pts_us = 6000000LL;
    CHECK( t, enc.push_frame( fr, auto_fin ).ok() );
    CHECK( t, auto_fin );
    CHECK( t, !enc.is_clip_active() );
    CHECK( t, enc.last_metadata().hit_duration_limit );

    ClipMetadata sentinel {};
    const std::string_view k_sentinel = "untouched";
    std::copy_n( k_sentinel.data(), k_sentinel.size(), sentinel.clip_id_buf.data() );
    sentinel.clip_id_buf[k_sentinel.size()] = '\0';
    sentinel.clip_id_len = static_cast<uint16_t>( k_sentinel.size() );
    sentinel.frames_encoded = 99U;
    CHECK( t, enc.finish_clip( sentinel ).code() == Errc::Failed );
    CHECK_EQ( t, sentinel.clip_id(), k_sentinel );
    CHECK_EQ( t, sentinel.frames_encoded, 99U );
}

void test_frame_cap_cpu_nv12_and_fsync_failure( TestRun& t )
{
    MockEncState enc_st {};
    MockDiskState disk_st {};
    ClipEncoderConfig cfg = make_valid_config( "/tmp" );
    cfg.width = 64;
    cfg.height = 64;
    cfg.fps = 1;
    cfg.max_clip_duration_ms = 5000U;
    MppClipEncoder enc( cfg, make_mock_disk_ops( disk_st ), make_mock_enc_ops( enc_st ) );
    CHECK( t, enc.init().ok() );
    CHECK( t, enc.start_clip( "frame_cap_clip", 0LL ).ok() );

    const std::vector<uint8_t> nv12( cfg.nv12_frame_bytes(), 128U );
    ClipFrameView cpu_fr {};
    cpu_fr.nv12_data = nv12.data();
    cpu_fr.nv12_bytes = nv12.size();
    bool auto_fin = false;
    for ( uint32_t i = 0U; i < 4U; ++i )
    {
        cpu_fr.pts_us = static_cast<int64_t>( i ) * 100000LL;
        CHECK( t, enc.push_frame( cpu_fr, auto_fin ).ok() );
        CHECK( t, !auto_fin );
    }
    cpu_fr.pts_us = 400000LL;
    CHECK( t, enc.push_frame( cpu_fr, auto_fin ).ok() );
    CHECK( t, auto_fin );
    CHECK( t, !enc.is_clip_active() );
    CHECK_EQ( t, enc.last_metadata().frames_encoded, 5U );

    disk_st.fail_fsync = true;
    CHECK( t, enc.start_clip( "fsync_fail_clip", 0LL ).ok() );
    cpu_fr.pts_us = 6000000LL;
    const Status fs_st = enc.push_frame( cpu_fr, auto_fin );
    CHECK( t, fs_st.code() == Errc::Lost );
    CHECK( t, !auto_fin );
    CHECK( t, !enc.is_clip_active() );
    CHECK_EQ( t, disk_st.unlink_calls, 1 );
    CHECK( t, enc.last_metadata().aborted_disk_error );

    CHECK( t, enc.start_clip( "fsync_finish_clip", 0LL ).ok() );
    cpu_fr.pts_us = 100000LL;
    CHECK( t, enc.push_frame( cpu_fr, auto_fin ).ok() );
    ClipMetadata sentinel {};
    const std::string_view k_tag = "keep_me";
    std::copy_n( k_tag.data(), k_tag.size(), sentinel.clip_id_buf.data() );
    sentinel.clip_id_buf[k_tag.size()] = '\0';
    sentinel.clip_id_len = static_cast<uint16_t>( k_tag.size() );
    sentinel.frames_encoded = 77U;
    CHECK( t, enc.finish_clip( sentinel ).code() == Errc::Lost );
    CHECK_EQ( t, sentinel.clip_id(), k_tag );
    CHECK_EQ( t, sentinel.frames_encoded, 77U );
    CHECK( t, !enc.is_clip_active() );
    CHECK_EQ( t, disk_st.unlink_calls, 2 );
    CHECK( t, enc.last_metadata().aborted_disk_error );
}

}  // namespace

void test_mpp_clip_encoder( TestRun& t )
{
    test_config_and_strides( t );
    test_clip_id_and_paths( t );
    test_host_default_ops_fail_closed( t );
    test_posix_happy_path_roundtrip( t );
    test_disk_preflight_and_mid_clip_enospc( t );
    test_duration_cap_and_error_guards( t );
    test_frame_cap_cpu_nv12_and_fsync_failure( t );
}
