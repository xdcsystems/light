// SPDX-License-Identifier: MIT
// include/media/mpp_clip_encoder.hpp
// Dedicated Rockchip MPP H.265/H.264 episodic clip encoder with isolated CMA
// pool (RkmppDrmPool<3>), fail-closed disk preflight, mid-clip disk error
// recovery, and bounded 5-10 s Annex-B clip output.
//
// SDK-free by default so host unit tests compile without Rockchip headers.
// Define LIGHT_AI_HAS_RKMPP on RK3588 builds to enable the native MPP_CTX_ENC
// hardware backend.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

#if defined( LIGHT_AI_HAS_RKMPP )
#include <rockchip/mpp_buffer.h>
#include <rockchip/mpp_frame.h>
#include <rockchip/mpp_packet.h>
#include <rockchip/rk_mpi.h>
#endif

#include "core/encoder_config.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#if defined( LIGHT_AI_HAS_RKMPP )
#include "media/rkmpp_drm_pool.hpp"
#endif

namespace light_ai::media
{

enum class ClipCodec : uint8_t
{
    H265 = 0,
    H264 = 1
};

constexpr uint32_t align_up_u32( uint32_t value, uint32_t align ) noexcept
{
    if ( align <= 1U )
        return value;
    const uint32_t rem = value % align;
    if ( rem == 0U )
        return value;
    const uint32_t pad = align - rem;
    return ( value <= std::numeric_limits<uint32_t>::max() - pad ) ? ( value + pad ) : value;
}

struct ClipEncoderConfig
{
    enum : int
    {
        kMinWidth = 64,
        kMaxWidth = 4096,
        kMinHeight = 64,
        kMaxHeight = 2160,
        kMinBitrateKbps = 1000,
        kMaxBitrateKbps = 50000,
        kMaxFps = 120
    };

    enum : uint32_t
    {
        kMinClipDurationMs = 5000U,
        kMaxClipDurationMs = 10000U,
        kHorStrideAlign = 16U,
        kVerStrideAlign = 64U,
        kInputPoolSlots = 3U,
        kMaxInputPoolSlots = 4U,
        kMaxClipIdLen = 96U,
        kMaxFilePathLen = 512U,
        kMaxOutputDirLen = kMaxFilePathLen - 1U - kMaxClipIdLen - 5U - 1U
    };

    enum : uint64_t
    {
        kMinAllowedFreeBytes = 1024ULL * 1024ULL,
        kDefaultMinFreeBytes = 64ULL * 1024ULL * 1024ULL
    };

    uint32_t hor_stride() const noexcept
    {
        return ( width > 0 ) ? align_up_u32( static_cast<uint32_t>( width ), kHorStrideAlign ) : 0U;
    }

    uint32_t ver_stride() const noexcept
    {
        return ( height > 0 ) ? align_up_u32( static_cast<uint32_t>( height ), kVerStrideAlign ) : 0U;
    }

    size_t nv12_frame_bytes() const noexcept
    {
        const size_t hs = static_cast<size_t>( hor_stride() );
        const size_t vs = static_cast<size_t>( ver_stride() );
        return ( hs * vs * 3U ) / 2U;
    }

    int effective_fps() const noexcept
    {
        EncoderConfig enc {};
        enc.fps = fps;
        return enc.nominal_fps();
    }

    int effective_gop() const noexcept
    {
        EncoderConfig enc {};
        enc.fps = fps;
        enc.gop_override = gop_frames;
        return enc.gop();
    }

    uint32_t max_frames_per_clip() const noexcept
    {
        const uint64_t eff_fps = static_cast<uint64_t>( effective_fps() );
        const uint64_t frames = ( static_cast<uint64_t>( max_clip_duration_ms ) * eff_fps ) / 1000ULL;
        return ( frames > 0ULL ) ? static_cast<uint32_t>( frames ) : 1U;
    }

    Status validate() const noexcept;

public:
    std::string output_dir;
    int width = 1280;
    int height = 720;
    int fps = 30;
    int bitrate_kbps = 2000;
    int gop_frames = 0;
    uint32_t max_clip_duration_ms = kMaxClipDurationMs;
    uint64_t min_free_bytes = kDefaultMinFreeBytes;
    ClipCodec codec = ClipCodec::H265;
    bool enable_rkmpp_dma32 = true;
};

// Input frame view. For CPU NV12 buffers (dmabuf_fd < 0), nv12_data must be
// laid out with ClipEncoderConfig::kHorStrideAlign (16-byte) horizontal stride
// and kVerStrideAlign (64-byte) vertical stride, and nv12_bytes must be at
// least ClipEncoderConfig::nv12_frame_bytes().
struct ClipFrameView
{
    const uint8_t* nv12_data = nullptr;
    size_t nv12_bytes = 0;
    int dmabuf_fd = -1;
    int64_t pts_us = 0;
    bool force_idr = false;
};

struct ClipEncodedPacket
{
    const uint8_t* data = nullptr;
    size_t size = 0;
    int64_t pts_us = 0;
    bool is_keyframe = false;
    bool is_eos = false;
};

struct ClipMetadata
{
    enum : size_t
    {
        kMaxFilePathBytes = static_cast<size_t>( ClipEncoderConfig::kMaxFilePathLen ),
        kMaxClipIdBytes = static_cast<size_t>( ClipEncoderConfig::kMaxClipIdLen ) + 1U
    };

    std::string_view file_path() const noexcept
    {
        const size_t n = ( file_path_len < kMaxFilePathBytes ) ? static_cast<size_t>( file_path_len ) : 0U;
        return std::string_view( file_path_buf.data(), n );
    }

    const char* file_path_cstr() const noexcept { return file_path_buf.data(); }

    std::string_view clip_id() const noexcept
    {
        const size_t n = ( clip_id_len < kMaxClipIdBytes ) ? static_cast<size_t>( clip_id_len ) : 0U;
        return std::string_view( clip_id_buf.data(), n );
    }

    const char* clip_id_cstr() const noexcept { return clip_id_buf.data(); }

public:
    std::array<char, kMaxFilePathBytes> file_path_buf {};
    std::array<char, kMaxClipIdBytes> clip_id_buf {};
    uint16_t file_path_len = 0U;
    uint16_t clip_id_len = 0U;
    ClipCodec codec = ClipCodec::H265;
    int width = 0;
    int height = 0;
    int fps = 0;
    int bitrate_kbps = 0;
    int64_t start_pts_us = 0;
    int64_t end_pts_us = 0;
    uint32_t frames_encoded = 0;
    uint64_t bytes_written = 0;
    bool hit_duration_limit = false;
    bool aborted_disk_error = false;
};

struct ClipEncoderStats
{
    uint64_t clips_started = 0;
    uint64_t clips_finalized = 0;
    uint64_t clips_aborted_disk = 0;
    uint64_t frames_submitted = 0;
    uint64_t frames_dropped_inactive = 0;
    uint64_t packets_written = 0;
    uint64_t total_bytes_written = 0;
    uint64_t last_free_bytes = 0;
};

// Injectable disk I/O operations table (const void* ctx for const-correctness).
struct ClipDiskOps
{
    Status ( *query_free_bytes )( const void* ctx, const char* dir_path, uint64_t& out_free_bytes ) noexcept = nullptr;
    Status ( *open_file )( const void* ctx, const char* file_path, int& out_fd ) noexcept = nullptr;
    Status ( *write_all )( const void* ctx, int fd, const uint8_t* data, size_t size ) noexcept = nullptr;
    Status ( *fsync_and_close )( const void* ctx, int fd ) noexcept = nullptr;
    void ( *unlink_file )( const void* ctx, const char* file_path ) noexcept = nullptr;
    const void* ctx = nullptr;
};

// Injectable encoder operations table (opaque uintptr_t handle, const void* ctx).
struct ClipEncoderOps
{
    Status ( *open_encoder )( const void* ctx, const ClipEncoderConfig& cfg, uintptr_t& out_handle ) noexcept = nullptr;
    Status ( *encode_frame )( const void* ctx,
                              uintptr_t handle,
                              const ClipFrameView& frame,
                              ClipEncodedPacket& out_pkt ) noexcept = nullptr;
    Status ( *flush_eos )( const void* ctx, uintptr_t handle, ClipEncodedPacket& out_pkt ) noexcept = nullptr;
    void ( *release_packet )( const void* ctx, uintptr_t handle, ClipEncodedPacket& pkt ) noexcept = nullptr;
    void ( *close_encoder )( const void* ctx, uintptr_t handle ) noexcept = nullptr;
    const void* ctx = nullptr;
};

#if defined( LIGHT_AI_HAS_RKMPP )
// Inline hardware state for the RK3588 MPP_CTX_ENC backend (zero heap allocation).
struct RkmppClipBackendState : private NonMovable<RkmppClipBackendState>
{
    enum : int
    {
        kInputPoolSlots = static_cast<int>( ClipEncoderConfig::kInputPoolSlots )
    };

    enum : int64_t
    {
        kPollTimeoutMs = 50
    };

    RkmppClipBackendState* self = nullptr;
    MppCtx ctx = nullptr;
    MppApi* mpi = nullptr;
    RkmppDrmPool<kInputPoolSlots> input_pool {};
    size_t pool_bytes = 0U;
    MppPacket active_pkt = nullptr;
    uint32_t next_slot = 0;
    ClipEncoderConfig cfg {};
    bool open = false;
    bool eos_sent = false;
};
#endif

// Default POSIX disk operations (statvfs, open, write, fsync+close, unlink).
ClipDiskOps default_posix_disk_ops() noexcept;

// Default encoder operations: native RKMPP on RK3588 builds, fail-closed otherwise.
ClipEncoderOps default_clip_encoder_ops() noexcept;

// Validates clip_id: 1..96 ASCII characters in [A-Za-z0-9_-], no path separators.
bool is_valid_clip_id( std::string_view clip_id ) noexcept;

// Builds "<output_dir>/<clip_id>.h265" (or ".h264") after normalizing trailing '/'.
std::string build_clip_path( std::string_view output_dir, std::string_view clip_id, ClipCodec codec );

class MppClipEncoder : private NonMovable<MppClipEncoder>
{
public:
    enum : uint32_t
    {
        kMaxFlushDrainSteps = 16U,
        kMaxClipIdLen = ClipEncoderConfig::kMaxClipIdLen,
        kInputPoolSlots = ClipEncoderConfig::kInputPoolSlots,
        kMaxInputPoolSlots = ClipEncoderConfig::kMaxInputPoolSlots
    };
    static_assert( kInputPoolSlots <= kMaxInputPoolSlots, "input pool slots exceed configured maximum" );

    explicit MppClipEncoder( ClipEncoderConfig cfg,
                             ClipDiskOps disk_ops = default_posix_disk_ops(),
                             ClipEncoderOps enc_ops = default_clip_encoder_ops() ) noexcept;
    ~MppClipEncoder() noexcept { teardown(); }

    Status init() noexcept;
    void teardown() noexcept;

    Status start_clip( std::string_view clip_id, int64_t start_pts_us ) noexcept;
    Status push_frame( const ClipFrameView& frame, bool& out_auto_finalized ) noexcept;
    Status finish_clip( ClipMetadata& out_meta ) noexcept;
    void abort_clip() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    bool is_clip_active() const noexcept { return clip_active_; }
    const ClipEncoderConfig& config() const noexcept { return cfg_; }
    const ClipEncoderStats& stats() const noexcept { return stats_; }
    const ClipMetadata& last_metadata() const noexcept { return last_meta_; }

private:
    bool ops_complete() const noexcept;
    size_t build_clip_path_into( std::string_view clip_id,
                                 std::array<char, ClipMetadata::kMaxFilePathBytes>& out_buf ) const noexcept;
    void copy_active_to_last_and_reset( bool disk_error ) noexcept;
    Status write_packet_or_abort( const ClipEncodedPacket& pkt ) noexcept;
    Status finish_active_clip() noexcept;
    void abort_active_clip_locked( bool disk_error ) noexcept;

private:
    ClipEncoderConfig cfg_;
    ClipDiskOps disk_ops_;
    ClipEncoderOps enc_ops_;
#if defined( LIGHT_AI_HAS_RKMPP )
    RkmppClipBackendState rkmpp_state_ {};
#endif
    uintptr_t enc_handle_ = 0U;
    int active_fd_ = -1;
    bool initialized_ = false;
    bool clip_active_ = false;
    std::array<char, ClipMetadata::kMaxFilePathBytes> scratch_path_ {};
    ClipMetadata active_meta_ {};
    ClipMetadata last_meta_ {};
    ClipEncoderStats stats_ {};
};

}  // namespace light_ai::media
