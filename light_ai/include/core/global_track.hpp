// Cross-camera person Re-ID gallery and crop scheduler (SDK-free, zero heap, noexcept).
// Runs entirely on the pipeline thread: Tracker keeps per-camera local IDs for
// trajectories, while GlobalTrackTable syncs TrackState::global_id across cameras.

#pragma once

#include <array>
#include <cstdint>

#include "core/geometry.hpp"  // LbGeom
#include "core/track.hpp"     // TrajList, TrackState

namespace reid_cfg
{
    enum
    {
        kMaxSources = 4,
        kMaxLocalTracks = TrajList::cap,
        kMaxGlobalTracks = 64,
        kReidDimMax = 512,
        kReidSlots = 4,
        kReidQueueCap = 4,
        kSwitchConfirmHits = 2,
        kNewConfirmHits = 2,  // consecutive unmatched crops required before allocating a new global id
        kProtosPerCam = 2,
        kMaxProtos = 4,
        kReidRefreshFrames = 15,
        kReidStableFrames = 30,
        kReidStableSamples = 5,
        kMaxCropsPerFrame = 2
    };
    static_assert( static_cast<int>( reid_cfg::kMaxGlobalTracks ) <= 64, "cannot_link fits uint64_t" );
}

struct ReidJob
{
    int slot = -1;
    int src_idx = 0;
    int local_id = 0;
    uint32_t gen = 0;
    int64_t ts_us = 0;
    // Diagnostics only (--reid-log): the per-source frame index and the crop size in tensor pixels.
    int frame = -1;
    int crop_w = 0;
    int crop_h = 0;
};

struct ReidResult
{
    int src_idx = 0;
    int local_id = 0;
    uint32_t gen = 0;
    int64_t ts_us = 0;
    int dim = 0;
    bool ok = false;
    std::array<float, reid_cfg::kReidDimMax> feat {};
    // Copied from the job (--reid-log).
    int frame = -1;
    int crop_w = 0;
    int crop_h = 0;
};

// The branch GlobalTrackTable::apply_result() took for one result.
enum class ReidDecisionKind : uint8_t
{
    Invalid,           // rejected result: not ok, bad source / dim, non-finite feature
    DeadLocal,         // the local track is gone
    BoundKeep,         // bound track stays on its global id
    BoundPending,      // switch or merge candidate seen, not yet confirmed
    BoundSwitch,       // switch confirmed, track rebound
    BoundMerge,        // clone merged into an older global id, the clone's slot cleared
    UnboundMatch,      // unbound track bound to a gallery entry
    UnboundAmbiguous,  // a match clears the threshold, but not the margin
    UnboundPending,    // unmatched crop, waiting for confirmation before allocating a new global id
    UnboundNew,        // new global id allocated
    UnboundFull        // no free or evictable slot (defensive: needs more local tracks than slots)
};

constexpr const char* reid_decision_name( ReidDecisionKind kind ) noexcept
{
    switch ( kind )
    {
        case ReidDecisionKind::Invalid:
            return "invalid";
        case ReidDecisionKind::DeadLocal:
            return "dead_local";
        case ReidDecisionKind::BoundKeep:
            return "bound_keep";
        case ReidDecisionKind::BoundPending:
            return "bound_pending";
        case ReidDecisionKind::BoundSwitch:
            return "bound_switch";
        case ReidDecisionKind::BoundMerge:
            return "bound_merge";
        case ReidDecisionKind::UnboundMatch:
            return "unbound_match";
        case ReidDecisionKind::UnboundAmbiguous:
            return "unbound_ambiguous";
        case ReidDecisionKind::UnboundPending:
            return "unbound_pending";
        case ReidDecisionKind::UnboundNew:
            return "unbound_new";
        case ReidDecisionKind::UnboundFull:
            return "unbound_full";
    }
    return "unknown";
}

// One apply_result() outcome, plain data for the caller to log. global_id is the
// id the track holds after the call (0: Invalid, DeadLocal, UnboundAmbiguous,
// UnboundPending, UnboundFull); best_gid and the similarities describe the gallery
// search as it saw the gallery (0 and -2: no search, or no such candidate).
struct ReidDecision
{
    int frame = -1;
    int64_t ts_us = 0;
    int src = 0;
    int local_id = 0;
    uint32_t gen = 0;
    int global_id = 0;
    int best_gid = 0;
    float best_sim = -2.0f;
    float second_sim = -2.0f;
    float cur_sim = -2.0f;
    ReidDecisionKind decision = ReidDecisionKind::Invalid;
    int crop_w = 0;
    int crop_h = 0;
};

struct ReidCropReq
{
    int local_id = 0;
    uint32_t gen = 0;
    LbGeom srect {};
};

struct LocalBinding
{
    int local_id = 0;
    uint32_t gen = 0;
    int64_t last_seen_us = 0;
    bool active = false;
};

// One L2-normalized appearance of a global track as one camera saw it.
struct ReidProto
{
    bool used = false;
    int src_idx = 0;
    int samples = 0;
    std::array<float, reid_cfg::kReidDimMax> feat {};
};

struct GlobalTrack
{
    bool used = false;
    int global_id = 0;
    int64_t birth_us = 0;
    int64_t last_seen_us = 0;
    int dim = 0;
    int samples = 0;
    std::array<ReidProto, reid_cfg::kMaxProtos> protos {};
    std::array<LocalBinding, reid_cfg::kMaxSources> cams {};
    // Bit s: the identity in slot s was a live track of one camera at the same time
    // as this one, so the two are never merged.
    uint64_t cannot_link = 0;
};

// In-place L2 normalization; returns false on zero/non-finite vector.
bool l2_normalize( float* vec, int dim ) noexcept;

// Inner product of two unit feature vectors (cosine similarity).
float dot_feature( const float* a, const float* b, int dim ) noexcept;

// best / second / cur rank every candidate. The *_other_* triple skips the track's own slot, so a
// clone merge sees its best outside candidate even while the clone itself scores higher.
struct ReidSimMatch
{
    int best_slot = -1;
    float best_sim = -2.0f;
    float second_sim = -2.0f;
    float cur_sim = -2.0f;
    int best_other_slot = -1;
    float best_other_sim = -2.0f;
    float second_other_sim = -2.0f;
};

struct CropBounds
{
    float sx = 1.0f;
    float sy = 1.0f;
    int min_w = 16;
    int min_h = 32;
};

struct CropCand
{
    ReidCropReq req {};
    bool need_init = false;
    int frames_since_reid = 0;
    int idx = 0;
};

class GlobalTrackTable
{
    struct LiveLocal
    {
        // Consecutive confirmations of one candidate in one mode (clone merge or switch).
        int count_pending( int gid, bool merge ) noexcept
        {
            const bool again = pending_switch_merge == merge && pending_switch_gid == gid;
            pending_switch_hits = again ? ( pending_switch_hits + 1 ) : 1;
            pending_switch_gid = gid;
            pending_switch_merge = merge;
            return pending_switch_hits;
        }
        void clear_pending() noexcept
        {
            pending_switch_gid = 0;
            pending_switch_hits = 0;
            pending_switch_merge = false;
        }

    public:
        bool alive = false;
        int local_id = 0;
        uint32_t gen = 0;
        int global_slot = -1;
        int pending_switch_gid = 0;
        int pending_switch_hits = 0;
        bool pending_switch_merge = false;
        uint8_t pending_new_hits = 0;
        int frames_since_reid = 0;
        int unbound_attempts = 0;
    };

    // One rule for a bound track: not met, met but unconfirmed, or applied.
    enum class BoundStep : uint8_t
    {
        Skip,
        Pending,
        Done
    };

public:
    explicit GlobalTrackTable( float sim_thr = 0.62f ) noexcept;

    void set_sim_thr( float thr ) noexcept { sim_thr_ = thr; }
    float sim_thr() const noexcept { return sim_thr_; }
    void reset() noexcept;

    // Synchronizes camera `src_idx`: deactivates vanished tracks, evicts expired
    // global tracks (> 45 s), and writes TrackState::global_id onto live trajs.
    void sync_cam( int src_idx, TrajList& trajs, int64_t ts_us ) noexcept;

    // Writes current global_id onto live trajs without advancing frame counters.
    void refresh_global_ids( int src_idx, TrajList& trajs ) const noexcept;

    // Applies an asynchronous Re-ID inference result with collision guard;
    // returns true when the track moves onto an existing gallery slot: an unbound
    // match (margin check, lower threshold for a camera that slot has no prototype
    // of), or a bound switch or clone merge (both with hysteresis). Low-quality,
    // clipped or occluded crops never get here: select_crops() refuses them up
    // front. A non-null out is overwritten with the decision taken.
    bool apply_result( const ReidResult& res, ReidDecision* out = nullptr ) noexcept;

    // Selects up to max_req confirmed track crops mapped to tensor pixels (even-aligned,
    // within lb, and at least 1/8 of dst_w x dst_h to obey RGA3/RGA2 8x upscale limit).
    // Quality gate: at least 40 x 112 tensor pixels with height / width in 1.0..4.5.
    // Clipped (touching the band edge, or squeezed below its height prior) and occluded
    // (IoU with a peer track >= 0.30) tracks are refused here, so results are always clean.
    int select_crops( int src_idx,
                      const TrajList& trajs,
                      const LbGeom& lb,
                      int src_w,
                      int src_h,
                      int dst_w,
                      int dst_h,
                      ReidCropReq* dst,
                      int max_req ) const noexcept;

    // Resets refresh counter only after RGA crop + queue submission succeeds.
    void mark_dispatched( int src_idx, int local_id, uint32_t gen ) noexcept;

    int active_global_count() const noexcept;

private:
    int find_live_idx( int src_idx, int local_id, uint32_t gen ) const noexcept;
    int find_global_by_local( int src_idx, int local_id, uint32_t gen ) const noexcept;
    int alloc_global_slot() noexcept;
    void bind_slot( int gslot, int src_idx, int local_id, uint32_t gen, int64_t ts_us ) noexcept;
    void clear_slot( int s ) noexcept;
    void link_live_on_cam( int src_idx, int gslot ) noexcept;
    void update_protos( GlobalTrack& g, int src_idx, const float* feat, int dim ) noexcept;
    void sync_global_entry( int s, int src_idx, const TrajList& trajs, int64_t ts_us ) noexcept;
    BoundStep try_merge_clone( const ReidResult& res, LiveLocal& lv, int cur_slot, const ReidSimMatch& m, ReidDecision* out ) noexcept;
    void merge_slots( int from, int into, const ReidResult& res, LiveLocal& lv ) noexcept;
    BoundStep try_switch_bound( const ReidResult& res, LiveLocal& lv, int cur_slot, const ReidSimMatch& m, ReidDecision* out ) noexcept;
    bool apply_bound_result( const ReidResult& res, LiveLocal& lv, int cur_slot, ReidDecision* out ) noexcept;
    bool apply_unbound_result( const ReidResult& res, LiveLocal& lv, ReidDecision* out ) noexcept;
    bool try_pick_crop( int src_idx,
                        const TrajList& trajs,
                        int k,
                        const LbGeom& lb,
                        float sx,
                        float sy,
                        int min_w,
                        int min_h,
                        bool& need_init,
                        int& frames_since_reid,
                        ReidCropReq& out ) const noexcept;

private:
    std::array<GlobalTrack, reid_cfg::kMaxGlobalTracks> tracks_ {};
    std::array<std::array<LiveLocal, reid_cfg::kMaxLocalTracks>, reid_cfg::kMaxSources> live_ {};
    int next_global_id_ = 1;
    float sim_thr_ = 0.62f;
};
