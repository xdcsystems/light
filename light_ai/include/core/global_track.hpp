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
        kNewConfirmHits = 3,  // unmatched seed-quality crops (non-seed misses neither count nor reset) before a new global id
        kProtosPerCam = 4,
        kMaxProtos = 8,
        kProbePoolCap = 16,   // pooled probe accumulators shared by the unbound / single-camera tracks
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
    // Seed-quality crop (see GlobalTrackTable::select_crops): may seed or refine a gallery prototype. A crop that
    // is only good enough to match (seed_ok == false) never mints a new global id and never stores a prototype.
    bool seed_ok = true;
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
    bool seed_ok = true;  // copied from the job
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
    bool seed_ok = true;
};

struct LocalBinding
{
    int local_id = 0;
    uint32_t gen = 0;
    int64_t last_seen_us = 0;
    bool active = false;
};

// One L2-normalized appearance of a global track as one camera saw it, quantized to Q1.14 (value * 16384).
struct ReidProto
{
    bool used = false;
    int src_idx = 0;
    int samples = 0;
    std::array<int16_t, reid_cfg::kReidDimMax> feat {};
};

struct GlobalTrack
{
    bool used = false;
    int global_id = 0;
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

// Q1.14 prototype helpers (value * 16384, clamped to +-32767): unit vectors keep ~1e-4 cosine accuracy.
// quantize_q14 writes dim values; dot_q14 is the inner product of a float vector with a Q1.14 one;
// ema_update_q14 folds a unit vector into a prototype (0.80 old + 0.20 new, renormalized), false on a bad vector.
void quantize_q14( const float* src, int16_t* dst, int dim ) noexcept;
float dot_q14( const float* a, const int16_t* q, int dim ) noexcept;
bool ema_update_q14( int16_t* proto, const float* vec, int dim ) noexcept;

// best / second / cur rank every candidate (switch decisions of a bound track).
struct ReidSimMatch
{
    int best_slot = -1;
    float best_sim = -2.0f;
    float second_sim = -2.0f;
    float cur_sim = -2.0f;
};

// The gallery ranked twice for one probe: over the prototypes the track's own camera stored (sc), and over the
// ones of every other camera (xc). A slot may rank in both. Slot -1: no candidate; second -2: no runner-up.
struct ReidSplitMatch
{
    int sc_slot = -1;
    float sc_best = -2.0f;
    float sc_sec = -2.0f;
    int xc_slot = -1;
    float xc_best = -2.0f;
    float xc_sec = -2.0f;
};

// One gallery candidate of an unbound track with the threshold and margin it has to clear.
struct ReidCandidate
{
    int slot = -1;
    float best = -2.0f;
    float sec = -2.0f;      // runner-up on the same side, -2: none
    float thr = 0.0f;
    float margin = 0.0f;
    bool lenient = false;   // binds on one crop without the strong-match bonus
};

using ReidFeat = std::array<float, reid_cfg::kReidDimMax>;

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
        // Consecutive confirmations of one candidate in one mode: clone merge, or switch (also the unbound bind
        // of a track without a probe_pool_ slot).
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
        // Sets global_slot; a binding lost here must not leave a switch count for the unbound pool-full fallback.
        void rebind( int gslot ) noexcept
        {
            if ( global_slot >= 0 && gslot < 0 )
                clear_pending();
            global_slot = gslot;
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
        int8_t probe_slot = -1;  // index into probe_pool_, -1: none (keeps a 2 KiB probe off the sync_cam() stack)
        int frames_since_reid = 0;
        int unbound_attempts = 0;
    };
    static_assert( sizeof( LiveLocal ) <= 40, "sync_cam() copies LiveLocal[kMaxLocalTracks] on the RT stack" );

    // Running sum of the seed-quality crops of one unbound or single-camera track (normalized on use).
    struct ProbeBuf
    {
        bool used = false;
        int dim = 0;
        int count = 0;
        std::array<float, reid_cfg::kReidDimMax> sum {};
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
    void reset() noexcept;

    // Synchronizes camera `src_idx`: deactivates vanished tracks, evicts expired global tracks (inactive for
    // > 45 s with prototypes of two cameras, > 20 s with one camera, > 8 s while barely sampled) and writes
    // TrackState::global_id onto live trajs.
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
    // Each request carries seed_ok: width >= 80 and height / width <= 3.4 tensor pixels. Smaller or
    // thinner crops may still match the gallery but never seed a prototype or a new global id.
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

    // Diagnostics and tests: how many probe_pool_ slots are taken.
    int probe_pool_used() const noexcept;

private:
    int find_live_idx( int src_idx, int local_id, uint32_t gen ) const noexcept;
    int find_global_by_local( int src_idx, int local_id, uint32_t gen ) const noexcept;
    int alloc_global_slot() noexcept;
    void bind_slot( int gslot, int src_idx, int local_id, uint32_t gen, int64_t ts_us ) noexcept;
    void clear_slot( int s ) noexcept;
    void link_live_on_cam( int src_idx, int gslot ) noexcept;
    void update_protos( GlobalTrack& g, int src_idx, const float* feat, int dim ) noexcept;
    void sync_global_entry( int s, int src_idx, const TrajList& trajs, int64_t ts_us ) noexcept;
    // probe_pool_ lifecycle: the slot is taken on the first seed-quality crop of an unbound (or single-camera)
    // track and given back on a bind to a multi-camera identity, a merge, a switch, the track's death or reset().
    int alloc_probe_slot() noexcept;
    void release_probe_slot( int slot ) noexcept;
    void release_probe( LiveLocal& lv ) noexcept;
    void release_vanished_probes( int src_idx, const std::array<LiveLocal, reid_cfg::kMaxLocalTracks>& next ) noexcept;
    // Pools res.feat of a seed-quality crop into lv's probe and returns the pooled crop count (0 without a pool
    // slot, or for a crop that is not pooled: not poolable or not seed-quality); probe is the L2-normalized pooled
    // vector, or res.feat itself without pooling.
    int accumulate_probe( const ReidResult& res, LiveLocal& lv, bool poolable, ReidFeat& probe ) noexcept;
    BoundStep try_merge_clone( const ReidResult& res, LiveLocal& lv, int cur_slot, const ReidSimMatch& m,
                               const ReidFeat& probe, int probe_n, ReidDecision* out ) noexcept;
    void merge_slots( int from, int into, const ReidResult& res, const ReidFeat& probe, LiveLocal& lv ) noexcept;
    BoundStep try_switch_bound( const ReidResult& res, LiveLocal& lv, int cur_slot, const ReidSimMatch& m, ReidDecision* out ) noexcept;
    bool apply_bound_result( const ReidResult& res, LiveLocal& lv, int cur_slot, ReidDecision* out ) noexcept;
    bool apply_unbound_result( const ReidResult& res, LiveLocal& lv, ReidDecision* out ) noexcept;
    bool resolve_unbound_candidate( const ReidResult& res, LiveLocal& lv, const ReidCandidate& c, const ReidFeat& probe,
                                    int probe_n, ReidDecision* out ) noexcept;
    bool alloc_new_global( const ReidResult& res, LiveLocal& lv, const ReidFeat& probe, ReidDecision* out ) noexcept;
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
    std::array<ProbeBuf, reid_cfg::kProbePoolCap> probe_pool_ {};
    int next_global_id_ = 1;
    float sim_thr_ = 0.62f;
};

static_assert( sizeof( GlobalTrackTable ) <= 700 * 1024, "GlobalTrackTable must fit stack budget" );
