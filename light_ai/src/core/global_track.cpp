#include <algorithm>
#include <cmath>
#include <numeric>

#include "core/box_math.hpp"
#include "core/global_track.hpp"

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

namespace
{
    constexpr float kReidMargin = 0.06f;
    constexpr float kSwitchMargin = 0.07f;
    // Switching a bound track to another identity requires extra confidence above sim_thr_.
    constexpr float kSwitchExtra = 0.07f;
    // A binding is weak when its current similarity is this far below the match threshold.
    constexpr float kCurWeakDelta = 0.05f;
    constexpr float kEmaAlpha = 0.20f;
    constexpr float kEmaRefreshExtra = 0.05f;
    constexpr float kMaxOtherIoU = 0.30f;
    constexpr float kClipHpRatio = 0.85f;
    constexpr int64_t kGlobalMaxAgeUs = 45LL * 1000 * 1000;
    constexpr int kUnboundRetryFrames = 5;
    // A camera's second prototype is a new view, not a near copy of its first one.
    constexpr float kNewProtoSimThr = 0.85f;
    constexpr float kNoSim = -2.0f;
    // First match from a camera the gallery entry has no prototype of: a lower threshold and margin.
    constexpr float kCrossCamDelta = 0.08f;
    constexpr float kCrossCamSingleDelta = 0.10f;  // only one candidate in the gallery
    constexpr float kCrossCamFloor = 0.45f;
    constexpr float kCrossCamMargin = 0.05f;
    // A bound track merges into an older identity only on a strong match.
    constexpr float kMergeExtra = 0.08f;
    constexpr float kMergeFloor = 0.70f;
    // Crop quality in tensor pixels: smaller or oddly shaped crops give unreliable features.
    constexpr int kMinQualityW = 40;
    constexpr int kMinQualityH = 112;
    constexpr float kMinQualityAspect = 1.0f;  // height / width
    constexpr float kMaxQualityAspect = 4.5f;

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

    bool any_cam_active( const GlobalTrack& g ) noexcept
    {
        return std::any_of( g.cams.begin(), g.cams.end(), []( const LocalBinding& b ) { return b.active; } );
    }

    bool collides_on_cam( const GlobalTrack& g, int src_idx, int local_id, uint32_t gen ) noexcept
    {
        const LocalBinding& b = g.cams[src_idx];
        return b.active && ( b.local_id != local_id || b.gen != gen );
    }

    bool active_on_other_cam( const GlobalTrack& g, int src_idx ) noexcept
    {
        const auto* const own = g.cams.begin() + src_idx;
        return std::any_of( g.cams.begin(), g.cams.end(), [own]( const LocalBinding& b ) { return b.active && &b != own; } );
    }

    // The cannot_link bit of gallery slot s, 0 <= s < kMaxGlobalTracks.
    constexpr uint64_t slot_bit( int s ) noexcept
    {
        return uint64_t { 1 } << static_cast<unsigned>( s );
    }

    int cam_proto_count( const GlobalTrack& g, int src_idx ) noexcept
    {
        return static_cast<int>( std::count_if( g.protos.begin(), g.protos.end(), [src_idx]( const ReidProto& p ) {
            return p.used && p.src_idx == src_idx;
        } ) );
    }

    int free_proto_idx( const GlobalTrack& g ) noexcept
    {
        const auto* const it = std::find_if( g.protos.begin(), g.protos.end(), []( const ReidProto& p ) { return !p.used; } );
        return it != g.protos.end() ? static_cast<int>( it - g.protos.begin() ) : -1;
    }

    // The best prototype similarity of one gallery entry, kNoSim without a prototype. A non-null
    // best_idx takes that prototype's index (-1: none); only_src >= 0 limits both to one camera.
    float best_proto_sim( const GlobalTrack& g, const float* feat, int dim, int only_src = -1, int* best_idx = nullptr ) noexcept
    {
        float best = kNoSim;
        int idx = -1;
        for ( int i = 0; i < reid_cfg::kMaxProtos; ++i )
        {
            const ReidProto& p = g.protos[i];
            if ( !p.used || ( only_src >= 0 && p.src_idx != only_src ) )
                continue;
            const float sim = dot_feature( feat, p.feat.data(), dim );
            if ( sim > best )
            {
                best = sim;
                idx = i;
            }
        }
        if ( best_idx != nullptr )
            *best_idx = idx;
        return best;
    }

    void store_proto( ReidProto& p, int src_idx, const float* feat, int dim ) noexcept
    {
        p.used = true;
        p.src_idx = src_idx;
        p.samples = 1;
        std::copy_n( feat, dim, p.feat.data() );
    }

    bool ema_proto( ReidProto& p, const float* feat, int dim ) noexcept
    {
        std::transform( p.feat.begin(), p.feat.begin() + dim, feat, p.feat.begin(),
                        []( float old_v, float new_v ) { return ( 1.0f - kEmaAlpha ) * old_v + kEmaAlpha * new_v; } );
        if ( !l2_normalize( p.feat.data(), dim ) )
            return false;
        ++p.samples;
        return true;
    }

    // With every slot taken: the least-sampled prototype of a camera that holds more than one.
    int find_evictable_proto( const GlobalTrack& g ) noexcept
    {
        int victim = -1;
        for ( int i = 0; i < reid_cfg::kMaxProtos; ++i )
        {
            const ReidProto& p = g.protos[i];
            if ( !p.used || cam_proto_count( g, p.src_idx ) <= 1 )
                continue;
            if ( victim < 0 || p.samples < g.protos[victim].samples )
                victim = i;
        }
        return victim;
    }

    // Moves a merged clone's prototypes into the free slots of dst, within the per-camera cap.
    void transfer_protos( GlobalTrack& dst, const GlobalTrack& from ) noexcept
    {
        for ( const ReidProto& p : from.protos )
        {
            const int free_idx = free_proto_idx( dst );
            if ( !p.used || free_idx < 0 || cam_proto_count( dst, p.src_idx ) >= reid_cfg::kProtosPerCam )
                continue;
            dst.protos[free_idx] = p;
            dst.samples += p.samples;
        }
    }

    bool has_live_track( const TrajList& trajs, int id, uint32_t gen ) noexcept
    {
        return std::any_of( trajs.d.begin(), trajs.d.begin() + trajs.n, [id, gen]( const TrackState& tr ) {
            return ( tr.state == TRACK_TENT || tr.state == TRACK_CONF ) && tr.id == id && tr.gen == gen;
        } );
    }

    float max_peer_iou( const TrajList& trajs, int self_k ) noexcept
    {
        const TrackState& a = trajs.d[self_k];
        float best = 0.0f;
        for ( int j = 0; j < trajs.n; ++j )
        {
            if ( j == self_k )
                continue;
            const TrackState& b = trajs.d[j];
            if ( b.state != TRACK_TENT && b.state != TRACK_CONF )
                continue;
            const float iou = box_iou( a.cx - a.bw * 0.5f, a.cy - a.bh * 0.5f, a.bw, a.bh,
                                       b.cx - b.bw * 0.5f, b.cy - b.bh * 0.5f, b.bw, b.bh );
            best = std::max( best, iou );
        }
        return best;
    }

    bool build_crop_rect( const TrackState& tr, const LbGeom& lb, const CropBounds& cb,
                          LbGeom& out, bool& clipped ) noexcept
    {
        if ( !std::isfinite( tr.cx ) || !std::isfinite( tr.cy ) ||
             !std::isfinite( tr.bw ) || !std::isfinite( tr.bh ) || tr.bw <= 0.0f || tr.bh <= 0.0f )
            return false;
        const float fl = static_cast<float>( lb.left );
        const float ft = static_cast<float>( lb.top );
        const float fr = static_cast<float>( lb.left + lb.w );
        const float fb = static_cast<float>( lb.top + lb.h );
        const int rx0 = static_cast<int>( std::clamp( std::floor( ( tr.cx - tr.bw * 0.5f ) * cb.sx + fl ), fl, fr ) );
        const int ry0 = static_cast<int>( std::clamp( std::floor( ( tr.cy - tr.bh * 0.5f ) * cb.sy + ft ), ft, fb ) );
        const int rx1 = static_cast<int>( std::clamp( std::ceil( ( tr.cx + tr.bw * 0.5f ) * cb.sx + fl ), fl, fr ) );
        const int ry1 = static_cast<int>( std::clamp( std::ceil( ( tr.cy + tr.bh * 0.5f ) * cb.sy + ft ), ft, fb ) );

        const int el = ( rx0 + 1 ) & ~1;
        const int et = ( ry0 + 1 ) & ~1;
        const int ew = ( rx1 & ~1 ) - el;
        const int eh = ( ry1 & ~1 ) - et;
        if ( ew < cb.min_w || eh < cb.min_h )
            return false;

        const float ar = static_cast<float>( eh ) / static_cast<float>( ew );
        if ( ar < kMinQualityAspect || ar > kMaxQualityAspect )
            return false;

        out = { el, ew, et, eh };
        const bool edge_touch = rx0 <= lb.left + 2 || ry0 <= lb.top + 2 || rx1 >= lb.left + lb.w - 2 || ry1 >= lb.top + lb.h - 2;
        clipped = edge_touch || ( tr.hp > 0.0f && tr.bh < kClipHpRatio * tr.hp );
        return true;
    }

    void rank_candidate( int slot, float sim, int& best_slot, float& best_sim, float& second_sim ) noexcept
    {
        if ( sim > best_sim )
        {
            second_sim = best_sim;
            best_sim = sim;
            best_slot = slot;
            return;
        }
        second_sim = std::max( second_sim, sim );
    }

    ReidSimMatch search_gallery( const std::array<GlobalTrack, reid_cfg::kMaxGlobalTracks>& tracks,
                                 const ReidResult& res,
                                 int cur_slot ) noexcept
    {
        ReidSimMatch m {};
        for ( int s = 0; s < reid_cfg::kMaxGlobalTracks; ++s )
        {
            const GlobalTrack& g = tracks[s];
            if ( !g.used || g.dim != res.dim )
                continue;
            if ( collides_on_cam( g, res.src_idx, res.local_id, res.gen ) )
                continue;
            const float sim = best_proto_sim( g, res.feat.data(), res.dim );
            if ( sim <= kNoSim )  // no prototype
                continue;
            rank_candidate( s, sim, m.best_slot, m.best_sim, m.second_sim );
            if ( s == cur_slot )
            {
                m.cur_sim = sim;
                continue;
            }
            rank_candidate( s, sim, m.best_other_slot, m.best_other_sim, m.second_other_sim );
        }
        return m;
    }

    // The --reid-log record of one apply_result() call; each is a no-op for a null out.
    void open_decision( ReidDecision* out, const ReidResult& res ) noexcept
    {
        if ( out == nullptr )
            return;
        *out = ReidDecision {};
        out->frame = res.frame;
        out->ts_us = res.ts_us;
        out->src = res.src_idx;
        out->local_id = res.local_id;
        out->gen = res.gen;
        out->crop_w = res.crop_w;
        out->crop_h = res.crop_h;
    }

    // Call right after the search: a merge or a new identity may clear the best slot later.
    void note_search( ReidDecision* out,
                      const std::array<GlobalTrack, reid_cfg::kMaxGlobalTracks>& tracks,
                      const ReidSimMatch& m ) noexcept
    {
        if ( out == nullptr )
            return;
        out->best_gid = m.best_slot >= 0 ? tracks[m.best_slot].global_id : 0;
        out->best_sim = m.best_sim;
        out->second_sim = m.second_sim;
        out->cur_sim = m.cur_sim;
    }

    void close_decision( ReidDecision* out, ReidDecisionKind kind, int global_id = 0 ) noexcept
    {
        if ( out == nullptr )
            return;
        out->decision = kind;
        out->global_id = global_id;
    }

}  // namespace

bool l2_normalize( float* vec, int dim ) noexcept
{
    if ( !vec || dim <= 0 )
        return false;
    if ( !std::all_of( vec, vec + dim, []( float x ) { return std::isfinite( x ); } ) )
        return false;
    const double sum = std::inner_product( vec, vec + dim, vec, 0.0, std::plus<>(), []( float x, float y ) {
        return static_cast<double>( x ) * static_cast<double>( y );
    } );
    if ( sum <= 1e-12 )
        return false;
    const float inv = static_cast<float>( 1.0 / std::sqrt( sum ) );
    std::transform( vec, vec + dim, vec, [inv]( float x ) { return x * inv; } );
    return true;
}

float dot_feature( const float* a, const float* b, int dim ) noexcept
{
    if ( !a || !b || dim <= 0 )
        return 0.0f;
    const double acc = std::inner_product( a, a + dim, b, 0.0, std::plus<>(), []( float x, float y ) {
        return static_cast<double>( x ) * static_cast<double>( y );
    } );
    return static_cast<float>( acc );
}

GlobalTrackTable::GlobalTrackTable( float sim_thr ) noexcept : sim_thr_( sim_thr )
{
}

void GlobalTrackTable::reset() noexcept
{
    tracks_.fill( GlobalTrack {} );
    for ( auto& row : live_ )
        row.fill( LiveLocal {} );
    next_global_id_ = 1;
}

int GlobalTrackTable::find_live_idx( int src_idx, int local_id, uint32_t gen ) const noexcept
{
    if ( src_idx < 0 || src_idx >= reid_cfg::kMaxSources )
        return -1;
    const auto& row = live_[src_idx];
    const auto* const it = std::find_if( row.begin(), row.end(), [local_id, gen]( const LiveLocal& lv ) {
        return lv.alive && lv.local_id == local_id && lv.gen == gen;
    } );
    return it != row.end() ? static_cast<int>( it - row.begin() ) : -1;
}

int GlobalTrackTable::find_global_by_local( int src_idx, int local_id, uint32_t gen ) const noexcept
{
    const auto* const it = std::find_if( tracks_.begin(), tracks_.end(), [src_idx, local_id, gen]( const GlobalTrack& g ) {
        if ( !g.used )
            return false;
        const LocalBinding& b = g.cams[src_idx];
        return b.active && b.local_id == local_id && b.gen == gen;
    } );
    return it != tracks_.end() ? static_cast<int>( it - tracks_.begin() ) : -1;
}

int GlobalTrackTable::alloc_global_slot() noexcept
{
    int oldest_inactive = -1;
    int64_t oldest_ts = 0;
    for ( int s = 0; s < reid_cfg::kMaxGlobalTracks; ++s )
    {
        if ( !tracks_[s].used )
            return s;
        if ( !any_cam_active( tracks_[s] ) && ( oldest_inactive < 0 || tracks_[s].last_seen_us < oldest_ts ) )
        {
            oldest_inactive = s;
            oldest_ts = tracks_[s].last_seen_us;
        }
    }
    return oldest_inactive;
}

void GlobalTrackTable::bind_slot( int gslot, int src_idx, int local_id, uint32_t gen, int64_t ts_us ) noexcept
{
    GlobalTrack& g = tracks_[gslot];
    g.cams[src_idx] = { local_id, gen, ts_us, true };
    g.last_seen_us = std::max( g.last_seen_us, ts_us );
    link_live_on_cam( src_idx, gslot );
}

void GlobalTrackTable::clear_slot( int s ) noexcept
{
    tracks_[s] = {};
    for ( GlobalTrack& g : tracks_ )
        g.cannot_link &= ~slot_bit( s );
}

// Tracks one camera shows at the same time are different people.
void GlobalTrackTable::link_live_on_cam( int src_idx, int gslot ) noexcept
{
    for ( const LiveLocal& lv : live_[src_idx] )
    {
        if ( !lv.alive || lv.global_slot < 0 || lv.global_slot == gslot )
            continue;
        tracks_[gslot].cannot_link |= slot_bit( lv.global_slot );
        tracks_[lv.global_slot].cannot_link |= slot_bit( gslot );
    }
}

void GlobalTrackTable::update_protos( GlobalTrack& g, int src_idx, const float* feat, int dim ) noexcept
{
    int near_idx = -1;
    const float near_sim = best_proto_sim( g, feat, dim, src_idx, &near_idx );
    const int cam_count = cam_proto_count( g, src_idx );
    const int free_idx = free_proto_idx( g );
    if ( cam_count < reid_cfg::kProtosPerCam && free_idx >= 0 && ( cam_count == 0 || near_sim < kNewProtoSimThr ) )
    {
        store_proto( g.protos[free_idx], src_idx, feat, dim );
        ++g.samples;
        return;
    }
    if ( near_idx >= 0 )
    {
        if ( ema_proto( g.protos[near_idx], feat, dim ) )
            ++g.samples;
        return;
    }
    // A new camera and no free slot.
    const int victim = find_evictable_proto( g );
    if ( victim >= 0 )
    {
        store_proto( g.protos[victim], src_idx, feat, dim );
        ++g.samples;
        return;
    }
    static_cast<void>( best_proto_sim( g, feat, dim, -1, &near_idx ) );
    if ( near_idx >= 0 && ema_proto( g.protos[near_idx], feat, dim ) )
        ++g.samples;
}

void GlobalTrackTable::sync_global_entry( int s, int src_idx, const TrajList& trajs, int64_t ts_us ) noexcept
{
    GlobalTrack& g = tracks_[s];
    if ( !g.used )
        return;
    if ( g.cams[src_idx].active )
    {
        if ( has_live_track( trajs, g.cams[src_idx].local_id, g.cams[src_idx].gen ) )
        {
            g.cams[src_idx].last_seen_us = ts_us;
            g.last_seen_us = std::max( g.last_seen_us, ts_us );
        }
        else
        {
            g.cams[src_idx].active = false;
        }
    }
    if ( !any_cam_active( g ) && ( ts_us - g.last_seen_us ) > kGlobalMaxAgeUs )
        clear_slot( s );
}

void GlobalTrackTable::sync_cam( int src_idx, TrajList& trajs, int64_t ts_us ) noexcept
{
    if ( src_idx < 0 || src_idx >= reid_cfg::kMaxSources )
        return;

    for ( int s = 0; s < reid_cfg::kMaxGlobalTracks; ++s )
        sync_global_entry( s, src_idx, trajs, ts_us );

    std::array<LiveLocal, reid_cfg::kMaxLocalTracks> next {};
    int out_n = 0;
    for ( int k = 0; k < trajs.n && out_n < reid_cfg::kMaxLocalTracks; ++k )
    {
        TrackState& tr = trajs.d[k];
        if ( tr.state != TRACK_TENT && tr.state != TRACK_CONF )
            continue;
        const int prev = find_live_idx( src_idx, tr.id, tr.gen );
        LiveLocal item = ( prev >= 0 ) ? live_[src_idx][prev] : LiveLocal {};
        item.alive = true;
        item.local_id = tr.id;
        item.gen = tr.gen;
        item.frames_since_reid = ( prev >= 0 ) ? ( item.frames_since_reid + 1 ) : reid_cfg::kReidRefreshFrames;
        const int gslot = find_global_by_local( src_idx, tr.id, tr.gen );
        item.global_slot = gslot;
        tr.global_id = ( gslot >= 0 ) ? tracks_[gslot].global_id : 0;
        next[out_n++] = item;
    }
    live_[src_idx] = next;
    for ( const LiveLocal& lv : next )
    {
        if ( lv.alive && lv.global_slot >= 0 )
            link_live_on_cam( src_idx, lv.global_slot );
    }
}

void GlobalTrackTable::refresh_global_ids( int src_idx, TrajList& trajs ) const noexcept
{
    if ( src_idx < 0 || src_idx >= reid_cfg::kMaxSources )
        return;
    for ( int k = 0; k < trajs.n; ++k )
    {
        TrackState& tr = trajs.d[k];
        if ( tr.state != TRACK_TENT && tr.state != TRACK_CONF )
            continue;
        const int gslot = find_global_by_local( src_idx, tr.id, tr.gen );
        tr.global_id = ( gslot >= 0 ) ? tracks_[gslot].global_id : 0;
    }
}

// A clone: a second identity of a person the gallery already knew, typically born on a camera
// before it could be matched. It is merged into the older one after two confirmations, and only
// while the track still resembles its current slot (cur_sim >= sim_thr - 0.05). A weaker binding
// is left to BoundSwitch: no prototype is copied and no slot is removed.
GlobalTrackTable::BoundStep GlobalTrackTable::try_merge_clone(
    const ReidResult& res, LiveLocal& lv, int cur_slot, const ReidSimMatch& m, ReidDecision* out ) noexcept
{
    const int cand = m.best_other_slot;
    if ( cand < 0 )
        return BoundStep::Skip;
    const bool not_linked = ( tracks_[cur_slot].cannot_link & slot_bit( cand ) ) == 0;
    const bool older_target = tracks_[cand].global_id < tracks_[cur_slot].global_id;
    const bool no_other_cam = !active_on_other_cam( tracks_[cur_slot], res.src_idx );
    const bool merge_margin_ok = m.second_other_sim < -1.0f || ( m.best_other_sim - m.second_other_sim ) >= kReidMargin;
    const float merge_thr = std::max( sim_thr_ + kMergeExtra, kMergeFloor );
    const bool cur_ok = m.cur_sim >= ( sim_thr_ - kCurWeakDelta );
    if ( !cur_ok || !not_linked || !older_target || !no_other_cam || !merge_margin_ok || m.best_other_sim < merge_thr )
        return BoundStep::Skip;

    const int cand_gid = tracks_[cand].global_id;
    if ( lv.count_pending( cand_gid, true ) < reid_cfg::kSwitchConfirmHits )
    {
        close_decision( out, ReidDecisionKind::BoundPending, tracks_[cur_slot].global_id );
        return BoundStep::Pending;
    }
    merge_slots( cur_slot, cand, res, lv );
    close_decision( out, ReidDecisionKind::BoundMerge, cand_gid );
    return BoundStep::Done;
}

// Folds slot `from` (bound only to res's track) into slot `into` and clears it.
void GlobalTrackTable::merge_slots( int from, int into, const ReidResult& res, LiveLocal& lv ) noexcept
{
    GlobalTrack& dst = tracks_[into];
    transfer_protos( dst, tracks_[from] );
    update_protos( dst, res.src_idx, res.feat.data(), res.dim );
    for ( GlobalTrack& g : tracks_ )
    {
        if ( ( g.cannot_link & slot_bit( from ) ) != 0 )
            g.cannot_link |= slot_bit( into );
    }
    dst.cannot_link |= tracks_[from].cannot_link;
    dst.cannot_link &= ~slot_bit( into );
    lv.global_slot = into;  // before bind_slot(): it links the slots of this camera's live tracks
    lv.clear_pending();
    bind_slot( into, res.src_idx, res.local_id, res.gen, res.ts_us );
    clear_slot( from );
}

// Switches only when the current affinity drops below the threshold and another gallery entry
// clears sim_thr_ + kSwitchExtra. cannot_link does not block it: the current binding is the doubtful one.
GlobalTrackTable::BoundStep GlobalTrackTable::try_switch_bound(
    const ReidResult& res, LiveLocal& lv, int cur_slot, const ReidSimMatch& m, ReidDecision* out ) noexcept
{
    const bool cur_weak = m.cur_sim < ( sim_thr_ - kCurWeakDelta );
    const bool margin_ok = m.second_sim < -1.0f || ( m.best_sim - m.second_sim ) >= kReidMargin;
    if ( !cur_weak || !margin_ok || m.best_slot < 0 || m.best_slot == cur_slot ||
         m.best_sim < ( sim_thr_ + kSwitchExtra ) || m.best_sim <= m.cur_sim + kSwitchMargin )
        return BoundStep::Skip;

    const int cand_gid = tracks_[m.best_slot].global_id;
    if ( lv.count_pending( cand_gid, false ) < reid_cfg::kSwitchConfirmHits )
    {
        close_decision( out, ReidDecisionKind::BoundPending, tracks_[cur_slot].global_id );
        return BoundStep::Pending;
    }
    tracks_[cur_slot].cams[res.src_idx].active = false;
    lv.global_slot = m.best_slot;  // before bind_slot(): the old id must not be linked to the new one
    lv.clear_pending();
    bind_slot( m.best_slot, res.src_idx, res.local_id, res.gen, res.ts_us );
    update_protos( tracks_[m.best_slot], res.src_idx, res.feat.data(), res.dim );
    close_decision( out, ReidDecisionKind::BoundSwitch, cand_gid );
    return BoundStep::Done;
}

bool GlobalTrackTable::apply_bound_result( const ReidResult& res, LiveLocal& lv, int cur_slot, ReidDecision* out ) noexcept
{
    const ReidSimMatch m = search_gallery( tracks_, res, cur_slot );
    note_search( out, tracks_, m );
    BoundStep step = try_merge_clone( res, lv, cur_slot, m, out );
    if ( step == BoundStep::Skip )
        step = try_switch_bound( res, lv, cur_slot, m, out );
    if ( step != BoundStep::Skip )
        return step == BoundStep::Done;

    lv.clear_pending();
    if ( tracks_[cur_slot].samples == 0 || m.cur_sim >= sim_thr_ + kEmaRefreshExtra )
        update_protos( tracks_[cur_slot], res.src_idx, res.feat.data(), res.dim );
    close_decision( out, ReidDecisionKind::BoundKeep, tracks_[cur_slot].global_id );
    return false;
}

bool GlobalTrackTable::apply_unbound_result( const ReidResult& res, LiveLocal& lv, ReidDecision* out ) noexcept
{
    const ReidSimMatch m = search_gallery( tracks_, res, -1 );
    note_search( out, tracks_, m );
    const bool cross_cam = m.best_slot >= 0 && cam_proto_count( tracks_[m.best_slot], res.src_idx ) == 0;
    const bool single_cand = m.second_sim < -1.0f;
    const float cross_delta = single_cand ? kCrossCamSingleDelta : kCrossCamDelta;
    const float eff_thr = cross_cam ? std::min( sim_thr_, std::max( kCrossCamFloor, sim_thr_ - cross_delta ) ) : sim_thr_;
    const float eff_margin = cross_cam ? kCrossCamMargin : kReidMargin;
    const bool margin_ok = single_cand || ( m.best_sim - m.second_sim ) >= eff_margin;
    if ( m.best_slot >= 0 && m.best_sim >= eff_thr )
    {
        if ( !margin_ok )
        {
            close_decision( out, ReidDecisionKind::UnboundAmbiguous );
            return false;
        }
        lv.global_slot = m.best_slot;
        lv.unbound_attempts = 0;
        bind_slot( m.best_slot, res.src_idx, res.local_id, res.gen, res.ts_us );
        if ( cross_cam || m.best_sim >= eff_thr + kEmaRefreshExtra )
            update_protos( tracks_[m.best_slot], res.src_idx, res.feat.data(), res.dim );
        close_decision( out, ReidDecisionKind::UnboundMatch, tracks_[m.best_slot].global_id );
        return true;
    }

    const int nslot = alloc_global_slot();
    if ( nslot < 0 )
    {
        close_decision( out, ReidDecisionKind::UnboundFull );
        return false;
    }
    clear_slot( nslot );
    GlobalTrack& g = tracks_[nslot];
    g.used = true;
    g.global_id = next_global_id_++;
    g.birth_us = res.ts_us;
    g.last_seen_us = res.ts_us;
    g.dim = res.dim;
    g.samples = 1;
    store_proto( g.protos[0], res.src_idx, res.feat.data(), res.dim );
    g.cams[res.src_idx] = { res.local_id, res.gen, res.ts_us, true };
    lv.global_slot = nslot;
    lv.unbound_attempts = 0;
    link_live_on_cam( res.src_idx, nslot );
    close_decision( out, ReidDecisionKind::UnboundNew, g.global_id );
    return false;
}

bool GlobalTrackTable::apply_result( const ReidResult& res, ReidDecision* out ) noexcept
{
    open_decision( out, res );  // starts as Invalid
    if ( !res.ok || res.src_idx < 0 || res.src_idx >= reid_cfg::kMaxSources || res.dim <= 0 ||
         res.dim > reid_cfg::kReidDimMax )
        return false;
    // One NaN / Inf would stay in the gallery prototypes and break every later similarity.
    if ( !std::all_of( res.feat.data(), res.feat.data() + res.dim, []( float v ) { return std::isfinite( v ); } ) )
        return false;

    const int lidx = find_live_idx( res.src_idx, res.local_id, res.gen );
    if ( lidx < 0 )
    {
        close_decision( out, ReidDecisionKind::DeadLocal );
        return false;
    }

    LiveLocal& lv = live_[res.src_idx][lidx];
    const int cur_slot = find_global_by_local( res.src_idx, res.local_id, res.gen );
    if ( cur_slot >= 0 )
        return apply_bound_result( res, lv, cur_slot, out );
    return apply_unbound_result( res, lv, out );
}

bool GlobalTrackTable::try_pick_crop( int src_idx,
                                      const TrajList& trajs,
                                      int k,
                                      const LbGeom& lb,
                                      float sx,
                                      float sy,
                                      int min_w,
                                      int min_h,
                                      bool& need_init,
                                      int& frames_since_reid,
                                      ReidCropReq& out ) const noexcept
{
    const TrackState& tr = trajs.d[k];
    if ( tr.state != TRACK_CONF )
        return false;
    const int lidx = find_live_idx( src_idx, tr.id, tr.gen );
    if ( lidx < 0 )
        return false;
    const LiveLocal& lv = live_[src_idx][lidx];
    need_init = ( lv.global_slot < 0 );
    frames_since_reid = lv.frames_since_reid;
    const int unbound_interval = std::min(
        kUnboundRetryFrames << std::min( lv.unbound_attempts, 2 ),
        static_cast<int>( reid_cfg::kReidRefreshFrames ) );
    const int interval = need_init
                               ? unbound_interval
                               : ( ( tracks_[lv.global_slot].samples >= reid_cfg::kReidStableSamples )
                                         ? reid_cfg::kReidStableFrames
                                         : reid_cfg::kReidRefreshFrames );
    if ( lv.frames_since_reid < interval )
        return false;

    LbGeom srect {};
    bool clipped = false;
    if ( !build_crop_rect( tr, lb, { sx, sy, min_w, min_h }, srect, clipped ) )
        return false;
    const bool occluded = max_peer_iou( trajs, k ) >= kMaxOtherIoU;
    if ( clipped || occluded )
        return false;
    out = { tr.id, tr.gen, srect };
    return true;
}

int GlobalTrackTable::select_crops( int src_idx,
                                    const TrajList& trajs,
                                    const LbGeom& lb,
                                    int src_w,
                                    int src_h,
                                    int dst_w,
                                    int dst_h,
                                    ReidCropReq* dst,
                                    int max_req ) const noexcept
{
    if ( !dst || max_req <= 0 || src_idx < 0 || src_idx >= reid_cfg::kMaxSources ||
         src_w <= 0 || src_h <= 0 || lb.w <= 0 || lb.h <= 0 || dst_w <= 0 || dst_h <= 0 )
        return 0;

    const float sx = static_cast<float>( lb.w ) / static_cast<float>( src_w );
    const float sy = static_cast<float>( lb.h ) / static_cast<float>( src_h );
    const int cap = std::min( max_req, static_cast<int>( reid_cfg::kMaxCropsPerFrame ) );
    const int min_w = std::max( ( dst_w + 7 ) / 8, kMinQualityW );
    const int min_h = std::max( ( dst_h + 7 ) / 8, kMinQualityH );

    std::array<CropCand, TrajList::cap> cands {};
    int n_cands = 0;
    for ( int k = 0; k < trajs.n && n_cands < TrajList::cap; ++k )
    {
        CropCand cand {};
        cand.idx = k;
        if ( try_pick_crop( src_idx, trajs, k, lb, sx, sy, min_w, min_h, cand.need_init, cand.frames_since_reid, cand.req ) )
            cands[n_cands++] = cand;
    }

    const int picked = std::min( cap, n_cands );
    const auto cmp = []( const CropCand& a, const CropCand& b ) {
        if ( a.need_init != b.need_init )
            return a.need_init;
        if ( a.frames_since_reid != b.frames_since_reid )
            return a.frames_since_reid > b.frames_since_reid;
        return a.idx < b.idx;
    };
    if ( n_cands > picked )
        std::partial_sort( cands.begin(), cands.begin() + picked, cands.begin() + n_cands, cmp );
    else
        std::sort( cands.begin(), cands.begin() + n_cands, cmp );

    for ( int i = 0; i < picked; ++i )
        dst[i] = cands[i].req;
    return picked;
}

void GlobalTrackTable::mark_dispatched( int src_idx, int local_id, uint32_t gen ) noexcept
{
    const int idx = find_live_idx( src_idx, local_id, gen );
    if ( idx >= 0 )
    {
        LiveLocal& lv = live_[src_idx][idx];
        lv.frames_since_reid = 0;
        if ( lv.global_slot < 0 && lv.unbound_attempts < 4 )
            ++lv.unbound_attempts;
    }
}

int GlobalTrackTable::active_global_count() const noexcept
{
    return static_cast<int>( std::count_if( tracks_.begin(), tracks_.end(), []( const GlobalTrack& g ) {
        return g.used;
    } ) );
}
