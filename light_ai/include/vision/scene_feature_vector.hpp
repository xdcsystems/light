// SPDX-License-Identifier: MIT
// include/vision/scene_feature_vector.hpp
// PR-SIGHT-00: Deterministic zero-heap 256-dim scene descriptor for VisionSdrEncoder.
// Layout (exact 256 dims):
//   [0..79]    80 disjoint COCO-80 class energy bins (eliminates cls % 64 collisions)
//   [80..143]  8x8 spatial detection energy grid (64 dims)
//   [144..255] 14 confirmed track slots x 8 motion/geometry features (112 dims)

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "core/detection.hpp"
#include "core/track.hpp"
#include "vision/vision_latent_sdr.hpp"

namespace light_ai::vision
{

inline constexpr std::size_t kSceneCocoClassBins = 80u;
inline constexpr std::size_t kSceneGridAxis = 8u;
inline constexpr std::size_t kSceneGridOffset = kSceneCocoClassBins;
inline constexpr std::size_t kSceneGridBins = kSceneGridAxis * kSceneGridAxis;
inline constexpr std::size_t kSceneTrackOffset = kSceneGridOffset + kSceneGridBins;
inline constexpr std::size_t kSceneTrackFeatures = 8u;
inline constexpr std::size_t kSceneTrackSlots =
    ( static_cast<std::size_t>( kVisionSdrDim ) - kSceneTrackOffset ) / kSceneTrackFeatures;

static_assert( kVisionSdrDim >= 256u, "scene feature vector requires >= 256 dims" );
static_assert( kSceneCocoClassBins == 80u, "COCO-80 requires 80 disjoint class bins" );
static_assert( kSceneTrackOffset + ( kSceneTrackSlots * kSceneTrackFeatures ) ==
                   static_cast<std::size_t>( kVisionSdrDim ),
               "scene feature vector layout must exactly fill kVisionSdrDim" );

inline bool scene_track_finite( const TrackState& tr ) noexcept
{
    return std::isfinite( tr.cx ) && std::isfinite( tr.cy ) && std::isfinite( tr.bw ) &&
           std::isfinite( tr.bh ) && std::isfinite( tr.vx ) && std::isfinite( tr.vy );
}

inline void accumulate_scene_detections( const DetList& dets,
                                         const float inv_w,
                                         const float inv_h,
                                         std::array<float, kVisionSdrDim>& out_emb ) noexcept
{
    const std::size_t det_count =
        ( dets.n > 0 ) ? std::min<std::size_t>( static_cast<std::size_t>( dets.n ), dets.d.size() ) : 0u;
    for ( std::size_t i = 0u; i < det_count; ++i )
    {
        const Detection& d = dets.d[i];
        if ( !det_usable( d ) || d.conf <= 0.0f )
        {
            continue;
        }
        const float conf = std::clamp( d.conf, 0.0f, 1.0f );
        if ( d.cls >= 0 && static_cast<std::size_t>( d.cls ) < kSceneCocoClassBins )
        {
            out_emb[static_cast<std::size_t>( d.cls )] += conf;
        }
        const float cx = std::clamp( ( d.x + ( 0.5f * d.w ) ) * inv_w, 0.0f, 1.0f );
        const float cy = std::clamp( ( d.y + ( 0.5f * d.h ) ) * inv_h, 0.0f, 1.0f );
        const float grid_f = static_cast<float>( kSceneGridAxis );
        const std::size_t gx = std::min<std::size_t>( kSceneGridAxis - 1u, static_cast<std::size_t>( cx * grid_f ) );
        const std::size_t gy = std::min<std::size_t>( kSceneGridAxis - 1u, static_cast<std::size_t>( cy * grid_f ) );
        out_emb[kSceneGridOffset + ( gy * kSceneGridAxis ) + gx] += conf;
    }
}

inline void encode_scene_tracks( const TrajList& trajs,
                                 const float inv_w,
                                 const float inv_h,
                                 std::array<float, kVisionSdrDim>& out_emb ) noexcept
{
    const std::size_t traj_count =
        ( trajs.n > 0 ) ? std::min<std::size_t>( static_cast<std::size_t>( trajs.n ), trajs.d.size() ) : 0u;
    std::size_t slot_idx = 0u;
    for ( std::size_t i = 0u; i < traj_count && slot_idx < kSceneTrackSlots; ++i )
    {
        const TrackState& tr = trajs.d[i];
        if ( tr.state != TRACK_CONF || !scene_track_finite( tr ) )
        {
            continue;
        }
        const std::size_t base = kSceneTrackOffset + ( slot_idx * kSceneTrackFeatures );
        out_emb[base + 0u] = std::clamp( tr.cx * inv_w, 0.0f, 1.0f );
        out_emb[base + 1u] = std::clamp( tr.cy * inv_h, 0.0f, 1.0f );
        out_emb[base + 2u] = std::clamp( tr.bw * inv_w, 0.0f, 1.0f );
        out_emb[base + 3u] = std::clamp( tr.bh * inv_h, 0.0f, 1.0f );
        out_emb[base + 4u] = std::clamp( tr.vx * inv_w, -2.0f, 2.0f );
        out_emb[base + 5u] = std::clamp( tr.vy * inv_h, -2.0f, 2.0f );
        out_emb[base + 6u] = 1.0f;
        out_emb[base + 7u] = std::clamp( static_cast<float>( tr.n_pts ) * 0.05f, 0.0f, 1.0f );
        ++slot_idx;
    }
}

inline void build_scene_feature_vector( const DetList& dets,
                                        const TrajList& trajs,
                                        const int frame_w,
                                        const int frame_h,
                                        std::array<float, kVisionSdrDim>& out_emb ) noexcept
{
    out_emb.fill( 0.0f );
    if ( frame_w <= 0 || frame_h <= 0 )
    {
        return;
    }
    const float inv_w = 1.0f / static_cast<float>( frame_w );
    const float inv_h = 1.0f / static_cast<float>( frame_h );
    accumulate_scene_detections( dets, inv_w, inv_h, out_emb );
    encode_scene_tracks( trajs, inv_w, inv_h, out_emb );
}

}  // namespace light_ai::vision
