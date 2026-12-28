// SPDX-License-Identifier: MIT
// include/app/sleep_activity_detector.hpp
// Sleep inactivity detectors:
//  1) VisualActivityDetector (pipeline thread): confirmed track motion (vx/vy px/s scaled by frame
//     diagonal), confirmed track appearance/disappearance, and global frame luma delta across all
//     active video sources (0..kMaxSources-1).
//  2) VoiceActivityDetector (RT bio thread): when voice heartbeat is fresh, KWS wake defers AND
//     interrupts sleep; non-idle dialog_fsm or barge_in_seq changes (after initial seed) defer
//     sleep start ONLY without interrupting already-started sleep.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/frame_view.hpp"
#include "core/ipc_contracts.hpp"
#include "core/track.hpp"

namespace light_ai::app
{
    inline constexpr std::size_t kMaxSleepActivitySources = static_cast<std::size_t>( ::kMaxSources );
    inline constexpr std::size_t kMaxTrackedConfIds = 16u;

    // Motion threshold justification:
    // Tracker measurement noise is kRMeas = 10 px^2 (sigma_pos ~= 3.16 px). Stationary YOLO box
    // jitter at 10-30 FPS produces zero-mean Kalman velocity oscillations of ~5-20 px/s.
    // Slow human walking at 3-5 m on a 1280x960 frame (diagonal 1600 px) is ~80-250 px/s.
    // 40 px/s at 1600 px diagonal (2.5% diag/s, ~8% of Tracker::kVClampPxs, scaled linearly by
    // frame diagonal and clamped to [15, 120] px/s) rejects stationary box jitter (>2x margin)
    // while reliably detecting real motion.
    inline constexpr float kDefaultMotionSpeedRefPxs = 40.0f;
    inline constexpr float kDefaultMotionRefDiagPx = 1600.0f;
    inline constexpr float kDefaultMotionMinSpeedPxs = 15.0f;
    inline constexpr float kDefaultMotionMaxSpeedPxs = 120.0f;
    inline constexpr float kDefaultLumaDeltaThreshold = 0.06f;  // ~15.3 / 255 normalized BT.601 luma

    struct VisualActivityConfig
    {
        float motion_speed_ref_pxs = kDefaultMotionSpeedRefPxs;
        float ref_diag_px = kDefaultMotionRefDiagPx;
        float min_speed_pxs = kDefaultMotionMinSpeedPxs;
        float max_speed_pxs = kDefaultMotionMaxSpeedPxs;
        float luma_delta_thr = kDefaultLumaDeltaThreshold;
    };

    struct VisualActivityResult
    {
        bool active = false;
        bool motion_detected = false;
        bool track_set_changed = false;
        bool luma_changed = false;
    };

    inline float compute_motion_speed_threshold_pxs( const VisualActivityConfig& cfg,
                                                     const int frame_w,
                                                     const int frame_h ) noexcept
    {
        if ( frame_w <= 0 || frame_h <= 0 || cfg.ref_diag_px <= 0.0f )
        {
            return cfg.motion_speed_ref_pxs;
        }
        const float fw = static_cast<float>( frame_w );
        const float fh = static_cast<float>( frame_h );
        const float diag = std::sqrt( fw * fw + fh * fh );
        const float scaled = cfg.motion_speed_ref_pxs * ( diag / cfg.ref_diag_px );
        return std::clamp( scaled, cfg.min_speed_pxs, cfg.max_speed_pxs );
    }

    struct SceneSummary
    {
        std::size_t tracks = 0u;   // tracks of all sources together
        bool active = false;       // at least one source is active
        bool task_switch = false;  // the number of tracks of the observed source changed
    };

    // Joins the frames of all video sources into one scene. Frames of different sources come in turn, so a decision made
    // on the last frame alone would flip on every frame when one camera sees somebody and another one does not.
    class SceneAggregator
    {
    public:
        SceneSummary observe( const std::size_t src_idx, const std::size_t tracks, const bool active ) noexcept
        {
            SceneSummary out {};
            if ( src_idx < kMaxSleepActivitySources )
            {
                out.task_switch = ( tracks != tracks_[src_idx] );
                tracks_[src_idx] = tracks;
                active_[src_idx] = active;
            }
            for ( std::size_t i = 0u; i < kMaxSleepActivitySources; ++i )
            {
                out.tracks += tracks_[i];
                out.active = out.active || active_[i];
            }
            return out;
        }

        // A source that went off no longer counts. Returns the updated scene summary;
        // task_switch is true only if the reset source had tracks. Invalid index changes nothing.
        SceneSummary reset_source( const std::size_t src_idx ) noexcept
        {
            SceneSummary out {};
            if ( src_idx < kMaxSleepActivitySources )
            {
                out.task_switch = ( tracks_[src_idx] > 0u );
                tracks_[src_idx] = 0u;
                active_[src_idx] = false;
            }
            for ( std::size_t i = 0u; i < kMaxSleepActivitySources; ++i )
            {
                out.tracks += tracks_[i];
                out.active = out.active || active_[i];
            }
            return out;
        }

    private:
        std::array<std::size_t, kMaxSleepActivitySources> tracks_ {};
        std::array<bool, kMaxSleepActivitySources> active_ {};
    };

    class VisualActivityDetector
    {
    public:
        explicit VisualActivityDetector( const VisualActivityConfig& cfg = VisualActivityConfig {} ) noexcept
          : cfg_( cfg )
        {
        }

        void reset_source( const std::size_t src_idx ) noexcept
        {
            if ( src_idx < kMaxSleepActivitySources )
            {
                sources_[src_idx] = SourceState {};
            }
        }

        void reset_all() noexcept
        {
            for ( std::size_t i = 0u; i < kMaxSleepActivitySources; ++i )
            {
                sources_[i] = SourceState {};
            }
        }

        VisualActivityResult observe( const std::size_t src_idx,
                                      const TrackState* const tracks,
                                      const std::size_t count,
                                      const int frame_w,
                                      const int frame_h,
                                      const float luma,
                                      const bool luma_valid ) noexcept
        {
            VisualActivityResult out {};
            if ( src_idx >= kMaxSleepActivitySources )
            {
                return out;
            }
            SourceState& st = sources_[src_idx];
            const float thr_pxs = compute_motion_speed_threshold_pxs( cfg_, frame_w, frame_h );
            const float thr_sq = thr_pxs * thr_pxs;

            std::array<int, kMaxTrackedConfIds> cur_ids {};
            std::size_t cur_count = 0u;
            collect_confirmed_tracks( tracks, count, thr_sq, cur_ids, cur_count, out.motion_detected );

            if ( st.seeded_tracks )
            {
                out.track_set_changed = !id_sets_equal( st.conf_ids, st.conf_count, cur_ids, cur_count );
            }
            st.conf_ids = cur_ids;
            st.conf_count = cur_count;
            st.seeded_tracks = true;

            if ( luma_valid && std::isfinite( luma ) )
            {
                if ( st.has_luma && std::fabs( luma - st.prev_luma ) >= cfg_.luma_delta_thr )
                {
                    out.luma_changed = true;
                }
                st.prev_luma = luma;
                st.has_luma = true;
            }

            out.active = out.motion_detected || out.track_set_changed || out.luma_changed;
            return out;
        }

    private:
        struct SourceState
        {
            std::array<int, kMaxTrackedConfIds> conf_ids {};
            std::size_t conf_count = 0u;
            float prev_luma = 0.0f;
            bool has_luma = false;
            bool seeded_tracks = false;
        };

        void collect_confirmed_tracks( const TrackState* const tracks,
                                       const std::size_t count,
                                       const float thr_sq,
                                       std::array<int, kMaxTrackedConfIds>& out_ids,
                                       std::size_t& out_count,
                                       bool& out_motion ) const noexcept
        {
            out_count = 0u;
            out_motion = false;
            if ( tracks == nullptr )
            {
                return;
            }
            for ( std::size_t i = 0u; i < count; ++i )
            {
                const TrackState& tr = tracks[i];
                if ( tr.state != TRACK_CONF )
                {
                    continue;
                }
                if ( out_count < kMaxTrackedConfIds )
                {
                    out_ids[out_count] = tr.id;
                    ++out_count;
                }
                if ( std::isfinite( tr.vx ) && std::isfinite( tr.vy ) )
                {
                    const float speed_sq = tr.vx * tr.vx + tr.vy * tr.vy;
                    if ( speed_sq >= thr_sq )
                    {
                        out_motion = true;
                    }
                }
            }
            std::sort( out_ids.begin(), out_ids.begin() + static_cast<std::ptrdiff_t>( out_count ) );
        }

        bool id_sets_equal( const std::array<int, kMaxTrackedConfIds>& a,
                            const std::size_t a_n,
                            const std::array<int, kMaxTrackedConfIds>& b,
                            const std::size_t b_n ) const noexcept
        {
            if ( a_n != b_n )
            {
                return false;
            }
            for ( std::size_t i = 0u; i < a_n; ++i )
            {
                if ( a[i] != b[i] )
                {
                    return false;
                }
            }
            return true;
        }

        VisualActivityConfig cfg_ {};
        std::array<SourceState, kMaxSleepActivitySources> sources_ {};
    };

    struct VoiceActivityInput
    {
        bool voice_alive = false;
        uint32_t dialog_fsm = 0u;
        uint32_t barge_in_seq = 0u;
        uint32_t kws_wake_seq = 0u;
    };

    struct VoiceActivityResult
    {
        bool update_last_activity = false;
        bool interrupt_sleep = false;
    };

    class VoiceActivityDetector
    {
    public:
        void reset() noexcept
        {
            last_kws_seq_ = 0u;
            last_barge_seq_ = 0u;
            kws_seeded_ = false;
            barge_seeded_ = false;
        }

        VoiceActivityResult observe( const VoiceActivityInput& in ) noexcept
        {
            VoiceActivityResult out {};
            if ( !in.voice_alive )
            {
                return out;
            }

            if ( kws_seeded_ && in.kws_wake_seq != last_kws_seq_ )
            {
                out.update_last_activity = true;
                out.interrupt_sleep = true;
            }
            last_kws_seq_ = in.kws_wake_seq;
            kws_seeded_ = true;

            if ( barge_seeded_ && in.barge_in_seq != last_barge_seq_ )
            {
                out.update_last_activity = true;
            }
            last_barge_seq_ = in.barge_in_seq;
            barge_seeded_ = true;

            if ( in.dialog_fsm != static_cast<uint32_t>( ipc::DialogFsmState::IdleObserve ) )
            {
                out.update_last_activity = true;
            }
            return out;
        }

    private:
        uint32_t last_kws_seq_ = 0u;
        uint32_t last_barge_seq_ = 0u;
        bool kws_seeded_ = false;
        bool barge_seeded_ = false;
    };
}  // namespace light_ai::app
