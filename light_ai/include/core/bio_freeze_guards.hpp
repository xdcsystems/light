#pragma once

// Aurora Bio-AI K-61: Batch 3 Feature Freeze core policy guards.
// Header-only, SDK-free, zero heap allocation, zero mutable statics, noexcept.

#include <algorithm>
#include <cstdint>

namespace core
{

inline constexpr uint32_t kMaxSpeechTags = 4096u;
inline constexpr uint32_t kDefaultUtteranceMaxBurst = 4u;
inline constexpr uint32_t kDefaultUtteranceMaxPerWindow = 6u;
inline constexpr uint64_t kDefaultUtteranceWindowNs = 10'000'000'000uLL;

enum class UpgradeFreezeDecision : uint8_t
{
    kAllowed = 0u,
    kBlockedByDegradedFreeze = 1u,
    kBlockedBySleepWindow = 2u,
    kBlockedByActiveTx = 3u,
    kAbortedByDegradedFreeze = 4u,
};

enum class UpgradeFreezeState : uint8_t
{
    kIdle = 0u,
    kPreparing = 1u,
    kCommitted = 2u,
    kAbortedByDegradedFreeze = 3u,
};

class UpgradeFreezeInterlock
{
public:
    UpgradeFreezeInterlock() noexcept = default;

    [[nodiscard]] UpgradeFreezeDecision can_start_upgrade(
        const bool degraded_freeze_active,
        const bool sleep_window_active,
        const uint32_t active_tx_count ) const noexcept
    {
        if ( degraded_freeze_active )
        {
            return UpgradeFreezeDecision::kBlockedByDegradedFreeze;
        }
        if ( sleep_window_active )
        {
            return UpgradeFreezeDecision::kBlockedBySleepWindow;
        }
        if ( active_tx_count > 0u )
        {
            return UpgradeFreezeDecision::kBlockedByActiveTx;
        }
        return UpgradeFreezeDecision::kAllowed;
    }

    [[nodiscard]] UpgradeFreezeDecision begin_prepare(
        const bool degraded_freeze_active,
        const bool sleep_window_active,
        const uint32_t active_tx_count ) noexcept
    {
        const UpgradeFreezeDecision policy =
            can_start_upgrade( degraded_freeze_active, sleep_window_active, active_tx_count );
        if ( policy != UpgradeFreezeDecision::kAllowed )
        {
            return policy;
        }
        if ( state_ == UpgradeFreezeState::kAbortedByDegradedFreeze )
        {
            return UpgradeFreezeDecision::kBlockedByDegradedFreeze;
        }
        if ( state_ != UpgradeFreezeState::kIdle )
        {
            return UpgradeFreezeDecision::kBlockedByActiveTx;
        }
        state_ = UpgradeFreezeState::kPreparing;
        return UpgradeFreezeDecision::kAllowed;
    }

    [[nodiscard]] UpgradeFreezeDecision on_degraded_freeze_entered() noexcept
    {
        if ( state_ == UpgradeFreezeState::kPreparing )
        {
            state_ = UpgradeFreezeState::kAbortedByDegradedFreeze;
            return UpgradeFreezeDecision::kAbortedByDegradedFreeze;
        }
        if ( state_ == UpgradeFreezeState::kAbortedByDegradedFreeze )
        {
            return UpgradeFreezeDecision::kAbortedByDegradedFreeze;
        }
        return UpgradeFreezeDecision::kBlockedByDegradedFreeze;
    }

    [[nodiscard]] UpgradeFreezeDecision commit_upgrade( const bool degraded_freeze_active ) noexcept
    {
        if ( degraded_freeze_active )
        {
            if ( state_ == UpgradeFreezeState::kPreparing )
            {
                state_ = UpgradeFreezeState::kAbortedByDegradedFreeze;
                return UpgradeFreezeDecision::kAbortedByDegradedFreeze;
            }
            return UpgradeFreezeDecision::kBlockedByDegradedFreeze;
        }
        if ( state_ == UpgradeFreezeState::kAbortedByDegradedFreeze )
        {
            return UpgradeFreezeDecision::kAbortedByDegradedFreeze;
        }
        if ( state_ != UpgradeFreezeState::kPreparing )
        {
            return UpgradeFreezeDecision::kBlockedByActiveTx;
        }
        state_ = UpgradeFreezeState::kCommitted;
        return UpgradeFreezeDecision::kAllowed;
    }

    void reset_to_idle() noexcept
    {
        state_ = UpgradeFreezeState::kIdle;
    }

    [[nodiscard]] UpgradeFreezeState state() const noexcept
    {
        return state_;
    }

private:
    UpgradeFreezeState state_ = UpgradeFreezeState::kIdle;
};

struct UtteranceRateLimiterConfig
{
    uint64_t window_ns = kDefaultUtteranceWindowNs;
    uint32_t max_burst = kDefaultUtteranceMaxBurst;
    uint32_t max_sustained_per_window = kDefaultUtteranceMaxPerWindow;
};

class UtteranceRateLimiter
{
public:
    explicit UtteranceRateLimiter(
        const UtteranceRateLimiterConfig& cfg = UtteranceRateLimiterConfig {} ) noexcept
        : cfg_( cfg )
        , tokens_( cfg.max_burst )
    {
    }

    [[nodiscard]] bool try_acquire( const uint64_t mono_ns ) noexcept
    {
        if ( ( cfg_.window_ns == 0uLL ) || ( cfg_.max_burst == 0u ) ||
             ( cfg_.max_sustained_per_window == 0u ) )
        {
            ++dropped_rate_limited_;
            return false;
        }
        if ( !has_last_mono_ns_ )
        {
            has_last_mono_ns_ = true;
            last_mono_ns_ = mono_ns;
            window_start_ns_ = mono_ns;
        }
        if ( mono_ns < last_mono_ns_ )
        {
            ++non_monotonic_rejects_;
            ++dropped_rate_limited_;
            return false;
        }

        const uint64_t elapsed_ns = mono_ns - window_start_ns_;
        const uint64_t full_windows = elapsed_ns / cfg_.window_ns;
        if ( full_windows > 0uLL )
        {
            const uint32_t headroom =
                ( tokens_ < cfg_.max_burst ) ? ( cfg_.max_burst - tokens_ ) : 0u;
            if ( headroom == 0u )
            {
                window_start_ns_ = mono_ns;
            }
            if ( headroom > 0u )
            {
                const uint64_t rate = static_cast<uint64_t>( cfg_.max_sustained_per_window );
                const uint64_t max_windows_needed =
                    ( static_cast<uint64_t>( headroom ) + rate - 1uLL ) / rate;
                if ( full_windows >= max_windows_needed )
                {
                    tokens_ = cfg_.max_burst;
                    window_start_ns_ = mono_ns;
                }
                if ( full_windows < max_windows_needed )
                {
                    const uint64_t added = full_windows * rate;
                    tokens_ = static_cast<uint32_t>( static_cast<uint64_t>( tokens_ ) + added );
                    window_start_ns_ += full_windows * cfg_.window_ns;
                }
            }
        }

        last_mono_ns_ = mono_ns;
        if ( tokens_ == 0u )
        {
            ++dropped_rate_limited_;
            return false;
        }
        --tokens_;
        return true;
    }

    [[nodiscard]] uint64_t dropped_rate_limited() const noexcept
    {
        return dropped_rate_limited_;
    }

    [[nodiscard]] uint64_t non_monotonic_rejects() const noexcept
    {
        return non_monotonic_rejects_;
    }

    [[nodiscard]] uint32_t available_tokens() const noexcept
    {
        return tokens_;
    }

private:
    UtteranceRateLimiterConfig cfg_ {};
    bool has_last_mono_ns_ = false;
    uint64_t last_mono_ns_ = 0uLL;
    uint64_t window_start_ns_ = 0uLL;
    uint32_t tokens_ = 0u;
    uint64_t dropped_rate_limited_ = 0uLL;
    uint64_t non_monotonic_rejects_ = 0uLL;
};

[[nodiscard]] inline double speech_tag_occupancy_ratio( const uint32_t active_tags ) noexcept
{
    const uint32_t clamped = std::min( active_tags, kMaxSpeechTags );
    return static_cast<double>( clamped ) / static_cast<double>( kMaxSpeechTags );
}

[[nodiscard]] inline bool is_speech_tag_capacity_exceeded( const uint32_t active_tags ) noexcept
{
    return active_tags > kMaxSpeechTags;
}

}  // namespace core
