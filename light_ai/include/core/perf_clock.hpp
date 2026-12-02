// Small timing helpers for the [perf] telemetry and the per-stage timings (#110):
//   ms_between / ms_since -- elapsed milliseconds between steady-clock stamps;
//   steady_us    -- a steady-clock stamp as integer microseconds;
//   MaxMs        -- the largest sample of a window, read and cleared by take();
//   CounterDelta -- a monotonic counter as per-window deltas;
//   Lap          -- the time since the previous event, none before the first one.
// std only, no allocation. Not thread-safe: each instance belongs to one thread.

#pragma once

#include <chrono>
#include <cstdint>

using PerfClock = std::chrono::steady_clock;

// Milliseconds from a to b (negative when b is earlier).
inline double ms_between( PerfClock::time_point a, PerfClock::time_point b ) noexcept
{
    return std::chrono::duration<double, std::milli>( b - a ).count();
}

// Milliseconds from t0 to now.
inline double ms_since( PerfClock::time_point t0 ) noexcept
{
    return ms_between( t0, PerfClock::now() );
}

// tp as microseconds since the steady clock's epoch (truncated toward zero).
inline int64_t steady_us( PerfClock::time_point tp ) noexcept
{
    return std::chrono::duration_cast<std::chrono::microseconds>( tp.time_since_epoch() ).count();
}

// Current steady-clock time as microseconds since epoch.
inline int64_t steady_now_us() noexcept
{
    return steady_us( PerfClock::now() );
}

// The window maximum: note() keeps the larger sample (a NaN never replaces
// it), take() returns it and starts the next window at 0.
class MaxMs
{
public:
    void note( double ms ) noexcept
    {
        if ( ms > max_ )
            max_ = ms;
    }

    double take() noexcept
    {
        const double out = max_;
        max_ = 0.0;
        return out;
    }

private:
    double max_ = 0.0;
};

// A monotonic uint64 counter read once per window: take( now ) returns the
// growth since the previous take (the first one: since init), truncated to
// uint32, and remembers now.
class CounterDelta
{
public:
    CounterDelta() noexcept = default;
    explicit CounterDelta( uint64_t init ) noexcept : prev_( init ) {}

    uint32_t take( uint64_t now ) noexcept
    {
        const auto out = static_cast<uint32_t>( now - prev_ );
        prev_ = now;
        return out;
    }

private:
    uint64_t prev_ = 0;
};

// The interval between consecutive events: lap( now, out_ms ) sets out_ms to
// the time since the previous lap and returns true; the first lap (and the
// first after reset()) only records now and returns false, out_ms untouched.
class Lap
{
public:
    bool lap( PerfClock::time_point now, double& out_ms ) noexcept
    {
        const bool had = has_last_;
        if ( had )
            out_ms = ms_between( last_, now );
        last_ = now;
        has_last_ = true;
        return had;
    }

    void reset() noexcept { has_last_ = false; }

private:
    PerfClock::time_point last_;
    bool has_last_ = false;
};
