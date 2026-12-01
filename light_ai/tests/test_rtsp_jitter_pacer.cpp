#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "check.hpp"
#include "core/rtp_clock.hpp"
#include "core/rtsp_jitter_pacer.hpp"
#include "suites.hpp"

namespace
{
    using Action = RtspJitterPacer::Action;
    using Push = RtspJitterPacer::Push;

    enum : int64_t
    {
        kFrameUs = 33333,            // 30 FPS
        kBaseDelayUs = 20000,        // the least network delay of the simulated stream
        kStartUs = 5000000000LL,     // local clock at the first unit
        kPtsOriginUs = 123456789LL,  // any media origin
    };

    // A unit whose first bytes carry its sequence number.
    Push push_seq( RtspJitterPacer& p, uint64_t seq, int64_t cap_us, bool key )
    {
        uint8_t bytes[sizeof( seq )];
        std::memcpy( bytes, &seq, sizeof( seq ) );
        return p.push( bytes, sizeof( bytes ), cap_us, key );
    }

    uint64_t seq_of( const std::vector<uint8_t>& au )
    {
        uint64_t seq = UINT64_MAX;
        if ( au.size() >= sizeof( seq ) )
            std::memcpy( &seq, au.data(), sizeof( seq ) );
        return seq;
    }

    bool decodes( Action a )
    {
        return a == Action::DecodeAndPublish || a == Action::FastForwardDecode;
    }

    void check_disabled( TestRun& t )
    {
        RtspJitterPacer p;
        CHECK( t, p.init( 0 ).ok() && p.reserved_bytes() == 0 && p.empty() );
        CHECK( t, p.poll_action( kStartUs ).action == Action::Empty );
        // Pass-through: due at its own capture time.
        CHECK( t, push_seq( p, 7, kStartUs, true ) == Push::Queued );
        CHECK( t, p.poll_action( kStartUs ).action == Action::DecodeAndPublish );
        std::vector<uint8_t> au;
        const RtspJitterPacer::Unit u = p.pop( kStartUs, au );
        CHECK( t, u.due_us == kStartUs && u.cap_us == kStartUs && u.is_key && seq_of( au ) == 7 );
        CHECK( t, p.empty() && p.underruns() == 0 && p.fast_forwards() == 0 );
        CHECK( t, p.pop( kStartUs, au ).cap_us == 0 && au.empty() );  // an empty ring hands out nothing
    }

    void check_schedule( TestRun& t, int ms )
    {
        const int64_t b = int64_t { ms } * 1000;
        RtspJitterPacer p;
        CHECK( t, p.init( ms ).ok() );
        CHECK( t, push_seq( p, 1, kStartUs, true ) == Push::Queued );
        RtspJitterPacer::Poll next = p.poll_action( kStartUs );
        CHECK( t, next.action == Action::Wait && next.wait_us == b && !p.due_changed_or_overflow() );
        next = p.poll_action( kStartUs + b - 1 );
        CHECK( t, next.action == Action::Wait && next.wait_us == 1 );
        CHECK( t, p.poll_action( kStartUs + b ).action == Action::DecodeAndPublish );
        std::vector<uint8_t> au;
        const RtspJitterPacer::Unit u = p.pop( kStartUs + b, au );
        CHECK( t, u.due_us == u.cap_us + b && seq_of( au ) == 1 && p.due_changed_or_overflow() );
        CHECK( t, p.poll_action( kStartUs + b ).action == Action::Empty );
        // The ring ran empty, but the next unit is in time: no underrun.
        CHECK( t, push_seq( p, 2, kStartUs + kFrameUs, false ) == Push::Queued );
        CHECK( t, p.poll_action( kStartUs + kFrameUs + b - 1 ).action == Action::Wait );
        p.pop( kStartUs + kFrameUs + b + RtspJitterPacer::kUnderrunSlackUs, au );
        CHECK( t, p.underruns() == 0 );
        push_seq( p, 3, kStartUs + 2 * kFrameUs, false );
        p.pop( kStartUs + 2 * kFrameUs + b + RtspJitterPacer::kUnderrunSlackUs + 1, au );
        CHECK( t, p.underruns() == 1 && p.max_depth() == 1 );
    }

    // The consumer of a simulation: pops everything due up to until_us, at the time it falls due.
    template <class OnPop>
    void consume_until( RtspJitterPacer& p, int64_t& now_us, int64_t until_us, std::vector<uint8_t>& au, const OnPop& on_pop )
    {
        bool more = true;
        while ( more )
        {
            const RtspJitterPacer::Poll next = p.poll_action( now_us );
            if ( decodes( next.action ) )
                on_pop( p.pop( now_us, au ), now_us );
            const bool due_later = next.action == Action::Wait && now_us + next.wait_us <= until_us;
            if ( due_later )
                now_us += next.wait_us;
            more = decodes( next.action ) || next.action == Action::Resync || due_later;
        }
        now_us = std::max( now_us, until_us );
    }

    struct WifiRun
    {
        uint64_t underruns = 0;
        int64_t max_delay_us = 0;      // pop time - jitter-free arrival
        int64_t settled_delay_us = 0;  // the same, from 10 units after the last gap
        int popped = 0;
    };

    // 30 FPS; each gap holds the stream back so that gap_ms passes between two arrivals, then the backlog comes at once.
    WifiRun run_wifi( const std::vector<int>& gaps_ms )
    {
        enum
        {
            kPeriod = 60,
            kTail = 90
        };
        RtspJitterPacer p;
        const bool ready = p.init( 150 ).ok();
        RtpClock clk;
        std::vector<uint8_t> au;
        WifiRun r;
        const int frames = static_cast<int>( gaps_ms.size() ) * kPeriod + kTail;
        const int settled = ( static_cast<int>( gaps_ms.size() ) - 1 ) * kPeriod + kPeriod / 2 + 20;
        int64_t now = kStartUs;
        int64_t last_recv = kStartUs;
        int i = 0;
        const auto on_pop = [&]( const RtspJitterPacer::Unit&, int64_t at ) {
            const int64_t on_time = kStartUs + r.popped * int64_t { kFrameUs } + kBaseDelayUs;
            r.max_delay_us = std::max( r.max_delay_us, at - on_time );
            if ( r.popped >= settled )
                r.settled_delay_us = std::max( r.settled_delay_us, at - on_time );
            ++r.popped;
        };
        for ( ; ready && i < frames; ++i )
        {
            const int64_t media = i * int64_t { kFrameUs };
            int64_t recv = std::max( kStartUs + media + kBaseDelayUs, last_recv );
            const auto g = static_cast<size_t>( i / kPeriod );
            if ( i % kPeriod == kPeriod / 2 && g < gaps_ms.size() )
                recv = last_recv + int64_t { gaps_ms[g] } * 1000;
            last_recv = recv;
            consume_until( p, now, recv, au, on_pop );
            push_seq( p, static_cast<uint64_t>( i ), clk.map( kPtsOriginUs + media, recv ), i % 30 == 0 );
        }
        consume_until( p, now, now + 1000000, au, on_pop );
        r.underruns = p.underruns();
        return r;
    }

    void check_wifi_profile( TestRun& t )
    {
        const int64_t b = 150000;
        const int64_t margin = 4000;  // the clock's upward steps after delayed units
        const WifiRun covered = run_wifi( { 88, 120, 150, 180, 183 } );
        CHECK( t, covered.popped == 390 );
        CHECK_EQ( t, covered.underruns, uint64_t { 0 } );
        CHECK( t, covered.max_delay_us <= b + margin && covered.settled_delay_us <= b + margin );
        // 209 ms is over B + one frame: late units, run without a sleep, and the delay is B again.
        const WifiRun over = run_wifi( { 88, 120, 209 } );
        CHECK( t, over.popped == 270 && over.underruns > 0 );
        CHECK( t, over.max_delay_us > b && over.settled_delay_us <= b + margin );
    }

    // 24 hours at 30 FPS with the sender's clock off by ppm, through RtpClock.
    void check_day_of_drift( TestRun& t, int64_t ppm )
    {
        const int frames = 24 * 3600 * 30;
        RtspJitterPacer p;
        CHECK( t, p.init( 150 ).ok() );
        RtpClock clk;
        std::vector<uint8_t> au;
        int64_t now = kStartUs;
        int64_t max_held = 0;  // pop time - capture time
        int64_t max_late_hour = 0;
        int popped = 0;
        const auto on_pop = [&]( const RtspJitterPacer::Unit& u, int64_t at ) {
            max_held = std::max( max_held, at - u.cap_us );
            if ( popped > frames - 3600 * 30 )
                max_late_hour = std::max( max_late_hour, at - u.cap_us );
            ++popped;
        };
        for ( int i = 0; i < frames; ++i )
        {
            const int64_t media = i * int64_t { kFrameUs };
            const int64_t jitter = i % 7 == 0 ? 0 : ( int64_t { i } * 7919 ) % 30000;
            const int64_t recv = std::max( kStartUs + media + media * ppm / 1000000 + kBaseDelayUs + jitter, now );
            consume_until( p, now, recv, au, on_pop );
            push_seq( p, static_cast<uint64_t>( i ), clk.map( kPtsOriginUs + media, recv ), i % 30 == 0 );
        }
        consume_until( p, now, now + 1000000, au, on_pop );
        CHECK_EQ( t, popped, frames );
        CHECK( t, max_held <= 150000 && max_late_hour <= 150000 );
        CHECK( t, p.max_depth() <= 7 );
        CHECK( t, p.underruns() == 0 && p.idr_skips() == 0 && p.overflow_resyncs() == 0 && clk.resyncs() == 0 );
    }

    void check_lag_skips_to_key( TestRun& t )
    {
        RtspJitterPacer p;
        CHECK( t, p.init( 120 ).ok() );
        // 0..4 within B + slack (155 ms); the key unit 3 is kept behind older ones until the span runs over.
        for ( int i = 0; i < 5; ++i )
            push_seq( p, static_cast<uint64_t>( i ), i * int64_t { kFrameUs }, i == 3 );
        CHECK( t, p.depth() == 5 && p.idr_skips() == 0 );
        CHECK( t, p.poll_action( 0 ).action == Action::Wait && !p.due_changed_or_overflow() );
        push_seq( p, 5, 5 * int64_t { kFrameUs }, false );
        CHECK( t, p.due_changed_or_overflow() && p.idr_skips() == 1 && p.depth() == 3 && !p.needs_resync() );
        std::vector<uint8_t> au;
        const RtspJitterPacer::Unit u = p.pop( 0, au );
        CHECK( t, u.is_key && seq_of( au ) == 3 );
    }

    void check_lag_without_key( TestRun& t )
    {
        RtspJitterPacer p;
        CHECK( t, p.init( 120 ).ok() );
        for ( int i = 0; i < 7; ++i )
            push_seq( p, static_cast<uint64_t>( i ), i * int64_t { kFrameUs }, i == 0 );  // a key head only: nothing to skip to
        // Nothing is due yet, but the ring spans 200 ms: no sleep, no unit lost.
        CHECK( t, p.depth() == 7 && p.idr_skips() == 0 );
        std::vector<uint8_t> au;
        int forwarded = 0;
        while ( p.poll_action( 0 ).action == Action::FastForwardDecode )
        {
            p.pop( 0, au );
            ++forwarded;
        }
        CHECK( t, forwarded == 2 && p.fast_forwards() == 2 && p.depth() == 5 && seq_of( au ) == 1 );
        CHECK( t, p.poll_action( 0 ).action == Action::Wait );
        // Two units due at once: the first runs as a fast forward, the last one is published on time.
        const int64_t late = 3 * int64_t { kFrameUs } + 120000;
        CHECK( t, p.poll_action( late ).action == Action::FastForwardDecode );
        p.pop( late, au );
        CHECK( t, p.poll_action( late ).action == Action::DecodeAndPublish && p.fast_forwards() == 3 );
    }

    // A stream at fps with no network delay (the longest queue) and a key unit every second, for 10 s.
    // True: the ring never had to drop a unit.
    bool rate_fits( int fps, int ms )
    {
        RtspJitterPacer p;
        if ( !p.init( ms ).ok() )
            return false;
        std::vector<uint8_t> au;
        for ( int i = 0; i < 10 * fps; ++i )
        {
            const int64_t now = kStartUs + int64_t { i } * 1000000 / fps;
            Action next = p.poll_action( now ).action;
            while ( next != Action::Wait && next != Action::Empty )
            {
                if ( decodes( next ) )
                    p.pop( now, au );
                next = p.poll_action( now ).action;
            }
            push_seq( p, static_cast<uint64_t>( i ), now, i % fps == 0 );
        }
        return p.idr_skips() == 0 && p.overflow_resyncs() == 0;
    }

    // The documented frame rate limit of the ring.
    void check_rate_limit( TestRun& t )
    {
        CHECK( t, rate_fits( 30, 500 ) );
        CHECK( t, rate_fits( 45, 500 ) );
        CHECK( t, rate_fits( 60, 350 ) );
        CHECK( t, !rate_fits( 60, 500 ) );
    }

    // A full ring of units 1 ms apart (the span stays small); key_at < 0: no key unit.
    void fill( RtspJitterPacer& p, int key_at )
    {
        for ( int i = 0; i < RtspJitterPacer::kMaxSlots; ++i )
            push_seq( p, static_cast<uint64_t>( i ), i * 1000, i == key_at );
    }

    void check_full_ring( TestRun& t )
    {
        std::vector<uint8_t> au;
        RtspJitterPacer p;
        CHECK( t, p.init( 500 ).ok() );
        fill( p, 10 );
        CHECK( t, p.depth() == RtspJitterPacer::kMaxSlots && p.idr_skips() == 0 );
        CHECK( t, push_seq( p, 24, 24000, false ) == Push::Queued );
        CHECK( t, p.idr_skips() == 1 && p.depth() == 15 && !p.needs_resync() );
        CHECK( t, p.pop( 0, au ).is_key && seq_of( au ) == 10 );

        p.clear();
        fill( p, -1 );
        CHECK( t, push_seq( p, 24, 24000, true ) == Push::Queued );  // the incoming unit is the key
        CHECK( t, p.idr_skips() == 1 && p.depth() == 1 && p.overflow_resyncs() == 0 && !p.needs_resync() );

        p.clear();
        fill( p, 0 );  // a key head frees nothing
        CHECK( t, push_seq( p, 24, 24000, false ) == Push::Overflow );
        CHECK( t, p.empty() && p.needs_resync() && p.overflow_resyncs() == 1 && p.idr_skips() == 0 );
        CHECK( t, p.poll_action( 0 ).action == Action::Resync );
        CHECK( t, !p.needs_resync() && p.poll_action( 0 ).action == Action::Empty );
        CHECK( t, p.max_depth() == RtspJitterPacer::kMaxSlots );
    }

    void check_corrupt_and_sizes( TestRun& t )
    {
        RtspJitterPacer p;
        CHECK( t, p.init( 150 ).ok() );
        const std::vector<uint8_t> big( RtspJitterPacer::kMaxAuBytes + 1, 0x5A );
        push_seq( p, 1, 1000, true );
        CHECK( t, p.push( big.data(), 0, 2000, false ) == Push::Ignored && p.push( nullptr, 8, 2000, false ) == Push::Ignored );
        CHECK( t, p.depth() == 1 && !p.needs_resync() );
        CHECK( t, p.push( big.data(), RtspJitterPacer::kMaxAuBytes, 3000, false ) == Push::Queued && p.depth() == 2 );
        CHECK( t, p.push( big.data(), big.size(), 4000, false ) == Push::Rejected );
        CHECK( t, p.empty() && p.needs_resync() && p.poll_action( 0 ).action == Action::Resync );

        push_seq( p, 2, 5000, true );
        CHECK( t, p.poll_action( 0 ).action == Action::Wait );
        p.on_corrupt();
        CHECK( t, p.empty() && p.needs_resync() && p.due_changed_or_overflow() );
        // What arrives after the damage stays queued behind the Resync.
        push_seq( p, 3, 6000, false );
        CHECK( t, p.poll_action( 0 ).action == Action::Resync && p.depth() == 1 );
        CHECK( t, p.poll_action( 0 ).action == Action::Wait && p.overflow_resyncs() == 0 );
    }

    // The slot buffers are reserved by init(), kept by clear(), and grow once each.
    void check_reserve( TestRun& t )
    {
        const size_t reserve = size_t { RtspJitterPacer::kDefaultSlotReserve } * RtspJitterPacer::kMaxSlots;
        RtspJitterPacer p;
        CHECK( t, p.init( 150 ).ok() && p.reserved_bytes() == reserve );
        const std::vector<uint8_t> unit( RtspJitterPacer::kDefaultSlotReserve, 1 );
        std::vector<uint8_t> au;
        au.reserve( RtspJitterPacer::kDefaultSlotReserve );
        for ( int i = 0; i < 100; ++i )
        {
            p.push( unit.data(), unit.size(), i, false );
            p.pop( i, au );
        }
        CHECK( t, p.reserved_bytes() == reserve && au.size() == unit.size() );
        const std::vector<uint8_t> idr( 200 * 1024, 2 );
        for ( int i = 0; i < 200; ++i )
        {
            p.push( idr.data(), idr.size(), 1000 + i, true );
            p.pop( 1000 + i, au );
        }
        const size_t grown = p.reserved_bytes();
        CHECK( t, grown > reserve && grown <= size_t { RtspJitterPacer::kMaxAuBytes } * RtspJitterPacer::kMaxSlots );
        p.on_corrupt();
        p.clear();
        CHECK( t, p.reserved_bytes() == grown && p.empty() && !p.needs_resync() && p.max_depth() == 0 );
        CHECK( t, p.init( 150 ).ok() && p.reserved_bytes() == grown );
    }

    // xorshift64: a fixed sequence, the same on every host.
    struct Rng
    {
        uint64_t next( uint64_t bound )
        {
            x ^= x << 13U;
            x ^= x >> 7U;
            x ^= x << 17U;
            return x % bound;
        }

    public:
        uint64_t x = 0x9E3779B97F4A7C15ULL;
    };

    struct Fuzz
    {
        RtspJitterPacer pacer;
        Rng rng;
        std::vector<uint8_t> au;
        std::vector<int64_t> caps;  // cap_us by sequence number
        int64_t now = kStartUs;
        int64_t last_cap = 0;
        uint64_t last_popped = 0;
        bool have_popped = false;
        bool reset_seen = true;  // a Resync since the last pop: any unit may follow
        bool depth_ok = true;
        bool wait_ok = true;
        bool order_ok = true;
        bool chain_ok = true;  // no P unit ever follows a hole without a Resync
        bool bytes_ok = true;
        bool drained_ok = true;
    };

    void fuzz_push( Fuzz& f, const std::vector<uint8_t>& big )
    {
        const uint64_t dice = f.rng.next( 100 );
        if ( dice < 2 )
        {
            f.pacer.push( big.data(), dice == 0 ? 0 : big.size(), f.now, false );
            return;
        }
        if ( dice < 4 )
        {
            f.pacer.on_corrupt();
            return;
        }
        // Capture times as RtpClock gives them: strictly increasing, in the past unless the clock stands still.
        const int64_t back = f.rng.next( 10 ) == 0 ? static_cast<int64_t>( f.rng.next( 800000 ) ) : 0;
        f.last_cap = std::max( f.now - back, f.last_cap + 1 );
        const bool key = f.rng.next( 100 ) < ( ( f.caps.size() / 2000 ) % 2 == 0 ? 8U : 1U );
        const auto seq = static_cast<uint64_t>( f.caps.size() );
        f.caps.push_back( f.last_cap );
        push_seq( f.pacer, seq, f.last_cap, key );
    }

    void fuzz_consume( Fuzz& f, int64_t b )
    {
        const RtspJitterPacer::Poll next = f.pacer.poll_action( f.now );
        if ( next.action == Action::Resync )
            f.reset_seen = true;
        if ( next.action == Action::Wait )
            f.wait_ok = f.wait_ok && next.wait_us > 0 && next.wait_us <= b + std::max<int64_t>( f.last_cap - f.now, 0 );
        if ( !decodes( next.action ) )
            return;
        const RtspJitterPacer::Unit u = f.pacer.pop( f.now, f.au );
        const uint64_t seq = seq_of( f.au );
        f.bytes_ok = f.bytes_ok && seq < f.caps.size() && f.caps[static_cast<size_t>( seq )] == u.cap_us && u.due_us == u.cap_us + b;
        f.order_ok = f.order_ok && ( !f.have_popped || seq > f.last_popped );
        f.chain_ok = f.chain_ok && ( f.reset_seen || u.is_key || seq == f.last_popped + 1 );
        f.last_popped = seq;
        f.have_popped = true;
        f.reset_seen = false;
    }

    void run_fuzz( TestRun& t, int ms, int steps, uint64_t seed, uint64_t ( &hits )[4] )
    {
        const int64_t b = int64_t { ms } * 1000;
        const std::vector<uint8_t> big( RtspJitterPacer::kMaxAuBytes + 1, 0 );
        Fuzz f;
        f.rng.x ^= seed;
        CHECK( t, f.pacer.init( ms ).ok() );
        for ( int i = 0; i < steps; ++i )
        {
            // Mostly short steps and bursts; sometimes a stall of up to 600 ms.
            const uint64_t dice = f.rng.next( 100 );
            const uint64_t span = dice < 3 ? 600000U : 40000U;
            f.now += dice < 30 ? 0 : static_cast<int64_t>( f.rng.next( span ) );
            const uint64_t pushes = dice == 99 ? 20 + f.rng.next( 20 ) : f.rng.next( 3 );
            for ( uint64_t n = 0; n < pushes; ++n )
                fuzz_push( f, big );
            for ( uint64_t n = f.rng.next( 4 ); n > 0; --n )
                fuzz_consume( f, b );
            f.depth_ok = f.depth_ok && f.pacer.depth() >= 0 && f.pacer.depth() <= RtspJitterPacer::kMaxSlots;
        }
        // Far enough in the future everything is due: the ring drains.
        f.now = std::max( f.now, f.last_cap ) + b + 1;
        for ( int i = 0; i <= RtspJitterPacer::kMaxSlots; ++i )
            fuzz_consume( f, b );
        f.drained_ok = f.pacer.empty() && !f.pacer.needs_resync();
        CHECK( t, f.depth_ok && f.pacer.max_depth() <= RtspJitterPacer::kMaxSlots );
        CHECK( t, f.wait_ok );
        CHECK( t, f.order_ok );
        CHECK( t, f.chain_ok );
        CHECK( t, f.bytes_ok );
        CHECK( t, f.drained_ok );
        hits[0] += f.pacer.fast_forwards();
        hits[1] += f.pacer.idr_skips();
        hits[2] += f.pacer.underruns();
        hits[3] += f.pacer.overflow_resyncs();
    }

    void check_fuzz( TestRun& t )
    {
        uint64_t hits[4] = {};
        uint64_t seed = 1;
        for ( const int ms : { 0, 120, 150, 500 } )
            run_fuzz( t, ms, 25000, seed++, hits );
        // Every branch ran.
        CHECK( t, hits[0] > 0 && hits[1] > 0 && hits[2] > 0 && hits[3] > 0 );
    }
}  // namespace

void test_rtsp_jitter_pacer( TestRun& t )
{
    check_disabled( t );
    for ( const int ms : { 120, 150, 500 } )
        check_schedule( t, ms );
    check_wifi_profile( t );
    check_day_of_drift( t, 100 );
    check_day_of_drift( t, -100 );
    check_lag_skips_to_key( t );
    check_lag_without_key( t );
    check_full_ring( t );
    check_corrupt_and_sizes( t );
    check_reserve( t );
    check_rate_limit( t );
    check_fuzz( t );
}
