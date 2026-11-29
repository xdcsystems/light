// ts_fanout framing (modules/ts_fanout/ts_framing.hpp): sync acquisition, the position inside a packet, the 0xFF
// padding of a cut packet, and a 50000-step deterministic fuzzer over chunks, partial sends and upstream closes.
// The model client queues and sends like the daemon's Client; the framing calls are the daemon's own.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "../modules/ts_fanout/ts_framing.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    using ts_framing::kTsPacketSize;
    using ts_framing::kTsStuffingByte;
    using ts_framing::kTsSyncByte;
    using Bytes = std::vector<uint8_t>;

    enum
    {
        kFuzzSteps = 50000,
        kFuzzSeed = 0x47188,
        kIdBytes = 4,          // bytes 1..4 of a test packet: its id, 6 bits each (never 0x47 or 0xFF)
        kModelQueue = 262144,  // the daemon's per-client ring
        kReadChunk = 16384     // the daemon's recv() size
    };

    // Byte j of test packet `id`. Even ids carry one lone 0x47 in the payload: never three, 188 bytes apart.
    uint8_t packet_byte( uint32_t id, std::size_t j )
    {
        if ( j == 0 )
            return kTsSyncByte;
        if ( j <= kIdBytes )
            return static_cast<uint8_t>( ( id >> ( 6 * ( j - 1 ) ) ) & 0x3FU );
        const std::size_t lone = kIdBytes + 1 + id % ( kTsPacketSize - kIdBytes - 1 );
        if ( id % 2 == 0 && j == lone )
            return kTsSyncByte;
        return static_cast<uint8_t>( ( id * 13U + j ) & 0x3FU );
    }

    // Packets first_id, first_id + 1, ... as one byte string.
    Bytes packets( uint32_t first_id, std::size_t count )
    {
        Bytes out;
        for ( std::size_t i = 0; i < count * kTsPacketSize; ++i )
            out.push_back( packet_byte( first_id + static_cast<uint32_t>( i / kTsPacketSize ), i % kTsPacketSize ) );
        return out;
    }

    // The upstream: an endless packet stream; a new session joins it mid-packet, some packets further on.
    struct Upstream
    {
        void new_session( std::mt19937& rng )
        {
            id += 2 + rng() % 5;
            pos = rng() % kTsPacketSize;
        }
        Bytes read( std::size_t n )
        {
            Bytes out;
            out.reserve( n );
            for ( std::size_t i = 0; i < n; ++i )
            {
                out.push_back( packet_byte( id, pos ) );
                if ( ++pos == kTsPacketSize )
                {
                    pos = 0;
                    ++id;
                }
            }
            return out;
        }

    public:
        uint32_t id = 0;
        std::size_t pos = 0;
    };

    // What a player sees: the client's sent bytes as 188-byte cells. A cell is one packet, or the head of one
    // followed by stuffing only; a packet that follows a whole one in the same session has the next id.
    struct Wire
    {
        void put( uint8_t b )
        {
            const std::size_t j = size % kTsPacketSize;
            ++size;
            if ( j == 0 )
                open_cell();
            cell[j] = b;
            if ( j == 0 && b != kTsSyncByte )
                ++bad_sync;
            if ( b == kTsStuffingByte )
            {
                stuffed = true;
                ++stuffing;
                bad_stuffing += ( j == 0 ) ? 1 : 0;
                return;
            }
            bad_stuffing += stuffed ? 1 : 0;
            if ( j == kIdBytes )
                read_id();
            if ( j > kIdBytes && have_id && !stuffed && b != packet_byte( cell_id, j ) )
                ++bad_data;
        }

        void open_cell()
        {
            prev_whole = have_id && !stuffed;
            prev_id = cell_id;
            stuffed = false;
            have_id = false;
        }

        void read_id()
        {
            if ( stuffed || cell[kIdBytes] == kTsStuffingByte )
                return;
            cell_id = 0;
            for ( std::size_t k = 1; k <= kIdBytes; ++k )
                cell_id |= static_cast<uint32_t>( cell[k] ) << ( 6 * ( k - 1 ) );
            have_id = true;
            if ( prev_whole && cell_id == prev_id + 1 )
                return;
            ++sessions;  // a jump in the ids: only a new session may jump, by 2 or more
            bad_data += ( prev_whole && cell_id < prev_id + 2 ) ? 1 : 0;
        }

    public:
        std::array<uint8_t, kTsPacketSize> cell {};
        std::size_t size = 0;
        std::size_t stuffing = 0;
        std::size_t sessions = 0;
        std::size_t bad_sync = 0;
        std::size_t bad_stuffing = 0;
        std::size_t bad_data = 0;
        uint32_t cell_id = 0;
        uint32_t prev_id = 0;
        bool have_id = false;
        bool prev_whole = false;
        bool stuffed = false;
    };

    // The daemon's Client with a scripted socket: send() takes at most `room` bytes (0 = EAGAIN), the rest is queued.
    struct ModelClient
    {
        std::size_t send( const uint8_t* data, std::size_t n )
        {
            const std::size_t sent = std::min( n, room );
            room -= sent;
            for ( std::size_t i = 0; i < sent; ++i )
                wire.put( data[i] );
            tx_mod = ts_framing::advance_tx_mod( tx_mod, sent );
            return sent;
        }
        bool enqueue( const uint8_t* data, std::size_t n )
        {
            const std::size_t sent = queue.empty() ? send( data, n ) : 0;
            if ( n - sent > kModelQueue - queue.size() )
                return false;
            queue.insert( queue.end(), data + sent, data + n );
            return true;
        }
        void flush()
        {
            const std::size_t sent = send( queue.data(), queue.size() );
            queue.erase( queue.begin(), queue.begin() + static_cast<std::ptrdiff_t>( sent ) );
        }
        bool feed( const Bytes& chunk )
        {
            return gate.feed( chunk.data(), chunk.size(), [this]( const uint8_t* p, std::size_t n ) { return enqueue( p, n ); } );
        }
        bool close_upstream()
        {
            queue.clear();
            gate.reset();
            return ts_framing::close_pad( tx_mod, [this]( const uint8_t* p, std::size_t n ) { return enqueue( p, n ); } );
        }

    public:
        ts_framing::SyncGate gate;
        Wire wire;
        Bytes queue;
        std::size_t tx_mod = 0;
        std::size_t room = 0;
    };

    void find_sync( TestRun& t )
    {
        Bytes d( 4 * kTsPacketSize, 0 );
        d[0] = d[kTsPacketSize] = d[2 * kTsPacketSize] = kTsSyncByte;
        CHECK_EQ( t, ts_framing::find_ts_sync( d.data(), d.size() ), std::size_t { 0 } );
        // The third sync byte must be inside the data: 377 bytes are the least.
        CHECK_EQ( t, ts_framing::find_ts_sync( d.data(), 2 * kTsPacketSize + 1 ), std::size_t { 0 } );
        CHECK_EQ( t, ts_framing::find_ts_sync( d.data(), 2 * kTsPacketSize ), 2 * kTsPacketSize );
        CHECK_EQ( t, ts_framing::find_ts_sync( d.data(), 0 ), std::size_t { 0 } );

        // A lone 0x47 at 3 and a pair at 7 and 195 are false starts; the real run begins at 50.
        Bytes f( 4 * kTsPacketSize, 0 );
        f[3] = f[7] = f[7 + kTsPacketSize] = kTsSyncByte;
        CHECK_EQ( t, ts_framing::find_ts_sync( f.data(), f.size() ), f.size() );
        f[50] = f[50 + kTsPacketSize] = f[50 + 2 * kTsPacketSize] = kTsSyncByte;
        CHECK_EQ( t, ts_framing::find_ts_sync( f.data(), f.size() ), std::size_t { 50 } );
    }

    void pad_math( TestRun& t )
    {
        CHECK_EQ( t, ts_framing::close_pad_len( 0 ), std::size_t { 0 } );
        CHECK_EQ( t, ts_framing::close_pad_len( 100 ), std::size_t { 88 } );
        CHECK_EQ( t, ts_framing::close_pad_len( 187 ), std::size_t { 1 } );
        CHECK_EQ( t, ts_framing::advance_tx_mod( 0, 188 ), std::size_t { 0 } );
        CHECK_EQ( t, ts_framing::advance_tx_mod( 100, 100 ), std::size_t { 12 } );
        bool emitted = false;
        CHECK( t, ts_framing::close_pad( 0, [&]( const uint8_t*, std::size_t ) { return emitted = true; } ) && !emitted );
        CHECK( t, !ts_framing::close_pad( 1, []( const uint8_t*, std::size_t ) { return false; } ) );
    }

    // The gate passes the same aligned bytes whatever the chunk size.
    void gate_chunks( TestRun& t )
    {
        const Bytes all = packets( 10, 9 );
        const Bytes joined( all.begin() + 50, all.end() );  // mid-packet join
        const Bytes want( all.begin() + kTsPacketSize, all.end() );
        for ( const std::size_t step : { std::size_t { 1 }, std::size_t { 7 }, std::size_t { 188 }, std::size_t { 751 }, joined.size() } )
        {
            ts_framing::SyncGate gate;
            Bytes got;
            const auto take = [&]( const uint8_t* p, std::size_t n )
            {
                got.insert( got.end(), p, p + n );
                return true;
            };
            bool ok = true;
            for ( std::size_t pos = 0; pos < joined.size(); pos += step )
                ok = gate.feed( joined.data() + pos, std::min( step, joined.size() - pos ), take ) && ok;
            CHECK( t, ok && gate.synced() );
            CHECK( t, got == want );
            gate.reset();
            CHECK( t, !gate.synced() );
        }
        ts_framing::SyncGate gate;
        const auto refuse = []( const uint8_t*, std::size_t ) { return false; };
        CHECK( t, !gate.feed( all.data(), all.size(), refuse ) );
        gate.reset();
        CHECK( t, gate.feed( all.data(), 100, refuse ) && !gate.synced() );  // nothing emitted, nothing refused
        CHECK( t, !gate.feed( all.data() + 100, all.size() - 100, refuse ) );
    }

    void partial_send_then_close( TestRun& t )
    {
        ModelClient c;
        c.room = 100;
        CHECK( t, c.feed( packets( 0, 4 ) ) );
        CHECK_EQ( t, c.wire.size, std::size_t { 100 } );
        c.room = kModelQueue;
        CHECK( t, c.close_upstream() );
        CHECK_EQ( t, c.wire.size, kTsPacketSize );
        CHECK_EQ( t, c.wire.stuffing, std::size_t { 88 } );
        CHECK( t, c.queue.empty() && c.tx_mod == 0 );
        CHECK( t, c.feed( packets( 20, 4 ) ) );
        CHECK_EQ( t, c.wire.size, 5 * kTsPacketSize );  // the new session's 0x47 landed at offset 188
        CHECK_EQ( t, c.wire.sessions, std::size_t { 2 } );
        CHECK( t, c.wire.bad_sync == 0 && c.wire.bad_stuffing == 0 && c.wire.bad_data == 0 );

        ModelClient idle;  // never synced: the close sends it nothing
        idle.room = kModelQueue;
        CHECK( t, idle.feed( packets( 0, 1 ) ) && idle.close_upstream() );
        CHECK( t, idle.wire.size == 0 && idle.queue.empty() );
    }

    void blocked_pad_and_repeated_close( TestRun& t )
    {
        ModelClient c;
        c.room = 100;
        CHECK( t, c.feed( packets( 0, 4 ) ) );
        c.room = 0;  // EAGAIN: the whole pad is queued
        CHECK( t, c.close_upstream() );
        CHECK_EQ( t, c.queue.size(), std::size_t { 88 } );
        CHECK( t, c.close_upstream() );
        CHECK_EQ( t, c.queue.size(), std::size_t { 88 } );
        c.room = 30;
        c.flush();
        CHECK( t, c.close_upstream() );
        CHECK_EQ( t, c.queue.size(), std::size_t { 58 } );
        CHECK( t, c.feed( packets( 20, 4 ) ) );  // the next session queues behind the pad
        c.room = kModelQueue;
        c.flush();
        CHECK_EQ( t, c.wire.size, 5 * kTsPacketSize );
        CHECK_EQ( t, c.wire.stuffing, std::size_t { 88 } );
        CHECK( t, c.wire.bad_sync == 0 && c.wire.bad_stuffing == 0 && c.wire.bad_data == 0 );
        CHECK( t, c.close_upstream() && c.queue.empty() );  // on a boundary: no pad
    }

    struct FuzzStats
    {
        std::size_t padded = 0;       // closes that owed stuffing
        std::size_t pad_blocked = 0;  // ... and could not send all of it at once
        std::size_t reclosed = 0;     // closes while an earlier pad was still queued
    };

    // What the socket takes in one step: often nothing or a few bytes, sometimes everything.
    std::size_t random_room( std::mt19937& rng )
    {
        switch ( rng() % 4 )
        {
            case 0: return 0;
            case 1: return rng() % 200;
            case 2: return rng() % 4000;
            default: return kModelQueue;
        }
    }

    bool fuzz_close( ModelClient& c, Upstream& up, std::mt19937& rng, FuzzStats& st )
    {
        const bool pad_queued = !c.queue.empty() && c.queue.size() < kTsPacketSize && c.queue.back() == kTsStuffingByte;
        const std::size_t owed = ts_framing::close_pad_len( c.tx_mod );
        const std::size_t before = c.wire.size;
        const bool ok = c.close_upstream();
        up.new_session( rng );
        st.reclosed += pad_queued ? 1 : 0;
        st.padded += owed != 0 ? 1 : 0;
        st.pad_blocked += c.wire.size - before < owed ? 1 : 0;
        // Exactly the missing bytes are sent or queued.
        return ok && c.wire.size - before + c.queue.size() == owed;
    }

    // One random event; false when a close broke its contract or a feed was refused (the queue never fills here).
    bool fuzz_step( ModelClient& c, Upstream& up, std::mt19937& rng, FuzzStats& st )
    {
        c.room = random_room( rng );
        const uint32_t op = rng() % 100;
        if ( op >= 94 )
            return fuzz_close( c, up, rng, st );
        if ( op >= 60 )
        {
            c.flush();
            return true;
        }
        const std::size_t n = 1 + rng() % ( op < 5 ? static_cast<uint32_t>( kReadChunk ) : 900U );
        return c.feed( up.read( n ) );
    }

    void fuzz_alignment( TestRun& t )
    {
        // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp): a fixed seed, so every run replays the same 50000 steps
        std::mt19937 rng( static_cast<uint32_t>( kFuzzSeed ) );
        ModelClient c;
        Upstream up;
        FuzzStats st;
        std::size_t bad_steps = 0;
        std::size_t bad_position = 0;
        for ( int step = 0; step < kFuzzSteps; ++step )
        {
            bad_steps += fuzz_step( c, up, rng, st ) ? 0 : 1;
            bad_position += c.tx_mod != c.wire.size % kTsPacketSize ? 1 : 0;
        }
        CHECK_EQ( t, bad_steps, std::size_t { 0 } );
        CHECK_EQ( t, bad_position, std::size_t { 0 } );
        CHECK_EQ( t, c.wire.bad_sync, std::size_t { 0 } );  // every cell starts at 0x47: every session on a boundary
        CHECK_EQ( t, c.wire.bad_stuffing, std::size_t { 0 } );
        CHECK_EQ( t, c.wire.bad_data, std::size_t { 0 } );
        // The run reached the cases it is here for.
        CHECK( t, c.wire.sessions > 500 );
        CHECK( t, st.padded > 500 );
        CHECK( t, st.pad_blocked > 100 );
        CHECK( t, st.reclosed > 20 );
    }
}  // namespace

void test_ts_fanout( TestRun& t )
{
    find_sync( t );
    pad_math( t );
    gate_chunks( t );
    partial_send_then_close( t );
    blocked_pad_and_repeated_close( t );
    fuzz_alignment( t );
}
