// ts_framing: the 188-byte MPEG-TS framing of ts_fanout (ITU-T H.222.0 / ISO/IEC 13818-1: 188-byte packets,
// sync byte 0x47). SDK-free and socket-free: the daemon and tests/test_ts_fanout.cpp run the same code.
//
// What it does:
//   SyncGate          -- holds a client back until the upstream bytes are packet aligned, then passes them on;
//   advance_tx_mod()  -- where a client's sent byte stream stands inside a packet;
//   close_pad()       -- completes the packet that a closed upstream session cut, with 0xFF bytes.
// A client's stream starts at a sync byte and only close_pad() ends a session, so every session starts at a
// multiple of 188 bytes in it.
//
// emit( data, n ) -> bool takes n bytes for one client (sends or queues all of them); false = drop the client.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ts_framing
{
    constexpr std::size_t kTsPacketSize = 188;
    constexpr uint8_t kTsSyncByte = 0x47;
    constexpr uint8_t kTsStuffingByte = 0xFF;

    // The first offset i with a sync byte at i, i + 188 and i + 376; n when there is none.
    inline std::size_t find_ts_sync( const uint8_t* data, std::size_t n ) noexcept
    {
        if ( n <= 2 * kTsPacketSize )
            return n;
        const std::size_t limit = n - 2 * kTsPacketSize;
        for ( std::size_t i = 0; i < limit; ++i )
        {
            if ( data[i] == kTsSyncByte && data[i + kTsPacketSize] == kTsSyncByte && data[i + 2 * kTsPacketSize] == kTsSyncByte )
                return i;
        }
        return n;
    }

    // tx_mod after `sent` more bytes of the client's stream went out.
    constexpr std::size_t advance_tx_mod( std::size_t tx_mod, std::size_t sent ) noexcept
    {
        return ( tx_mod + sent ) % kTsPacketSize;
    }

    // The bytes that complete the packet at tx_mod; 0 on a boundary (a client that got nothing yet included).
    constexpr std::size_t close_pad_len( std::size_t tx_mod ) noexcept
    {
        return ( tx_mod == 0 ) ? 0 : ( kTsPacketSize - tx_mod );
    }

    // The end of an upstream session for one client, after its unsent bytes were dropped: emits the stuffing that
    // completes the cut packet, nothing on a boundary. tx_mod counts sent bytes only, so a repeated close after a
    // partly sent (or unsent) pad emits exactly what is still missing. Returns emit()'s result.
    template <typename Emit>
    bool close_pad( std::size_t tx_mod, Emit&& emit ) noexcept
    {
        const std::size_t pad = close_pad_len( tx_mod );
        if ( pad == 0 )
            return true;
        std::array<uint8_t, kTsPacketSize> pad_buf {};
        pad_buf.fill( kTsStuffingByte );
        return emit( pad_buf.data(), pad );
    }

    // Sync acquisition of one client within one upstream session: nothing passes until three sync bytes 188 bytes
    // apart were seen; from the first of them on every byte passes. reset() at the end of the session.
    class SyncGate
    {
    public:
        bool synced() const noexcept { return synced_; }

        void reset() noexcept
        {
            synced_ = false;
            len_ = 0;
        }

        // The next upstream bytes. false when emit() returned false.
        template <typename Emit>
        bool feed( const uint8_t* data, std::size_t n, Emit&& emit ) noexcept
        {
            if ( synced_ )
                return emit( data, n );
            if ( len_ == 0 )
            {
                const std::size_t off = find_ts_sync( data, n );
                if ( off < n )
                {
                    synced_ = true;
                    return emit( data + off, n - off );
                }
            }
            // Accumulate small or unaligned chunks until the three sync bytes appear.
            std::size_t pos = 0;
            while ( pos < n && !synced_ )
            {
                const std::size_t take = std::min( n - pos, buf_.size() - len_ );
                std::memcpy( buf_.data() + len_, data + pos, take );
                len_ += take;
                pos += take;
                const std::size_t off = find_ts_sync( buf_.data(), len_ );
                if ( off == len_ )
                {
                    trim();
                    continue;
                }
                synced_ = true;
                const std::size_t held = len_ - off;
                len_ = 0;
                if ( !emit( buf_.data() + off, held ) )
                    return false;
            }
            return ( !synced_ || pos == n ) ? true : emit( data + pos, n - pos );
        }

    private:
        // A full buffer keeps its trailing 2 * 188 bytes: the offsets that find_ts_sync() could not test yet.
        void trim() noexcept
        {
            if ( len_ < buf_.size() )
                return;
            const std::size_t keep = 2 * kTsPacketSize;
            std::memmove( buf_.data(), buf_.data() + ( buf_.size() - keep ), keep );
            len_ = keep;
        }

    private:
        std::array<uint8_t, 4 * kTsPacketSize> buf_ {};
        std::size_t len_ = 0;
        bool synced_ = false;
    };
}  // namespace ts_framing
