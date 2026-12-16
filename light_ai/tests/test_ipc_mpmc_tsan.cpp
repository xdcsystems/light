// SPDX-License-Identifier: MIT
// Tier 2 TSan stress & fuzz tests for Vyukov MpmcRing256 (MPSC + MPMC) and SeqlockBox<TelemetrySnapshotShm>.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "check.hpp"
#include "core/ipc_contracts.hpp"
#include "suites.hpp"

namespace
{
    void mpsc_producer_loop( ipc::MpmcRing256<64>& ring, const uint32_t producer_id, const uint32_t msgs_per_producer )
    {
        for ( uint32_t seq = 0u; seq < msgs_per_producer; ++seq )
        {
            const uint64_t encoded = ( static_cast<uint64_t>( producer_id ) << 32u ) | static_cast<uint64_t>( seq );
            const ipc::EventSocialReward msg{ encoded, encoded, static_cast<int32_t>( seq ), producer_id };
            while ( !ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ), msg ) )
            {
                std::this_thread::yield();
            }
        }
    }

    template <uint32_t ProducerCount>
    uint32_t mpsc_consumer_loop( ipc::MpmcRing256<64>& ring,
                                 const uint32_t total_msgs,
                                 std::array<uint32_t, ProducerCount>& expected_seq,
                                 uint32_t& bad_count )
    {
        uint32_t received = 0u;
        uint8_t buf[ipc::kRingPayloadMaxBytes] = {};
        while ( received < total_msgs )
        {
            uint16_t msg_type = 0u;
            uint16_t msg_len = 0u;
            if ( !ipc::ring_try_pop( ring, msg_type, msg_len, buf ) )
            {
                std::this_thread::yield();
                continue;
            }
            if ( msg_type != static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ) ||
                 msg_len != static_cast<uint16_t>( sizeof( ipc::EventSocialReward ) ) )
            {
                ++bad_count;
                ++received;
                continue;
            }
            ipc::EventSocialReward msg{};
            std::memcpy( &msg, buf, sizeof( msg ) );
            const auto prod = static_cast<uint32_t>( msg.episode_id >> 32u );
            const auto seq = static_cast<uint32_t>( msg.episode_id & 0xFFFFFFFFuLL );
            if ( prod >= ProducerCount || seq != expected_seq[prod] || msg.knowledge_id != prod )
            {
                ++bad_count;
            }
            if ( prod < ProducerCount )
            {
                ++expected_seq[prod];
            }
            ++received;
        }
        return received;
    }

    void run_mpsc_4p1c_80k( TestRun& t )
    {
        constexpr uint32_t producer_count = 4u;
        constexpr uint32_t msgs_per_producer = 20000u;
        constexpr uint32_t total_msgs = producer_count * msgs_per_producer;

        ipc::MpmcRing256<64> ring{};
        ipc::ring_init( ring );

        std::array<std::thread, producer_count> producers{};
        for ( uint32_t p = 0u; p < producer_count; ++p )
        {
            producers[p] = std::thread(
                [&ring, p]()
                {
                    mpsc_producer_loop( ring, p, msgs_per_producer );
                } );
        }

        std::array<uint32_t, producer_count> expected_seq{};
        uint32_t bad_count = 0u;
        const uint32_t received = mpsc_consumer_loop<producer_count>( ring, total_msgs, expected_seq, bad_count );

        for ( std::thread& th : producers )
        {
            th.join();
        }

        CHECK_EQ( t, received, total_msgs );
        CHECK_EQ( t, bad_count, 0u );
        for ( uint32_t p = 0u; p < producer_count; ++p )
        {
            CHECK_EQ( t, expected_seq[p], msgs_per_producer );
        }
    }

    void mpmc_producer_loop( ipc::MpmcRing256<32>& ring, const uint32_t producer_id, const uint32_t msgs_per_producer )
    {
        for ( uint32_t seq = 0u; seq < msgs_per_producer; ++seq )
        {
            const uint32_t id = ( producer_id * msgs_per_producer ) + seq;
            const ipc::KwsWakeTrigger msg{ id, id, 1u, 1u };
            while ( !ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::KwsWakeTrigger ), msg ) )
            {
                std::this_thread::yield();
            }
        }
    }

    void mpmc_consumer_loop( ipc::MpmcRing256<32>& ring, std::atomic<uint32_t>& remaining, std::vector<uint32_t>& captured )
    {
        uint8_t buf[ipc::kRingPayloadMaxBytes] = {};
        while ( remaining.load( std::memory_order_acquire ) > 0u )
        {
            uint16_t msg_type = 0u;
            uint16_t msg_len = 0u;
            if ( !ipc::ring_try_pop( ring, msg_type, msg_len, buf ) )
            {
                std::this_thread::yield();
                continue;
            }
            if ( msg_type != static_cast<uint16_t>( ipc::VoiceToCoreType::KwsWakeTrigger ) ||
                 msg_len != static_cast<uint16_t>( sizeof( ipc::KwsWakeTrigger ) ) )
            {
                captured.push_back( std::numeric_limits<uint32_t>::max() );
                remaining.fetch_sub( 1u, std::memory_order_acq_rel );
                continue;
            }
            ipc::KwsWakeTrigger msg{};
            std::memcpy( &msg, buf, sizeof( msg ) );
            captured.push_back( msg.wake_seq );
            remaining.fetch_sub( 1u, std::memory_order_acq_rel );
        }
    }

    template <uint32_t ConsumerCount>
    void verify_mpmc_captured( TestRun& t,
                               const std::array<std::vector<uint32_t>, ConsumerCount>& captured,
                               const uint32_t total_msgs )
    {
        std::vector<uint8_t> seen( total_msgs, 0u );
        uint32_t duplicates = 0u;
        uint32_t out_of_range = 0u;
        for ( uint32_t c = 0u; c < ConsumerCount; ++c )
        {
            for ( const uint32_t id : captured[c] )
            {
                if ( id >= total_msgs )
                {
                    ++out_of_range;
                    continue;
                }
                if ( seen[id] != 0u )
                {
                    ++duplicates;
                }
                seen[id] = 1u;
            }
        }

        uint32_t missing = 0u;
        for ( const uint8_t flag : seen )
        {
            if ( flag == 0u )
            {
                ++missing;
            }
        }
        CHECK_EQ( t, out_of_range, 0u );
        CHECK_EQ( t, duplicates, 0u );
        CHECK_EQ( t, missing, 0u );
    }

    void run_mpmc_2p2c_40k( TestRun& t )
    {
        constexpr uint32_t producer_count = 2u;
        constexpr uint32_t consumer_count = 2u;
        constexpr uint32_t msgs_per_producer = 20000u;
        constexpr uint32_t total_msgs = producer_count * msgs_per_producer;

        ipc::MpmcRing256<32> ring{};
        ipc::ring_init( ring );

        std::atomic<uint32_t> remaining{ total_msgs };
        std::array<std::vector<uint32_t>, consumer_count> captured{};
        captured[0].reserve( total_msgs );
        captured[1].reserve( total_msgs );

        std::array<std::thread, producer_count> producers{};
        for ( uint32_t p = 0u; p < producer_count; ++p )
        {
            producers[p] = std::thread(
                [&ring, p]()
                {
                    mpmc_producer_loop( ring, p, msgs_per_producer );
                } );
        }

        std::array<std::thread, consumer_count> consumers{};
        for ( uint32_t c = 0u; c < consumer_count; ++c )
        {
            consumers[c] = std::thread(
                [&ring, &remaining, &captured, c]()
                {
                    mpmc_consumer_loop( ring, remaining, captured[c] );
                } );
        }

        for ( std::thread& th : producers )
        {
            th.join();
        }
        for ( std::thread& th : consumers )
        {
            th.join();
        }

        verify_mpmc_captured<consumer_count>( t, captured, total_msgs );
    }

    bool verify_telemetry_coherent( const ipc::TelemetrySnapshotShm& snap ) noexcept
    {
        const uint64_t gen = snap.ts_mono_ns;
        if ( ( snap.seq & 1u ) != 0u )
        {
            return false;
        }
        if ( gen == 0uLL )
        {
            return snap.bion_generation_id == 0uLL && snap.active_synapses == 0u;
        }
        if ( snap.bion_generation_id != ( gen ^ 0xA5A55A5A5A5A5A5AuLL ) )
        {
            return false;
        }
        if ( snap.active_synapses != static_cast<uint32_t>( gen ) || snap.rss_core_kib != static_cast<uint32_t>( gen * 3uLL ) )
        {
            return false;
        }
        return snap.curiosity_facts_today == static_cast<uint32_t>( gen ) &&
               snap.cluster_spike_hz[15] == static_cast<float>( gen + 15uLL );
    }

    void seqlock_reader_loop( const ipc::SeqlockBox<ipc::TelemetrySnapshotShm>& ro_box,
                              const std::atomic<bool>& writer_done,
                              uint32_t& ok_reads,
                              uint32_t& torn_reads )
    {
        ipc::TelemetrySnapshotShm snap{};
        uint32_t last_seq = 0u;
        while ( !writer_done.load( std::memory_order_acquire ) )
        {
            if ( ipc::seqlock_read( ro_box, snap, 8u ) )
            {
                if ( snap.seq < last_seq || !verify_telemetry_coherent( snap ) )
                {
                    ++torn_reads;
                }
                last_seq = snap.seq;
                ++ok_reads;
            }
            std::this_thread::yield();
        }
        // Final post-write read must always succeed cleanly
        if ( !ipc::seqlock_read( ro_box, snap, 8u ) || !verify_telemetry_coherent( snap ) )
        {
            ++torn_reads;
            return;
        }
        ++ok_reads;
    }

    void run_seqlock_concurrent_stress( TestRun& t )
    {
        ipc::SeqlockBox<ipc::TelemetrySnapshotShm> box{};
        std::atomic<bool> writer_done{ false };
        constexpr uint32_t reader_count = 2u;
        std::array<uint32_t, reader_count> ok_reads{};
        std::array<uint32_t, reader_count> torn_reads{};

        std::array<std::thread, reader_count> readers{};
        for ( uint32_t r = 0u; r < reader_count; ++r )
        {
            readers[r] = std::thread(
                [&box, &writer_done, &ok_reads, &torn_reads, r]()
                {
                    seqlock_reader_loop( box, writer_done, ok_reads[r], torn_reads[r] );
                } );
        }

        ipc::TelemetrySnapshotShm src{};
        src.abi_magic = ipc::kTelemetryMagic;
        src.abi_version = ipc::kTelemetryAbiVersion;
        for ( uint64_t gen = 1uLL; gen <= 4000uLL; ++gen )
        {
            src.ts_mono_ns = gen;
            src.bion_generation_id = gen ^ 0xA5A55A5A5A5A5A5AuLL;
            src.active_synapses = static_cast<uint32_t>( gen );
            src.rss_core_kib = static_cast<uint32_t>( gen * 3uLL );
            src.curiosity_facts_today = static_cast<uint32_t>( gen );
            src.cluster_spike_hz[15] = static_cast<float>( gen + 15uLL );
            ipc::seqlock_write( box, src );
            if ( ( gen & 15uLL ) == 0uLL )
            {
                std::this_thread::yield();
            }
        }
        writer_done.store( true, std::memory_order_release );

        for ( std::thread& th : readers )
        {
            th.join();
        }

        for ( uint32_t r = 0u; r < reader_count; ++r )
        {
            CHECK_EQ( t, torn_reads[r], 0u );
            CHECK( t, ok_reads[r] > 0u );
        }
    }
}  // namespace

void test_ipc_mpmc_tsan( TestRun& t )
{
    run_mpsc_4p1c_80k( t );
    run_mpmc_2p2c_40k( t );
    run_seqlock_concurrent_stress( t );
}
