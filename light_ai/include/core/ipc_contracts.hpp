// SPDX-License-Identifier: MIT
// include/core/ipc_contracts.hpp
// Cross-process POSIX SHM ABI, Vyukov bounded lock-free MPMC ring, PROT_READ-safe SeqlockBox,
// 4 KiB TelemetrySnapshotShm, and AF_UNIX SOCK_SEQPACKET curiosity protocol (Master Plan v3.0 s2.1).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "core/crc32c.hpp"

namespace ipc
{
    inline constexpr uint32_t kIpcMagic = 0x4C414931u;             // "LAI1"
    inline constexpr uint32_t kIpcAbiVersion = 3u;
    inline constexpr uint32_t kMemoryRemapMaxEntries = 1024u;
    inline constexpr uint32_t kTelemetryMagic = 0x4C544531u;       // "LTE1"
    // Minimum trusted RTC/NTP wall-clock epoch (2026-01-01T00:00:00Z).
    inline constexpr int64_t kMinValidEpochSec = 1767225600LL;
    inline constexpr uint32_t kTelemetryAbiVersion = 3u;
    inline constexpr uint32_t kTelemExtInvariants = 1u << 0u;
    inline constexpr uint32_t kTelemExtTier1 = 1u << 1u;
    inline constexpr uint32_t kTelemExtBg = 1u << 2u;
    inline constexpr uint32_t kTelemExtCurator = 1u << 3u;
    inline constexpr uint32_t kTelemExtSocialReward = 1u << 4u;
    inline constexpr uint32_t kTelemExtVoice = 1u << 5u;
    inline constexpr uint32_t kTelemExtBionSlot = 1u << 6u;
    inline constexpr uint32_t kTelemExtVision = 1u << 7u;
    inline constexpr uint32_t kTelemExtPredictor = 1u << 8u;
    inline constexpr uint32_t kTelemExtTraining = 1u << 9u;
    inline constexpr uint32_t kTelemExtRateStop = 1u << 10u;
    // Non-finite telemetry bitmask (PR-GUARD-01a G9): bits 0..8 cover base/ext groups, bits 9..19 cover training floats.
    inline constexpr uint32_t kNonFiniteNeuromod = 1u << 0u;
    inline constexpr uint32_t kNonFinitePerf = 1u << 1u;
    inline constexpr uint32_t kNonFiniteTemps = 1u << 2u;
    inline constexpr uint32_t kNonFiniteClusterHz = 1u << 3u;
    inline constexpr uint32_t kNonFiniteInvariants = 1u << 4u;
    inline constexpr uint32_t kNonFiniteTier1 = 1u << 5u;
    inline constexpr uint32_t kNonFiniteBg = 1u << 6u;
    inline constexpr uint32_t kNonFiniteCurator = 1u << 7u;
    inline constexpr uint32_t kNonFiniteVision = 1u << 8u;
    inline constexpr uint32_t kNonFiniteIonDriftMax = 1u << 9u;
    inline constexpr uint32_t kNonFiniteWMin = 1u << 10u;
    inline constexpr uint32_t kNonFiniteWP50 = 1u << 11u;
    inline constexpr uint32_t kNonFiniteWMax = 1u << 12u;
    inline constexpr uint32_t kNonFiniteWSatFrac = 1u << 13u;
    inline constexpr uint32_t kNonFiniteDwMeanRel = 1u << 14u;
    inline constexpr uint32_t kNonFiniteDwMaxAbs = 1u << 15u;
    inline constexpr uint32_t kNonFiniteRateHzWin = 1u << 16u;
    inline constexpr uint32_t kNonFiniteSilenceBioSec = 1u << 17u;
    inline constexpr uint32_t kNonFiniteHighHzBioSec = 1u << 18u;
    inline constexpr uint32_t kNonFiniteLastDaApplied = 1u << 19u;
    inline constexpr uint32_t kGuardMagic = 0x4C475231u;           // "LGR1"
    inline constexpr uint32_t kGuardAbiVersion = 1u;
    inline constexpr char kDefaultGuardShmName[] = "/light_ai_guard_v1";
    inline constexpr uint32_t kCurioMagic = 0x43555231u;           // "CUR1"
    inline constexpr uint32_t kCurioMaxPayloadBytes = 30720u;      // Header(32B) + Payload <= 32 KiB
    inline constexpr uint32_t kRingPayloadMaxBytes = 248u;
    inline constexpr uint32_t kVoiceToCoreProsodyWaterline = 48u;  // 16 slots reserved for control events

    static_assert( __atomic_always_lock_free( sizeof( uint32_t ), nullptr ), "uint32_t must be lock-free" );
    static_assert( __atomic_always_lock_free( sizeof( uint64_t ), nullptr ), "uint64_t must be lock-free" );

    // C++17 cross-process lock-free atomic wrappers over plain SHM integers (preserve standard-layout/trivially-copyable ABI).
    template <typename T>
    inline T atomic_load_acquire( const T& obj ) noexcept
    {
        static_assert( std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t> );
        return __atomic_load_n( &obj, __ATOMIC_ACQUIRE );
    }

    template <typename T>
    inline T atomic_load_relaxed( const T& obj ) noexcept
    {
        static_assert( std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t> );
        return __atomic_load_n( &obj, __ATOMIC_RELAXED );
    }

    template <typename T>
    inline void atomic_store_release( T& obj, const std::common_type_t<T> val ) noexcept
    {
        static_assert( std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t> );
        __atomic_store_n( &obj, val, __ATOMIC_RELEASE );
    }

    template <typename T>
    inline void atomic_store_relaxed( T& obj, const std::common_type_t<T> val ) noexcept
    {
        static_assert( std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t> );
        __atomic_store_n( &obj, val, __ATOMIC_RELAXED );
    }

    template <typename T>
    inline bool atomic_cas_acq_rel( T& obj, T& expected, const std::common_type_t<T> desired ) noexcept
    {
        static_assert( std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t> );
        return __atomic_compare_exchange_n( &obj, &expected, desired, true, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED );
    }

    template <typename T>
    inline T atomic_fetch_add_acq_rel( T& obj, const std::common_type_t<T> delta ) noexcept
    {
        static_assert( std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t> );
        return __atomic_fetch_add( &obj, delta, __ATOMIC_ACQ_REL );
    }

    enum class AudioAecMode : uint32_t
    {
        NativeCodecAec3 = 0,  // On-board I2S codec (e.g. ES8389) + WebRTC AEC3
        UsbAec = 1,
        HalfDuplex = 2,
        SpeexDspAec = 3,      // Software SpeexDSP AEC (libspeexdsp.so.1, 16 kHz / 160-sample frame)
    };

    enum class BioPhase : uint8_t
    {
        Awake = 0,
        QuietWatch = 1,
        SleepConsolidation = 2,
        WakeOnDemand = 3,
        DegradedFreeze = 4,
        DegradedSlowTime = 5,
    };

    enum class CircadianPhase : uint8_t
    {
        Wake = 0,
        Twilight = 1,
        SleepQuiet = 2,
    };

    enum class ActionDirective : uint8_t
    {
        SilentWatch = 0,
        SpeakRespond = 1,
        SpeakInitiate = 2,
        OrientTrack = 3,
        SleepConsolidate = 4,
    };

    enum class DialogFsmState : uint8_t
    {
        IdleObserve = 0,
        Listening = 1,
        Thinking = 2,
        Speaking = 3,
        BargeInRecovery = 4,
    };

    enum class VoiceToCoreType : uint16_t
    {
        ProsodyFrame = 1,
        VoiceIdEmbedding = 2,       // notification -> VoiceIdMailbox (seqlock)
        EventBargeIn = 3,           // stage 1: STN/GPe 0 DA; stage 2: valence update 1-2 s later
        EventSocialReward = 4,      // {da_social_q16, episode_id}
        EventCuriosityNovelty = 5,  // {novelty_q16, topic_hash}, DA_curiosity <= 0.25 * DA_social, no STDP
        EpisodePodReady = 6,        // notification -> EpisodePodMailbox (seqlock <= 4 KiB)
        KwsWakeTrigger = 7,         // exit SleepConsolidation -> WakeOnDemand (< 200 ms)
        RemapAck = 8,               // ack for CoreToVoiceType::MemoryRemapReady
        FastPredictorFeedback = 9,  // <= 4 Hz clamped RPE [-0.25, +0.25] feedback
    };

    enum class CoreToVoiceType : uint16_t
    {
        CuratorDirective = 1,
        CmdConsolidateEpisodes = 2,
        SceneContextUpdate = 3,
        ThermalPolicyUpdate = 4,
        MemoryRemapReady = 5,       // notification -> MemoryRemapMailbox (seqlock)
    };

    enum class CurioMsgType : uint16_t
    {
        CmdFetchQuery = 1,
        CmdAbortAll = 2,
        CmdPing = 3,
        RespCleanText = 10,
        RespRejected = 11,
        RespPong = 12,
    };

    // Ring payloads: alignof(T) <= 8; transferred strictly via std::memcpy into/out of RingSlot256::payload.
    struct alignas( 8 ) EventBargeIn
    {
        uint64_t ts_mono_ns;
        uint32_t gen_id;
        uint8_t stage;          // 1 = motor_stop (STN/GPe, 0 DA), 2 = valence_update (1-2 s)
        uint8_t stop_word_hit;  // 1 = explicit stop-word matched
        int16_t valence_q15;
    };
    static_assert( sizeof( EventBargeIn ) == 16 && alignof( EventBargeIn ) <= 8 );
    static_assert( sizeof( EventBargeIn ) <= kRingPayloadMaxBytes && std::is_trivially_copyable_v<EventBargeIn> );

    struct alignas( 8 ) EventSocialReward
    {
        uint64_t ts_mono_ns;
        uint64_t episode_id;
        int32_t da_social_q16;
        uint32_t knowledge_id;
    };
    static_assert( sizeof( EventSocialReward ) == 24 && alignof( EventSocialReward ) <= 8 );
    static_assert( sizeof( EventSocialReward ) <= kRingPayloadMaxBytes && std::is_trivially_copyable_v<EventSocialReward> );

    struct alignas( 8 ) EventCuriosityNovelty
    {
        uint64_t ts_mono_ns;
        uint64_t topic_hash;  // stored in SQLite INTEGER via core::bit_cast<int64_t>
        uint32_t novelty_q16;
        uint32_t flags;       // bit0 = has_speak_candidate (routed via SPEAK_INITIATE gate)
    };
    static_assert( sizeof( EventCuriosityNovelty ) == 24 && alignof( EventCuriosityNovelty ) <= 8 );
    static_assert( sizeof( EventCuriosityNovelty ) <= kRingPayloadMaxBytes &&
                   std::is_trivially_copyable_v<EventCuriosityNovelty> );

    struct alignas( 8 ) ProsodyFrame
    {
        uint64_t ts_mono_ns;
        float f0_hz;
        float energy_dbfs;
        float speech_rate_sps;
        float vad_prob;
        uint8_t is_speech;
        uint8_t pad[7];
    };
    static_assert( sizeof( ProsodyFrame ) == 32 && alignof( ProsodyFrame ) <= 8 );
    static_assert( sizeof( ProsodyFrame ) <= kRingPayloadMaxBytes && std::is_trivially_copyable_v<ProsodyFrame> );

    struct alignas( 8 ) VoiceIdEmbedding
    {
        uint64_t ts_mono_ns;
        uint32_t utterance_id;
        uint32_t mailbox_seq;  // matches VoiceIdMailbox::seq (even)
        float snr_db;
        float duration_sec;
    };
    static_assert( sizeof( VoiceIdEmbedding ) == 24 && alignof( VoiceIdEmbedding ) <= 8 );
    static_assert( sizeof( VoiceIdEmbedding ) <= kRingPayloadMaxBytes && std::is_trivially_copyable_v<VoiceIdEmbedding> );

    struct alignas( 8 ) EpisodePodReady
    {
        uint64_t ts_mono_ns;
        uint32_t mailbox_seq;  // matches EpisodePodMailbox::seq (even)
        uint32_t payload_bytes;
        uint32_t episode_count;
        uint32_t flags;
    };
    static_assert( sizeof( EpisodePodReady ) == 24 && alignof( EpisodePodReady ) <= 8 );
    static_assert( sizeof( EpisodePodReady ) <= kRingPayloadMaxBytes && std::is_trivially_copyable_v<EpisodePodReady> );

    struct alignas( 8 ) KwsWakeTrigger
    {
        uint64_t ts_mono_ns;
        uint32_t wake_seq;  // matches SharedControlBlock::kws_wake_seq
        uint16_t confidence_q16;
        uint16_t source_flags;  // bit0 = kws_aurora, bit1 = manual_wake
    };
    static_assert( sizeof( KwsWakeTrigger ) == 16 && alignof( KwsWakeTrigger ) <= 8 );
    static_assert( sizeof( KwsWakeTrigger ) <= kRingPayloadMaxBytes && std::is_trivially_copyable_v<KwsWakeTrigger> );

    struct alignas( 8 ) FastPredictorFeedback
    {
        uint64_t ts_mono_ns;  // CLOCK_MONOTONIC ns
        float rpe_clamped;    // clamped strictly to [-0.25, +0.25]
        uint16_t pred_class;  // predicted reflex class id
        uint16_t trust_q16;   // online head trust [0..65535]
        uint32_t veto_mask;   // active veto bitmask (0 = allowed)
        uint32_t latency_us;  // predictor latency (us)
    };
    static_assert( sizeof( FastPredictorFeedback ) == 24 && alignof( FastPredictorFeedback ) <= 8 );
    static_assert( sizeof( FastPredictorFeedback ) <= kRingPayloadMaxBytes &&
                   std::is_trivially_copyable_v<FastPredictorFeedback> );

    struct alignas( 8 ) CuratorDirectivePayload
    {
        uint64_t ts_mono_ns;
        uint32_t gen_id;
        uint8_t directive;          // ActionDirective
        uint8_t tone_tag;           // 0=calm, 1=warm, 2=curious, 3=cautious, 4=sleepy
        uint8_t scene_tag;          // 0=empty, 1=person_near, 2=person_returned, 3=motion
        uint8_t proactive_allowed;  // 1 = SPEAK_INITIATE anti-spam gate passed
        uint64_t topic_hash_hint;
    };
    static_assert( sizeof( CuratorDirectivePayload ) == 24 && alignof( CuratorDirectivePayload ) <= 8 );
    static_assert( sizeof( CuratorDirectivePayload ) <= kRingPayloadMaxBytes &&
                   std::is_trivially_copyable_v<CuratorDirectivePayload> );

    struct alignas( 8 ) CmdConsolidateEpisodes
    {
        uint64_t ts_mono_ns;
        uint64_t bion_generation_id;
        uint16_t backup_pages_per_step;  // 64..128 pages (< 200 ms KWS preemption)
        uint8_t run_emmc_backup;
        uint8_t run_fts_optimize;
        uint8_t pad[4];
    };
    static_assert( sizeof( CmdConsolidateEpisodes ) == 24 && alignof( CmdConsolidateEpisodes ) <= 8 );
    static_assert( sizeof( CmdConsolidateEpisodes ) <= kRingPayloadMaxBytes &&
                   std::is_trivially_copyable_v<CmdConsolidateEpisodes> );

    struct alignas( 8 ) SceneContextUpdate
    {
        uint64_t ts_mono_ns;
        uint32_t active_person_count;  // 0..16
        uint32_t nearest_track_id;
        float approach_vel_norm;
        float visual_novelty;
        uint64_t face_match_hash;  // 0 if Face-ID disabled or no match (0 PII)
    };
    static_assert( sizeof( SceneContextUpdate ) == 32 && alignof( SceneContextUpdate ) <= 8 );
    static_assert( sizeof( SceneContextUpdate ) <= kRingPayloadMaxBytes &&
                   std::is_trivially_copyable_v<SceneContextUpdate> );

    struct alignas( 8 ) ThermalPolicyUpdate
    {
        uint64_t ts_mono_ns;
        uint8_t thermal_level;  // 0=normal, 1=L1(>=70C), 2=L2(>=75C), 3=L3(>=80C) with hysteresis
        uint8_t pause_curiosity;
        uint8_t max_llama_threads;
        uint8_t pause_noncritical_llm;  // 1 on L2+
        uint8_t pause_voice;            // 1 on L3 (emergency silent pause without systemctl)
        uint8_t pad[3];
        float temp_soc_c;
        float temp_gpu_c;
    };
    static_assert( sizeof( ThermalPolicyUpdate ) == 24 && alignof( ThermalPolicyUpdate ) <= 8 );
    static_assert( sizeof( ThermalPolicyUpdate ) <= kRingPayloadMaxBytes &&
                   std::is_trivially_copyable_v<ThermalPolicyUpdate> );

    struct alignas( 8 ) RemapAckPayload
    {
        uint64_t acked_bion_gen_id;
        uint64_t ack_core_epoch;
        uint32_t status_code;
        uint32_t reserved;
    };
    static_assert( sizeof( RemapAckPayload ) == 24 && alignof( RemapAckPayload ) <= 8 );
    static_assert( sizeof( RemapAckPayload ) <= kRingPayloadMaxBytes &&
                   std::is_trivially_copyable_v<RemapAckPayload> );

    struct alignas( 8 ) MemoryRemapReadyPayload
    {
        uint64_t bion_generation_id;
        uint64_t core_epoch;
        uint32_t entry_count;
        uint32_t flags;
    };
    static_assert( sizeof( MemoryRemapReadyPayload ) == 24 && alignof( MemoryRemapReadyPayload ) <= 8 );
    static_assert( sizeof( MemoryRemapReadyPayload ) <= kRingPayloadMaxBytes &&
                   std::is_trivially_copyable_v<MemoryRemapReadyPayload> );

    struct alignas( 8 ) MemoryRemapEntry
    {
        uint32_t old_attr_id;
        uint32_t new_attr_id;
    };
    static_assert( sizeof( MemoryRemapEntry ) == 8 && alignof( MemoryRemapEntry ) <= 8 );
    static_assert( std::is_trivial_v<MemoryRemapEntry> );
    static_assert( std::is_trivially_copyable_v<MemoryRemapEntry> );

    // Seqlock mailboxes (`seq` or `seqlock_seq` at offset 0 is the even/odd seqlock counter).
    struct alignas( 64 ) MemoryRemapMailbox
    {
        uint32_t seqlock_seq;  // seqlock even/odd counter (words[0])
        uint32_t seqlock_pad;
        uint64_t seq;
        uint64_t core_epoch;
        uint64_t bion_generation_id;
        uint32_t entry_count;
        uint32_t flags;
        uint32_t payload_crc32c;
        uint32_t reserved;
        MemoryRemapEntry entries[kMemoryRemapMaxEntries];
        uint32_t tail_pad[4];
    };
    static_assert( sizeof( MemoryRemapMailbox ) == 8256 );
    static_assert( offsetof( MemoryRemapMailbox, seqlock_seq ) == 0 );
    static_assert( offsetof( MemoryRemapMailbox, seq ) == 8 );
    static_assert( offsetof( MemoryRemapMailbox, payload_crc32c ) == 40 );
    static_assert( offsetof( MemoryRemapMailbox, entries ) == 48 );
    static_assert( std::is_trivial_v<MemoryRemapMailbox> );
    static_assert( std::is_trivially_copyable_v<MemoryRemapMailbox> );

    inline uint32_t memory_remap_crc32c( const MemoryRemapMailbox& box ) noexcept
    {
        uint32_t crc = core::crc32c( &box.seq, sizeof( box.seq ) );
        crc = core::crc32c_update( crc, &box.core_epoch, sizeof( box.core_epoch ) );
        crc = core::crc32c_update( crc, &box.bion_generation_id, sizeof( box.bion_generation_id ) );
        crc = core::crc32c_update( crc, &box.entry_count, sizeof( box.entry_count ) );
        crc = core::crc32c_update( crc, &box.flags, sizeof( box.flags ) );
        const uint32_t count = std::min( box.entry_count, kMemoryRemapMaxEntries );
        if ( count > 0u )
        {
            crc = core::crc32c_update( crc, box.entries, static_cast<size_t>( count ) * sizeof( MemoryRemapEntry ) );
        }
        return crc;
    }

    struct alignas( 64 ) VoiceIdMailbox
    {
        uint32_t seq;
        uint32_t utterance_id;
        uint64_t ts_mono_ns;
        uint16_t emb_fp16[192];  // 384 B, L2-normalized CAM++ embedding
        float snr_db;
        float duration_sec;
        uint8_t pad[40];
    };
    static_assert( sizeof( VoiceIdMailbox ) == 448 && offsetof( VoiceIdMailbox, seq ) == 0 );
    static_assert( std::is_trivially_copyable_v<VoiceIdMailbox> );

    struct alignas( 64 ) EpisodePodMailbox
    {
        uint32_t seq;
        uint32_t payload_bytes;  // <= 4072
        uint64_t ts_mono_ns;
        uint32_t episode_count;
        uint32_t flags;
        uint8_t data[4072];
    };
    static_assert( sizeof( EpisodePodMailbox ) == 4096 && offsetof( EpisodePodMailbox, seq ) == 0 );
    static_assert( std::is_trivially_copyable_v<EpisodePodMailbox> );

    // Strict-aliasing-clean C++17 Seqlock container (no reinterpret_cast, no const_cast, PROT_READ-safe loads).
    // Zero-initialized by default so initial words[0] == seq == 0 (even).
    template <typename T>
    struct alignas( alignof( T ) ) SeqlockBox
    {
        static_assert( std::is_trivially_copyable_v<T> );
        static_assert( ( sizeof( T ) % sizeof( uint32_t ) ) == 0u );
        static_assert( alignof( T ) >= alignof( uint32_t ) );
        uint32_t words[sizeof( T ) / sizeof( uint32_t )]{};  // words[0] == T::seq
    };

    template <typename T>
    inline void seqlock_write( SeqlockBox<T>& box, const T& local_src ) noexcept
    {
        constexpr size_t word_count = sizeof( T ) / sizeof( uint32_t );
        std::array<uint32_t, word_count> tmp {};
        std::memcpy( tmp.data(), &local_src, sizeof( T ) );

        // Self-heal even if a prior writer crashed mid-write leaving words[0] odd in persistent SHM.
        const uint32_t odd_seq = ( atomic_load_relaxed( box.words[0] ) + 1u ) | 1u;
        atomic_store_relaxed( box.words[0], odd_seq );
        std::atomic_thread_fence( std::memory_order_release );

        for ( size_t i = 1u; i < word_count; ++i )
        {
            atomic_store_relaxed( box.words[i], tmp[i] );
        }

        atomic_store_release( box.words[0], odd_seq + 1u );
    }

    template <typename T>
    inline bool seqlock_read( const SeqlockBox<T>& box_mmap_ro, T& local_dst, const uint32_t max_retries = 5u ) noexcept
    {
        constexpr size_t word_count = sizeof( T ) / sizeof( uint32_t );
        std::array<uint32_t, word_count> tmp {};

        for ( uint32_t attempt = 0u; attempt < max_retries; ++attempt )
        {
            const uint32_t s1 = atomic_load_acquire( box_mmap_ro.words[0] );
            if ( ( s1 & 1u ) != 0u )
            {
                continue;
            }
            tmp[0] = s1;
            for ( size_t i = 1u; i < word_count; ++i )
            {
                tmp[i] = atomic_load_relaxed( box_mmap_ro.words[i] );
            }
            std::atomic_thread_fence( std::memory_order_acquire );
            const uint32_t s2 = atomic_load_relaxed( box_mmap_ro.words[0] );
            if ( s1 == s2 )
            {
                std::memcpy( &local_dst, tmp.data(), sizeof( T ) );
                return true;
            }
        }
        return false;
    }

    // Vyukov bounded lock-free MPMC/MPSC ring slot (256 B = 4 cache lines).
    struct alignas( 64 ) RingSlot256
    {
        uint32_t seq;          // per-slot sequence (init = slot index 0..CapacityPow2-1)
        uint16_t type;         // VoiceToCoreType / CoreToVoiceType
        uint16_t payload_len;  // <= kRingPayloadMaxBytes (248)
        uint8_t payload[kRingPayloadMaxBytes];
    };
    static_assert( sizeof( RingSlot256 ) == 256 );
    static_assert( offsetof( RingSlot256, seq ) == 0 && offsetof( RingSlot256, payload ) == 8 );

    template <uint32_t CapacityPow2>
    struct alignas( 64 ) MpmcRing256
    {
        static_assert( CapacityPow2 > 1u && ( CapacityPow2 & ( CapacityPow2 - 1u ) ) == 0u );
        alignas( 64 ) uint32_t head;
        alignas( 64 ) uint32_t tail;
        alignas( 64 ) RingSlot256 slots[CapacityPow2];
    };

    template <uint32_t CapacityPow2>
    inline void ring_init( MpmcRing256<CapacityPow2>& ring ) noexcept
    {
        atomic_store_relaxed( ring.head, 0u );
        atomic_store_relaxed( ring.tail, 0u );
        for ( uint32_t i = 0u; i < CapacityPow2; ++i )
        {
            atomic_store_relaxed( ring.slots[i].seq, i );
        }
        std::atomic_thread_fence( std::memory_order_release );
    }

    template <uint32_t CapacityPow2>
    inline uint32_t ring_used_approx( const MpmcRing256<CapacityPow2>& ring ) noexcept
    {
        const uint32_t tail = atomic_load_acquire( ring.tail );
        const uint32_t head = atomic_load_acquire( ring.head );
        const uint32_t used = head - tail;
        return std::min( used, CapacityPow2 );
    }

    template <uint32_t CapacityPow2, typename PayloadT>
    inline bool ring_try_push( MpmcRing256<CapacityPow2>& ring, const uint16_t msg_type, const PayloadT& msg ) noexcept
    {
        static_assert( sizeof( PayloadT ) <= kRingPayloadMaxBytes && std::is_trivially_copyable_v<PayloadT> );

        constexpr uint32_t mask = CapacityPow2 - 1u;
        constexpr uint32_t max_cas_retries = 1024u;
        uint32_t pos = atomic_load_relaxed( ring.head );
        for ( uint32_t spin = 0u; spin < max_cas_retries; ++spin )
        {
            RingSlot256& slot = ring.slots[pos & mask];
            const uint32_t seq = atomic_load_acquire( slot.seq );
            const int32_t diff = static_cast<int32_t>( seq - pos );
            if ( diff == 0 )
            {
                if ( atomic_cas_acq_rel( ring.head, pos, pos + 1u ) )
                {
                    slot.type = msg_type;
                    slot.payload_len = static_cast<uint16_t>( sizeof( PayloadT ) );
                    std::memcpy( slot.payload, &msg, sizeof( PayloadT ) );
                    atomic_store_release( slot.seq, pos + 1u );
                    return true;
                }
                continue;
            }
            if ( diff < 0 )
            {
                return false;
            }
            pos = atomic_load_relaxed( ring.head );
        }
        return false;
    }

    template <uint32_t CapacityPow2, typename PayloadT>
    inline bool ring_try_push_waterline( MpmcRing256<CapacityPow2>& ring,
                                         const uint16_t msg_type,
                                         const PayloadT& msg,
                                         const uint32_t waterline ) noexcept
    {
        if ( ring_used_approx( ring ) >= waterline )
        {
            return false;
        }
        return ring_try_push( ring, msg_type, msg );
    }

    inline bool ring_extract_slot( const RingSlot256& slot,
                                   uint16_t& out_type,
                                   uint16_t& out_len,
                                   uint8_t ( &out_buf )[kRingPayloadMaxBytes] ) noexcept
    {
        const uint16_t payload_len = slot.payload_len;
        if ( payload_len > kRingPayloadMaxBytes )
        {
            return false;
        }
        out_type = slot.type;
        out_len = payload_len;
        std::memcpy( out_buf, slot.payload, payload_len );
        return true;
    }

    template <uint32_t CapacityPow2>
    inline bool ring_try_pop( MpmcRing256<CapacityPow2>& ring,
                              uint16_t& out_type,
                              uint16_t& out_len,
                              uint8_t ( &out_buf )[kRingPayloadMaxBytes] ) noexcept
    {
        constexpr uint32_t mask = CapacityPow2 - 1u;
        constexpr uint32_t max_cas_retries = 1024u;
        uint32_t pos = atomic_load_relaxed( ring.tail );
        for ( uint32_t spin = 0u; spin < max_cas_retries; ++spin )
        {
            RingSlot256& slot = ring.slots[pos & mask];
            const uint32_t seq = atomic_load_acquire( slot.seq );
            const int32_t diff = static_cast<int32_t>( seq - ( pos + 1u ) );
            if ( diff == 0 )
            {
                if ( atomic_cas_acq_rel( ring.tail, pos, pos + 1u ) )
                {
                    const bool ok = ring_extract_slot( slot, out_type, out_len, out_buf );
                    atomic_store_release( slot.seq, pos + CapacityPow2 );
                    return ok;
                }
                continue;
            }
            if ( diff < 0 )
            {
                return false;
            }
            pos = atomic_load_relaxed( ring.tail );
        }
        return false;
    }

    struct alignas( 64 ) SharedControlBlock
    {
        // Cache line 0 (bytes 0..63): immutable SHM header written once at creation
        uint32_t abi_magic;
        uint32_t abi_version;
        uint32_t shm_bytes;
        uint32_t reserved0[13];

        // Cache line 1 (bytes 64..127): written ONLY by light-ai-voice, read by light-ai-core
        alignas( 64 ) uint64_t voice_heartbeat_ns;
        uint32_t voice_pid;
        uint32_t voice_epoch;            // incremented on light-ai-voice start/restart
        uint32_t voice_ring_reset_ack;   // handshake ack for core_epoch
        uint32_t llm_burst_active;
        uint32_t dialog_fsm_state;
        uint32_t active_gen_id;
        uint32_t audio_aec_mode;         // AudioAecMode: 0=NativeCodecAec3, 1=UsbAec, 2=HalfDuplex, 3=SpeexDspAec
        uint32_t barge_in_seq;           // monotonic priority counter (never dropped)
        uint32_t kws_wake_seq;           // monotonic priority counter (never dropped)
        uint32_t curiosity_enabled;      // mirrored into TelemetrySnapshotShm by core
        uint32_t curiosity_facts_today;  // mirrored into TelemetrySnapshotShm by core
        uint32_t voice_remap_ack_epoch;  // core_epoch acknowledged by voice remap apply
        uint64_t voice_remap_acked_gen;  // latest bion_generation_id acknowledged by voice

        // Cache line 2 (bytes 128..191): written ONLY by light-ai-core, read by light-ai-voice
        alignas( 64 ) uint64_t core_heartbeat_ns;
        uint32_t core_pid;
        uint32_t core_epoch;           // incremented on light-ai-core start/restart
        uint32_t core_ring_reset_ack;  // handshake ack for voice_epoch
        uint32_t bio_phase;
        uint32_t circadian_phase;
        uint32_t person_absent_sec;
        uint32_t thermal_level;
        uint32_t pad_core0;
        uint64_t core_remap_seq;
        uint64_t core_bion_generation_id;
        uint32_t pad_core[2];
    };
    static_assert( sizeof( SharedControlBlock ) == 192 );
    static_assert( offsetof( SharedControlBlock, voice_heartbeat_ns ) == 64 );
    static_assert( offsetof( SharedControlBlock, voice_remap_ack_epoch ) == 116 );
    static_assert( offsetof( SharedControlBlock, voice_remap_acked_gen ) == 120 );
    static_assert( offsetof( SharedControlBlock, core_heartbeat_ns ) == 128 );
    static_assert( offsetof( SharedControlBlock, core_remap_seq ) == 168 );
    static_assert( offsetof( SharedControlBlock, core_bion_generation_id ) == 176 );
    static_assert( std::is_trivially_copyable_v<SharedControlBlock> );

    struct alignas( 4096 ) CoreIpcShm
    {
        SharedControlBlock ctrl{};
        MpmcRing256<64> voice_to_core{};
        MpmcRing256<32> core_to_voice{};
        SeqlockBox<VoiceIdMailbox> voice_id_box;
        SeqlockBox<EpisodePodMailbox> episode_pod_box;
        SeqlockBox<MemoryRemapMailbox> memory_remap_box{};
    };
    static_assert( sizeof( CoreIpcShm ) == 40960 );
    static_assert( std::is_trivially_copyable_v<CoreIpcShm> );

    // 4 KiB read-only seqlock SHM for modules/telemetry (strictly 0 PII)
    struct alignas( 4096 ) TelemetrySnapshotShm
    {
        uint32_t seq;  // seqlock counter (odd = writer active, even = committed)
        uint32_t abi_magic;
        uint32_t abi_version;
        uint32_t reserved0;
        uint64_t ts_mono_ns;
        float da_level;
        float sht_level;
        float ne_level;
        float ach_level;
        float adenosine_level;
        float melatonin_level;
        uint8_t bio_phase;
        uint8_t circadian_phase;
        uint8_t dialog_fsm;
        uint8_t thermal_level;
        uint16_t active_neurons;
        uint16_t active_compartments;
        uint32_t active_synapses;
        uint32_t w_hot_bytes;
        float vision_fps;
        float gpu_wall_ms;
        float rt_p99_jitter_ms;
        float temp_soc_c;
        float temp_gpu_c;
        float temp_nvme_c;
        uint32_t rss_core_kib;
        uint32_t rss_voice_kib;
        uint32_t rss_telemetry_kib;
        uint32_t rss_curiosity_kib;
        uint64_t bion_generation_id;
        float cluster_spike_hz[16];
        uint32_t curiosity_enabled;
        uint32_t curiosity_facts_today;
        float biocore_time_scale;  // bio_dt_ms / wall_step_ms (e.g. 0.5 / 20.0 = 0.025 at 50 Hz); 0.0 = frozen/faulted
        // ABI v3 Bio-AI extensions (172 B = 43 x uint32_t words, zero implicit padding, 0 PII)
        // Tier 0 invariants & watchdogs (24 B)
        uint32_t inv_flags;
        uint32_t inv_fault_count;
        uint32_t inv_first_fault_comp;
        float inv_max_abs_vm;
        float inv_max_abs_dv_dt;
        float inv_min_ion_conc;
        // Tier 1 AdEx & Hybrid Bridge (24 B)
        uint32_t t1_active_neurons;
        uint32_t t1_spike_count;
        uint32_t t1_sat_flag;
        uint32_t t1_ticks_bridged;
        float t1_firing_rate_pct;
        uint8_t t1_mode;
        uint8_t t1_stepped;
        uint16_t t1_pad;
        // Basal Ganglia gating (20 B)
        uint8_t bg_action;
        uint8_t bg_conflict_brake;
        uint16_t bg_pad;
        float bg_rpe;
        float bg_theta_go;
        float bg_stn_global;
        float bg_mean_go;
        // CuratorVoice gating & backoff (20 B)
        uint8_t curator_directive;
        uint8_t curator_tone_tag;
        uint8_t curator_backoff_stage;
        uint8_t curator_proactive_allowed;
        uint32_t curator_hourly_count;
        uint32_t curator_daily_curiosity_count;
        float curator_voice_energy;
        uint32_t curator_cooldown_rem_ms;
        // Social reward & DA-STDP gate (24 B)
        uint32_t sr_popped;
        uint32_t sr_accepted;
        uint32_t sr_clamped;
        uint32_t sr_rejected;
        uint32_t da_stdp_gate_active;
        uint32_t sr_pad;
        // Voice CORE_2 / ALSA / VAD / barge-in (52 B)
        uint8_t voice_state;
        uint8_t voice_models_loaded;
        uint8_t voice_speech_active;
        uint8_t voice_running;
        uint32_t voice_mem_avail_kib;
        uint32_t voice_kws_runs;
        uint32_t voice_asr_runs;
        uint32_t voice_tts_chunks;
        uint32_t voice_barge_in_aborts;
        uint32_t voice_lazy_load_denials;
        uint32_t voice_barge_in_last_us;
        uint32_t voice_barge_in_max_us;
        uint32_t voice_alsa_frames_dropped;
        uint32_t voice_alsa_xruns;
        uint32_t voice_vad_wake_triggers;
        uint32_t voice_vad_silence_ms;
        // .bion A/B slot, governor & populated-group bitmask (8 B)
        uint8_t bion_active_slot;
        uint8_t bion_horizon_reason;
        uint8_t gov_state;
        uint8_t bion_pad;
        uint32_t ext_flags;
        // Vision ventral/dorsal pipeline & latency chain (32 B, 0 PII, 8-byte aligned at offset 360)
        uint32_t vision_dropped_frames;
        uint32_t vision_stale_frames;
        float vision_to_brain_p99_ms;
        uint32_t foa_clamp_events;
        uint64_t vision_capture_mono_ns;       // 0 sentinel = no frame yet; > 0 = CLOCK_MONOTONIC ns
        uint64_t vision_brain_inject_mono_ns;  // 0 sentinel when capture == 0; else >= vision_capture_mono_ns
        // Training & guard supervision block (112 B, 8-byte aligned at offset 392; ABI stays v3, kTelemExtTraining = 1u << 9u).
        // Fields populated in PR-GUARD-01a Part 2 or PR-TRAIN-00 are zero-initialized in Part 1.
        uint64_t train_session_id;    // offset 392: session id, 0 outside training
        uint64_t train_lesson_seq;    // offset 400: lesson sequence number
        uint64_t w_curr_fnv1a;        // offset 408: FNV-1a hash of current weights
        uint32_t train_state;         // offset 416: 0=none, 1=running, 2=hold, 3=done, 4=aborted
        uint32_t train_trial_idx;     // offset 420: trial index
        uint32_t slow_stdp_passes;    // offset 424: count of passes that mutated weights
        uint32_t rewards_applied;     // offset 428: applied rewards
        uint32_t rewards_rejected;    // offset 432: rejected rewards
        uint32_t nonfinite_mask;      // offset 436: kNonFinite* bitmask (G9)
        float ion_drift_max;          // offset 440: max ion drift
        float w_min;                  // offset 444: min weight
        float w_p50;                  // offset 448: median weight
        float w_max;                  // offset 452: max weight
        float w_sat_frac;             // offset 456: fraction of saturated weights
        float dw_mean_rel;            // offset 460: mean relative weight delta since session start
        float dw_max_abs;             // offset 464: max absolute single-weight delta
        float rate_hz_win;            // offset 468: firing rate in last 100 ms bio-time window
        float silence_bio_sec;        // offset 472: silence duration with stimulus present (s)
        float high_hz_bio_sec;        // offset 476: >80 Hz duration (s)
        float last_da_applied;        // offset 480: last applied reward DA
        uint32_t cma_free_kib;        // offset 484: CmaFree (KiB)
        uint32_t mem_available_kib;   // offset 488: MemAvailable (KiB)
        uint32_t cgroup_mem_kib;      // offset 492: service memory.current (KiB)
        uint32_t safe_hold_reason;    // offset 496: GuardStopReason code (0 = none, 1..17)
        uint32_t train_pad;           // offset 500: alignment pad, always 0
        // Fast predictor state & veto block (32 B, 8-byte aligned at offset 504; ABI stays v3, kTelemExtPredictor = 1u << 8u).
        uint64_t predictor_last_mono_ns;  // offset 504: CLOCK_MONOTONIC ns of last predictor step
        uint32_t predictor_veto_mask;     // offset 512: fail-closed veto bitmask (0 = allowed)
        uint16_t predictor_trust_q16;     // offset 516: [0..65535] online head trust
        uint16_t predictor_active_class;  // offset 518: latest predicted reflex class
        uint32_t predictor_inferences;    // offset 520: total predictor runs
        uint32_t predictor_veto_drops;    // offset 524: total fail-closed veto drops
        float predictor_last_rpe;         // offset 528: last clamped RPE in [-0.25, +0.25]
        uint32_t predictor_pad;           // offset 532: alignment pad, always 0
        uint32_t padding_to_4096[890];
    };
    static_assert( sizeof( TelemetrySnapshotShm ) == 4096 && offsetof( TelemetrySnapshotShm, seq ) == 0 );
    static_assert( offsetof( TelemetrySnapshotShm, ext_flags ) == 356u );
    static_assert( offsetof( TelemetrySnapshotShm, vision_dropped_frames ) == 360u );
    static_assert( offsetof( TelemetrySnapshotShm, vision_capture_mono_ns ) == 376u );
    static_assert( offsetof( TelemetrySnapshotShm, vision_brain_inject_mono_ns ) == 384u );
    static_assert( offsetof( TelemetrySnapshotShm, train_session_id ) == 392u );
    static_assert( offsetof( TelemetrySnapshotShm, train_lesson_seq ) == 400u );
    static_assert( offsetof( TelemetrySnapshotShm, w_curr_fnv1a ) == 408u );
    static_assert( offsetof( TelemetrySnapshotShm, train_state ) == 416u );
    static_assert( offsetof( TelemetrySnapshotShm, train_trial_idx ) == 420u );
    static_assert( offsetof( TelemetrySnapshotShm, slow_stdp_passes ) == 424u );
    static_assert( offsetof( TelemetrySnapshotShm, rewards_applied ) == 428u );
    static_assert( offsetof( TelemetrySnapshotShm, rewards_rejected ) == 432u );
    static_assert( offsetof( TelemetrySnapshotShm, nonfinite_mask ) == 436u );
    static_assert( offsetof( TelemetrySnapshotShm, ion_drift_max ) == 440u );
    static_assert( offsetof( TelemetrySnapshotShm, w_min ) == 444u );
    static_assert( offsetof( TelemetrySnapshotShm, w_p50 ) == 448u );
    static_assert( offsetof( TelemetrySnapshotShm, w_max ) == 452u );
    static_assert( offsetof( TelemetrySnapshotShm, w_sat_frac ) == 456u );
    static_assert( offsetof( TelemetrySnapshotShm, dw_mean_rel ) == 460u );
    static_assert( offsetof( TelemetrySnapshotShm, dw_max_abs ) == 464u );
    static_assert( offsetof( TelemetrySnapshotShm, rate_hz_win ) == 468u );
    static_assert( offsetof( TelemetrySnapshotShm, silence_bio_sec ) == 472u );
    static_assert( offsetof( TelemetrySnapshotShm, high_hz_bio_sec ) == 476u );
    static_assert( offsetof( TelemetrySnapshotShm, last_da_applied ) == 480u );
    static_assert( offsetof( TelemetrySnapshotShm, cma_free_kib ) == 484u );
    static_assert( offsetof( TelemetrySnapshotShm, mem_available_kib ) == 488u );
    static_assert( offsetof( TelemetrySnapshotShm, cgroup_mem_kib ) == 492u );
    static_assert( offsetof( TelemetrySnapshotShm, safe_hold_reason ) == 496u );
    static_assert( offsetof( TelemetrySnapshotShm, train_pad ) == 500u );
    static_assert( offsetof( TelemetrySnapshotShm, predictor_last_mono_ns ) == 504u );
    static_assert( offsetof( TelemetrySnapshotShm, predictor_veto_mask ) == 512u );
    static_assert( offsetof( TelemetrySnapshotShm, predictor_trust_q16 ) == 516u );
    static_assert( offsetof( TelemetrySnapshotShm, predictor_active_class ) == 518u );
    static_assert( offsetof( TelemetrySnapshotShm, predictor_inferences ) == 520u );
    static_assert( offsetof( TelemetrySnapshotShm, predictor_veto_drops ) == 524u );
    static_assert( offsetof( TelemetrySnapshotShm, predictor_last_rpe ) == 528u );
    static_assert( offsetof( TelemetrySnapshotShm, predictor_pad ) == 532u );
    static_assert( offsetof( TelemetrySnapshotShm, padding_to_4096 ) == 536u );
    static_assert( sizeof( SeqlockBox<TelemetrySnapshotShm> ) == 4096 );
    static_assert( std::is_trivially_copyable_v<TelemetrySnapshotShm> );

    enum class GuardState : uint32_t
    {
        Arming = 0u,
        Run = 1u,
        Stop = 2u,
    };

    enum class GuardStopReason : uint32_t
    {
        None = 0u,
        NonFiniteOrInvariant = 1u,
        IonDrift = 2u,
        Silence = 3u,
        OverExcitation = 4u,
        Weights = 5u,
        TelemetryStale = 6u,
        ProcessExited = 7u,
        HostHeartbeatLost = 8u,
        GuardHeartbeatLost = 9u,
        Temperature = 10u,
        MemoryOrOom = 11u,
        DiskWriteOrHash = 12u,
        DoseMismatch = 13u,
        SensorUnavailable = 14u,
        Jitter = 15u,
        OperatorCommand = 16u,
        CorridorOther = 17u,
    };

    // Guard control SHM (/light_ai_guard_v1, 0640, group light-ai; sole writer: aurora-guard; read via SeqlockBox).
    struct alignas( 64 ) GuardControlShm
    {
        uint32_t seq;                // offset 0: seqlock even/odd counter
        uint32_t magic;              // offset 4: kGuardMagic ("LGR1")
        uint32_t version;            // offset 8: kGuardAbiVersion (1)
        uint32_t state;              // offset 12: GuardState (0=Arming, 1=Run, 2=Stop)
        uint64_t guard_beat_mono_ns; // offset 16: CLOCK_MONOTONIC ns of last guard beat
        uint64_t host_beat_mono_ns;  // offset 24: CLOCK_MONOTONIC ns of last host beat (written by guard)
        uint64_t session_id;         // offset 32: active session id
        uint32_t limits_crc32c;      // offset 40: CRC32C of loaded guard limits
        uint32_t latch;              // offset 44: 0=clear, 1=latched stop
        uint32_t reason;             // offset 48: GuardStopReason (0..17)
        uint32_t pad0;               // offset 52: alignment pad, 0
        double observed_value;       // offset 56: triggering observed value
        double limit_value;          // offset 64: violated limit value
        uint64_t stop_mono_ns;       // offset 72: CLOCK_MONOTONIC ns when stop latched
        uint8_t pad_tail[48];        // offset 80..127: reserved zero padding
    };
    static_assert( sizeof( GuardControlShm ) == 128u && alignof( GuardControlShm ) == 64u );
    static_assert( offsetof( GuardControlShm, seq ) == 0u );
    static_assert( offsetof( GuardControlShm, magic ) == 4u );
    static_assert( offsetof( GuardControlShm, version ) == 8u );
    static_assert( offsetof( GuardControlShm, state ) == 12u );
    static_assert( offsetof( GuardControlShm, guard_beat_mono_ns ) == 16u );
    static_assert( offsetof( GuardControlShm, host_beat_mono_ns ) == 24u );
    static_assert( offsetof( GuardControlShm, session_id ) == 32u );
    static_assert( offsetof( GuardControlShm, limits_crc32c ) == 40u );
    static_assert( offsetof( GuardControlShm, latch ) == 44u );
    static_assert( offsetof( GuardControlShm, reason ) == 48u );
    static_assert( offsetof( GuardControlShm, pad0 ) == 52u );
    static_assert( offsetof( GuardControlShm, observed_value ) == 56u );
    static_assert( offsetof( GuardControlShm, limit_value ) == 64u );
    static_assert( offsetof( GuardControlShm, stop_mono_ns ) == 72u );
    static_assert( offsetof( GuardControlShm, pad_tail ) == 80u );
    static_assert( sizeof( SeqlockBox<GuardControlShm> ) == 128u );
    static_assert( std::is_trivially_copyable_v<GuardControlShm> );

    // AF_UNIX SOCK_SEQPACKET (/run/light_ai_curiosity/curiosity.sock, 0660, SO_PEERCRED, <= 32 KiB)
    // crc32c covers CurioHeader bytes [0..24) concatenated with payload[0..payload_len).
    struct alignas( 8 ) CurioHeader
    {
        uint32_t magic;
        uint16_t version;
        uint16_t msg_type;  // CurioMsgType
        uint64_t req_id;
        uint32_t payload_len;  // <= kCurioMaxPayloadBytes
        uint32_t flags;        // bits[0..1]: ring_id (1,2,3); bit[2]: truncated
        uint32_t crc32c;       // CRC32C over header[0..24) || payload[0..payload_len)
        uint32_t reserved;
    };
    static_assert( sizeof( CurioHeader ) == 32 && offsetof( CurioHeader, crc32c ) == 24 );
    static_assert( std::is_trivially_copyable_v<CurioHeader> );

    inline uint32_t curio_header_crc32c( const CurioHeader& hdr, const void* const payload, const size_t payload_len ) noexcept
    {
        const uint32_t hdr_crc = core::crc32c( &hdr, offsetof( CurioHeader, crc32c ) );
        return core::crc32c_update( hdr_crc, payload, payload_len );
    }

    struct alignas( 8 ) CurioCmdFetchQuery
    {
        uint64_t topic_hash;
        uint32_t max_clean_chars;  // <= 1536
        uint16_t url_bytes;        // followed by url[url_bytes] + query[query_bytes] UTF-8
        uint16_t query_bytes;
    };
    static_assert( sizeof( CurioCmdFetchQuery ) == 16 && std::is_trivially_copyable_v<CurioCmdFetchQuery> );

    struct alignas( 8 ) CurioCmdAbortAll
    {
        uint64_t ts_mono_ns;
        uint32_t reason_code;  // 1=vad_speech, 2=person_detected, 3=barge_in, 4=thermal_l1
        uint32_t pad;
    };
    static_assert( sizeof( CurioCmdAbortAll ) == 16 && std::is_trivially_copyable_v<CurioCmdAbortAll> );

    struct alignas( 8 ) CurioPingPong
    {
        uint64_t ts_mono_ns;
        uint32_t worker_rss_kib;
        uint32_t active_requests;
    };
    static_assert( sizeof( CurioPingPong ) == 16 && std::is_trivially_copyable_v<CurioPingPong> );

    struct alignas( 8 ) CurioRespCleanTextHeader
    {
        uint64_t topic_hash;
        uint32_t http_status;
        uint32_t raw_bytes_read;
        uint16_t final_url_bytes;   // followed by final_url UTF-8
        uint16_t clean_text_bytes;  // followed by sanitized clean_text UTF-8 (<= 1536 chars)
        uint32_t redirect_hops;     // <= 3
    };
    static_assert( sizeof( CurioRespCleanTextHeader ) == 24 && std::is_trivially_copyable_v<CurioRespCleanTextHeader> );

    struct alignas( 8 ) CurioRespRejected
    {
        uint64_t topic_hash;
        uint32_t reject_code;  // 1=ssrf_blocked, 2=allowlist_denied, 3=size_exceeded, 4=timeout, 5=aborted
        uint32_t http_status;
    };
    static_assert( sizeof( CurioRespRejected ) == 16 && std::is_trivially_copyable_v<CurioRespRejected> );
}  // namespace ipc
