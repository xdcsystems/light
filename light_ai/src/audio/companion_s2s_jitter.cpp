// SPDX-License-Identifier: MIT
// src/audio/companion_s2s_jitter.cpp
// Fixed-capacity, zero-heap jitter buffer for Companion S2S 24 kHz mono PCM frames (PR-W6-01).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "audio/companion_s2s_jitter.hpp"

namespace light_ai::audio
{

namespace
{

constexpr float kInt16ToFloatScale = 1.0f / 32768.0f;
constexpr uint32_t kJitterSeqHalfRange = 0x80000000u;

bool seq_less( const uint32_t a, const uint32_t b ) noexcept
{
    const uint32_t diff = b - a;
    return diff != 0u && diff < kJitterSeqHalfRange;
}

}  // namespace

Status CompanionS2sJitterBuffer::configure( const uint32_t target_depth_frames,
                                            const int64_t idle_timeout_ns ) noexcept
{
    if ( target_depth_frames < kCompanionJitterMinDepth || target_depth_frames > kCompanionJitterMaxDepth )
    {
        return make_status( Errc::Invalid, "companion_jitter: target depth out of range [1, 8]" );
    }
    if ( idle_timeout_ns <= 0LL )
    {
        return make_status( Errc::Invalid, "companion_jitter: idle timeout must be positive" );
    }
    target_depth_ = target_depth_frames;
    idle_timeout_ns_ = idle_timeout_ns;
    reset();
    return {};
}

void CompanionS2sJitterBuffer::reset() noexcept
{
    clear_slots();
    active_ = false;
    playing_ = false;
    eos_seen_ = false;
    seq_initialized_ = false;
    stream_id_ = 0u;
    next_play_seq_ = 0u;
    last_rx_ns_ = 0LL;
    last_sample_ = 0.0f;
}

void CompanionS2sJitterBuffer::begin_stream( const uint32_t stream_id, const int64_t now_ns ) noexcept
{
    clear_slots();
    active_ = true;
    playing_ = false;
    eos_seen_ = false;
    seq_initialized_ = false;
    stream_id_ = stream_id;
    next_play_seq_ = 0u;
    last_rx_ns_ = now_ns;
    last_sample_ = 0.0f;
}

void CompanionS2sJitterBuffer::mark_stream_end( const uint32_t stream_id, const int64_t now_ns ) noexcept
{
    if ( !active_ || stream_id != stream_id_ )
    {
        return;
    }
    eos_seen_ = true;
    last_rx_ns_ = now_ns;
}

void CompanionS2sJitterBuffer::touch_activity( const uint32_t stream_id, const int64_t now_ns ) noexcept
{
    if ( active_ && stream_id == stream_id_ )
    {
        last_rx_ns_ = now_ns;
    }
}

Status CompanionS2sJitterBuffer::push_pcm16_bytes( const uint32_t stream_id,
                                                   const uint32_t seq_num,
                                                   const uint8_t* const pcm_bytes,
                                                   const std::size_t sample_count,
                                                   const uint16_t flags,
                                                   const int64_t now_ns ) noexcept
{
    if ( pcm_bytes == nullptr || sample_count == 0u || sample_count > kCompanionS2sMaxSamples )
    {
        return make_status( Errc::Invalid, "companion_jitter: invalid pcm frame" );
    }

    if ( !active_ )
    {
        begin_stream( stream_id, now_ns );
    }
    if ( stream_id != stream_id_ )
    {
        return make_status( Errc::Invalid, "companion_jitter: mismatched stream_id" );
    }

    last_rx_ns_ = now_ns;
    if ( !seq_initialized_ )
    {
        seq_initialized_ = true;
        next_play_seq_ = seq_num;
    }

    if ( playing_ && seq_less( seq_num, next_play_seq_ ) )
    {
        ++stats_.late_dropped;
        return {};
    }
    if ( find_slot_index( seq_num ) >= 0 )
    {
        ++stats_.duplicate_dropped;
        return {};
    }

    int slot_idx = find_free_slot_index();
    if ( slot_idx < 0 )
    {
        slot_idx = find_oldest_slot_index();
        if ( slot_idx < 0 )
        {
            return make_status( Errc::Failed, "companion_jitter: no slot available" );
        }
        const uint32_t evicted_seq = slots_[static_cast<std::size_t>( slot_idx )].seq_num;
        slots_[static_cast<std::size_t>( slot_idx )].occupied = false;
        --queued_frames_;
        ++stats_.overrun_dropped;
        if ( !seq_less( evicted_seq, next_play_seq_ ) )
        {
            next_play_seq_ = evicted_seq + 1u;
        }
    }

    if ( !playing_ && seq_less( seq_num, next_play_seq_ ) )
    {
        next_play_seq_ = seq_num;
    }

    CompanionJitterSlot& dst = slots_[static_cast<std::size_t>( slot_idx )];
    std::memcpy( dst.pcm.data(), pcm_bytes, sample_count * sizeof( int16_t ) );
    dst.seq_num = seq_num;
    dst.sample_count = static_cast<uint16_t>( sample_count );
    dst.flags = flags;
    dst.occupied = true;
    ++queued_frames_;
    ++stats_.pushed;
    if ( ( flags & kCompanionFlagEos ) != 0u )
    {
        eos_seen_ = true;
    }
    return {};
}

Status CompanionS2sJitterBuffer::push_pcm16( const uint32_t stream_id,
                                             const uint32_t seq_num,
                                             const int16_t* const pcm_s16,
                                             const std::size_t sample_count,
                                             const uint16_t flags,
                                             const int64_t now_ns ) noexcept
{
    const uint8_t* const raw = ( pcm_s16 != nullptr ) ? reinterpret_cast<const uint8_t*>( pcm_s16 ) : nullptr;
    return push_pcm16_bytes( stream_id, seq_num, raw, sample_count, flags, now_ns );
}

std::size_t CompanionS2sJitterBuffer::emit_underrun_fade( float* const out_pcm, const std::size_t out_cap ) noexcept
{
    ++stats_.underruns;
    const std::size_t fade_count = std::min<std::size_t>( kCompanionS2sMaxSamples, out_cap );
    const float start_val = last_sample_;
    for ( std::size_t i = 0u; i < fade_count; ++i )
    {
        const float alpha = 1.0f - ( static_cast<float>( i + 1u ) / static_cast<float>( fade_count ) );
        out_pcm[i] = start_val * alpha;
    }
    last_sample_ = 0.0f;
    if ( queued_frames_ > 0u )
    {
        ++next_play_seq_;
    }
    return fade_count;
}

CompanionPopResult CompanionS2sJitterBuffer::pop_24k_float( float* const out_pcm,
                                                            const std::size_t out_cap,
                                                            std::size_t& out_count,
                                                            const int64_t now_ns ) noexcept
{
    out_count = 0u;
    if ( out_pcm == nullptr || out_cap == 0u || !active_ )
    {
        return CompanionPopResult::Buffering;
    }

    if ( queued_frames_ == 0u && eos_seen_ )
    {
        reset();
        return CompanionPopResult::EndOfStream;
    }

    if ( now_ns >= last_rx_ns_ &&
         ( static_cast<uint64_t>( now_ns ) - static_cast<uint64_t>( last_rx_ns_ ) ) >
             static_cast<uint64_t>( idle_timeout_ns_ ) )
    {
        reset();
        return CompanionPopResult::IdleTimeout;
    }

    if ( !playing_ )
    {
        if ( ( queued_frames_ < target_depth_ && !eos_seen_ ) || queued_frames_ == 0u )
        {
            return CompanionPopResult::Buffering;
        }
        playing_ = true;
        advance_to_oldest_occupied();
    }

    const int exact_idx = find_slot_index( next_play_seq_ );
    if ( exact_idx >= 0 )
    {
        CompanionJitterSlot& src = slots_[static_cast<std::size_t>( exact_idx )];
        const std::size_t count = std::min<std::size_t>( src.sample_count, out_cap );
        for ( std::size_t i = 0u; i < count; ++i )
        {
            out_pcm[i] = static_cast<float>( src.pcm[i] ) * kInt16ToFloatScale;
        }
        last_sample_ = ( count > 0u ) ? out_pcm[count - 1u] : 0.0f;
        src.occupied = false;
        --queued_frames_;
        ++next_play_seq_;
        ++stats_.popped;
        out_count = count;
        return CompanionPopResult::AudioFrame;
    }

    out_count = emit_underrun_fade( out_pcm, out_cap );
    return CompanionPopResult::UnderrunFade;
}

void CompanionS2sJitterBuffer::clear_slots() noexcept
{
    for ( CompanionJitterSlot& slot : slots_ )
    {
        slot.occupied = false;
        slot.sample_count = 0u;
        slot.flags = 0u;
        slot.seq_num = 0u;
    }
    queued_frames_ = 0u;
}

void CompanionS2sJitterBuffer::advance_to_oldest_occupied() noexcept
{
    const int oldest_idx = find_oldest_slot_index();
    if ( oldest_idx >= 0 )
    {
        next_play_seq_ = slots_[static_cast<std::size_t>( oldest_idx )].seq_num;
    }
}

int CompanionS2sJitterBuffer::find_slot_index( const uint32_t seq_num ) const noexcept
{
    for ( std::size_t i = 0u; i < slots_.size(); ++i )
    {
        if ( slots_[i].occupied && slots_[i].seq_num == seq_num )
        {
            return static_cast<int>( i );
        }
    }
    return -1;
}

int CompanionS2sJitterBuffer::find_free_slot_index() const noexcept
{
    for ( std::size_t i = 0u; i < slots_.size(); ++i )
    {
        if ( !slots_[i].occupied )
        {
            return static_cast<int>( i );
        }
    }
    return -1;
}

int CompanionS2sJitterBuffer::find_oldest_slot_index() const noexcept
{
    int best = -1;
    uint32_t best_seq = 0u;
    for ( std::size_t i = 0u; i < slots_.size(); ++i )
    {
        if ( !slots_[i].occupied )
        {
            continue;
        }
        if ( best < 0 || seq_less( slots_[i].seq_num, best_seq ) )
        {
            best = static_cast<int>( i );
            best_seq = slots_[i].seq_num;
        }
    }
    return best;
}

}  // namespace light_ai::audio
