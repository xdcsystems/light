// SPDX-License-Identifier: MIT
// include/core/piper_framing.hpp
// Standalone MIT-licensed framing header shared by light-ai-voice and GPL-3.0 modules/piper_worker.
#pragma once

#include <cstdint>
#include <type_traits>

namespace piper_ipc
{
    inline constexpr uint32_t kPiperMaxUtf8Bytes = 4096u;
    inline constexpr uint32_t kPiperSampleRateHz = 22050u;

    inline constexpr uint32_t kPiperReqFlagCancelPrevious = 1u << 0u;
    inline constexpr uint32_t kPiperReqFlagEndOfUtterance = 1u << 1u;

    inline constexpr uint32_t kPiperRespFlagEosSentence = 1u << 0u;
    inline constexpr uint32_t kPiperRespFlagError = 1u << 1u;

    struct PiperReqFrameHeader
    {
        uint32_t gen_id;      // worker drops queued sentences when gen_id != current
        uint32_t flags;       // bit0 = CANCEL_PREVIOUS, bit1 = END_OF_UTTERANCE
        uint32_t utf8_bytes;  // <= kPiperMaxUtf8Bytes (normalized UTF-8)
    };
    static_assert( sizeof( PiperReqFrameHeader ) == 12 );
    static_assert( std::is_trivially_copyable_v<PiperReqFrameHeader> );

    struct PiperRespFrameHeader
    {
        uint32_t gen_id;       // voice drops chunks with gen_id < active_gen_id
        uint32_t chunk_bytes;  // 0 on EOS; otherwise 22050 Hz mono S16_LE PCM
        uint32_t flags;        // bit0 = EOS_SENTENCE, bit1 = ERROR
    };
    static_assert( sizeof( PiperRespFrameHeader ) == 12 );
    static_assert( std::is_trivially_copyable_v<PiperRespFrameHeader> );
}  // namespace piper_ipc
