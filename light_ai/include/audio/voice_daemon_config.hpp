// SPDX-License-Identifier: MIT
// include/audio/voice_daemon_config.hpp
// CLI status and daemon configuration structs for the dedicated A55 voice process (light-ai-voice).

#pragma once

#include <cstdint>

#include "audio/alsa_capture.hpp"
#include "audio/voice_npu_stage.hpp"
#include "core/log.hpp"

namespace light_ai::audio
{

enum class VoiceCliStatus : uint8_t
{
    Run = 0,
    Help = 1,
    Error = 2,
};

struct VoiceDaemonConfig
{
    AlsaCaptureConfig alsa {};
    VoiceNpuConfig npu {};
    Log::Level log_level = Log::Level::Info;
};

}  // namespace light_ai::audio
