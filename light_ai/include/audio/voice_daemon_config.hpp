// SPDX-License-Identifier: MIT
// include/audio/voice_daemon_config.hpp
// CLI status and daemon configuration structs for the dedicated A55 voice process (light-ai-voice).

#pragma once

#include <cstdint>
#include <string>

#include "audio/alsa_capture.hpp"
#include "audio/curiosity_client.hpp"
#include "audio/voice_npu_stage.hpp"
#include "core/log.hpp"
#include "sys/core_ipc_shm.hpp"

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
    std::string core_ipc_shm = light_ai::sys::kDefaultCoreIpcShmName;
    std::string curiosity_sock = kDefaultCuriositySockPath;
    Log::Level log_level = Log::Level::Info;
    bool allow_unlocked_mem = false;
};

}  // namespace light_ai::audio
