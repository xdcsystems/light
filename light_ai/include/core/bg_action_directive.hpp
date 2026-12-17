// SPDX-License-Identifier: MIT
// include/core/bg_action_directive.hpp
// Shared POD DTO naming the winning basal-ganglia action channel for one Awake tick (Master Plan v3.0 s3.4). Lives
// outside any BIOCORE_FLAVOUR_NS so a core/* caller does not drag the flavour in. Kept distinct from
// ipc::ActionDirective (which is the speech/orient directive emitted to the Voice layer): the BG picks which motor
// channel wins, the speech/orient mapping is a separate decision made later in the pipeline.
#pragma once

#include <cstdint>

namespace core
{
    enum class BgActionDirective : uint8_t
    {
        kNone = 0,
        kChannel0 = 1,
        kChannel1 = 2,
        kChannel2 = 3,
        kChannel3 = 4,
        kChannel4 = 5,
        kQuietWatch = 6,
    };
}  // namespace core
