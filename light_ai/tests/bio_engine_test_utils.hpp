// SPDX-License-Identifier: MIT
// tests/bio_engine_test_utils.hpp
// Shared test utilities for BioEngine unit tests. Extracted from test_bio_engine_sleep.cpp so that
// other suites (e.g. test_bio_engine_grn68, test_bio_engine_phase_c) can reuse HookContext without ODR
// violations from defining it in multiple translation units.
#pragma once

#include "biocore/bio_engine.hpp"

namespace biocore_test
{
    struct HookContext
    {
        biocore::BioEngine* engine { nullptr };
        biocore::SleepPhase abort_in { biocore::SleepPhase::kIdle };
        int fires { 0 };
    };

    // Zero-allocation function-pointer hook: fires request_abort() the first time the configured phase is seen.
    inline void hook_abort_on_phase( const biocore::SleepPhase ph, void* const ctx_raw ) noexcept
    {
        auto* const ctx = static_cast<HookContext*>( ctx_raw );
        if ( ctx == nullptr )
        {
            return;
        }
        ++ctx->fires;
        if ( ph == ctx->abort_in && ctx->engine != nullptr )
        {
            ctx->engine->request_abort();
        }
    }
}  // namespace biocore_test
