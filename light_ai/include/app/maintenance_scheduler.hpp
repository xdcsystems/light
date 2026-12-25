// SPDX-License-Identifier: MIT
// include/app/maintenance_scheduler.hpp
// Decouples 1 s BioRuntimeStage periodic maintenance (RSS telemetry, periodic .bion checkpoint,
// nightly sleep polling) from thermal governor initialization so thermal init failure never
// disables checkpoints or sleep. Preserves thermal-freeze gating when thermal IS initialized.
#pragma once

#include <cstdint>

namespace light_ai::app
{
    inline constexpr uint64_t kMaintenancePeriodNs = 1000000000uLL;  // 1 s

    struct MaintenanceInputs
    {
        uint64_t now_mono_ns = 0uLL;
        bool thermal_initialized = false;
        bool thermal_frozen = false;
        bool bio_enabled = false;
    };

    struct MaintenanceActions
    {
        bool run_thermal_poll = false;
        bool run_bio_maintenance = false;
    };

    inline bool can_run_non_emergency_bio_ops( const MaintenanceInputs& in ) noexcept
    {
        if ( !in.bio_enabled )
        {
            return false;
        }
        if ( in.thermal_initialized && in.thermal_frozen )
        {
            return false;
        }
        return true;
    }

    class MaintenanceScheduler
    {
    public:
        MaintenanceActions poll_if_due( const MaintenanceInputs& in ) noexcept
        {
            MaintenanceActions out {};
            if ( polled_ &&
                 ( in.now_mono_ns < last_poll_ns_ || ( in.now_mono_ns - last_poll_ns_ ) < kMaintenancePeriodNs ) )
            {
                return out;
            }
            polled_ = true;
            last_poll_ns_ = in.now_mono_ns;
            out.run_thermal_poll = in.thermal_initialized;
            out.run_bio_maintenance = in.bio_enabled;
            return out;
        }

        void reset() noexcept
        {
            last_poll_ns_ = 0uLL;
            polled_ = false;
        }

    private:
        uint64_t last_poll_ns_ = 0uLL;
        bool polled_ = false;
    };
}  // namespace light_ai::app
