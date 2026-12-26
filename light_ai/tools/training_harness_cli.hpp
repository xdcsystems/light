// SPDX-License-Identifier: MIT
// tools/training_harness_cli.hpp
// CLI option parsing for training_harness (shared with automated systemd unit flag verification tests).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "training_harness_lib.hpp"

namespace training
{
    struct TrainingCliArgs
    {
        std::string check_lesson_path;
        std::string promote_candidate_path;
        std::string expected_sha256;
        std::string slot_dir;
        std::string quarantine_slots_dir;
        std::string session_card_path;
        std::string emmc_backup_dir;
        bool allow_fresh_slots = false;
        std::string config_path;
        std::string input_bion;
        std::string base_card_path;
        std::string candidate_dir;
        std::string lesson_path;
        std::string mode_str;
        std::string base_sha256;
        std::string audit_path;
        std::string guard_shm;
        std::string telemetry_shm;
        bool has_base_crc32c = false;
        uint32_t base_crc32c = 0u;
        uint32_t target_ticks_override = 0u;
    };

    namespace cli_detail
    {
        inline bool consume_promote_path_option( const std::string_view arg,
                                                 const char* const val,
                                                 TrainingCliArgs& out )
        {
            if ( arg == "--promote" )
            {
                out.promote_candidate_path = val;
                return true;
            }
            if ( arg == "--slot-dir" )
            {
                out.slot_dir = val;
                return true;
            }
            if ( arg == "--quarantine-slots" )
            {
                out.quarantine_slots_dir = val;
                return true;
            }
            if ( arg == "--session-card" )
            {
                out.session_card_path = val;
                return true;
            }
            if ( arg == "--emmc-backup-dir" )
            {
                out.emmc_backup_dir = val;
                return true;
            }
            return false;
        }

        inline bool consume_session_path_option( const std::string_view arg,
                                                 const char* const val,
                                                 TrainingCliArgs& out )
        {
            if ( arg == "--check-lesson" )
            {
                out.check_lesson_path = val;
                return true;
            }
            if ( arg == "--config" )
            {
                out.config_path = val;
                return true;
            }
            if ( arg == "--input" )
            {
                out.input_bion = val;
                return true;
            }
            if ( arg == "--base-card" )
            {
                out.base_card_path = val;
                return true;
            }
            if ( arg == "--candidate-dir" )
            {
                out.candidate_dir = val;
                return true;
            }
            if ( arg == "--lesson" )
            {
                out.lesson_path = val;
                return true;
            }
            if ( arg == "--audit-log" )
            {
                out.audit_path = val;
                return true;
            }
            if ( arg == "--guard-shm" )
            {
                out.guard_shm = val;
                return true;
            }
            if ( arg == "--telemetry-shm" )
            {
                out.telemetry_shm = val;
                return true;
            }
            return false;
        }

        inline bool consume_cli_option( const int argc,
                                        const char* const* const argv,
                                        int& idx,
                                        TrainingCliArgs& out )
        {
            const std::string_view arg( argv[idx] );
            if ( arg == "--allow-fresh-slots" )
            {
                out.allow_fresh_slots = true;
                return true;
            }
            if ( ( idx + 1 ) >= argc )
            {
                return false;
            }
            const char* const val = argv[++idx];
            if ( consume_promote_path_option( arg, val, out ) || consume_session_path_option( arg, val, out ) )
            {
                return true;
            }
            if ( arg == "--expected-sha256" )
            {
                out.expected_sha256 = val;
                return true;
            }
            if ( arg == "--mode" )
            {
                out.mode_str = val;
                return true;
            }
            if ( arg == "--base-crc32c" )
            {
                out.has_base_crc32c = true;
                return parse_hex_u32_exact( val, out.base_crc32c );
            }
            if ( arg == "--base-sha256" )
            {
                out.base_sha256 = val;
                return true;
            }
            if ( arg == "--target-ticks" )
            {
                return parse_u32_strict( val, out.target_ticks_override ) && ( out.target_ticks_override != 0u );
            }
            return false;
        }

        inline bool has_only_promote_flags( const TrainingCliArgs& out ) noexcept
        {
            return out.check_lesson_path.empty() && out.config_path.empty() && out.input_bion.empty() &&
                   out.base_card_path.empty() && out.candidate_dir.empty() && out.lesson_path.empty() &&
                   out.mode_str.empty() && out.base_sha256.empty() && out.guard_shm.empty() &&
                   out.telemetry_shm.empty() && !out.has_base_crc32c && ( out.target_ticks_override == 0u ) &&
                   !out.expected_sha256.empty() && !out.slot_dir.empty();
        }

        inline bool has_no_promote_flags( const TrainingCliArgs& out ) noexcept
        {
            return out.promote_candidate_path.empty() && out.expected_sha256.empty() && out.slot_dir.empty() &&
                   out.quarantine_slots_dir.empty() && out.session_card_path.empty() && out.emmc_backup_dir.empty() &&
                   !out.allow_fresh_slots;
        }
    }  // namespace cli_detail

    inline bool parse_training_cli( const int argc, const char* const* const argv, TrainingCliArgs& out )
    {
        for ( int i = 1; i < argc; ++i )
        {
            if ( !cli_detail::consume_cli_option( argc, argv, i, out ) )
            {
                return false;
            }
        }
        if ( !out.check_lesson_path.empty() )
        {
            return cli_detail::has_no_promote_flags( out ) && out.config_path.empty() && out.input_bion.empty() &&
                   out.base_card_path.empty() && out.candidate_dir.empty() && out.lesson_path.empty() &&
                   out.mode_str.empty() && out.base_sha256.empty() && out.audit_path.empty() &&
                   out.guard_shm.empty() && out.telemetry_shm.empty() && !out.has_base_crc32c &&
                   ( out.target_ticks_override == 0u );
        }
        if ( !out.promote_candidate_path.empty() )
        {
            return cli_detail::has_only_promote_flags( out );
        }
        return cli_detail::has_no_promote_flags( out ) && !out.config_path.empty() && !out.input_bion.empty();
    }
}  // namespace training
