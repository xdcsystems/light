// SPDX-License-Identifier: MIT
// tools/training_harness_cli.hpp
// CLI option parsing for training_harness (shared with automated systemd unit flag verification tests).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "training_harness_io.hpp"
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
        bool measure_rss_a1 = false;
        bool measure_rss_b1d = false;
        std::string rss_profile_str;
        std::string trace_format_str;
        uint64_t trainable_synapses = 0uLL;
        std::string eval_cross_route_path;
        std::string readout_fc_config_path;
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

        inline bool consume_flag_option( const std::string_view arg, TrainingCliArgs& out ) noexcept
        {
            if ( arg == "--allow-fresh-slots" )
            {
                out.allow_fresh_slots = true;
                return true;
            }
            if ( arg == "--measure-rss-a1" )
            {
                out.measure_rss_a1 = true;
                return true;
            }
            if ( arg == "--measure-rss-b1d" )
            {
                out.measure_rss_b1d = true;
                return true;
            }
            return false;
        }

        inline bool consume_misc_value_option( const std::string_view arg,
                                               const char* const val,
                                               TrainingCliArgs& out )
        {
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

        inline constexpr uint64_t kMaxRssProbeTrainableSynapses = 21000000uLL;

        inline bool consume_rss_value_option( const std::string_view arg,
                                              const char* const val,
                                              TrainingCliArgs& out )
        {
            if ( arg == "--rss-profile" )
            {
                const std::string_view pval( val );
                if ( ( pval != "a1" ) && ( pval != "b1d" ) )
                {
                    return false;
                }
                if ( !out.rss_profile_str.empty() && ( std::string_view( out.rss_profile_str ) != pval ) )
                {
                    return false;
                }
                out.rss_profile_str = val;
                return true;
            }
            if ( arg == "--trace-format" )
            {
                const std::string_view tval( val );
                if ( ( tval != "none" ) && ( tval != "int16" ) && ( tval != "fp32" ) )
                {
                    return false;
                }
                out.trace_format_str = val;
                return true;
            }
            if ( arg == "--trainable-synapses" )
            {
                uint64_t parsed = 0uLL;
                if ( !parse_u64_strict( val, parsed ) || ( parsed == 0uLL ) ||
                     ( parsed > kMaxRssProbeTrainableSynapses ) )
                {
                    return false;
                }
                out.trainable_synapses = parsed;
                return true;
            }
            return false;
        }

        inline bool consume_cross_route_path_option( const std::string_view arg,
                                                     const char* const val,
                                                     TrainingCliArgs& out )
        {
            if ( arg == "--eval-cross-route" )
            {
                out.eval_cross_route_path = val;
                return true;
            }
            if ( arg == "--readout-fc-config" )
            {
                out.readout_fc_config_path = val;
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
            if ( consume_flag_option( arg, out ) )
            {
                return true;
            }
            if ( ( idx + 1 ) >= argc )
            {
                return false;
            }
            const char* const val = argv[++idx];
            return consume_promote_path_option( arg, val, out ) || consume_session_path_option( arg, val, out ) ||
                   consume_misc_value_option( arg, val, out ) || consume_rss_value_option( arg, val, out ) ||
                   consume_cross_route_path_option( arg, val, out );
        }

        inline bool has_no_cross_route_flags( const TrainingCliArgs& out ) noexcept
        {
            return out.eval_cross_route_path.empty() && out.readout_fc_config_path.empty();
        }

        inline bool has_no_promote_flags( const TrainingCliArgs& out ) noexcept
        {
            return out.promote_candidate_path.empty() && out.expected_sha256.empty() && out.slot_dir.empty() &&
                   out.quarantine_slots_dir.empty() && out.session_card_path.empty() && out.emmc_backup_dir.empty() &&
                   !out.allow_fresh_slots && has_no_cross_route_flags( out );
        }

        inline bool has_no_session_flags( const TrainingCliArgs& out ) noexcept
        {
            return out.config_path.empty() && out.input_bion.empty() && out.base_card_path.empty() &&
                   out.candidate_dir.empty() && out.lesson_path.empty() && out.mode_str.empty() &&
                   out.base_sha256.empty() && out.audit_path.empty() && out.guard_shm.empty() &&
                   out.telemetry_shm.empty() && !out.has_base_crc32c && ( out.target_ticks_override == 0u ) &&
                   has_no_cross_route_flags( out );
        }

        inline bool has_only_promote_flags( const TrainingCliArgs& out ) noexcept
        {
            return out.check_lesson_path.empty() && out.config_path.empty() && out.input_bion.empty() &&
                   out.base_card_path.empty() && out.candidate_dir.empty() && out.lesson_path.empty() &&
                   out.mode_str.empty() && out.base_sha256.empty() && out.guard_shm.empty() &&
                   out.telemetry_shm.empty() && !out.has_base_crc32c && ( out.target_ticks_override == 0u ) &&
                   !out.measure_rss_a1 && !out.measure_rss_b1d && out.rss_profile_str.empty() &&
                   out.trace_format_str.empty() && ( out.trainable_synapses == 0uLL ) &&
                   has_no_cross_route_flags( out ) && !out.expected_sha256.empty() && !out.slot_dir.empty();
        }

        // Both paths and not one flag of another mode; the RSS flags are ruled out before this check.
        inline bool has_only_cross_route_flags( const TrainingCliArgs& out )
        {
            TrainingCliArgs rest = out;
            rest.eval_cross_route_path.clear();
            rest.readout_fc_config_path.clear();
            return !out.eval_cross_route_path.empty() && !out.readout_fc_config_path.empty() && rest.check_lesson_path.empty() &&
                   has_no_promote_flags( rest ) && has_no_session_flags( rest );
        }

        inline bool validate_rss_cli_mode( TrainingCliArgs& out ) noexcept
        {
            if ( out.measure_rss_a1 && out.measure_rss_b1d )
            {
                return false;
            }
            if ( out.measure_rss_a1 && ( std::string_view( out.rss_profile_str ) == "b1d" ) )
            {
                return false;
            }
            if ( out.measure_rss_b1d && ( std::string_view( out.rss_profile_str ) == "a1" ) )
            {
                return false;
            }
            if ( std::string_view( out.rss_profile_str ) == "b1d" )
            {
                out.measure_rss_b1d = true;
            }
            if ( std::string_view( out.rss_profile_str ) == "a1" )
            {
                out.measure_rss_a1 = true;
            }
            return has_no_promote_flags( out ) && out.check_lesson_path.empty() && has_no_session_flags( out );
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
        if ( out.measure_rss_a1 || out.measure_rss_b1d || !out.rss_profile_str.empty() )
        {
            return cli_detail::validate_rss_cli_mode( out );
        }
        if ( !out.trace_format_str.empty() || ( out.trainable_synapses != 0uLL ) )
        {
            return false;
        }
        if ( !out.eval_cross_route_path.empty() )
        {
            return cli_detail::has_only_cross_route_flags( out );
        }
        if ( !out.check_lesson_path.empty() )
        {
            return cli_detail::has_no_promote_flags( out ) && cli_detail::has_no_session_flags( out );
        }
        if ( !out.promote_candidate_path.empty() )
        {
            return cli_detail::has_only_promote_flags( out );
        }
        return cli_detail::has_no_promote_flags( out ) && !out.config_path.empty() && !out.input_bion.empty();
    }
}  // namespace training
