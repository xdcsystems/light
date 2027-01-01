// SPDX-License-Identifier: MIT
// tools/training_cross_route_runner.hpp
// training_harness --eval-cross-route: read-only recall of one genome on the four cross-route lessons (full AV and one
// probe per modality). Slot map -> AV bridge -> Tier-0 network on CpuNeonFp64Backend -> cortical readout -> recall.
//
// Manifest (ASCII without spaces or '#', LF, at most 256 KiB, as a Lesson v1 text), records in this order:
//   X,version,1
//   X,genome,<path>                     .bion v15; its SHA-256 and CRC32C are H,base_sha256 and H,base_crc32c
//   X,slot_map,<path>,<sha256>          canonical text of lesson_v2_map.hpp
//   I,<v2_it|a1_aud|par_att>,<na>       stimulus current, one record per modality in this order
//   H,... R,... B,...                   as in Lesson v1, parsed by its own handlers
//   C,<clip_id>,<class_id>,<positive|contrastive>
//   D,<v2_it|a1_aud|par_att>,<64 hex>   SDR of the clip above: four words of 16 hex digits, word 0 (bits 0-63) first
//   E,<record_count>,<crc32c>           as in Lesson v1
// A relative path starts at the directory of the manifest.
//
// Readout gates (INI, every key once, decimals with at most 9 fraction digits):
//   [readout_fc] min_confidence, min_margin, max_consecutive_same, reject_on_self_voice (0|1)
// Activity of a neuron is its spike count over the response window, so min_margin is in spikes per neuron. A
// min_confidence below chance, 1 / num_classes, is refused.
//
// Invariants:
//   isolation   every route starts with reset() and an import of the same genome bytes; inside a route the network
//               state runs on from trial to trial, as in a lesson;
//   read-only   TrialMode::Eval keeps the DA gate and slow STDP shut; the SHA-256 over w_curr and w_late is compared
//               with the one of the first import after every import and after every route. No file is written, no
//               shared memory is opened;
//   offline     no robot is listening to itself: the self-voice and STN brake inputs of the readout are false;
//   memory      the trial loop works in buffers reserved before it;
//   outputs     the public functions leave their output parameters untouched unless they succeed.
#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iterator>
#include <locale>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "biocore/area_registry.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/bion_format.hpp"
#include "core/file_io.hpp"
#include "core/perf_clock.hpp"
#include "core/sha256.hpp"
#include "core/status.hpp"
#include "ini.h"
#include "teacher_exam.hpp"
#include "training/av_sdr_bridge.hpp"
#include "training/cross_route_eval.hpp"
#include "training/lesson_format.hpp"
#include "training/lesson_v2_map.hpp"
#include "training/readout_fc.hpp"
#include "training_harness_cli.hpp"
#include "training_harness_io.hpp"
#include "training_harness_lib.hpp"
#include "training_trial.hpp"

namespace training
{
    using light_ai::training::CrossRouteLessonBundle;
    using light_ai::training::CrossRouteSummary;
    using light_ai::training::ReadoutFcConfig;
    using light_ai::training::RouteRecallMetrics;
    using light_ai::training::Tier0RecallTrial;
    using light_ai::training::TwoClocksReport;

    inline constexpr uint32_t kCrossRouteManifestVersion = 1u;
    inline constexpr const char* kCrossRouteReportSchema = "cross_route_eval_v1";
    // The position is the value of AvSdrRouteMode.
    inline constexpr std::array<const char*, 4u> kCrossRouteNames = { "full_av", "audio_probe", "vision_probe", "spatial_probe" };

    struct CrossRouteManifest
    {
        std::string genome_path {};
        std::string slot_map_path {};
        std::string slot_map_sha256 {};
        AvSdrBridgeConfig bridge {};
        std::vector<AvSdrClip> clips {};
    };

    // Wall time of whole trials and the longest single step.
    struct CrossRouteLatency
    {
        double trial_p50_ms { 0.0 };
        double trial_p99_ms { 0.0 };
        double trial_max_ms { 0.0 };
        double step_max_ms { 0.0 };
    };

    struct CrossRouteReport
    {
        CrossRouteSummary summary {};
        std::array<CrossRouteLatency, kCrossRouteNames.size()> latency {};
        std::array<AvSdrBuildStats, kCrossRouteNames.size()> stats {};
        uint32_t num_classes { 0u };
        uint64_t genome_generation { 0u };
        std::string genome_sha256 {};
        std::string weights_sha256 {};  // the same before the run and after every route
    };

    enum class CrossRoutePhase : uint8_t
    {
        Loaded = 0u,   // the genome is imported, no step has run
        Finished = 1u  // the last trial is over, the weights are not yet checked
    };

    // Test seam, as TrialStepHook: a plain function pointer, null in production.
    using CrossRouteHookFn = void ( * )( biocore::CpuNeonFp64Backend& backend,
                                         AvSdrRouteMode mode,
                                         CrossRoutePhase phase,
                                         void* ctx ) noexcept;

    struct CrossRouteHook
    {
        CrossRouteHookFn fn { nullptr };
        void* ctx { nullptr };
    };

    namespace cross_route_detail
    {
        using Fields = std::array<std::string_view, 4u>;

        struct ManifestState
        {
            CrossRouteManifest manifest {};
            detail::LessonParseState lesson {};  // H, R, B and E records
            std::size_t preamble { 0u };         // X and I records read so far
        };

        inline constexpr std::size_t kPathRecords = 3u;
        inline constexpr std::size_t kPreambleRecords = kPathRecords + kLessonV2ModalityCount;

        inline Status parse_preamble_record( std::string_view line, ManifestState& st )
        {
            Fields fields {};
            const std::size_t index = st.preamble;
            st.preamble += 1u;
            if ( index >= kPathRecords )
            {
                const std::size_t modality = index - kPathRecords;
                const std::array<double*, kLessonV2ModalityCount> currents = {
                    &st.manifest.bridge.vision_current_na, &st.manifest.bridge.audio_current_na, &st.manifest.bridge.spatial_current_na
                };
                const bool ok = detail::split_csv_fields( line, fields, 3u ) && fields[0u] == "I" &&
                                fields[1u] == kLessonModalityCodes[modality] &&
                                detail::parse_strict_decimal_nonneg( fields[2u], *currents[modality] );
                return ok ? Status {} : make_status( Errc::Invalid, "manifest needs I records for v2_it, a1_aud, par_att" );
            }
            if ( index == 0u )
            {
                uint32_t version = 0u;
                const bool ok = detail::split_csv_fields( line, fields, 3u ) && fields[0u] == "X" && fields[1u] == "version" &&
                                detail::parse_strict_u32( fields[2u], version ) && version == kCrossRouteManifestVersion;
                return ok ? Status {} : make_status( Errc::Invalid, "manifest must start with X,version,1" );
            }
            if ( index == 1u )
            {
                if ( !detail::split_csv_fields( line, fields, 3u ) || fields[0u] != "X" || fields[1u] != "genome" || fields[2u].empty() )
                {
                    return make_status( Errc::Invalid, "manifest needs X,genome,<path> after the version" );
                }
                st.manifest.genome_path = fields[2u];
                return {};
            }
            if ( !detail::split_csv_fields( line, fields, 4u ) || fields[0u] != "X" || fields[1u] != "slot_map" || fields[2u].empty() ||
                 !is_valid_lower_sha256_hex( fields[3u] ) )
            {
                return make_status( Errc::Invalid, "manifest needs X,slot_map,<path>,<sha256> after the genome" );
            }
            st.manifest.slot_map_path = fields[2u];
            st.manifest.slot_map_sha256 = fields[3u];
            return {};
        }

        inline Status parse_clip_record( std::string_view line, ManifestState& st )
        {
            if ( st.lesson.section == detail::LessonSection::Readout || st.lesson.section == detail::LessonSection::Bias )
            {
                const Status classes_st = detail::finalize_readout_classes( st.lesson );
                if ( !classes_st.ok() )
                {
                    return classes_st;
                }
                st.lesson.section = detail::LessonSection::Trial;
            }
            if ( st.lesson.section != detail::LessonSection::Trial )
            {
                return make_status( Errc::Invalid, "C record out of section order" );
            }
            Fields fields {};
            AvSdrClip clip {};
            if ( !detail::split_csv_fields( line, fields, 4u ) || !detail::parse_strict_u32( fields[1u], clip.clip_id ) ||
                 !detail::parse_strict_u32( fields[2u], clip.class_id ) )
            {
                return make_status( Errc::Invalid, "malformed C record" );
            }
            if ( fields[3u] != "positive" && fields[3u] != "contrastive" )
            {
                return make_status( Errc::Invalid, "unknown C trial kind" );
            }
            clip.trial_kind = fields[3u] == "positive" ? AvSdrTrialKind::Positive : AvSdrTrialKind::ContrastiveNegative;
            st.manifest.clips.push_back( clip );
            return {};
        }

        inline bool parse_sdr_hex( std::string_view hex, light_ai::audio::SdrCode& out ) noexcept
        {
            constexpr std::size_t word_digits = 16u;
            if ( hex.size() != light_ai::audio::kSdrWords * word_digits || !std::all_of( hex.begin(), hex.end(), detail::is_lower_hex ) )
            {
                return false;
            }
            light_ai::audio::SdrCode code {};
            std::size_t active = 0u;
            for ( std::size_t w = 0u; w < code.bits.size(); ++w )
            {
                const char* const first = hex.data() + ( w * word_digits );
                const auto res = std::from_chars( first, first + word_digits, code.bits[w], 16 );
                if ( res.ec != std::errc {} )
                {
                    return false;
                }
                active += std::bitset<64u>( code.bits[w] ).count();
            }
            code.active_count = static_cast<uint16_t>( active );
            out = code;
            return true;
        }

        // A clip that lacks a modality passes here: build_cross_route_bundle() refuses it on the route of that modality.
        inline Status parse_sdr_record( std::string_view line, ManifestState& st ) noexcept
        {
            Fields fields {};
            if ( st.manifest.clips.empty() || !detail::split_csv_fields( line, fields, 3u ) )
            {
                return make_status( Errc::Invalid, "malformed D record or no clip before it" );
            }
            AvSdrClip& clip = st.manifest.clips.back();
            const std::array<std::pair<bool*, light_ai::audio::SdrCode*>, kLessonV2ModalityCount> targets = { {
                { &clip.has_vision, &clip.vision_sdr },
                { &clip.has_audio, &clip.audio_sdr },
                { &clip.has_spatial, &clip.spatial_sdr },
            } };
            for ( std::size_t m = 0u; m < targets.size(); ++m )
            {
                if ( fields[1u] != kLessonModalityCodes[m] )
                {
                    continue;
                }
                if ( *targets[m].first || !parse_sdr_hex( fields[2u], *targets[m].second ) )
                {
                    return make_status( Errc::Invalid, "D record repeated or not 64 lower hex digits" );
                }
                *targets[m].first = true;
                return {};
            }
            return make_status( Errc::Invalid, "unknown D modality code" );
        }

        // text[begin, end) is the line, without its LF.
        inline Status parse_manifest_line( std::string_view text, std::size_t begin, std::size_t end, ManifestState& st )
        {
            const std::string_view line = text.substr( begin, end - begin );
            if ( line.size() < 2u || line[1u] != ',' )
            {
                return make_status( Errc::Invalid, "empty or malformed manifest record" );
            }
            if ( line[0u] == 'E' )
            {
                return detail::handle_end_line( line, text, begin, end + 1u, st.lesson );
            }
            st.lesson.records_before_end += 1u;
            if ( st.preamble < kPreambleRecords )
            {
                return parse_preamble_record( line, st );
            }
            switch ( line[0u] )
            {
                case 'H':
                    return detail::handle_header_line( line, st.lesson );
                case 'R':
                    return detail::handle_readout_line( line, st.lesson );
                case 'B':
                    return detail::handle_bias_line( line, st.lesson );
                case 'C':
                    return parse_clip_record( line, st );
                case 'D':
                    return parse_sdr_record( line, st );
                default:
                    return make_status( Errc::Invalid, "unknown manifest record type" );
            }
        }
    }  // namespace cross_route_detail

    // Syntax, order, count and CRC of the records. Classes, currents, timing against the slot map and the modalities of
    // the clips are checked by build_cross_route_bundle().
    [[nodiscard]] inline Status parse_cross_route_manifest( std::string_view text, CrossRouteManifest& out )
    {
        const Status hygiene_st = detail::check_input_hygiene( text );
        if ( !hygiene_st.ok() )
        {
            return hygiene_st;
        }
        cross_route_detail::ManifestState st {};
        std::size_t begin = 0u;
        while ( begin < text.size() )
        {
            const std::size_t end = text.find( '\n', begin );  // found: the text ends with LF
            const Status line_st = cross_route_detail::parse_manifest_line( text, begin, end, st );
            if ( !line_st.ok() )
            {
                return line_st;
            }
            begin = end + 1u;
        }
        if ( st.lesson.section != detail::LessonSection::End )
        {
            return make_status( Errc::Invalid, "manifest has no E record" );
        }
        st.manifest.bridge.header = st.lesson.lesson.header;
        st.manifest.bridge.num_classes = st.lesson.lesson.num_classes;
        st.manifest.bridge.readout_groups = std::move( st.lesson.lesson.readout_groups );
        st.manifest.bridge.biases = std::move( st.lesson.lesson.biases );
        out = std::move( st.manifest );
        return {};
    }

    namespace cross_route_detail
    {
        inline constexpr std::array<std::string_view, 4u> kGateKeys = { "min_confidence", "min_margin", "max_consecutive_same",
                                                                        "reject_on_self_voice" };
        inline constexpr uint32_t kAllGateKeys = ( 1u << kGateKeys.size() ) - 1u;

        struct GateIniContext
        {
            ReadoutFcConfig gates {};
            uint32_t seen { 0u };  // bit i: kGateKeys[i]
            bool failed { false };
        };

        inline bool apply_gate_key( std::size_t key, std::string_view value, ReadoutFcConfig& gates ) noexcept
        {
            double decimal = 0.0;
            uint8_t flag = 0u;
            switch ( key )
            {
                case 0u:
                    if ( !detail::parse_strict_decimal_nonneg( value, decimal ) )
                    {
                        return false;
                    }
                    gates.min_confidence = static_cast<float>( decimal );
                    return true;
                case 1u:
                    if ( !detail::parse_strict_decimal_nonneg( value, decimal ) )
                    {
                        return false;
                    }
                    gates.min_margin = static_cast<float>( decimal );
                    return true;
                case 2u:
                    return detail::parse_strict_u32( value, gates.max_consecutive_same );
                case 3u:
                    if ( !parse_u8_bool( value, flag ) )
                    {
                        return false;
                    }
                    gates.reject_on_self_voice = flag != 0u;
                    return true;
                default:
                    return false;
            }
        }

        // inih calls it with a null name for a section line (INI_CALL_HANDLER_ON_NEW_SECTION).
        inline int gate_ini_handler( void* user, const char* section, const char* name, const char* value ) noexcept
        {
            auto& ctx = *static_cast<GateIniContext*>( user );
            const bool section_ok = std::string_view( section ) == "readout_fc";
            if ( section_ok && name == nullptr )
            {
                return 1;
            }
            if ( !section_ok || value == nullptr )
            {
                ctx.failed = true;
                return 0;
            }
            const auto* const keys_end = kGateKeys.data() + kGateKeys.size();
            const auto* const found = std::find( kGateKeys.data(), keys_end, std::string_view( name ) );
            const auto key = static_cast<std::size_t>( found - kGateKeys.data() );
            const uint32_t bit = 1u << key;  // an unknown key has the bit after the last one
            if ( ( ctx.seen & bit ) != 0u || !apply_gate_key( key, value, ctx.gates ) )
            {
                ctx.failed = true;
                return 0;
            }
            ctx.seen |= bit;
            return 1;
        }
    }  // namespace cross_route_detail

    // Fills the four gates of out_gates; its classes, groups and intent nodes keep their defaults.
    [[nodiscard]] inline Status parse_readout_fc_ini( std::string_view text, ReadoutFcConfig& out_gates )
    {
        if ( text.empty() || !is_pure_ascii( text ) )
        {
            return make_status( Errc::Invalid, "readout INI must be non-empty pure ASCII" );
        }
        cross_route_detail::GateIniContext ctx {};
        const std::string owned( text );
        const int rc = ini_parse_string( owned.c_str(), cross_route_detail::gate_ini_handler, &ctx );
        if ( rc != 0 || ctx.failed || ctx.seen != cross_route_detail::kAllGateKeys )
        {
            return make_status( Errc::Invalid, "readout INI syntax, key missing, unknown or repeated, or bad value" );
        }
        out_gates = std::move( ctx.gates );
        return {};
    }

    // The readout of the lesson under these gates. min_confidence is compared as the float that the readout uses: for
    // every class count from 2 to 8 the float nearest to 1 / num_classes is not below it.
    [[nodiscard]] inline Status build_cross_route_readout( const Lesson& lesson, const ReadoutFcConfig& gates, ReadoutFcConfig& out )
    {
        ReadoutFcConfig cfg {};
        const Status st = light_ai::training::build_readout_fc_from_lesson( lesson, gates, cfg );
        if ( !st.ok() )
        {
            return st;
        }
        if ( static_cast<double>( cfg.min_confidence ) < 1.0 / static_cast<double>( cfg.num_classes ) )
        {
            return make_status( Errc::Invalid, "min_confidence below 1 / num_classes" );
        }
        out = std::move( cfg );
        return {};
    }

    namespace cross_route_detail
    {
        // Everything that a route allocates, before its first trial.
        struct RouteBuffers
        {
            TrialScratchBuffers scratch {};
            std::vector<float> activity {};  // one row of kAreaRegistryT0CorticalCount per trial
            std::vector<Tier0RecallTrial> trials {};
            std::vector<double> trial_ms {};
        };

        inline std::string hash_weights( const biocore::CpuNeonFp64Backend& backend )
        {
            std::vector<double> weights {};
            snapshot_active_w_curr( backend, weights );
            const std::vector<double>& w_late = backend.w_late_view();
            weights.insert( weights.end(), w_late.begin(), w_late.end() );
            return core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( weights.data() ), weights.size() * sizeof( double ) );
        }

        // The first call fills reference, the later ones compare with it.
        inline Status check_weights( const biocore::CpuNeonFp64Backend& backend, std::string& reference )
        {
            std::string digest = hash_weights( backend );
            if ( reference.empty() )
            {
                reference = std::move( digest );
                return {};
            }
            return digest == reference ? Status {} : make_status( Errc::Failed, "weights changed in a read-only evaluation" );
        }

        // The full route must reach every readout neuron directly, as a lesson must. A probe route that does not is a
        // result, a recall of 0, and no error.
        inline Status check_wiring( const Lesson& lesson, AvSdrRouteMode mode, const biocore::CpuNeonFp64Backend& backend )
        {
            if ( mode != AvSdrRouteMode::FullAv )
            {
                return {};
            }
            std::vector<LessonEdge> edges {};
            extract_active_synapse_edges( backend, edges );
            return validate_lesson_readout_connectivity( lesson, edges );
        }

        inline Status load_route( const std::vector<uint8_t>& genome,
                                  const Lesson& lesson,
                                  AvSdrRouteMode mode,
                                  biocore::CpuNeonFp64Backend& backend,
                                  CrossRouteReport& report )
        {
            backend.reset();
            const std::string_view expected_sha( lesson.header.base_sha256.data(), kSha256HexLen );
            const Status load_st =
                exam_detail::validate_and_load_candidate( genome, expected_sha, backend, report.genome_sha256, report.genome_generation );
            if ( !load_st.ok() )
            {
                return load_st;
            }
            if ( !is_deterministic_production_backend( backend ) )
            {
                return make_status( Errc::Invalid, "genome is smaller than Tier-0 or stochastic" );
            }
            const Status lesson_st = detail::validate_lesson_for_backend( lesson, backend, kDefaultFastTickDtMs );
            return lesson_st.ok() ? check_wiring( lesson, mode, backend ) : lesson_st;
        }

        // One trial: the currents are prepared first, the clock runs around the step loop only. activity: one zeroed row.
        inline Status run_trial( biocore::CpuNeonFp64Backend& backend,
                                 const Lesson& lesson,
                                 const LessonTrial& trial,
                                 TrialScratchBuffers& scratch,
                                 float* activity,
                                 Tier0RecallTrial& out,
                                 double& step_max_ms )
        {
            const LessonPattern* const pattern = lesson.find_pattern( trial.pattern_id );
            if ( pattern == nullptr )
            {
                return make_status( Errc::Invalid, "trial references an unknown pattern" );
            }
            const Status prep_st = detail::prepare_trial_currents( lesson, *pattern, backend.active_neurons(), scratch );
            if ( !prep_st.ok() )
            {
                return prep_st;
            }
            TrialSessionConfig cfg {};
            cfg.mode = TrialMode::Eval;
            const biocore::SensorySpikeBatch stim_batch = detail::make_batch( scratch.stim_indices, scratch.stim_currents );
            const biocore::SensorySpikeBatch bias_batch = detail::make_batch( scratch.bias_indices, scratch.bias_currents );
            const double step_bio_sec = cfg.dt_ms * static_cast<double>( kFusedK ) * 1.0e-3;
            const detail::TrialStepContext ctx { lesson,         cfg,          stim_batch,
                                                 bias_batch,     trial.class_id, step_bio_sec,
                                                 mode_opens_da_gate( cfg.mode ), !pattern->currents.empty() };
            std::array<uint64_t, kMaxClasses> group_spikes {};
            TrialGovernorState governor {};
            TrialResult result {};
            const LessonHeader& header = lesson.header;
            const PerfClock::time_point start = PerfClock::now();
            for ( uint32_t t = 0u; t < header.trial_ticks; t += kFusedK )
            {
                double step_ms = 0.0;
                const Status step_st =
                    detail::execute_trial_step( backend, ctx, t / kFusedK, group_spikes, governor, result, nullptr, step_ms );
                if ( !step_st.ok() )
                {
                    return step_st;
                }
                if ( result.invariant_aborted )
                {
                    return make_status( Errc::Failed, "biocore invariant violated during a trial" );
                }
                step_max_ms = std::max( step_max_ms, step_ms );
                const bool in_response = t >= header.resp_begin && t < header.resp_end;
                for ( uint32_t n = 0u; in_response && n < biocore::kAreaRegistryT0CorticalCount; ++n )
                {
                    activity[n] += static_cast<float>( backend.last_step_neuron_spikes( n ) );
                }
            }
            out.wall_time_ms = ms_since( start );
            out.sim_time_ms = static_cast<double>( header.trial_ticks ) * cfg.dt_ms;
            out.expected_class = trial.class_id;
            out.t0_activity = activity;
            out.t0_count = biocore::kAreaRegistryT0CorticalCount;
            return {};
        }

        inline CrossRouteLatency measure_latency( const std::vector<Tier0RecallTrial>& trials,
                                                  double step_max_ms,
                                                  std::vector<double>& trial_ms )
        {
            trial_ms.clear();
            std::transform( trials.begin(), trials.end(), std::back_inserter( trial_ms ),
                            []( const Tier0RecallTrial& trial ) { return trial.wall_time_ms; } );
            std::sort( trial_ms.begin(), trial_ms.end() );
            const std::size_t last = trial_ms.size() - 1u;
            return CrossRouteLatency { trial_ms[( last * 50u ) / 100u], trial_ms[( last * 99u ) / 100u], trial_ms[last], step_max_ms };
        }

        // Runs the loaded network over the lesson. Only buffers may be changed on error.
        inline Status run_route( biocore::CpuNeonFp64Backend& backend,
                                 const Lesson& lesson,
                                 AvSdrRouteMode mode,
                                 const ReadoutFcConfig& readout,
                                 RouteBuffers& buffers,
                                 RouteRecallMetrics& out_metrics,
                                 CrossRouteLatency& out_latency )
        {
            detail::reserve_trial_scratch( lesson, buffers.scratch );
            buffers.activity.assign( lesson.trials.size() * biocore::kAreaRegistryT0CorticalCount, 0.0f );
            buffers.trials.assign( lesson.trials.size(), Tier0RecallTrial {} );
            double step_max_ms = 0.0;
            for ( std::size_t i = 0u; i < lesson.trials.size(); ++i )
            {
                float* const row = buffers.activity.data() + ( i * biocore::kAreaRegistryT0CorticalCount );
                const Status st = run_trial( backend, lesson, lesson.trials[i], buffers.scratch, row, buffers.trials[i], step_max_ms );
                if ( !st.ok() )
                {
                    return st;
                }
            }
            const Status recall_st = light_ai::training::evaluate_route_recall_from_t0( mode, readout, buffers.trials.data(),
                                                                                        buffers.trials.size(), out_metrics );
            if ( !recall_st.ok() )
            {
                return recall_st;
            }
            out_latency = measure_latency( buffers.trials, step_max_ms, buffers.trial_ms );
            return {};
        }
    }  // namespace cross_route_detail

    // Evaluates the genome on the lessons of build_cross_route_bundle(), full AV, audio, vision, spatial in this order.
    // Errc::Invalid: the inputs do not fit together. Errc::Failed: the simulation broke down or the weights changed.
    [[nodiscard]] inline Status run_cross_route_eval( const CrossRouteLessonBundle& lessons,
                                                      const ReadoutFcConfig& gates,
                                                      const std::vector<uint8_t>& genome,
                                                      CrossRouteReport& out,
                                                      const CrossRouteHook& hook = {} )
    {
        ReadoutFcConfig readout {};
        const Status readout_st = build_cross_route_readout( lessons.full_av, gates, readout );
        if ( !readout_st.ok() )
        {
            return readout_st;
        }
        const std::array<const Lesson*, kCrossRouteNames.size()> routes = { &lessons.full_av, &lessons.audio_probe,
                                                                            &lessons.vision_probe, &lessons.spatial_probe };
        CrossRouteReport report {};
        report.num_classes = readout.num_classes;
        report.stats = { lessons.full_stats, lessons.audio_stats, lessons.vision_stats, lessons.spatial_stats };
        std::array<RouteRecallMetrics, kCrossRouteNames.size()> metrics {};
        cross_route_detail::RouteBuffers buffers {};
        biocore::CpuNeonFp64Backend backend {};
        for ( std::size_t r = 0u; r < routes.size(); ++r )
        {
            const auto mode = static_cast<AvSdrRouteMode>( r );
            const Status load_st = cross_route_detail::load_route( genome, *routes[r], mode, backend, report );
            if ( !load_st.ok() )
            {
                return load_st;
            }
            if ( hook.fn != nullptr )
            {
                hook.fn( backend, mode, CrossRoutePhase::Loaded, hook.ctx );
            }
            const Status before_st = cross_route_detail::check_weights( backend, report.weights_sha256 );
            if ( !before_st.ok() )
            {
                return before_st;
            }
            const Status run_st =
                cross_route_detail::run_route( backend, *routes[r], mode, readout, buffers, metrics[r], report.latency[r] );
            if ( !run_st.ok() )
            {
                return run_st;
            }
            if ( hook.fn != nullptr )
            {
                hook.fn( backend, mode, CrossRoutePhase::Finished, hook.ctx );
            }
            const Status after_st = cross_route_detail::check_weights( backend, report.weights_sha256 );
            if ( !after_st.ok() )
            {
                return after_st;
            }
        }
        const Status summary_st =
            light_ai::training::summarize_cross_route_recall( metrics[0u], metrics[1u], metrics[2u], metrics[3u], report.summary );
        if ( !summary_st.ok() )
        {
            return summary_st;
        }
        out = std::move( report );
        return {};
    }

    namespace cross_route_detail
    {
        inline void write_clocks( std::ostream& os, const TwoClocksReport& clocks )
        {
            os << R"("sim_time_ms": )" << clocks.sim_time_ms << R"(, "wall_time_ms": )" << clocks.wall_time_ms << R"(, "time_scale": )"
               << clocks.time_scale;
        }

        inline void write_interval( std::ostream& os, const char* name, uint32_t hits, uint32_t total )
        {
            const WilsonCi95 ci = compute_wilson_ci95( hits, total );
            os << '"' << name << R"(": )" << ci.mean << ", \"" << name << R"(_ci95": [)" << ci.low << ", " << ci.high << "], ";
        }

        inline void write_route( std::ostream& os,
                                 const char* name,
                                 const RouteRecallMetrics& metrics,
                                 const AvSdrBuildStats& stats,
                                 const CrossRouteLatency& latency )
        {
            os << R"(    { "route": ")" << name << R"(", "trials": )" << metrics.total_trials << R"(, "contrastive": )"
               << stats.contrastive_trials << R"(, "answered": )" << metrics.answered_trials << R"(, "correct": )" << metrics.correct_trials
               << R"(, "incorrect": )" << metrics.incorrect_trials << R"(, "abstain": )" << metrics.abstain_trials
               << R"(, "tie_abstain": )" << metrics.tie_abstain_trials << R"(, "self_voice_suppressed": )"
               << metrics.self_voice_suppressed_trials << ",\n      ";
            write_interval( os, "accuracy_on_answered", metrics.correct_trials, metrics.answered_trials );
            write_interval( os, "recall", metrics.correct_trials, metrics.total_trials );
            os << R"("coverage": )" << metrics.coverage << ",\n      " << R"("bound_slots": )" << stats.bound_slot_hits
               << R"(, "unbound_slots": )" << stats.unbound_slot_skips << R"(, "max_consecutive_same": )"
               << metrics.telemetry.max_consecutive_same_seen << ",\n      ";
            write_clocks( os, metrics.clocks );
            os << R"(, "trial_p50_ms": )" << latency.trial_p50_ms << R"(, "trial_p99_ms": )" << latency.trial_p99_ms
               << R"(, "trial_max_ms": )" << latency.trial_max_ms << R"(, "step_max_ms": )" << latency.step_max_ms << " }";
        }
    }  // namespace cross_route_detail

    // JSON in the classic locale whatever the global one is. "recall" counts an abstention as a miss.
    [[nodiscard]] inline std::string format_cross_route_report_json( const CrossRouteReport& report )
    {
        const CrossRouteSummary& summary = report.summary;
        const std::array<const RouteRecallMetrics*, kCrossRouteNames.size()> routes = { &summary.full_av, &summary.audio_probe,
                                                                                        &summary.vision_probe, &summary.spatial_probe };
        std::ostringstream os {};
        os.imbue( std::locale::classic() );
        os << std::fixed << std::setprecision( 6 );
        os << "{\n" << R"(  "schema": ")" << kCrossRouteReportSchema << "\",\n";
        os << R"(  "genome_sha256": ")" << report.genome_sha256 << "\",\n";
        os << R"(  "genome_generation": )" << report.genome_generation << ",\n";
        os << R"(  "weights_sha256": ")" << report.weights_sha256 << "\",\n";
        os << R"(  "zero_weight_mutations": true)" << ",\n";
        os << R"(  "num_classes": )" << report.num_classes << ",\n";
        os << R"(  "routes": [)" << "\n";
        for ( std::size_t r = 0u; r < routes.size(); ++r )
        {
            cross_route_detail::write_route( os, kCrossRouteNames[r], *routes[r], report.stats[r], report.latency[r] );
            os << ( r + 1u < routes.size() ? ",\n" : "\n" );
        }
        os << "  ],\n" << R"(  "min_probe_accuracy": )" << summary.min_probe_accuracy << ",\n";
        os << R"(  "min_probe_coverage": )" << summary.min_probe_coverage << ",\n  ";
        cross_route_detail::write_clocks( os, summary.total_clocks );
        os << "\n}\n";
        return os.str();
    }

    namespace cross_route_detail
    {
        struct Inputs
        {
            CrossRouteLessonBundle lessons {};
            ReadoutFcConfig gates {};
            std::vector<uint8_t> genome {};
        };

        // An absolute path stays as it is.
        inline std::string resolve_path( const std::string& manifest_path, const std::string& path )
        {
            return ( std::filesystem::path( manifest_path ).parent_path() / path ).string();
        }

        inline Status load_lessons( const std::string& manifest_path, CrossRouteManifest& manifest, CrossRouteLessonBundle& lessons )
        {
            std::string text {};
            const Status read_st = read_lesson_file_secure( manifest_path, text );
            if ( !read_st.ok() )
            {
                return read_st;
            }
            const Status manifest_st = parse_cross_route_manifest( text, manifest );
            if ( !manifest_st.ok() )
            {
                return manifest_st;
            }
            std::string map_text {};
            const Status map_read_st = read_lesson_file_secure( resolve_path( manifest_path, manifest.slot_map_path ), map_text );
            if ( !map_read_st.ok() )
            {
                return map_read_st;
            }
            const std::string map_sha = core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( map_text.data() ), map_text.size() );
            if ( map_sha != manifest.slot_map_sha256 )
            {
                return make_status( Errc::Invalid, "slot map SHA-256 differs from the manifest" );
            }
            LessonV2SlotMap map {};
            const Status map_st = parse_lesson_v2_slot_map( map_text, map );
            if ( !map_st.ok() )
            {
                return map_st;
            }
            return light_ai::training::build_cross_route_bundle( manifest.bridge, map, manifest.clips.data(), manifest.clips.size(),
                                                                 lessons );
        }

        inline Status load_gates( const std::string& path, ReadoutFcConfig& gates )
        {
            std::vector<uint8_t> bytes {};
            const Status read_st = core::read_file_bytes( path, bytes, 1u, kMaxIniFileBytes );
            if ( !read_st.ok() )
            {
                return read_st;
            }
            return parse_readout_fc_ini( std::string_view( reinterpret_cast<const char*>( bytes.data() ), bytes.size() ), gates );
        }

        inline Status load_inputs( const TrainingCliArgs& cli, Inputs& out )
        {
            CrossRouteManifest manifest {};
            const Status lessons_st = load_lessons( cli.eval_cross_route_path, manifest, out.lessons );
            if ( !lessons_st.ok() )
            {
                return lessons_st;
            }
            const Status gates_st = load_gates( cli.readout_fc_config_path, out.gates );
            if ( !gates_st.ok() )
            {
                return gates_st;
            }
            const Status genome_st = core::read_file_bytes( resolve_path( cli.eval_cross_route_path, manifest.genome_path ), out.genome,
                                                            bion::kHeaderBytes, static_cast<std::size_t>( kMaxBionFileBytes ) );
            if ( !genome_st.ok() )
            {
                return genome_st;
            }
            const std::string_view sha( out.lessons.full_av.header.base_sha256.data(), kSha256HexLen );
            return verify_base_genome_lesson( out.genome, out.lessons.full_av, sha, false, 0u );
        }
    }  // namespace cross_route_detail

    // The report goes to os, one diagnostic line to err. Returns kTrialExitOk (0) or kTrialExitError (1).
    [[nodiscard]] inline int run_eval_cross_route( const TrainingCliArgs& cli, std::ostream& os, std::ostream& err )
    {
        cross_route_detail::Inputs inputs {};
        const Status load_st = cross_route_detail::load_inputs( cli, inputs );
        if ( !load_st.ok() )
        {
            err << "training_harness: cross-route input error: " << load_st << "\n";
            return kTrialExitError;
        }
        CrossRouteReport report {};
        const Status run_st = run_cross_route_eval( inputs.lessons, inputs.gates, inputs.genome, report );
        if ( !run_st.ok() )
        {
            err << "training_harness: cross-route run error: " << run_st << "\n";
            return kTrialExitError;
        }
        os << format_cross_route_report_json( report ) << std::flush;
        if ( !os )
        {
            err << "training_harness: cross-route report could not be written\n";
            return kTrialExitError;
        }
        return kTrialExitOk;
    }
}  // namespace training
