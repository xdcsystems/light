// SPDX-License-Identifier: MIT
// include/training/av_sdr_bridge.hpp
// AV -> lesson bridge: turns multimodal SDR clips (V2_IT, A1_AUD, PAR_ATT) into a Lesson v1 through the Lesson v2
// slot map, and writes any valid Lesson as the canonical text that parse_lesson_v1() reads.
//
// One clip becomes one pattern and one trial: a set SDR bit is a slot id of its modality, the slot map names the
// neuron, the config gives the current. Within a trial the stimulus (cue) comes first, the response window next and
// the reward step at t == resp_end (reveal) last; enforce_predict_then_reveal keeps the cue out of the window.
// The single-modality routes build cross-route recall probes from the same clips.
//
// Invariants:
//   resolution  currents and biases have a step of 1e-9 nA, the finest one the Lesson v1 text can carry. The bridge
//               stores the double that the parser reads back, so a built lesson equals parse( format( lesson ) );
//   trial kind  Lesson v1 has no field for it: it only reaches AvSdrBuildStats;
//   outputs     every function leaves its output parameters untouched unless it succeeds.
// The frozen Lesson v1 and slot map headers are used as they stand.
#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "audio/voice_sdr_encoder.hpp"
#include "core/crc32c.hpp"
#include "core/status.hpp"
#include "training/lesson_format.hpp"
#include "training/lesson_v2_map.hpp"

namespace training
{
    enum class AvSdrRouteMode : uint8_t
    {
        FullAv = 0u,
        AudioOnlyProbe = 1u,
        VisionOnlyProbe = 2u,
        SpatialOnlyProbe = 3u
    };

    enum class AvSdrTrialKind : uint8_t
    {
        Positive = 0u,
        ContrastiveNegative = 1u
    };

    struct AvSdrClip
    {
        uint32_t clip_id { 0u };
        uint32_t class_id { 0u };
        AvSdrTrialKind trial_kind { AvSdrTrialKind::Positive };
        bool has_vision { false };
        bool has_audio { false };
        bool has_spatial { false };
        light_ai::audio::SdrCode vision_sdr {};
        light_ai::audio::SdrCode audio_sdr {};
        light_ai::audio::SdrCode spatial_sdr {};
    };

    struct AvSdrBridgeConfig
    {
        LessonHeader header {};
        uint32_t num_classes { kMinClasses };
        std::array<std::vector<uint32_t>, kMaxClasses> readout_groups {};
        std::vector<LessonBias> biases {};
        double vision_current_na { 10.0 };
        double audio_current_na { 10.0 };
        double spatial_current_na { 8.0 };
        AvSdrRouteMode route_mode { AvSdrRouteMode::FullAv };
        // false: active bits without a slot binding are skipped and counted; true: one such bit rejects the clip.
        bool require_all_active_bits_bound { false };
        // true: the response window may not open before the stimulus ends.
        bool enforce_predict_then_reveal { true };
    };

    // For one clip: its own contribution. For a lesson: the sum over its clips.
    struct AvSdrBuildStats
    {
        uint32_t total_trials { 0u };
        uint32_t positive_trials { 0u };
        uint32_t contrastive_trials { 0u };
        uint32_t unique_patterns { 0u };  // P patterns by pattern_id: one per clip, equal content is not merged
        uint32_t bound_slot_hits { 0u };
        uint32_t unbound_slot_skips { 0u };
        uint32_t resolved_vision_neurons { 0u };
        uint32_t resolved_audio_neurons { 0u };
        uint32_t resolved_spatial_neurons { 0u };
    };

    namespace detail
    {
        using LessonNeuronMask = std::array<uint8_t, kValidNeuronLimit>;

        // Inclusive range in steps of 1e-9 nA.
        struct NanoStepRange
        {
            int64_t min_steps { 0 };
            int64_t max_steps { 0 };
        };

        inline constexpr uint64_t kNanoStepsPerNa = 1000000000u;
        inline constexpr double kNanoStepScale = 1000000000.0;
        inline constexpr NanoStepRange kCurrentSteps { 1, static_cast<int64_t>( kMaxCurrentNa * kNanoStepScale ) };
        inline constexpr NanoStepRange kBiasSteps { 0, static_cast<int64_t>( kMaxBiasNaExclusive * kNanoStepScale ) - 1 };
        static_assert( kNanoStepScale == kPow10Div.back(), "the step must match the finest fraction of the parser" );
        static_assert( kMaxBiasNaExclusive <= kMaxCurrentNa, "is_na_in_range() bounds both by kMaxCurrentNa first" );

        // The value must be in range before and after rounding: 1e-10 rounds to 0, 7.9999999999 rounds to 8.
        inline bool is_na_in_range( double value_na, const NanoStepRange& range ) noexcept
        {
            if ( !std::isfinite( value_na ) || value_na < 0.0 || value_na > kMaxCurrentNa )
            {
                return false;
            }
            const int64_t steps = std::llround( value_na * kNanoStepScale );
            return steps >= range.min_steps && steps <= range.max_steps;
        }

        // Call with a value that passed is_na_in_range().
        inline uint64_t na_to_nano_steps( double value_na ) noexcept
        {
            return static_cast<uint64_t>( std::llround( value_na * kNanoStepScale ) );
        }

        // The double that parse_strict_decimal_nonneg() returns for the text of this value. Same precondition.
        inline double round_na_as_parsed( double value_na ) noexcept
        {
            const uint64_t steps = na_to_nano_steps( value_na );
            const uint64_t whole = steps / kNanoStepsPerNa;
            const uint64_t fraction = steps % kNanoStepsPerNa;
            return static_cast<double>( whole ) + ( static_cast<double>( fraction ) / kNanoStepScale );
        }

        inline Status check_v1_header( const LessonHeader& hdr ) noexcept
        {
            if ( hdr.format != kLessonFormatVersion || hdr.lesson_seq < 1u || hdr.phase < 1u || hdr.phase > 2u )
            {
                return make_status( Errc::Invalid, "invalid format, lesson_seq or phase" );
            }
            if ( hdr.da_abs_q16 > kMaxDaAbsQ16 || hdr.margin_spikes < 1u || hdr.margin_spikes > kMaxMarginSpikes )
            {
                return make_status( Errc::Invalid, "da_abs_q16 or margin_spikes out of range" );
            }
            std::array<char, kSha256HexLen + 1u> sha_hex {};
            if ( !parse_strict_hex_str<kSha256HexLen>( { hdr.base_sha256.data(), kSha256HexLen }, sha_hex ) ||
                 hdr.base_sha256.back() != '\0' )
            {
                return make_status( Errc::Invalid, "invalid base_sha256" );
            }
            std::array<char, kCrc32cHexLen + 1u> crc_hex {};
            uint32_t crc = 0u;
            if ( !parse_strict_hex_u32( { hdr.base_crc32c_hex.data(), kCrc32cHexLen }, crc, crc_hex ) ||
                 hdr.base_crc32c_hex.back() != '\0' || crc != hdr.base_crc32c )
            {
                return make_status( Errc::Invalid, "base_crc32c_hex invalid or not equal to base_crc32c" );
            }
            return validate_header_timing( hdr );
        }

        // Groups 0 .. num_classes - 1 in use, the rest empty. Every readout neuron must be free in taken and is added to it.
        inline Status claim_readout_neurons( uint32_t num_classes,
                                             const std::array<std::vector<uint32_t>, kMaxClasses>& groups,
                                             LessonNeuronMask& taken ) noexcept
        {
            if ( num_classes < kMinClasses || num_classes > kMaxClasses )
            {
                return make_status( Errc::Invalid, "class count out of [2, 8]" );
            }
            for ( uint32_t c = 0u; c < kMaxClasses; ++c )
            {
                if ( groups[c].empty() != ( c >= num_classes ) )
                {
                    return make_status( Errc::Invalid, "readout groups do not match num_classes" );
                }
                for ( const uint32_t neuron : groups[c] )
                {
                    if ( neuron >= kValidNeuronLimit || taken[neuron] != 0u )
                    {
                        return make_status( Errc::Invalid, "readout neuron out of range or already in use" );
                    }
                    taken[neuron] = 1u;
                }
            }
            return {};
        }

        inline Status check_v1_biases( const std::vector<LessonBias>& biases ) noexcept
        {
            LessonNeuronMask seen {};
            for ( const LessonBias& bias : biases )
            {
                if ( bias.neuron >= kValidNeuronLimit || seen[bias.neuron] != 0u || !is_na_in_range( bias.bias_na, kBiasSteps ) )
                {
                    return make_status( Errc::Invalid, "bias neuron repeated or out of range, or bias out of [0, 8) nA" );
                }
                seen[bias.neuron] = 1u;
            }
            return {};
        }

        inline Status check_v1_patterns( const Lesson& lesson, const LessonNeuronMask& readout ) noexcept
        {
            if ( lesson.patterns.empty() || lesson.patterns.size() > kMaxPatterns )
            {
                return make_status( Errc::Invalid, "pattern count out of range" );
            }
            for ( const LessonPattern& pattern : lesson.patterns )
            {
                // find_pattern() returns the first pattern with this id.
                if ( pattern.currents.empty() || lesson.find_pattern( pattern.pattern_id ) != &pattern )
                {
                    return make_status( Errc::Invalid, "empty pattern or repeated pattern_id" );
                }
                LessonNeuronMask taken = readout;
                for ( const LessonCurrent& current : pattern.currents )
                {
                    if ( current.neuron >= kValidNeuronLimit || taken[current.neuron] != 0u )
                    {
                        return make_status( Errc::Invalid, "pattern neuron out of range, repeated or a readout neuron" );
                    }
                    if ( !is_na_in_range( current.current_na, kCurrentSteps ) )
                    {
                        return make_status( Errc::Invalid, "pattern current out of (0, 14] nA" );
                    }
                    taken[current.neuron] = 1u;
                }
            }
            return {};
        }

        // Call after the class and pattern counts have been checked.
        inline Status check_v1_trials( const Lesson& lesson ) noexcept
        {
            if ( lesson.trials.empty() || lesson.trials.size() > kMaxTrials )
            {
                return make_status( Errc::Invalid, "trial count out of range" );
            }
            std::array<uint8_t, kMaxClasses> class_used {};
            std::array<uint8_t, kMaxPatterns> pattern_used {};
            for ( size_t i = 0u; i < lesson.trials.size(); ++i )
            {
                const LessonTrial& trial = lesson.trials[i];
                const LessonPattern* const pattern = lesson.find_pattern( trial.pattern_id );
                if ( trial.idx != i || trial.class_id >= lesson.num_classes || pattern == nullptr )
                {
                    return make_status( Errc::Invalid, "trial idx not contiguous, or unknown class or pattern" );
                }
                class_used[trial.class_id] = 1u;
                pattern_used[static_cast<size_t>( pattern - lesson.patterns.data() )] = 1u;
            }
            const auto is_used = []( uint8_t used ) { return used != 0u; };
            if ( !std::all_of( class_used.data(), class_used.data() + lesson.num_classes, is_used ) ||
                 !std::all_of( pattern_used.data(), pattern_used.data() + lesson.patterns.size(), is_used ) )
            {
                return make_status( Errc::Invalid, "class or pattern unused in the trials" );
            }
            return {};
        }

        // All the parser requires of a lesson except record_count and the CRC, which follow from the text.
        inline Status check_v1_lesson( const Lesson& lesson ) noexcept
        {
            const Status header_st = check_v1_header( lesson.header );
            if ( !header_st.ok() )
            {
                return header_st;
            }
            LessonNeuronMask readout {};
            const Status readout_st = claim_readout_neurons( lesson.num_classes, lesson.readout_groups, readout );
            if ( !readout_st.ok() )
            {
                return readout_st;
            }
            const Status bias_st = check_v1_biases( lesson.biases );
            if ( !bias_st.ok() )
            {
                return bias_st;
            }
            const Status pattern_st = check_v1_patterns( lesson, readout );
            if ( !pattern_st.ok() )
            {
                return pattern_st;
            }
            return check_v1_trials( lesson );
        }

        inline void append_number( std::string& text, uint64_t value )
        {
            std::array<char, 20u> digits {};
            const auto res = std::to_chars( digits.data(), digits.data() + digits.size(), value );
            text.append( digits.data(), static_cast<size_t>( res.ptr - digits.data() ) );
        }

        // Decimal nA without trailing zeros, and without the point when the fraction is 0.
        // Call with a value that passed is_na_in_range().
        inline void append_na( std::string& text, double value_na )
        {
            const uint64_t steps = na_to_nano_steps( value_na );
            append_number( text, steps / kNanoStepsPerNa );
            const uint64_t fraction = steps % kNanoStepsPerNa;
            if ( fraction == 0u )
            {
                return;
            }
            // 10^9 + fraction always has ten digits: a leading 1, then the fraction with its left zeros.
            std::array<char, 10u> digits {};
            std::to_chars( digits.data(), digits.data() + digits.size(), kNanoStepsPerNa + fraction );
            const std::string_view padded( digits.data() + 1u, digits.size() - 1u );
            text += '.';
            text += padded.substr( 0u, padded.find_last_not_of( '0' ) + 1u );
        }

        // "<tag>,<n>,<n>..." without the LF.
        inline void append_fields( std::string& text, char tag, std::initializer_list<uint64_t> numbers )
        {
            text += tag;
            for ( const uint64_t number : numbers )
            {
                text += ',';
                append_number( text, number );
            }
        }

        inline void append_header_text( std::string& text, size_t key_index, std::string_view value )
        {
            text += "H,";
            text += kHeaderKeys[key_index];
            text += ',';
            text += value;
            text += '\n';
        }

        inline void append_header_number( std::string& text, size_t key_index, uint64_t value )
        {
            std::string digits;
            append_number( digits, value );
            append_header_text( text, key_index, digits );
        }

        // The indices are those of kHeaderKeys.
        inline void append_v1_header( std::string& text, const LessonHeader& hdr )
        {
            append_header_number( text, 0u, hdr.format );
            append_header_number( text, 1u, hdr.lesson_seq );
            append_header_number( text, 2u, hdr.phase );
            append_header_number( text, 3u, hdr.base_generation );
            append_header_text( text, 4u, { hdr.base_sha256.data(), kSha256HexLen } );
            append_header_text( text, 5u, { hdr.base_crc32c_hex.data(), kCrc32cHexLen } );
            append_header_number( text, 6u, hdr.seed );
            append_header_number( text, 7u, hdr.da_abs_q16 );
            append_header_number( text, 8u, hdr.margin_spikes );
            append_header_number( text, 9u, hdr.stim_ticks );
            append_header_number( text, 10u, hdr.resp_begin );
            append_header_number( text, 11u, hdr.resp_end );
            append_header_number( text, 12u, hdr.trial_ticks );
        }

        // Every record before E: the bytes that the lesson CRC covers.
        inline void append_v1_body( std::string& text, const Lesson& lesson )
        {
            append_v1_header( text, lesson.header );
            for ( uint32_t c = 0u; c < lesson.num_classes; ++c )
            {
                for ( const uint32_t neuron : lesson.readout_groups[c] )
                {
                    append_fields( text, 'R', { c, neuron } );
                    text += '\n';
                }
            }
            for ( const LessonBias& bias : lesson.biases )
            {
                append_fields( text, 'B', { bias.neuron } );
                text += ',';
                append_na( text, bias.bias_na );
                text += '\n';
            }
            for ( const LessonPattern& pattern : lesson.patterns )
            {
                for ( const LessonCurrent& current : pattern.currents )
                {
                    append_fields( text, 'P', { pattern.pattern_id, current.neuron } );
                    text += ',';
                    append_na( text, current.current_na );
                    text += '\n';
                }
            }
            for ( const LessonTrial& trial : lesson.trials )
            {
                append_fields( text, 'T', { trial.idx, trial.pattern_id, trial.class_id } );
                text += '\n';
            }
        }

        inline std::array<char, kCrc32cHexLen + 1u> crc_to_hex( uint32_t crc ) noexcept
        {
            std::array<char, kCrc32cHexLen> digits {};
            const auto res = std::to_chars( digits.data(), digits.data() + digits.size(), crc, 16 );
            const auto len = static_cast<size_t>( res.ptr - digits.data() );
            std::array<char, kCrc32cHexLen + 1u> hex {};
            std::fill_n( hex.data(), kCrc32cHexLen - len, '0' );
            std::copy_n( digits.data(), len, hex.data() + ( kCrc32cHexLen - len ) );
            return hex;
        }

        struct RenderedLesson
        {
            std::string text {};
            uint32_t record_count { 0u };
            uint32_t crc32c { 0u };
            std::array<char, kCrc32cHexLen + 1u> crc32c_hex {};
        };

        // Validates the lesson and renders its whole text.
        inline Status render_v1_lesson( const Lesson& lesson, RenderedLesson& out )
        {
            const Status st = check_v1_lesson( lesson );
            if ( !st.ok() )
            {
                return st;
            }
            RenderedLesson rendered {};
            append_v1_body( rendered.text, lesson );
            rendered.record_count = static_cast<uint32_t>( std::count( rendered.text.begin(), rendered.text.end(), '\n' ) );
            rendered.crc32c = core::crc32c( rendered.text.data(), rendered.text.size() );
            rendered.crc32c_hex = crc_to_hex( rendered.crc32c );
            append_fields( rendered.text, 'E', { rendered.record_count } );
            rendered.text += ',';
            rendered.text.append( rendered.crc32c_hex.data(), kCrc32cHexLen );
            rendered.text += '\n';
            if ( rendered.text.size() > kMaxLessonBytes )
            {
                return make_status( Errc::Invalid, "lesson text exceeds kMaxLessonBytes" );
            }
            out = std::move( rendered );
            return {};
        }
    }  // namespace detail

    // Writes the canonical Lesson v1 text. Accepts exactly the lessons that the parser could have produced, up to the
    // 1e-9 nA rounding. The record_count and crc32c fields of the lesson are not read: the text defines them.
    [[nodiscard]] inline Status format_lesson_v1( const Lesson& lesson, std::string& out_text )
    {
        detail::RenderedLesson rendered {};
        const Status st = detail::render_v1_lesson( lesson, rendered );
        if ( !st.ok() )
        {
            return st;
        }
        out_text = std::move( rendered.text );
        return {};
    }

    // Everything the bridge needs from its config and slot map, before any clip is looked at. Heap-free.
    [[nodiscard]] inline Status validate_av_sdr_bridge_config( const AvSdrBridgeConfig& cfg, const LessonV2SlotMap& map ) noexcept
    {
        const Status map_st = validate_lesson_v2_slot_map( map );
        if ( !map_st.ok() )
        {
            return map_st;
        }
        const Status header_st = detail::check_v1_header( cfg.header );
        if ( !header_st.ok() )
        {
            return header_st;
        }
        if ( cfg.enforce_predict_then_reveal && cfg.header.resp_begin < cfg.header.stim_ticks )
        {
            return make_status( Errc::Invalid, "response window opens before the stimulus ends" );
        }
        detail::LessonNeuronMask taken {};
        for ( uint32_t i = 0u; i < map.count(); ++i )
        {
            taken[map.entries[i].neuron_id] = 1u;
        }
        const Status readout_st = detail::claim_readout_neurons( cfg.num_classes, cfg.readout_groups, taken );
        if ( !readout_st.ok() )
        {
            return readout_st;
        }
        const Status bias_st = detail::check_v1_biases( cfg.biases );
        if ( !bias_st.ok() )
        {
            return bias_st;
        }
        const std::array<double, kLessonV2ModalityCount> currents = { cfg.vision_current_na, cfg.audio_current_na,
                                                                      cfg.spatial_current_na };
        const bool currents_ok = std::all_of( currents.begin(), currents.end(), []( double current_na ) {
            return detail::is_na_in_range( current_na, detail::kCurrentSteps );
        } );
        if ( !currents_ok )
        {
            return make_status( Errc::Invalid, "modality current out of (0, 14] nA" );
        }
        if ( cfg.route_mode > AvSdrRouteMode::SpatialOnlyProbe )
        {
            return make_status( Errc::Invalid, "unknown route mode" );
        }
        return {};
    }

    namespace detail
    {
        // One modality of a clip together with its config.
        struct AvSdrSource
        {
            const light_ai::audio::SdrCode* code { nullptr };
            double current_na { 0.0 };
            LessonSlotModality modality { LessonSlotModality::AudioA1 };
            bool present { false };
        };

        inline bool is_sdr_consistent( const light_ai::audio::SdrCode& code ) noexcept
        {
            size_t active = 0u;
            for ( const uint64_t word : code.bits )
            {
                active += std::bitset<64u>( word ).count();
            }
            return active == code.active_count;  // at most kSdrDim by construction of bits
        }

        inline bool is_bit_set( const light_ai::audio::SdrCode& code, uint32_t bit ) noexcept
        {
            return ( ( code.bits[bit / 64u] >> ( bit % 64u ) ) & 1u ) != 0u;
        }

        inline bool is_routed( AvSdrRouteMode mode, LessonSlotModality modality ) noexcept
        {
            switch ( mode )
            {
                case AvSdrRouteMode::FullAv:
                    return true;
                case AvSdrRouteMode::AudioOnlyProbe:
                    return modality == LessonSlotModality::AudioA1;
                case AvSdrRouteMode::VisionOnlyProbe:
                    return modality == LessonSlotModality::VisionV2It;
                case AvSdrRouteMode::SpatialOnlyProbe:
                    return modality == LessonSlotModality::SpatialParAtt;
            }
            return false;
        }

        // Appends the bound neurons of one modality; out_resolved receives their number.
        inline Status project_source( const AvSdrSource& source,
                                      const LessonV2SlotMap& map,
                                      bool require_bound,
                                      std::vector<LessonCurrent>& currents,
                                      uint32_t& out_resolved )
        {
            const double current_na = round_na_as_parsed( source.current_na );
            uint32_t resolved = 0u;
            for ( uint32_t bit = 0u; bit < light_ai::audio::kSdrDim; ++bit )
            {
                if ( !is_bit_set( *source.code, bit ) )
                {
                    continue;
                }
                uint32_t neuron = 0u;
                const bool bound = map.resolve_neuron( source.modality, bit, neuron );
                if ( !bound && require_bound )
                {
                    return make_status( Errc::Invalid, "active SDR bit has no slot binding" );
                }
                if ( bound )
                {
                    currents.push_back( LessonCurrent { neuron, current_na } );
                    resolved += 1u;
                }
            }
            out_resolved = resolved;
            return {};
        }

        // Call with a config and map that pass validate_av_sdr_bridge_config(): it keeps every bound neuron below
        // kValidNeuronLimit, unique and out of the readout groups. Adds the clip to stats; on error both outputs
        // may be partly written, so they must be temporaries.
        inline Status project_valid_clip( const AvSdrClip& clip,
                                          const LessonV2SlotMap& map,
                                          const AvSdrBridgeConfig& cfg,
                                          LessonPattern& pattern,
                                          AvSdrBuildStats& stats )
        {
            if ( clip.trial_kind > AvSdrTrialKind::ContrastiveNegative )
            {
                return make_status( Errc::Invalid, "unknown trial kind" );
            }
            const std::array<AvSdrSource, kLessonV2ModalityCount> sources = { {
                { &clip.vision_sdr, cfg.vision_current_na, LessonSlotModality::VisionV2It, clip.has_vision },
                { &clip.audio_sdr, cfg.audio_current_na, LessonSlotModality::AudioA1, clip.has_audio },
                { &clip.spatial_sdr, cfg.spatial_current_na, LessonSlotModality::SpatialParAtt, clip.has_spatial },
            } };
            std::array<uint32_t, kLessonV2ModalityCount> resolved {};
            for ( size_t m = 0u; m < sources.size(); ++m )
            {
                const AvSdrSource& source = sources[m];
                const bool routed = is_routed( cfg.route_mode, source.modality );
                if ( !source.present && routed && cfg.route_mode != AvSdrRouteMode::FullAv )
                {
                    return make_status( Errc::Invalid, "clip lacks the modality of the probe route" );
                }
                // A present code is checked even when the route leaves it out: the clip is damaged either way.
                if ( source.present && !is_sdr_consistent( *source.code ) )
                {
                    return make_status( Errc::Invalid, "SDR active_count differs from its bits" );
                }
                if ( !source.present || !routed )
                {
                    continue;
                }
                const Status st = project_source( source, map, cfg.require_all_active_bits_bound, pattern.currents, resolved[m] );
                if ( !st.ok() )
                {
                    return st;
                }
                stats.unbound_slot_skips += source.code->active_count - resolved[m];
            }
            if ( pattern.currents.empty() )
            {
                return make_status( Errc::Invalid, "clip activates no bound neuron" );
            }
            std::sort( pattern.currents.begin(), pattern.currents.end(),
                       []( const LessonCurrent& a, const LessonCurrent& b ) { return a.neuron < b.neuron; } );
            const bool positive = clip.trial_kind == AvSdrTrialKind::Positive;
            stats.total_trials += 1u;
            stats.positive_trials += positive ? 1u : 0u;
            stats.contrastive_trials += positive ? 0u : 1u;
            stats.unique_patterns += 1u;
            stats.bound_slot_hits += static_cast<uint32_t>( pattern.currents.size() );
            stats.resolved_vision_neurons += resolved[0u];
            stats.resolved_audio_neurons += resolved[1u];
            stats.resolved_spatial_neurons += resolved[2u];
            return {};
        }
    }  // namespace detail

    // Projects one clip into the pattern pattern_id, currents in ascending neuron order. Validates the config and the
    // map as well; clip.class_id belongs to the trial and is not read. out_delta receives the counters of this clip.
    [[nodiscard]] inline Status project_av_sdr_clip( const AvSdrClip& clip,
                                                     const LessonV2SlotMap& map,
                                                     const AvSdrBridgeConfig& cfg,
                                                     uint32_t pattern_id,
                                                     LessonPattern& out_pattern,
                                                     AvSdrBuildStats* const out_delta = nullptr )
    {
        const Status cfg_st = validate_av_sdr_bridge_config( cfg, map );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        LessonPattern pattern { pattern_id, {} };
        AvSdrBuildStats delta {};
        const Status st = detail::project_valid_clip( clip, map, cfg, pattern, delta );
        if ( !st.ok() )
        {
            return st;
        }
        out_pattern = std::move( pattern );
        if ( out_delta != nullptr )
        {
            *out_delta = delta;
        }
        return {};
    }

    // Clip i becomes pattern i and trial i; every class needs a clip. out_lesson equals what parse_lesson_v1() reads
    // from format_lesson_v1( out_lesson ), the record count and the CRC included.
    [[nodiscard]] inline Status build_av_sdr_lesson( const AvSdrBridgeConfig& cfg,
                                                     const LessonV2SlotMap& map,
                                                     const AvSdrClip* const clips,
                                                     size_t clip_count,
                                                     Lesson& out_lesson,
                                                     AvSdrBuildStats* const out_stats = nullptr )
    {
        const Status cfg_st = validate_av_sdr_bridge_config( cfg, map );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        if ( clips == nullptr || clip_count < cfg.num_classes || clip_count > kMaxTrials )
        {
            return make_status( Errc::Invalid, "clip count out of [num_classes, kMaxTrials]" );
        }
        Lesson lesson {};
        lesson.header = cfg.header;
        lesson.num_classes = cfg.num_classes;
        lesson.readout_groups = cfg.readout_groups;
        lesson.biases = cfg.biases;
        for ( LessonBias& bias : lesson.biases )
        {
            bias.bias_na = detail::round_na_as_parsed( bias.bias_na );
        }
        AvSdrBuildStats stats {};
        for ( uint32_t i = 0u; i < clip_count; ++i )
        {
            lesson.patterns.push_back( LessonPattern { i, {} } );
            const Status st = detail::project_valid_clip( clips[i], map, cfg, lesson.patterns.back(), stats );
            if ( !st.ok() )
            {
                return st;
            }
            lesson.trials.push_back( LessonTrial { i, i, clips[i].class_id } );
        }
        // Rejects an unknown class_id, a class without trials and a text over kMaxLessonBytes.
        detail::RenderedLesson rendered {};
        const Status render_st = detail::render_v1_lesson( lesson, rendered );
        if ( !render_st.ok() )
        {
            return render_st;
        }
        lesson.record_count = rendered.record_count;
        lesson.crc32c = rendered.crc32c;
        lesson.crc32c_hex = rendered.crc32c_hex;
        const Status disjoint_st = validate_lesson_v2_readout_disjoint( map, lesson );
        if ( !disjoint_st.ok() )
        {
            return disjoint_st;
        }
        out_lesson = std::move( lesson );
        if ( out_stats != nullptr )
        {
            *out_stats = stats;
        }
        return {};
    }

    [[nodiscard]] inline Status build_av_sdr_lesson( const AvSdrBridgeConfig& cfg,
                                                     const LessonV2SlotMap& map,
                                                     const std::vector<AvSdrClip>& clips,
                                                     Lesson& out_lesson,
                                                     AvSdrBuildStats* const out_stats = nullptr )
    {
        return build_av_sdr_lesson( cfg, map, clips.data(), clips.size(), out_lesson, out_stats );
    }
}  // namespace training
