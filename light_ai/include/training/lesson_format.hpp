// SPDX-License-Identifier: MIT
// include/training/lesson_format.hpp
// Lesson v1 format definitions, pure I/O-free parser (std::from_chars; no
// parser exceptions, though vector growth may throw std::bad_alloc), and T3
// readout-to-stimulus connectivity validator (PR-TRAIN-00).
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/crc32c.hpp"
#include "core/status.hpp"

namespace training
{
    inline constexpr uint32_t kLessonFormatVersion = 1u;
    inline constexpr size_t kMaxLessonBytes = 256u * 1024u;
    inline constexpr size_t kMaxTrials = 1000u;
    inline constexpr size_t kMaxPatterns = kMaxTrials;
    inline constexpr uint32_t kMinClasses = 2u;
    inline constexpr uint32_t kMaxClasses = 8u;

    inline constexpr double kDaQ16Scale = 65536.0;
    inline constexpr double kMaxDaAbs = 0.25;
    inline constexpr uint32_t kMaxDaAbsQ16 = 16384u;
    inline constexpr double kMaxCurrentNa = 14.0;
    inline constexpr double kMaxBiasNaExclusive = 8.0;
    inline constexpr uint32_t kFusedK = 10u;
    inline constexpr uint32_t kMaxTrialTicks = 1000000u;
    inline constexpr uint32_t kMaxMarginSpikes = 10000u;
    inline constexpr uint32_t kValidNeuronLimit = 208u;

    inline constexpr size_t kSha256HexLen = 64u;
    inline constexpr size_t kCrc32cHexLen = 8u;
    inline constexpr size_t kHeaderKeyCount = 13u;

    struct LessonHeader
    {
        double da_abs() const noexcept { return static_cast<double>( da_abs_q16 ) / kDaQ16Scale; }

        uint32_t format = 0u;
        uint64_t lesson_seq = 0u;
        uint32_t phase = 0u;
        uint64_t base_generation = 0u;
        std::array<char, kSha256HexLen + 1u> base_sha256 {};
        uint32_t base_crc32c = 0u;
        std::array<char, kCrc32cHexLen + 1u> base_crc32c_hex {};
        uint64_t seed = 0u;
        uint32_t da_abs_q16 = 0u;
        uint32_t margin_spikes = 0u;
        uint32_t stim_ticks = 0u;
        uint32_t resp_begin = 0u;
        uint32_t resp_end = 0u;
        uint32_t trial_ticks = 0u;
    };

    struct LessonBias
    {
        uint32_t neuron = 0u;
        double bias_na = 0.0;
    };

    struct LessonCurrent
    {
        uint32_t neuron = 0u;
        double current_na = 0.0;
    };

    struct LessonPattern
    {
        uint32_t pattern_id = 0u;
        std::vector<LessonCurrent> currents {};
    };

    struct LessonTrial
    {
        uint32_t idx = 0u;
        uint32_t pattern_id = 0u;
        uint32_t class_id = 0u;
    };

    struct LessonEdge
    {
        uint32_t pre = 0u;
        uint32_t post = 0u;
    };

    struct Lesson
    {
        const LessonPattern* find_pattern( uint32_t pattern_id ) const noexcept
        {
            const auto it = std::find_if( patterns.begin(), patterns.end(), [pattern_id]( const LessonPattern& pat ) {
                return pat.pattern_id == pattern_id;
            } );
            if ( it == patterns.end() )
            {
                return nullptr;
            }
            return &( *it );
        }

        LessonHeader header {};
        uint32_t num_classes = 0u;
        std::array<std::vector<uint32_t>, kMaxClasses> readout_groups {};
        std::vector<LessonBias> biases {};
        std::vector<LessonPattern> patterns {};
        std::vector<LessonTrial> trials {};
        uint32_t record_count = 0u;
        uint32_t crc32c = 0u;
        std::array<char, kCrc32cHexLen + 1u> crc32c_hex {};
    };

    namespace detail
    {
        enum class LessonSection : uint8_t
        {
            Header = 0u,
            Readout = 1u,
            Bias = 2u,
            Pattern = 3u,
            Trial = 4u,
            End = 5u
        };

        struct LessonParseState
        {
            Lesson lesson {};
            LessonSection section = LessonSection::Header;
            size_t header_index = 0u;
            uint32_t records_before_end = 0u;
            std::array<uint8_t, kValidNeuronLimit> readout_mask {};
            std::array<uint8_t, kValidNeuronLimit> bias_mask {};
            std::array<uint8_t, kMaxClasses> class_used_in_trials {};
            std::vector<uint8_t> pattern_used_in_trials {};
        };

        inline constexpr std::array<std::string_view, kHeaderKeyCount> kHeaderKeys = {
            "format",          "lesson_seq", "phase",      "base_generation", "base_sha256",
            "base_crc32c",     "seed",       "da_abs_q16", "margin_spikes",   "stim_ticks",
            "resp_begin",      "resp_end",   "trial_ticks"
        };

        inline constexpr std::array<double, 10u> kPow10Div = {
            1.0,       10.0,       100.0,       1000.0,       10000.0,
            100000.0,  1000000.0,  10000000.0,  100000000.0,  1000000000.0
        };

        inline bool is_ascii_digit( char ch ) noexcept
        {
            return ch >= '0' && ch <= '9';
        }

        inline bool is_lower_hex( char ch ) noexcept
        {
            return is_ascii_digit( ch ) || ( ch >= 'a' && ch <= 'f' );
        }

        inline Status check_input_hygiene( std::string_view input ) noexcept
        {
            if ( input.empty() || input.size() > kMaxLessonBytes )
            {
                return make_status( Errc::Invalid, "lesson size out of bounds" );
            }
            if ( input.back() != '\n' )
            {
                return make_status( Errc::Invalid, "lesson missing trailing LF" );
            }
            for ( const char ch : input )
            {
                const auto byte = static_cast<unsigned char>( ch );
                const bool is_lf = ( byte == static_cast<unsigned char>( '\n' ) );
                const bool is_printable_no_space = ( byte >= 0x21u && byte <= 0x7Eu && ch != '#' );
                if ( !is_lf && !is_printable_no_space )
                {
                    return make_status( Errc::Invalid, "lesson contains forbidden character" );
                }
            }
            return {};
        }

        inline bool parse_strict_u64( std::string_view sv, uint64_t& out ) noexcept
        {
            if ( sv.empty() )
            {
                return false;
            }
            if ( sv.size() > 1u && sv.front() == '0' )
            {
                return false;
            }
            for ( const char ch : sv )
            {
                if ( !is_ascii_digit( ch ) )
                {
                    return false;
                }
            }
            uint64_t val = 0u;
            const auto res = std::from_chars( sv.data(), sv.data() + sv.size(), val, 10 );
            if ( res.ec != std::errc {} || res.ptr != sv.data() + sv.size() )
            {
                return false;
            }
            out = val;
            return true;
        }

        inline bool parse_strict_u32( std::string_view sv, uint32_t& out ) noexcept
        {
            uint64_t tmp = 0u;
            if ( !parse_strict_u64( sv, tmp ) || tmp > 0xFFFFFFFFuLL )
            {
                return false;
            }
            out = static_cast<uint32_t>( tmp );
            return true;
        }

        inline bool parse_strict_decimal_nonneg( std::string_view sv, double& out ) noexcept
        {
            if ( sv.empty() )
            {
                return false;
            }
            const size_t dot = sv.find( '.' );
            const std::string_view int_sv = ( dot == std::string_view::npos ) ? sv : sv.substr( 0u, dot );
            uint64_t int_part = 0u;
            if ( !parse_strict_u64( int_sv, int_part ) )
            {
                return false;
            }
            if ( dot == std::string_view::npos )
            {
                const double val = static_cast<double>( int_part );
                if ( !std::isfinite( val ) )
                {
                    return false;
                }
                out = val;
                return true;
            }
            const std::string_view frac_sv = sv.substr( dot + 1u );
            if ( frac_sv.empty() || frac_sv.size() >= kPow10Div.size() )
            {
                return false;
            }
            for ( const char ch : frac_sv )
            {
                if ( !is_ascii_digit( ch ) )
                {
                    return false;
                }
            }
            uint64_t frac_part = 0u;
            const auto res = std::from_chars( frac_sv.data(), frac_sv.data() + frac_sv.size(), frac_part, 10 );
            if ( res.ec != std::errc {} || res.ptr != frac_sv.data() + frac_sv.size() )
            {
                return false;
            }
            const double val = static_cast<double>( int_part ) +
                               ( static_cast<double>( frac_part ) / kPow10Div[frac_sv.size()] );
            if ( !std::isfinite( val ) )
            {
                return false;
            }
            out = val;
            return true;
        }

        template <size_t N>
        inline bool parse_strict_hex_str( std::string_view sv, std::array<char, N + 1u>& out ) noexcept
        {
            if ( sv.size() != N )
            {
                return false;
            }
            for ( size_t i = 0u; i < N; ++i )
            {
                if ( !is_lower_hex( sv[i] ) )
                {
                    return false;
                }
            }
            for ( size_t i = 0u; i < N; ++i )
            {
                out[i] = sv[i];
            }
            out[N] = '\0';
            return true;
        }

        inline bool parse_strict_hex_u32( std::string_view sv,
                                          uint32_t& out_val,
                                          std::array<char, kCrc32cHexLen + 1u>& out_str ) noexcept
        {
            if ( !parse_strict_hex_str<kCrc32cHexLen>( sv, out_str ) )
            {
                return false;
            }
            uint32_t val = 0u;
            const auto res = std::from_chars( sv.data(), sv.data() + sv.size(), val, 16 );
            if ( res.ec != std::errc {} || res.ptr != sv.data() + sv.size() )
            {
                return false;
            }
            out_val = val;
            return true;
        }

        inline bool split_csv_fields( std::string_view line, std::array<std::string_view, 4u>& fields, size_t expected ) noexcept
        {
            size_t pos = 0u;
            for ( size_t i = 0u; i < expected; ++i )
            {
                const size_t comma = line.find( ',', pos );
                if ( i + 1u < expected )
                {
                    if ( comma == std::string_view::npos )
                    {
                        return false;
                    }
                    fields[i] = line.substr( pos, comma - pos );
                    pos = comma + 1u;
                }
                else
                {
                    if ( comma != std::string_view::npos )
                    {
                        return false;
                    }
                    fields[i] = line.substr( pos );
                }
            }
            return true;
        }

        inline Status validate_header_timing( const LessonHeader& hdr ) noexcept
        {
            const bool multiples_ok = ( ( hdr.stim_ticks % kFusedK ) == 0u ) &&
                                      ( ( hdr.resp_begin % kFusedK ) == 0u ) &&
                                      ( ( hdr.resp_end % kFusedK ) == 0u ) &&
                                      ( ( hdr.trial_ticks % kFusedK ) == 0u );
            if ( !multiples_ok )
            {
                return make_status( Errc::Invalid, "timing boundaries must be multiples of fused_k" );
            }
            const bool caps_ok = ( hdr.stim_ticks >= kFusedK ) && ( hdr.stim_ticks <= kMaxTrialTicks ) &&
                                 ( hdr.resp_begin <= kMaxTrialTicks ) &&
                                 ( hdr.resp_end >= kFusedK ) && ( hdr.resp_end <= kMaxTrialTicks ) &&
                                 ( hdr.trial_ticks >= ( kFusedK * 2u ) ) && ( hdr.trial_ticks <= kMaxTrialTicks );
            if ( !caps_ok )
            {
                return make_status( Errc::Invalid, "timing field out of range" );
            }
            if ( hdr.resp_end <= hdr.resp_begin || hdr.stim_ticks > hdr.resp_end || hdr.trial_ticks < hdr.stim_ticks )
            {
                return make_status( Errc::Invalid, "timing window order invalid" );
            }
            if ( hdr.trial_ticks < hdr.resp_end || ( hdr.trial_ticks - hdr.resp_end ) < kFusedK )
            {
                return make_status( Errc::Invalid, "pause after reward must be >= fused_k" );
            }
            return {};
        }

        inline Status parse_u32_bounded( std::string_view val,
                                         uint32_t& out,
                                         uint32_t min_v,
                                         uint32_t max_v,
                                         const char* err ) noexcept
        {
            uint32_t tmp = 0u;
            if ( !parse_strict_u32( val, tmp ) || tmp < min_v || tmp > max_v )
            {
                return make_status( Errc::Invalid, err );
            }
            out = tmp;
            return {};
        }

        inline Status parse_u64_min( std::string_view val, uint64_t& out, uint64_t min_v, const char* err ) noexcept
        {
            uint64_t tmp = 0u;
            if ( !parse_strict_u64( val, tmp ) || tmp < min_v )
            {
                return make_status( Errc::Invalid, err );
            }
            out = tmp;
            return {};
        }

        inline Status parse_header_value_part1( size_t idx, std::string_view val, LessonHeader& hdr ) noexcept
        {
            switch ( idx )
            {
                case 0u:
                    return parse_u32_bounded( val, hdr.format, kLessonFormatVersion, kLessonFormatVersion,
                                              "invalid format version" );
                case 1u:
                    return parse_u64_min( val, hdr.lesson_seq, 1u, "invalid lesson_seq" );
                case 2u:
                    return parse_u32_bounded( val, hdr.phase, 1u, 2u, "invalid phase" );
                case 3u:
                    return parse_u64_min( val, hdr.base_generation, 0u, "invalid base_generation" );
                case 4u:
                    return parse_strict_hex_str<kSha256HexLen>( val, hdr.base_sha256 )
                               ? Status {}
                               : make_status( Errc::Invalid, "invalid base_sha256" );
                case 5u:
                    return parse_strict_hex_u32( val, hdr.base_crc32c, hdr.base_crc32c_hex )
                               ? Status {}
                               : make_status( Errc::Invalid, "invalid base_crc32c" );
                case 6u:
                    return parse_u64_min( val, hdr.seed, 0u, "invalid seed" );
                default:
                    return make_status( Errc::Invalid, "unexpected header index" );
            }
        }

        inline Status parse_header_value_part2( size_t idx, std::string_view val, LessonHeader& hdr ) noexcept
        {
            switch ( idx )
            {
                case 7u:
                    if ( !parse_strict_u32( val, hdr.da_abs_q16 ) || hdr.da_abs_q16 > kMaxDaAbsQ16 )
                    {
                        return make_status( Errc::Invalid, "invalid da_abs_q16" );
                    }
                    return {};
                case 8u:
                    if ( !parse_strict_u32( val, hdr.margin_spikes ) ||
                         hdr.margin_spikes < 1u || hdr.margin_spikes > kMaxMarginSpikes )
                    {
                        return make_status( Errc::Invalid, "invalid margin_spikes" );
                    }
                    return {};
                case 9u:
                    if ( !parse_strict_u32( val, hdr.stim_ticks ) )
                    {
                        return make_status( Errc::Invalid, "invalid stim_ticks" );
                    }
                    return {};
                case 10u:
                    if ( !parse_strict_u32( val, hdr.resp_begin ) )
                    {
                        return make_status( Errc::Invalid, "invalid resp_begin" );
                    }
                    return {};
                case 11u:
                    if ( !parse_strict_u32( val, hdr.resp_end ) )
                    {
                        return make_status( Errc::Invalid, "invalid resp_end" );
                    }
                    return {};
                case 12u:
                    if ( !parse_strict_u32( val, hdr.trial_ticks ) )
                    {
                        return make_status( Errc::Invalid, "invalid trial_ticks" );
                    }
                    return validate_header_timing( hdr );
                default:
                    return make_status( Errc::Invalid, "unexpected header index" );
            }
        }

        inline Status handle_header_line( std::string_view line, LessonParseState& st ) noexcept
        {
            if ( st.section != LessonSection::Header || st.header_index >= kHeaderKeyCount )
            {
                return make_status( Errc::Invalid, "unexpected H record" );
            }
            std::array<std::string_view, 4u> fields {};
            if ( !split_csv_fields( line, fields, 3u ) )
            {
                return make_status( Errc::Invalid, "malformed H record" );
            }
            if ( fields[1u] != kHeaderKeys[st.header_index] )
            {
                return make_status( Errc::Invalid, "unknown, duplicate, or out-of-order H key" );
            }
            const Status val_st = ( st.header_index < 7u )
                                      ? parse_header_value_part1( st.header_index, fields[2u], st.lesson.header )
                                      : parse_header_value_part2( st.header_index, fields[2u], st.lesson.header );
            if ( !val_st.ok() )
            {
                return val_st;
            }
            st.header_index += 1u;
            return {};
        }

        inline Status handle_readout_line( std::string_view line, LessonParseState& st )
        {
            if ( st.header_index != kHeaderKeyCount )
            {
                return make_status( Errc::Invalid, "incomplete header before R" );
            }
            if ( st.section != LessonSection::Header && st.section != LessonSection::Readout )
            {
                return make_status( Errc::Invalid, "R record out of section order" );
            }
            st.section = LessonSection::Readout;
            std::array<std::string_view, 4u> fields {};
            if ( !split_csv_fields( line, fields, 3u ) )
            {
                return make_status( Errc::Invalid, "malformed R record" );
            }
            uint32_t cls_id = 0u;
            uint32_t neuron = 0u;
            if ( !parse_strict_u32( fields[1u], cls_id ) || !parse_strict_u32( fields[2u], neuron ) )
            {
                return make_status( Errc::Invalid, "invalid R numeric field" );
            }
            if ( cls_id >= kMaxClasses || neuron >= kValidNeuronLimit )
            {
                return make_status( Errc::Invalid, "R class or neuron out of range" );
            }
            if ( st.readout_mask[neuron] != 0u )
            {
                return make_status( Errc::Invalid, "duplicate or overlapping readout neuron" );
            }
            st.readout_mask[neuron] = 1u;
            st.lesson.readout_groups[cls_id].push_back( neuron );
            return {};
        }

        inline Status handle_bias_line( std::string_view line, LessonParseState& st )
        {
            if ( st.section != LessonSection::Readout && st.section != LessonSection::Bias )
            {
                return make_status( Errc::Invalid, "B record out of section order" );
            }
            st.section = LessonSection::Bias;
            std::array<std::string_view, 4u> fields {};
            if ( !split_csv_fields( line, fields, 3u ) )
            {
                return make_status( Errc::Invalid, "malformed B record" );
            }
            uint32_t neuron = 0u;
            double bias_na = 0.0;
            if ( !parse_strict_u32( fields[1u], neuron ) || !parse_strict_decimal_nonneg( fields[2u], bias_na ) )
            {
                return make_status( Errc::Invalid, "invalid B field" );
            }
            if ( neuron >= kValidNeuronLimit || bias_na < 0.0 || bias_na >= kMaxBiasNaExclusive )
            {
                return make_status( Errc::Invalid, "B neuron or bias out of range" );
            }
            if ( st.bias_mask[neuron] != 0u )
            {
                return make_status( Errc::Invalid, "duplicate B neuron" );
            }
            st.bias_mask[neuron] = 1u;
            st.lesson.biases.push_back( LessonBias { neuron, bias_na } );
            return {};
        }

        inline Status append_pattern_current( uint32_t pat_id,
                                              uint32_t neuron,
                                              double current_na,
                                              LessonParseState& st )
        {
            auto it = std::find_if( st.lesson.patterns.begin(), st.lesson.patterns.end(),
                                    [pat_id]( const LessonPattern& pat ) { return pat.pattern_id == pat_id; } );
            if ( it == st.lesson.patterns.end() )
            {
                if ( st.lesson.patterns.size() >= kMaxPatterns )
                {
                    return make_status( Errc::Invalid, "pattern count exceeds 1000" );
                }
                st.lesson.patterns.push_back( LessonPattern { pat_id, {} } );
                st.pattern_used_in_trials.push_back( 0u );
                it = st.lesson.patterns.end() - 1;
            }
            const bool dup_neuron = std::any_of( it->currents.begin(), it->currents.end(),
                                                 [neuron]( const LessonCurrent& cur ) { return cur.neuron == neuron; } );
            if ( dup_neuron )
            {
                return make_status( Errc::Invalid, "duplicate neuron in P pattern" );
            }
            it->currents.push_back( LessonCurrent { neuron, current_na } );
            return {};
        }

        inline Status handle_pattern_line( std::string_view line, LessonParseState& st )
        {
            const bool section_ok = ( st.section == LessonSection::Readout ) ||
                                    ( st.section == LessonSection::Bias ) ||
                                    ( st.section == LessonSection::Pattern );
            if ( !section_ok )
            {
                return make_status( Errc::Invalid, "P record out of section order" );
            }
            st.section = LessonSection::Pattern;
            std::array<std::string_view, 4u> fields {};
            if ( !split_csv_fields( line, fields, 4u ) )
            {
                return make_status( Errc::Invalid, "malformed P record" );
            }
            uint32_t pat_id = 0u;
            uint32_t neuron = 0u;
            double current_na = 0.0;
            if ( !parse_strict_u32( fields[1u], pat_id ) ||
                 !parse_strict_u32( fields[2u], neuron ) ||
                 !parse_strict_decimal_nonneg( fields[3u], current_na ) )
            {
                return make_status( Errc::Invalid, "invalid P field" );
            }
            if ( neuron >= kValidNeuronLimit || st.readout_mask[neuron] != 0u )
            {
                return make_status( Errc::Invalid, "P neuron out of range or overlaps readout" );
            }
            if ( current_na <= 0.0 || current_na > kMaxCurrentNa )
            {
                return make_status( Errc::Invalid, "P current out of (0, 14] nA" );
            }
            return append_pattern_current( pat_id, neuron, current_na, st );
        }

        inline Status finalize_readout_classes( LessonParseState& st ) noexcept
        {
            uint32_t count = 0u;
            for ( uint32_t c = 0u; c < kMaxClasses; ++c )
            {
                if ( !st.lesson.readout_groups[c].empty() )
                {
                    if ( c != count )
                    {
                        return make_status( Errc::Invalid, "readout classes not contiguous from 0" );
                    }
                    count += 1u;
                }
            }
            if ( count < kMinClasses || count > kMaxClasses )
            {
                return make_status( Errc::Invalid, "class count out of [2, 8]" );
            }
            st.lesson.num_classes = count;
            return {};
        }

        inline Status handle_trial_line( std::string_view line, LessonParseState& st )
        {
            if ( st.section == LessonSection::Pattern )
            {
                const Status cls_st = finalize_readout_classes( st );
                if ( !cls_st.ok() )
                {
                    return cls_st;
                }
                st.section = LessonSection::Trial;
            }
            if ( st.section != LessonSection::Trial )
            {
                return make_status( Errc::Invalid, "T record out of section order" );
            }
            if ( st.lesson.trials.size() >= kMaxTrials )
            {
                return make_status( Errc::Invalid, "trial count exceeds 1000" );
            }
            std::array<std::string_view, 4u> fields {};
            if ( !split_csv_fields( line, fields, 4u ) )
            {
                return make_status( Errc::Invalid, "malformed T record" );
            }
            uint32_t idx = 0u;
            uint32_t pat_id = 0u;
            uint32_t cls_id = 0u;
            if ( !parse_strict_u32( fields[1u], idx ) ||
                 !parse_strict_u32( fields[2u], pat_id ) ||
                 !parse_strict_u32( fields[3u], cls_id ) )
            {
                return make_status( Errc::Invalid, "invalid T field" );
            }
            if ( idx != static_cast<uint32_t>( st.lesson.trials.size() ) )
            {
                return make_status( Errc::Invalid, "T trial idx not contiguous from 0" );
            }
            if ( cls_id >= st.lesson.num_classes )
            {
                return make_status( Errc::Invalid, "T references unknown class" );
            }
            const auto pat_it = std::find_if( st.lesson.patterns.begin(), st.lesson.patterns.end(),
                                              [pat_id]( const LessonPattern& pat ) { return pat.pattern_id == pat_id; } );
            if ( pat_it == st.lesson.patterns.end() )
            {
                return make_status( Errc::Invalid, "T references unknown pattern" );
            }
            const auto pat_idx = static_cast<size_t>( pat_it - st.lesson.patterns.begin() );
            st.pattern_used_in_trials[pat_idx] = 1u;
            st.class_used_in_trials[cls_id] = 1u;
            st.lesson.trials.push_back( LessonTrial { idx, pat_id, cls_id } );
            return {};
        }

        inline Status handle_end_line( std::string_view line,
                                       std::string_view full_input,
                                       size_t line_start,
                                       size_t next_pos,
                                       LessonParseState& st ) noexcept
        {
            if ( st.section != LessonSection::Trial || next_pos != full_input.size() )
            {
                return make_status( Errc::Invalid, "E record misplaced or followed by trailing data" );
            }
            std::array<std::string_view, 4u> fields {};
            if ( !split_csv_fields( line, fields, 3u ) )
            {
                return make_status( Errc::Invalid, "malformed E record" );
            }
            uint32_t rec_count = 0u;
            uint32_t crc_val = 0u;
            if ( !parse_strict_u32( fields[1u], rec_count ) ||
                 !parse_strict_hex_u32( fields[2u], crc_val, st.lesson.crc32c_hex ) )
            {
                return make_status( Errc::Invalid, "invalid E fields" );
            }
            if ( rec_count != st.records_before_end )
            {
                return make_status( Errc::Invalid, "E record_count mismatch" );
            }
            const uint32_t computed_crc = core::crc32c( full_input.data(), line_start );
            if ( computed_crc != crc_val )
            {
                return make_status( Errc::Invalid, "E crc32c mismatch" );
            }
            st.lesson.record_count = rec_count;
            st.lesson.crc32c = crc_val;
            st.section = LessonSection::End;
            return {};
        }

        inline Status validate_cross_record_consistency( const LessonParseState& st ) noexcept
        {
            if ( st.section != LessonSection::End || st.lesson.trials.empty() )
            {
                return make_status( Errc::Invalid, "incomplete lesson or missing E record" );
            }
            for ( uint32_t c = 0u; c < st.lesson.num_classes; ++c )
            {
                if ( st.class_used_in_trials[c] == 0u )
                {
                    return make_status( Errc::Invalid, "readout class unused in T trials" );
                }
            }
            for ( const uint8_t used : st.pattern_used_in_trials )
            {
                if ( used == 0u )
                {
                    return make_status( Errc::Invalid, "pattern in P unused in T trials" );
                }
            }
            return {};
        }

        inline Status dispatch_record_line( std::string_view line,
                                            std::string_view full_input,
                                            size_t line_start,
                                            size_t next_pos,
                                            LessonParseState& st )
        {
            if ( line.size() < 2u || line[1u] != ',' )
            {
                return make_status( Errc::Invalid, "empty or malformed record prefix" );
            }
            switch ( line[0u] )
            {
                case 'H':
                    st.records_before_end += 1u;
                    return handle_header_line( line, st );
                case 'R':
                    st.records_before_end += 1u;
                    return handle_readout_line( line, st );
                case 'B':
                    st.records_before_end += 1u;
                    return handle_bias_line( line, st );
                case 'P':
                    st.records_before_end += 1u;
                    return handle_pattern_line( line, st );
                case 'T':
                    st.records_before_end += 1u;
                    return handle_trial_line( line, st );
                case 'E':
                    return handle_end_line( line, full_input, line_start, next_pos, st );
                default:
                    return make_status( Errc::Invalid, "unknown record type" );
            }
        }
    }  // namespace detail

    // Pure I/O-free v1 lesson parser. Reports all format/validation errors via Status
    // without throwing parser exceptions (internal std::vector growth may still throw
    // std::bad_alloc on OOM). On any error or exception, `out` is left untouched.
    [[nodiscard]] inline Status parse_lesson_v1( std::string_view input, Lesson& out )
    {
        const Status hygiene_st = detail::check_input_hygiene( input );
        if ( !hygiene_st.ok() )
        {
            return hygiene_st;
        }
        detail::LessonParseState st {};
        size_t pos = 0u;
        while ( pos < input.size() )
        {
            const size_t lf = input.find( '\n', pos );
            if ( lf == std::string_view::npos )
            {
                return make_status( Errc::Invalid, "unterminated line" );
            }
            const std::string_view line = input.substr( pos, lf - pos );
            const size_t next_pos = lf + 1u;
            const Status line_st = detail::dispatch_record_line( line, input, pos, next_pos, st );
            if ( !line_st.ok() )
            {
                return line_st;
            }
            pos = next_pos;
        }
        const Status final_st = detail::validate_cross_record_consistency( st );
        if ( !final_st.ok() )
        {
            return final_st;
        }
        out = std::move( st.lesson );
        return {};
    }

    namespace detail
    {
        inline std::array<uint8_t, kValidNeuronLimit> collect_stimulus_mask( const Lesson& lesson ) noexcept
        {
            std::array<uint8_t, kValidNeuronLimit> stim_mask {};
            for ( const LessonPattern& pat : lesson.patterns )
            {
                for ( const LessonCurrent& cur : pat.currents )
                {
                    if ( cur.neuron < kValidNeuronLimit )
                    {
                        stim_mask[cur.neuron] = 1u;
                    }
                }
            }
            return stim_mask;
        }

        inline std::array<uint8_t, kValidNeuronLimit> collect_connected_mask(
            const std::array<uint8_t, kValidNeuronLimit>& stim_mask,
            const LessonEdge* edges,
            size_t edge_count ) noexcept
        {
            std::array<uint8_t, kValidNeuronLimit> has_input {};
            for ( size_t i = 0u; i < edge_count; ++i )
            {
                const uint32_t pre = edges[i].pre;
                const uint32_t post = edges[i].post;
                if ( pre < kValidNeuronLimit && post < kValidNeuronLimit && stim_mask[pre] != 0u )
                {
                    has_input[post] = 1u;
                }
            }
            return has_input;
        }
    }  // namespace detail

    // T3: Every readout neuron must have at least one direct incoming edge from a
    // stimulus neuron defined in P, checked against the supplied directed edge list.
    [[nodiscard]] inline Status validate_lesson_readout_connectivity( const Lesson& lesson,
                                                                      const LessonEdge* edges,
                                                                      size_t edge_count ) noexcept
    {
        if ( edge_count > 0u && edges == nullptr )
        {
            return make_status( Errc::Invalid, "null edges with non-zero edge_count" );
        }
        if ( lesson.num_classes < kMinClasses || lesson.num_classes > kMaxClasses )
        {
            return make_status( Errc::Invalid, "lesson has invalid num_classes" );
        }
        const std::array<uint8_t, kValidNeuronLimit> stim_mask = detail::collect_stimulus_mask( lesson );
        const std::array<uint8_t, kValidNeuronLimit> has_input =
            detail::collect_connected_mask( stim_mask, edges, edge_count );
        for ( uint32_t c = 0u; c < lesson.num_classes; ++c )
        {
            if ( lesson.readout_groups[c].empty() )
            {
                return make_status( Errc::Invalid, "empty readout group" );
            }
            for ( const uint32_t neuron : lesson.readout_groups[c] )
            {
                if ( neuron >= kValidNeuronLimit || has_input[neuron] == 0u )
                {
                    return make_status( Errc::Invalid, "readout neuron lacks direct stimulus input" );
                }
            }
        }
        return {};
    }

    [[nodiscard]] inline Status validate_lesson_readout_connectivity( const Lesson& lesson,
                                                                      const std::vector<LessonEdge>& edges ) noexcept
    {
        return validate_lesson_readout_connectivity( lesson, edges.data(), edges.size() );
    }
}  // namespace training
