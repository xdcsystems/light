// SPDX-License-Identifier: MIT
// include/training/lesson_v2_map.hpp
// Lesson v2 slot map: a versioned table (modality, slot) -> Tier-0 cortical neuron over the V2_IT, A1_AUD and
// PAR_ATT slices of the AreaRegistry, with a seeded builder, a canonical text form and fail-closed validation.
//
// Canonical text (ASCII, LF only, trailing LF, no '#', no leading zeros):
//   H,version,2
//   H,seed,<u64>
//   M,<v2_it|a1_aud|par_att>,<slot_id>,<neuron_id>     1 .. kLessonV2MaxSlots records, any order
//   E,<record_count>,<crc32c>                          records before E; CRC32C of the bytes before E, 8 lower hex digits
//
// Invariants:
//   order      the parser keeps the file order in entries[] and the formatter writes entries[] as they stand, so
//              format( parse( text ) ) == text for every accepted text, and map.crc32c is the CRC of that text;
//   seed       records how the table was built; explicit bindings are accepted without replaying the builder;
//   outputs    every function leaves its output parameters untouched unless it succeeds.
// The Lesson v1 format and its parser (lesson_format.hpp) are not affected.
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/bio_freeze_guards.hpp"
#include "core/crc32c.hpp"
#include "core/status.hpp"
#include "training/lesson_format.hpp"

namespace training
{
    inline constexpr uint32_t kLessonV2MapVersion = 2u;
    inline constexpr uint32_t kLessonV2MaxSlots = 52u;
    inline constexpr uint32_t kLessonV2MaxSliceNeurons = 20u;
    inline constexpr size_t kLessonV2ModalityCount = 3u;

    enum class LessonSlotModality : uint8_t
    {
        VisionV2It = 0u,
        AudioA1 = 1u,
        SpatialParAtt = 2u
    };

    // Half-open range of Tier-0 neuron ids.
    struct LessonModalitySlice
    {
        constexpr uint32_t size() const noexcept { return end - begin; }

        uint32_t begin { 0u };
        uint32_t end { 0u };
    };

    // Indexed by LessonSlotModality; must match V2_IT, A1_AUD and PAR_ATT of biocore::make_profile_a1_specs().
    inline constexpr std::array<LessonModalitySlice, kLessonV2ModalityCount> kLessonModalitySlices = { {
        { 24u, 44u },
        { 44u, 60u },
        { 92u, 108u },
    } };
    inline constexpr std::array<std::string_view, kLessonV2ModalityCount> kLessonModalityCodes = { "v2_it", "a1_aud", "par_att" };

    static_assert( kLessonModalitySlices[0u].size() + kLessonModalitySlices[1u].size() + kLessonModalitySlices[2u].size() ==
                   kLessonV2MaxSlots );
    static_assert( kLessonModalitySlices[0u].size() == kLessonV2MaxSliceNeurons );
    static_assert( kLessonModalitySlices[1u].size() <= kLessonV2MaxSliceNeurons );
    static_assert( kLessonModalitySlices[2u].size() <= kLessonV2MaxSliceNeurons );
    static_assert( kLessonModalitySlices[0u].end <= kLessonModalitySlices[1u].begin );
    static_assert( kLessonModalitySlices[1u].end <= kLessonModalitySlices[2u].begin );
    static_assert( kLessonModalitySlices[2u].end <= kValidNeuronLimit );

    // Size of the longest canonical text: every field at its widest accepted value.
    inline constexpr size_t kLessonV2MaxTextBytes =
        std::string_view( "H,version,2\nH,seed,18446744073709551615\n" ).size() +
        ( kLessonV2MaxSlots * std::string_view( "M,par_att,4095,107\n" ).size() ) + std::string_view( "E,54,ffffffff\n" ).size();
    static_assert( core::kMaxSpeechTags <= 10000u, "a slot id has at most 4 digits" );
    static_assert( kLessonV2MaxTextBytes <= kMaxLessonBytes );

    struct LessonSlotBinding
    {
        uint32_t slot_id { 0u };
        uint32_t neuron_id { 0u };
        LessonSlotModality modality { LessonSlotModality::AudioA1 };
    };

    namespace detail
    {
        inline bool is_binding_in_range( const LessonSlotBinding& binding ) noexcept
        {
            const auto index = static_cast<size_t>( binding.modality );
            if ( index >= kLessonModalitySlices.size() || binding.slot_id >= core::kMaxSpeechTags )
            {
                return false;
            }
            const LessonModalitySlice& slice = kLessonModalitySlices[index];
            return binding.neuron_id >= slice.begin && binding.neuron_id < slice.end;
        }
    }  // namespace detail

    struct LessonV2SlotMap
    {
        // Lookup without heap or CRC work: load the map through build / parse / validate first. A miss, a map of
        // another version or a binding outside its slice returns false and leaves out_neuron untouched.
        [[nodiscard]] bool resolve_neuron( LessonSlotModality modality, uint32_t slot_id, uint32_t& out_neuron ) const noexcept
        {
            if ( version != kLessonV2MapVersion )
            {
                return false;
            }
            const auto* const last = entries.data() + std::min( entry_count, kLessonV2MaxSlots );
            const auto* const hit = std::find_if( entries.data(), last, [modality, slot_id]( const LessonSlotBinding& binding ) {
                return binding.modality == modality && binding.slot_id == slot_id;
            } );
            if ( hit == last || !detail::is_binding_in_range( *hit ) )
            {
                return false;
            }
            out_neuron = hit->neuron_id;
            return true;
        }

        [[nodiscard]] uint32_t count() const noexcept { return entry_count; }

        uint32_t version { 0u };
        uint64_t seed { 0u };
        uint32_t entry_count { 0u };
        uint32_t crc32c { 0u };
        std::array<LessonSlotBinding, kLessonV2MaxSlots> entries {};
    };

    namespace detail
    {
        // Same step as splitmix64_next of tools/training_trial.hpp, which include/ must not depend on.
        inline uint64_t lesson_v2_splitmix64_next( uint64_t& state ) noexcept
        {
            state += 0x9E3779B97F4A7C15uLL;
            uint64_t z = state;
            z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
            z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
            return z ^ ( z >> 31u );
        }

        // Appends slots 0 .. count - 1 of one modality, bound to a descending Fisher-Yates shuffle of its slice.
        inline void append_shuffled_slice( size_t modality_index, uint32_t count, uint64_t& state, LessonV2SlotMap& map ) noexcept
        {
            const LessonModalitySlice& slice = kLessonModalitySlices[modality_index];
            std::array<uint32_t, kLessonV2MaxSliceNeurons> pool {};
            std::iota( pool.begin(), pool.begin() + slice.size(), slice.begin );
            for ( uint32_t i = slice.size() - 1u; i > 0u; --i )
            {
                const auto j = static_cast<uint32_t>( lesson_v2_splitmix64_next( state ) % ( static_cast<uint64_t>( i ) + 1u ) );
                std::swap( pool[i], pool[j] );
            }
            for ( uint32_t slot = 0u; slot < count; ++slot )
            {
                map.entries[map.entry_count] = LessonSlotBinding { slot, pool[slot], static_cast<LessonSlotModality>( modality_index ) };
                map.entry_count += 1u;
            }
        }

        // Checks one binding against its slice and against the prior_count bindings already in the table.
        inline Status check_binding( const LessonV2SlotMap& map, uint32_t prior_count, const LessonSlotBinding& binding ) noexcept
        {
            if ( prior_count >= kLessonV2MaxSlots )
            {
                return make_status( Errc::Invalid, "slot map has too many bindings" );
            }
            if ( !is_binding_in_range( binding ) )
            {
                return make_status( Errc::Invalid, "slot map binding outside its modality slice or slot limit" );
            }
            const bool duplicate =
                std::any_of( map.entries.data(), map.entries.data() + prior_count, [&binding]( const LessonSlotBinding& prior ) {
                    const bool same_slot = prior.modality == binding.modality && prior.slot_id == binding.slot_id;
                    return same_slot || prior.neuron_id == binding.neuron_id;
                } );
            if ( duplicate )
            {
                return make_status( Errc::Invalid, "duplicate slot or neuron in slot map" );
            }
            return {};
        }

        // Everything validate_lesson_v2_slot_map() requires except the CRC.
        inline Status check_slot_map_structure( const LessonV2SlotMap& map ) noexcept
        {
            if ( map.version != kLessonV2MapVersion )
            {
                return make_status( Errc::Invalid, "invalid slot map version" );
            }
            if ( map.entry_count == 0u || map.entry_count > kLessonV2MaxSlots )
            {
                return make_status( Errc::Invalid, "slot map binding count out of range" );
            }
            for ( uint32_t i = 0u; i < map.entry_count; ++i )
            {
                const Status st = check_binding( map, i, map.entries[i] );
                if ( !st.ok() )
                {
                    return st;
                }
            }
            return {};
        }

        // Canonical text under construction. The appends do not check the capacity: kLessonV2MaxTextBytes covers
        // every map that passes check_slot_map_structure(), and only such maps are rendered.
        struct SlotMapText
        {
            std::string_view view() const noexcept { return { bytes.data(), len }; }

            std::array<char, kLessonV2MaxTextBytes> bytes {};
            size_t len { 0u };
        };

        inline void append_text( SlotMapText& text, std::string_view piece ) noexcept
        {
            std::copy( piece.begin(), piece.end(), text.bytes.data() + text.len );
            text.len += piece.size();
        }

        inline void append_decimal( SlotMapText& text, uint64_t value ) noexcept
        {
            std::array<char, 20u> digits {};
            const auto res = std::to_chars( digits.data(), digits.data() + digits.size(), value );
            append_text( text, { digits.data(), static_cast<size_t>( res.ptr - digits.data() ) } );
        }

        inline void append_hex8( SlotMapText& text, uint32_t value ) noexcept
        {
            std::array<char, kCrc32cHexLen> digits {};
            const auto res = std::to_chars( digits.data(), digits.data() + digits.size(), value, 16 );
            const std::string_view hex( digits.data(), static_cast<size_t>( res.ptr - digits.data() ) );
            append_text( text, std::string_view( "00000000" ).substr( hex.size() ) );
            append_text( text, hex );
        }

        // Every record before E: the bytes that crc32c covers.
        inline void render_slot_map_prefix( const LessonV2SlotMap& map, SlotMapText& text ) noexcept
        {
            append_text( text, "H,version," );
            append_decimal( text, map.version );
            append_text( text, "\nH,seed," );
            append_decimal( text, map.seed );
            append_text( text, "\n" );
            for ( uint32_t i = 0u; i < map.entry_count; ++i )
            {
                const LessonSlotBinding& binding = map.entries[i];
                append_text( text, "M," );
                append_text( text, kLessonModalityCodes[static_cast<size_t>( binding.modality )] );
                append_text( text, "," );
                append_decimal( text, binding.slot_id );
                append_text( text, "," );
                append_decimal( text, binding.neuron_id );
                append_text( text, "\n" );
            }
        }

        inline uint32_t slot_map_record_count( const LessonV2SlotMap& map ) noexcept
        {
            return 2u + map.entry_count;
        }

        // Validates the map and leaves its rendered prefix in text.
        inline Status validate_and_render_prefix( const LessonV2SlotMap& map, SlotMapText& text ) noexcept
        {
            const Status st = check_slot_map_structure( map );
            if ( !st.ok() )
            {
                return st;
            }
            render_slot_map_prefix( map, text );
            if ( core::crc32c( text.bytes.data(), text.len ) != map.crc32c )
            {
                return make_status( Errc::Invalid, "slot map crc32c mismatch" );
            }
            return {};
        }
    }  // namespace detail

    // Fills the table from a seed, bit-identical on every platform: one SplitMix64 state runs through V2_IT, A1_AUD,
    // PAR_ATT in this order; a modality with count 0 draws nothing. Fails when a count exceeds its slice or all are 0.
    [[nodiscard]] inline Status build_lesson_v2_slot_map( uint64_t seed,
                                                          uint32_t v2_it_count,
                                                          uint32_t a1_aud_count,
                                                          uint32_t par_att_count,
                                                          LessonV2SlotMap& out ) noexcept
    {
        const std::array<uint32_t, kLessonV2ModalityCount> counts = { v2_it_count, a1_aud_count, par_att_count };
        for ( size_t m = 0u; m < counts.size(); ++m )
        {
            if ( counts[m] > kLessonModalitySlices[m].size() )
            {
                return make_status( Errc::Invalid, "slot count exceeds its modality slice" );
            }
        }
        if ( v2_it_count + a1_aud_count + par_att_count == 0u )
        {
            return make_status( Errc::Invalid, "slot map needs at least one binding" );
        }
        LessonV2SlotMap map {};
        map.version = kLessonV2MapVersion;
        map.seed = seed;
        uint64_t state = seed;
        for ( size_t m = 0u; m < counts.size(); ++m )
        {
            if ( counts[m] > 0u )
            {
                detail::append_shuffled_slice( m, counts[m], state, map );
            }
        }
        detail::SlotMapText text {};
        detail::render_slot_map_prefix( map, text );
        map.crc32c = core::crc32c( text.bytes.data(), text.len );
        out = map;
        return {};
    }

    // Version, binding count, slices, slot limit, duplicates and the CRC of the canonical text.
    [[nodiscard]] inline Status validate_lesson_v2_slot_map( const LessonV2SlotMap& map ) noexcept
    {
        detail::SlotMapText text {};
        return detail::validate_and_render_prefix( map, text );
    }

    // Heap-free formatter: writes the canonical text of a valid map to out_text[0, out_len).
    [[nodiscard]] inline Status format_lesson_v2_slot_map_to_buf( const LessonV2SlotMap& map,
                                                                  std::array<char, kLessonV2MaxTextBytes>& out_text,
                                                                  size_t& out_len ) noexcept
    {
        detail::SlotMapText text {};
        const Status st = detail::validate_and_render_prefix( map, text );
        if ( !st.ok() )
        {
            return st;
        }
        detail::append_text( text, "E," );
        detail::append_decimal( text, detail::slot_map_record_count( map ) );
        detail::append_text( text, "," );
        detail::append_hex8( text, map.crc32c );
        detail::append_text( text, "\n" );
        out_text = text.bytes;
        out_len = text.len;
        return {};
    }

    // Offline convenience over format_lesson_v2_slot_map_to_buf(); the string may allocate.
    [[nodiscard]] inline Status format_lesson_v2_slot_map( const LessonV2SlotMap& map, std::string& out_text )
    {
        std::array<char, kLessonV2MaxTextBytes> buf {};
        size_t len = 0u;
        const Status st = format_lesson_v2_slot_map_to_buf( map, buf, len );
        if ( !st.ok() )
        {
            return st;
        }
        out_text.assign( buf.data(), len );
        return {};
    }

    namespace detail
    {
        struct SlotMapParseState
        {
            LessonV2SlotMap map {};
            uint32_t records { 0u };  // records before E
            bool ended { false };
        };

        inline Status parse_slot_map_version( std::string_view line, LessonV2SlotMap& map ) noexcept
        {
            std::array<std::string_view, 4u> fields {};
            if ( !split_csv_fields( line, fields, 3u ) || fields[0u] != "H" || fields[1u] != "version" )
            {
                return make_status( Errc::Invalid, "slot map must start with H,version" );
            }
            return parse_u32_bounded( fields[2u], map.version, kLessonV2MapVersion, kLessonV2MapVersion, "invalid slot map version" );
        }

        inline Status parse_slot_map_seed( std::string_view line, LessonV2SlotMap& map ) noexcept
        {
            std::array<std::string_view, 4u> fields {};
            if ( !split_csv_fields( line, fields, 3u ) || fields[0u] != "H" || fields[1u] != "seed" )
            {
                return make_status( Errc::Invalid, "slot map needs H,seed after H,version" );
            }
            return parse_u64_min( fields[2u], map.seed, 0u, "invalid slot map seed" );
        }

        inline Status parse_slot_map_binding( std::string_view line, LessonV2SlotMap& map ) noexcept
        {
            std::array<std::string_view, 4u> fields {};
            if ( !split_csv_fields( line, fields, 4u ) || fields[0u] != "M" )
            {
                return make_status( Errc::Invalid, "malformed M record" );
            }
            const auto* const codes_end = kLessonModalityCodes.data() + kLessonModalityCodes.size();
            const auto* const code = std::find( kLessonModalityCodes.data(), codes_end, fields[1u] );
            if ( code == codes_end )
            {
                return make_status( Errc::Invalid, "unknown M modality code" );
            }
            LessonSlotBinding binding {};
            binding.modality = static_cast<LessonSlotModality>( code - kLessonModalityCodes.data() );
            if ( !parse_strict_u32( fields[2u], binding.slot_id ) || !parse_strict_u32( fields[3u], binding.neuron_id ) )
            {
                return make_status( Errc::Invalid, "invalid M numeric field" );
            }
            const Status st = check_binding( map, map.entry_count, binding );
            if ( !st.ok() )
            {
                return st;
            }
            map.entries[map.entry_count] = binding;
            map.entry_count += 1u;
            return {};
        }

        // prefix: the input before this E record.
        inline Status parse_slot_map_end( std::string_view line, std::string_view prefix, SlotMapParseState& st ) noexcept
        {
            std::array<std::string_view, 4u> fields {};
            std::array<char, kCrc32cHexLen + 1u> crc_hex {};
            uint32_t record_count = 0u;
            uint32_t crc = 0u;
            if ( !split_csv_fields( line, fields, 3u ) || !parse_strict_u32( fields[1u], record_count ) ||
                 !parse_strict_hex_u32( fields[2u], crc, crc_hex ) )
            {
                return make_status( Errc::Invalid, "malformed E record" );
            }
            if ( st.map.entry_count == 0u || record_count != st.records )
            {
                return make_status( Errc::Invalid, "E record_count mismatch or no M records" );
            }
            if ( core::crc32c( prefix.data(), prefix.size() ) != crc )
            {
                return make_status( Errc::Invalid, "E crc32c mismatch" );
            }
            st.map.crc32c = crc;
            st.ended = true;
            return {};
        }

        inline Status parse_slot_map_record( std::string_view line, SlotMapParseState& st ) noexcept
        {
            const uint32_t index = st.records;
            st.records += 1u;
            switch ( index )
            {
                case 0u:
                    return parse_slot_map_version( line, st.map );
                case 1u:
                    return parse_slot_map_seed( line, st.map );
                default:
                    return parse_slot_map_binding( line, st.map );
            }
        }
    }  // namespace detail

    // Parses the canonical text (header comment). Any deviation, trailing data included, is Errc::Invalid.
    [[nodiscard]] inline Status parse_lesson_v2_slot_map( std::string_view input, LessonV2SlotMap& out ) noexcept
    {
        const Status hygiene_st = detail::check_input_hygiene( input );
        if ( !hygiene_st.ok() )
        {
            return hygiene_st;
        }
        detail::SlotMapParseState st {};
        size_t pos = 0u;
        while ( pos < input.size() )
        {
            if ( st.ended )
            {
                return make_status( Errc::Invalid, "data after the E record" );
            }
            const size_t lf = input.find( '\n', pos );  // always found: the hygiene check requires a trailing LF
            const std::string_view line = input.substr( pos, lf - pos );
            const bool is_end = line.substr( 0u, 2u ) == "E,";
            const Status line_st = is_end ? detail::parse_slot_map_end( line, input.substr( 0u, pos ), st )
                                          : detail::parse_slot_map_record( line, st );
            if ( !line_st.ok() )
            {
                return line_st;
            }
            pos = lf + 1u;
        }
        if ( !st.ended )
        {
            return make_status( Errc::Invalid, "slot map lacks the E record" );
        }
        out = st.map;
        return {};
    }

    // Requires a valid map and a lesson whose readout neurons are all Tier-0 cortical and none of them bound by the map.
    [[nodiscard]] inline Status validate_lesson_v2_readout_disjoint( const LessonV2SlotMap& map, const Lesson& lesson ) noexcept
    {
        const Status map_st = validate_lesson_v2_slot_map( map );
        if ( !map_st.ok() )
        {
            return map_st;
        }
        if ( lesson.num_classes < kMinClasses || lesson.num_classes > kMaxClasses )
        {
            return make_status( Errc::Invalid, "lesson has invalid num_classes" );
        }
        std::array<uint8_t, kValidNeuronLimit> bound {};
        for ( uint32_t i = 0u; i < map.entry_count; ++i )
        {
            bound[map.entries[i].neuron_id] = 1u;
        }
        for ( const std::vector<uint32_t>& group : lesson.readout_groups )
        {
            const bool conflict = std::any_of( group.begin(), group.end(), [&bound]( uint32_t neuron ) {
                return neuron >= kValidNeuronLimit || bound[neuron] != 0u;
            } );
            if ( conflict )
            {
                return make_status( Errc::Invalid, "readout neuron out of range or bound by the slot map" );
            }
        }
        return {};
    }
}  // namespace training
