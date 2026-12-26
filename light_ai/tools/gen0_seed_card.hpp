// SPDX-License-Identifier: MIT
// tools/gen0_seed_card.hpp
// T19 gen-0 session card generation and byte-exact existing-file card emission for gen0_seed_writer.
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "biocore/gen0_seed.hpp"
#include "core/bion_format.hpp"
#include "core/crc32c.hpp"
#include "core/file_io.hpp"
#include "core/sha256.hpp"
#include "core/status.hpp"
#include "platform/unique_fd.hpp"
#include "training_session_card.hpp"

namespace gen0_cli
{
    inline constexpr int kCardMaxEintrRetries = 16;
    inline constexpr std::size_t kCardMaxBionVerifyBytes = 64u * 1024u * 1024u;

    namespace card_io_detail
    {
        inline Status write_all_fd( const int fd, const uint8_t* const data, const std::size_t len ) noexcept
        {
            std::size_t done = 0u;
            int eintr_count = 0;
            while ( done < len )
            {
                const ssize_t n = ::write( fd, data + done, len - done );
                if ( n > 0 )
                {
                    done += static_cast<std::size_t>( n );
                    eintr_count = 0;
                    continue;
                }
                if ( ( n < 0 ) && ( errno == EINTR ) && ( eintr_count < kCardMaxEintrRetries ) )
                {
                    ++eintr_count;
                    continue;
                }
                const int err = ( n < 0 ) ? errno : EIO;
                return errno_status( Errc::Failed, "gen0_seed_writer: write failed", err );
            }
            return {};
        }

        inline Status fsync_dir_of( const std::string_view file_path ) noexcept
        {
            const std::size_t slash = file_path.rfind( '/' );
            const std::string dir_path = ( slash == std::string_view::npos )
                                             ? std::string( "." )
                                             : ( ( slash == 0u ) ? std::string( "/" )
                                                                 : std::string( file_path.substr( 0u, slash ) ) );
            const light_ai::platform::UniqueFd dfd( ::open( dir_path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC ) );
            if ( !dfd )
            {
                return errno_status( Errc::Failed, "gen0_seed_writer: open parent dir failed", errno );
            }
            for ( int i = 0; i < kCardMaxEintrRetries; ++i )
            {
                if ( ::fsync( dfd.get() ) == 0 )
                {
                    return {};
                }
                if ( errno != EINTR )
                {
                    return errno_status( Errc::Failed, "gen0_seed_writer: fsync parent dir failed", errno );
                }
            }
            return errno_status( Errc::Failed, "gen0_seed_writer: fsync parent dir interrupted", EINTR );
        }

        inline Status fdatasync_fd_retry( const int fd ) noexcept
        {
            for ( int i = 0; i < kCardMaxEintrRetries; ++i )
            {
                if ( ::fdatasync( fd ) == 0 )
                {
                    return {};
                }
                if ( errno != EINTR )
                {
                    return errno_status( Errc::Failed, "gen0_seed_writer: fdatasync failed", errno );
                }
            }
            return errno_status( Errc::Failed, "gen0_seed_writer: fdatasync interrupted", EINTR );
        }
    }  // namespace card_io_detail

    inline Status write_bytes_atomic( const std::string& path,
                                      const uint8_t* const data,
                                      const std::size_t len ) noexcept
    {
        const std::string tmp_path = path + ".tmp." + std::to_string( static_cast<long>( ::getpid() ) );
        light_ai::platform::UniqueFd fd(
            ::open( tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644 ) );
        if ( !fd )
        {
            return errno_status( Errc::Failed, "gen0_seed_writer: open temp file failed", errno );
        }
        const Status wr_st = card_io_detail::write_all_fd( fd.get(), data, len );
        if ( !wr_st.ok() )
        {
            fd.reset();
            static_cast<void>( ::unlink( tmp_path.c_str() ) );
            return wr_st;
        }
        const Status sync_st = card_io_detail::fdatasync_fd_retry( fd.get() );
        if ( !sync_st.ok() )
        {
            fd.reset();
            static_cast<void>( ::unlink( tmp_path.c_str() ) );
            return sync_st;
        }
        const int close_rc = fd.close_checked();
        if ( close_rc != 0 )
        {
            const int close_err = errno;
            static_cast<void>( ::unlink( tmp_path.c_str() ) );
            return errno_status( Errc::Failed, "gen0_seed_writer: close failed", close_err );
        }
        if ( ::rename( tmp_path.c_str(), path.c_str() ) != 0 )
        {
            const int err = errno;
            static_cast<void>( ::unlink( tmp_path.c_str() ) );
            return errno_status( Errc::Failed, "gen0_seed_writer: rename failed", err );
        }
        return card_io_detail::fsync_dir_of( path );
    }

    inline Status format_gen0_session_card( const biocore::Gen0SeedConfig& cfg,
                                            const std::vector<uint8_t>& bion_bytes,
                                            const biocore::Gen0SeedResult& info,
                                            std::string& out_card_text )
    {
        out_card_text.clear();
        if ( ( info.active_neurons == 0u ) || ( info.active_compartments == 0u ) || ( info.active_synapses == 0u ) )
        {
            return make_status( Errc::Invalid,
                                "gen0_seed_writer: session card requires non-zero neurons, compartments, and synapses" );
        }
        training::SessionCard card {};
        card.format = training::kSessionCardFormatVersion;
        card.kind = training::SessionCardKind::Gen0;
        card.result_generation = 0uLL;
        card.result_sha256 = core::sha256_bytes_hex( bion_bytes.data(), bion_bytes.size() );
        card.result_crc32c = core::crc32c( bion_bytes.data(), bion_bytes.size() );
        card.gen0_seed = cfg.seed;
        card.gen0_neurons = info.active_neurons;
        card.gen0_compartments = info.active_compartments;
        card.gen0_synapses = info.active_synapses;
        card.gen0_timestamp_ns = cfg.timestamp_utc_ns;

        const std::string text = training::format_session_card( card );
        training::SessionCard parsed {};
        const Status pst = training::parse_session_card( text, parsed );
        if ( !pst.ok() || ( parsed.result_sha256 != card.result_sha256 ) ||
             ( parsed.result_crc32c != card.result_crc32c ) )
        {
            return make_status( Errc::Failed, "gen0_seed_writer: generated gen-0 session card failed round-trip check" );
        }
        out_card_text = text;
        return {};
    }

    inline Status write_gen0_session_card_atomic( const biocore::Gen0SeedConfig& cfg,
                                                  const std::vector<uint8_t>& bion_bytes,
                                                  const biocore::Gen0SeedResult& info,
                                                  const std::string& card_path )
    {
        std::string card_text;
        const Status fst = format_gen0_session_card( cfg, bion_bytes, info, card_text );
        if ( !fst.ok() )
        {
            return fst;
        }
        const std::vector<uint8_t> card_bytes( card_text.begin(), card_text.end() );
        return write_bytes_atomic( card_path, card_bytes.data(), card_bytes.size() );
    }

    inline Status emit_gen0_card_for_existing_file( const biocore::Gen0SeedConfig& cfg,
                                                    const std::string& existing_bion_path,
                                                    const std::string& card_path,
                                                    biocore::Gen0SeedResult& out_info )
    {
        out_info = {};
        std::vector<uint8_t> disk_bytes;
        const Status rd_st =
            core::read_file_bytes( existing_bion_path, disk_bytes, sizeof( bion::HeaderV15 ), kCardMaxBionVerifyBytes );
        if ( !rd_st.ok() )
        {
            return rd_st;
        }
        std::vector<uint8_t> rebuilt_bytes;
        biocore::Gen0SeedResult info {};
        const Status build_st = biocore::build_gen0_seed_bion( cfg, rebuilt_bytes, info );
        if ( !build_st.ok() )
        {
            return build_st;
        }
        if ( ( disk_bytes.size() != rebuilt_bytes.size() ) || ( disk_bytes != rebuilt_bytes ) )
        {
            return make_status( Errc::Invalid,
                                "gen0_seed_writer: existing gen-0 file bytes do not match rebuilt parameters" );
        }
        const Status wr_st = write_gen0_session_card_atomic( cfg, disk_bytes, info, card_path );
        if ( !wr_st.ok() )
        {
            return wr_st;
        }
        out_info = info;
        return {};
    }
}  // namespace gen0_cli
