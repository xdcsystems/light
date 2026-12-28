// SPDX-License-Identifier: MIT

#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "core/bion_format.hpp"
#include "core/file_io.hpp"
#include "core/status.hpp"
#include "teacher_exam.hpp"

namespace
{

constexpr int kExitOk = 0;
constexpr int kExitFail = 1;
constexpr int kExitUsage = 2;
constexpr std::size_t kMaxPackBytes = 4u * 1024u * 1024u;
constexpr uint32_t kMaxAtomicTmpAttempts = 64u;

struct TeacherExamCli
{
    std::string candidate_path {};
    std::string candidate_sha256 {};
    std::string pack_path {};
    std::string pack_sha256 {};
    std::string cert_out_path {};
    bool negative_control = false;
    uint64_t negative_control_seed = 0u;
    bool help = false;
};

void print_usage()
{
    std::cout << "Usage: teacher_exam --candidate <file.bion> --pack <exam200.lesson>"
              << " --pack-sha256 <64hex> [--candidate-sha256 <64hex>]"
              << " [--cert-out <path>] [--negative-control-seed <u64>]\n";
}

bool parse_u64_arg( const std::string_view text, uint64_t& out ) noexcept
{
    if ( text.empty() )
    {
        return false;
    }
    uint64_t v = 0u;
    const auto res = std::from_chars( text.data(), text.data() + text.size(), v, 10 );
    if ( ( res.ec != std::errc{} ) || ( res.ptr != ( text.data() + text.size() ) ) )
    {
        return false;
    }
    out = v;
    return true;
}

bool apply_cli_pair( const std::string_view arg, const std::string_view val, TeacherExamCli& cli )
{
    if ( val.empty() )
    {
        return false;
    }
    if ( arg == "--candidate" )
    {
        cli.candidate_path = std::string( val );
        return true;
    }
    if ( arg == "--candidate-sha256" )
    {
        cli.candidate_sha256 = std::string( val );
        return true;
    }
    if ( arg == "--pack" )
    {
        cli.pack_path = std::string( val );
        return true;
    }
    if ( arg == "--pack-sha256" )
    {
        cli.pack_sha256 = std::string( val );
        return true;
    }
    if ( arg == "--cert-out" )
    {
        cli.cert_out_path = std::string( val );
        return true;
    }
    if ( arg == "--negative-control-seed" )
    {
        uint64_t seed = 0u;
        if ( !parse_u64_arg( val, seed ) )
        {
            return false;
        }
        cli.negative_control = true;
        cli.negative_control_seed = seed;
        return true;
    }
    return false;
}

bool parse_cli( const int argc, char* const* const argv, TeacherExamCli& out )
{
    TeacherExamCli cli {};
    int i = 1;
    while ( i < argc )
    {
        const std::string_view arg( argv[i] );
        if ( ( arg == "--help" ) || ( arg == "-h" ) )
        {
            cli.help = true;
            out = cli;
            return true;
        }
        if ( ( i + 1 ) >= argc )
        {
            return false;
        }
        if ( !apply_cli_pair( arg, std::string_view( argv[i + 1] ), cli ) )
        {
            return false;
        }
        i += 2;
    }
    if ( cli.candidate_path.empty() || cli.pack_path.empty() || cli.pack_sha256.empty() )
    {
        return false;
    }
    out = cli;
    return true;
}

int open_unique_temp_file( const std::string& path, std::string& out_tmp_path )
{
    const long pid = static_cast<long>( ::getpid() );
    for ( uint32_t attempt = 0u; attempt < kMaxAtomicTmpAttempts; ++attempt )
    {
        const std::string candidate = path + ".tmp." + std::to_string( pid ) + "." + std::to_string( attempt );
        const int fd = ::open( candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0640 );
        if ( fd >= 0 )
        {
            out_tmp_path = candidate;
            return fd;
        }
        if ( errno != EEXIST )
        {
            return -1;
        }
    }
    return -1;
}

Status write_file_atomic( const std::string& path, const std::string_view content )
{
    std::string tmp_path {};
    const int fd = open_unique_temp_file( path, tmp_path );
    if ( fd < 0 )
    {
        return make_status( Errc::Failed, "teacher_exam: failed to open unique cert temp file" );
    }
    std::size_t off = 0u;
    while ( off < content.size() )
    {
        const ssize_t n = ::write( fd, content.data() + off, content.size() - off );
        if ( ( n < 0 ) && ( errno == EINTR ) )
        {
            continue;
        }
        if ( n <= 0 )
        {
            (void)::close( fd );
            (void)::unlink( tmp_path.c_str() );
            return make_status( Errc::Failed, "teacher_exam: short write to cert temp file" );
        }
        off += static_cast<std::size_t>( n );
    }
    if ( ::fsync( fd ) != 0 )
    {
        (void)::close( fd );
        (void)::unlink( tmp_path.c_str() );
        return make_status( Errc::Failed, "teacher_exam: fsync cert temp file failed" );
    }
    if ( ::close( fd ) != 0 )
    {
        (void)::unlink( tmp_path.c_str() );
        return make_status( Errc::Failed, "teacher_exam: close cert temp file failed" );
    }
    if ( ::rename( tmp_path.c_str(), path.c_str() ) != 0 )
    {
        (void)::unlink( tmp_path.c_str() );
        return make_status( Errc::Failed, "teacher_exam: atomic rename cert failed" );
    }
    const std::filesystem::path parent = std::filesystem::path( path ).parent_path();
    const std::string dir_str = parent.empty() ? "." : parent.string();
    const int dir_fd = ::open( dir_str.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC );
    if ( dir_fd >= 0 )
    {
        (void)::fsync( dir_fd );
        (void)::close( dir_fd );
    }
    return Status{};
}

} // namespace

int main( const int argc, char* const* const argv )
{
    TeacherExamCli cli {};
    if ( !parse_cli( argc, argv, cli ) )
    {
        print_usage();
        return kExitUsage;
    }
    if ( cli.help )
    {
        print_usage();
        return kExitOk;
    }

    std::vector<uint8_t> cand_bytes {};
    const Status cst = core::read_file_bytes(
        cli.candidate_path, cand_bytes, bion::kHeaderBytes, bion::kMaxBionFileBytes );
    if ( !cst.ok() )
    {
        std::cerr << "teacher_exam: failed to read candidate: " << cst.what() << "\n";
        return kExitFail;
    }

    std::vector<uint8_t> pack_bytes {};
    const Status pst = core::read_file_bytes( cli.pack_path, pack_bytes, 1u, kMaxPackBytes );
    if ( !pst.ok() )
    {
        std::cerr << "teacher_exam: failed to read pack: " << pst.what() << "\n";
        return kExitFail;
    }
    const std::string pack_text( reinterpret_cast<const char*>( pack_bytes.data() ), pack_bytes.size() );

    training::TeacherExamReport rep {};
    const Status est = cli.negative_control
        ? training::run_teacher_exam_negative_control(
              cand_bytes, cli.candidate_sha256, pack_text, cli.pack_sha256, cli.negative_control_seed, rep )
        : training::run_teacher_exam_from_bytes(
              cand_bytes, cli.candidate_sha256, pack_text, cli.pack_sha256, rep );
    if ( !est.ok() )
    {
        std::cerr << "teacher_exam: exam error: " << est.what() << "\n";
        return kExitFail;
    }

    const std::string cert_json = training::format_teacher_exam_certificate_json( rep );
    if ( !cli.cert_out_path.empty() )
    {
        const Status wst = write_file_atomic( cli.cert_out_path, cert_json );
        if ( !wst.ok() )
        {
            std::cerr << "teacher_exam: " << wst.what() << "\n";
            return kExitFail;
        }
    }
    else
    {
        std::cout << cert_json;
    }
    return rep.pass ? kExitOk : kExitFail;
}
