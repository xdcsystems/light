// SPDX-License-Identifier: MIT
// tests/test_training_promote_card.cpp
// PR-TRAIN-00 Part 5 tests: real byte-level SHA-256, T16 --promote, T17 Phase 2 invariants,
// T19 session/gen-0 cards, and Linux comm length <= 15.

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/gen0_seed.hpp"
#include "core/audit_log.hpp"
#include "core/crc32c.hpp"
#include "core/file_io.hpp"
#include "core/ipc_contracts.hpp"
#include "core/sha256.hpp"
#include "check.hpp"
#include "platform/audit_file_sink.hpp"
#include "suites.hpp"
#include "training_guard_telem.hpp"
#include "training_harness_cli.hpp"
#include "training_harness_io.hpp"
#include "training_promote.hpp"
#include "training_session_card.hpp"

namespace
{
    class ScopedPromoteTempDir
    {
    public:
        explicit ScopedPromoteTempDir( const char* const tag )
        {
            const std::string name =
                std::string( "light_ai_p5_" ) + tag + "_" + std::to_string( static_cast<long>( ::getpid() ) );
            path_ = std::filesystem::temp_directory_path() / name;
            std::error_code ec;
            std::filesystem::remove_all( path_, ec );
            std::filesystem::create_directories( path_, ec );
        }

        ~ScopedPromoteTempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all( path_, ec );
        }

        ScopedPromoteTempDir( const ScopedPromoteTempDir& ) = delete;
        ScopedPromoteTempDir& operator=( const ScopedPromoteTempDir& ) = delete;

        const std::filesystem::path& path() const noexcept
        {
            return path_;
        }

    private:
        std::filesystem::path path_;
    };

    std::string hex_u32( const uint32_t v )
    {
        return training::card_detail::hex_u32_lower( v );
    }

    bool write_bytes_file( const std::filesystem::path& path, const std::vector<uint8_t>& bytes )
    {
        std::ofstream os( path, std::ios::binary | std::ios::trunc );
        if ( !os.is_open() )
        {
            return false;
        }
        os.write( reinterpret_cast<const char*>( bytes.data() ), static_cast<std::streamsize>( bytes.size() ) );
        return os.good();
    }

    bool write_text_file( const std::filesystem::path& path, const std::string& text )
    {
        std::ofstream os( path, std::ios::binary | std::ios::trunc );
        if ( !os.is_open() )
        {
            return false;
        }
        os.write( text.data(), static_cast<std::streamsize>( text.size() ) );
        return os.good();
    }

    training::SessionCard make_gen0_card( const std::vector<uint8_t>& seed_bytes )
    {
        training::SessionCard card {};
        card.format = training::kSessionCardFormatVersion;
        card.kind = training::SessionCardKind::Gen0;
        card.result_generation = 0uLL;
        card.result_sha256 = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
        card.result_crc32c = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        card.gen0_seed = 42uLL;
        card.gen0_neurons = 256u;
        card.gen0_compartments = 768u;
        card.gen0_synapses = 1024u;
        card.gen0_timestamp_ns = 1000000uLL;
        return card;
    }

    bool fake_p5_mem( uint64_t& out_bytes, const void* /*ctx*/ ) noexcept
    {
        out_bytes = 64uLL * 1024uLL * 1024uLL;
        return true;
    }

    bool fake_p5_rss( uint64_t& out ) noexcept
    {
        out = 64uLL * 1024uLL * 1024uLL;
        return true;
    }

    core::ThermalSample fake_p5_thermal() noexcept
    {
        return core::ThermalSample { 1000uLL, 45.0f, 45.0f, 45.0f, 45.0f, 45.0f };
    }

    std::string build_p5_lesson_text( const uint32_t base_crc32c, const std::string& base_sha256 )
    {
        std::string body;
        body += "H,format,1\n";
        body += "H,lesson_seq,55\n";
        body += "H,phase,1\n";
        body += "H,base_generation,0\n";
        body += "H,base_sha256," + base_sha256 + "\n";
        body += "H,base_crc32c," + hex_u32( base_crc32c ) + "\n";
        body += "H,seed,77\n";
        body += "H,da_abs_q16,16384\n";
        body += "H,margin_spikes,1\n";
        body += "H,stim_ticks,1000\n";
        body += "H,resp_begin,0\n";
        body += "H,resp_end,1000\n";
        body += "H,trial_ticks,1020\n";
        body += "R,0,4\n";
        body += "R,1,20\n";
        body += "B,4,7.9\n";
        body += "B,20,7.9\n";
        for ( uint32_t n = 0u; n < 4u; ++n )
        {
            body += "P,0," + std::to_string( n ) + ",14.0\n";
        }
        for ( uint32_t n = 16u; n < 20u; ++n )
        {
            body += "P,1," + std::to_string( n ) + ",14.0\n";
        }
        body += "T,0,0,0\n";
        body += "T,1,1,1\n";
        const uint32_t crc = core::crc32c( reinterpret_cast<const uint8_t*>( body.data() ), body.size() );
        return body + "E,27," + hex_u32( crc ) + "\n";
    }

    void test_sha256_nist_vectors_and_byte_check( TestRun& t )
    {
        const std::string h_empty = core::sha256_bytes_hex( nullptr, 0u );
        CHECK( t, h_empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" );

        const std::string s_abc = "abc";
        const std::string h_abc = core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( s_abc.data() ), s_abc.size() );
        CHECK( t, h_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" );

        const std::string s_448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        const std::string h_448 = core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( s_448.data() ), s_448.size() );
        CHECK( t, h_448 == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" );

        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string real_sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
        const std::string fake_sha( 64u, 'a' );

        // Phase 0: real SHA-256 passes; wrong SHA-256 rejected even when CRC-32C matches.
        CHECK( t, training::verify_base_genome_phase0( seed_bytes, true, seed_crc, real_sha ).ok() );
        CHECK( t, !training::verify_base_genome_phase0( seed_bytes, true, seed_crc, fake_sha ).ok() );

        // Lesson mode: string-matching fake SHA-256 in both CLI and lesson header MUST fail byte-level check!
        training::Lesson fake_lesson {};
        CHECK( t, training::parse_lesson_v1( build_p5_lesson_text( seed_crc, fake_sha ), fake_lesson ).ok() );
        CHECK( t, !training::verify_base_genome_lesson( seed_bytes, fake_lesson, fake_sha, true, seed_crc ).ok() );

        training::Lesson real_lesson {};
        CHECK( t, training::parse_lesson_v1( build_p5_lesson_text( seed_crc, real_sha ), real_lesson ).ok() );
        CHECK( t, training::verify_base_genome_lesson( seed_bytes, real_lesson, real_sha, true, seed_crc ).ok() );
    }

    void test_session_card_parse_and_t19( TestRun& t )
    {
        const ScopedPromoteTempDir tmp( "card_t19" );
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );

        const training::SessionCard gen0_card = make_gen0_card( seed_bytes );
        const std::string gen0_text = training::format_session_card( gen0_card );
        training::SessionCard parsed_gen0 {};
        CHECK( t, training::parse_session_card( gen0_text, parsed_gen0 ).ok() );
        CHECK( t, parsed_gen0.kind == training::SessionCardKind::Gen0 );
        CHECK( t, parsed_gen0.result_sha256 == gen0_card.result_sha256 );
        CHECK( t, parsed_gen0.gen0_neurons == 256u );

        // Reject unknown and duplicate keys.
        CHECK( t, !training::parse_session_card( gen0_text + "extra_key=1\n", parsed_gen0 ).ok() );
        CHECK( t, !training::parse_session_card( gen0_text + "gen0_seed=42\n", parsed_gen0 ).ok() );

        // Write valid card and verify against genome bytes.
        const std::filesystem::path card_path = tmp.path() / "gen0.bion.card";
        CHECK( t, write_text_file( card_path, gen0_text ) );
        training::SessionCard verified {};
        CHECK( t, training::verify_genome_bytes_against_card( card_path.string(), seed_bytes, verified ).ok() );

        // Missing card fails closed (T19).
        CHECK( t, !training::verify_genome_bytes_against_card( ( tmp.path() / "missing.card" ).string(), seed_bytes,
                                                               verified )
                       .ok() );

        // Matching generation number (0 == 0) with different hash MUST fail closed (T19).
        training::SessionCard bad_card = gen0_card;
        bad_card.result_sha256 = std::string( 64u, 'f' );
        const std::filesystem::path bad_card_path = tmp.path() / "bad_gen0.bion.card";
        CHECK( t, write_text_file( bad_card_path, training::format_session_card( bad_card ) ) );
        CHECK( t, !training::verify_genome_bytes_against_card( bad_card_path.string(), seed_bytes, verified ).ok() );
    }

    double fake_p5_step_ms_steady( const uint32_t /*step_idx*/, const void* /*ctx*/ ) noexcept
    {
        return 0.1;
    }

    training::TrainingConfig make_p5_lesson_cfg( const uint32_t phase ) noexcept
    {
        training::TrainingConfig cfg {};
        cfg.phase = phase;
        cfg.target_ticks = 4000u;
        cfg.window_steps = 10u;
        cfg.fused_k = 10u;
        cfg.dt_ms = 0.05;
        cfg.zero_hz_abort_sec = 0.02;
        cfg.high_hz_abort_sec = 0.02;
        cfg.ion_drift_limit = 1.0e-9;
        cfg.rss_limit_bytes = 1000uLL * 1024uLL * 1024uLL;
        cfg.run_sleep_cycles = 1u;
        cfg.step_duration_ms_fn = &fake_p5_step_ms_steady;
        cfg.da_stdp_gate = 1u;
        cfg.bias_current_na = 6.0;
        cfg.memory_reader = &fake_p5_mem;
        return cfg;
    }

    void test_lesson_session_writes_card_and_enforces_base_card( TestRun& t )
    {
        const ScopedPromoteTempDir tmp( "lesson_card" );
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string seed_sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
        const std::string lesson_text = build_p5_lesson_text( seed_crc, seed_sha );
        training::Lesson lesson {};
        CHECK( t, training::parse_lesson_v1( lesson_text, lesson ).ok() );

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        const std::filesystem::path cand_dir = tmp.path() / "candidates";
        std::filesystem::create_directories( cand_dir );
        core::AuditLog audit_log;
        light_ai::platform::AuditFileSink audit_sink;
        uint64_t lseq = 0uLL;
        uint32_t lcrc = 0u;
        CHECK( t, audit_sink.open( ( tmp.path() / "audit.bin" ).string(), lseq, lcrc ).ok() );

        training::LessonHarnessRequest req {};
        req.cfg = make_p5_lesson_cfg( 1u );
        req.mode = training::TrialMode::Lesson;
        req.base_generation_id = 0uLL;
        req.base_sha256 = seed_sha;
        req.require_base_card = true;
        req.lesson_sha256 =
            core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( lesson_text.data() ), lesson_text.size() );
        req.candidate_dir = cand_dir.string();
        req.has_cli_crc32c = true;
        req.cli_crc32c = seed_crc;
        req.rss_reader = &fake_p5_rss;
        req.thermal_reader = &fake_p5_thermal;

        // Missing base_card_path with require_base_card=true MUST fail before any trial runs.
        training::LessonHarnessResult res {};
        CHECK( t, !training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, &audit_sink, res )
                       .ok() );
        CHECK( t, !res.candidate_written );

        // With valid gen-0 base card, session succeeds and writes both candidate and .card.
        const std::filesystem::path base_card_path = tmp.path() / "gen0.bion.card";
        CHECK( t, write_text_file( base_card_path, training::format_session_card( make_gen0_card( seed_bytes ) ) ) );
        req.base_card_path = base_card_path.string();
        CHECK( t, training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, &audit_sink, res )
                      .ok() );
        CHECK( t, res.candidate_written );
        CHECK( t, !res.session_card_path.empty() );

        std::vector<uint8_t> cand_bytes;
        CHECK( t, core::read_file_bytes( res.candidate_path, cand_bytes, bion::kHeaderBytes, training::kMaxBionFileBytes )
                      .ok() );
        training::SessionCard out_card {};
        CHECK( t, training::verify_genome_bytes_against_card( res.session_card_path, cand_bytes, out_card ).ok() );
        CHECK( t, ( out_card.kind == training::SessionCardKind::Session ) && ( out_card.phase == 1u ) &&
                      ( out_card.mode == "lesson" ) );
        CHECK( t, ( out_card.base_sha256 == seed_sha ) && ( out_card.lesson_sha256 == req.lesson_sha256 ) &&
                      ( out_card.result_sha256 == res.result_sha256 ) );
        CHECK( t, audit_sink.close().ok() );
    }

    void test_phase2_live_rejects_invalid_curator_class_id( TestRun& t )
    {
        std::vector<uint8_t> seed_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, seed_bytes, gres ).ok() );
        const uint32_t seed_crc = core::crc32c( seed_bytes.data(), seed_bytes.size() );
        const std::string seed_sha = core::sha256_bytes_hex( seed_bytes.data(), seed_bytes.size() );
        const std::string lesson_text = build_p5_lesson_text( seed_crc, seed_sha );
        training::Lesson lesson {};
        CHECK( t, training::parse_lesson_v1( lesson_text, lesson ).ok() );
        lesson.trials[0].class_id = 2u;

        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( seed_bytes.data(), seed_bytes.size() ).ok() );

        training::LessonHarnessRequest req {};
        req.cfg = make_p5_lesson_cfg( 2u );
        req.mode = training::TrialMode::Eval;
        req.base_generation_id = 1uLL;
        req.base_sha256 = seed_sha;
        req.lesson_sha256 =
            core::sha256_bytes_hex( reinterpret_cast<const uint8_t*>( lesson_text.data() ), lesson_text.size() );
        req.has_cli_crc32c = true;
        req.cli_crc32c = seed_crc;
        req.rss_reader = &fake_p5_rss;
        req.thermal_reader = &fake_p5_thermal;

        core::AuditLog audit_log;
        training::LessonHarnessResult res {};
        const Status st =
            training::run_lesson_harness_session( req, lesson, seed_bytes, backend, &audit_log, nullptr, res );
        CHECK( t, !st.ok() );
        CHECK_EQ( t, st.code(), Errc::Invalid );
        CHECK_EQ( t, res.exit_code, training::kTrialExitError );
    }

    void test_promote_candidate_to_slot( TestRun& t )
    {
        const ScopedPromoteTempDir tmp( "promote" );
        const std::filesystem::path cand_dir = tmp.path() / "cand";
        const std::filesystem::path slot_dir = tmp.path() / "slots";
        std::filesystem::create_directories( cand_dir );
        std::filesystem::create_directories( slot_dir );

        std::vector<uint8_t> gen0_bytes;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, gen0_bytes, gres ).ok() );
        const std::string gen0_sha = core::sha256_bytes_hex( gen0_bytes.data(), gen0_bytes.size() );
        const std::filesystem::path cand0 = cand_dir / "gen0.bion";
        const std::filesystem::path card0 = cand_dir / "gen0.bion.card";
        CHECK( t, write_bytes_file( cand0, gen0_bytes ) );
        CHECK( t, write_text_file( card0, training::format_session_card( make_gen0_card( gen0_bytes ) ) ) );

        // 1. Fresh slot dir rejected without allow_fresh_slots.
        training::PromoteRequest req {};
        req.candidate_path = cand0.string();
        req.expected_sha256 = gen0_sha;
        req.slot_dir = slot_dir.string();
        req.session_card_path = card0.string();
        req.allow_fresh_slots = false;
        training::PromoteResult res {};
        CHECK( t, !training::promote_candidate_to_slot( req, res ).ok() );

        // 2. Wrong SHA-256 rejected even with allow_fresh_slots=true.
        req.allow_fresh_slots = true;
        req.expected_sha256 = std::string( 64u, 'b' );
        CHECK( t, !training::promote_candidate_to_slot( req, res ).ok() );
        CHECK( t, !std::filesystem::exists( slot_dir / "slot_A.bion" ) );

        // 3. Valid promotion into fresh slot dir writes slot_A.bion.
        req.expected_sha256 = gen0_sha;
        CHECK( t, training::promote_candidate_to_slot( req, res ).ok() );
        CHECK( t, res.slot_id == biocore::BionSlotId::SlotA );
        CHECK( t, res.sha256 == gen0_sha );
        CHECK( t, training::format_promote_ok_line( res ).rfind( "PROMOTE_OK slot=A generation=0 ", 0u ) == 0u );

        // 4. Candidate inside slot_dir is rejected (T16).
        training::PromoteRequest self_req = req;
        self_req.candidate_path = ( slot_dir / "slot_A.bion" ).string();
        CHECK( t, !training::promote_candidate_to_slot( self_req, res ).ok() );

        // 5. Corrupted .bion rejected even if expected_sha256 matches corrupted bytes.
        std::vector<uint8_t> corrupt_bytes = gen0_bytes;
        corrupt_bytes[corrupt_bytes.size() - 1u] ^= 0xFFu;
        const std::filesystem::path corrupt_path = cand_dir / "corrupt.bion";
        CHECK( t, write_bytes_file( corrupt_path, corrupt_bytes ) );
        training::PromoteRequest corrupt_req {};
        corrupt_req.candidate_path = corrupt_path.string();
        corrupt_req.expected_sha256 = core::sha256_bytes_hex( corrupt_bytes.data(), corrupt_bytes.size() );
        corrupt_req.slot_dir = slot_dir.string();
        CHECK( t, !training::promote_candidate_to_slot( corrupt_req, res ).ok() );

        // 6. Second promotion with gen-1 alternates to slot_B.bion (without allow_fresh_slots).
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( gen0_bytes.data(), gen0_bytes.size() ).ok() );
        std::vector<uint8_t> gen1_bytes;
        CHECK( t, training::export_bion_v15_checked( backend, 1.0e-9, 1uLL, 2000000uLL, gen1_bytes ).ok() );
        const std::filesystem::path cand1 = cand_dir / "gen1.bion";
        CHECK( t, write_bytes_file( cand1, gen1_bytes ) );
        training::PromoteRequest req1 {};
        req1.candidate_path = cand1.string();
        req1.expected_sha256 = core::sha256_bytes_hex( gen1_bytes.data(), gen1_bytes.size() );
        req1.slot_dir = slot_dir.string();
        req1.allow_fresh_slots = false;
        CHECK( t, training::promote_candidate_to_slot( req1, res ).ok() );
        CHECK( t, res.slot_id == biocore::BionSlotId::SlotB );
        CHECK( t, res.generation_id == 1uLL );
    }

    void test_t17_phase2_invariants_and_comm_limit( TestRun& t )
    {
        // T17: feedback comes strictly from trial.class_id, never from loop/trial index.
        for ( uint32_t idx = 0u; idx < 4u; ++idx )
        {
            const training::LessonTrial tr_ign { idx, 0u, 0u };
            training::CuratorFeedbackKind kind = training::CuratorFeedbackKind::Replied;
            CHECK( t, training::resolve_phase2_curator_feedback( tr_ign, kind ).ok() );
            CHECK( t, kind == training::CuratorFeedbackKind::Ignored );

            const training::LessonTrial tr_rep { idx, 1u, 1u };
            CHECK( t, training::resolve_phase2_curator_feedback( tr_rep, kind ).ok() );
            CHECK( t, kind == training::CuratorFeedbackKind::Replied );
        }
        const training::LessonTrial tr_bad { 0u, 0u, 2u };
        training::CuratorFeedbackKind bad_kind = training::CuratorFeedbackKind::Ignored;
        CHECK( t, !training::resolve_phase2_curator_feedback( tr_bad, bad_kind ).ok() );

        // T17: BG channels 3 and 4 unchanged invariant.
        biocore::BgState bg {};
        const training::BgChannels34Snapshot snap = training::capture_bg_channels_3_4( bg );
        CHECK( t, training::verify_bg_channels_3_4_unchanged( snap, bg ).ok() );
        bg.go[3] = 0.25;
        CHECK( t, !training::verify_bg_channels_3_4_unchanged( snap, bg ).ok() );
        bg.go[3] = 0.0;
        bg.stn_gpe[4] = 0.1;
        CHECK( t, !training::verify_bg_channels_3_4_unchanged( snap, bg ).ok() );

        // Entry 068: training process comm name must fit Linux TASK_COMM_LEN - 1 == 15.
        CHECK( t, std::strlen( training::kTrainingProcessComm ) <= training::kLinuxTaskCommMaxLen );
        CHECK( t, std::strcmp( training::kTrainingProcessComm, "aurora-train" ) == 0 );
    }
    void test_promote_quarantine_slots_and_rollback( TestRun& t )
    {
        const ScopedPromoteTempDir tmp( "quarantine" );
        const std::filesystem::path slot_dir = tmp.path() / "slots";
        const std::filesystem::path cand_dir = tmp.path() / "cands";
        const std::filesystem::path q_dir = tmp.path() / "quarantine_1";
        std::filesystem::create_directories( slot_dir );
        std::filesystem::create_directories( cand_dir );

        std::vector<uint8_t> gen0;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, gen0, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( gen0.data(), gen0.size() ).ok() );
        std::vector<uint8_t> gen1;
        CHECK( t, training::export_bion_v15_checked( backend, 1.0e-9, 1uLL, 2000000uLL, gen1 ).ok() );
        const std::string gen0_sha = core::sha256_bytes_hex( gen0.data(), gen0.size() );
        const std::string gen1_sha = core::sha256_bytes_hex( gen1.data(), gen1.size() );
        const std::string gen0_path = ( cand_dir / "gen0.bion" ).string();
        const std::string gen1_path = ( cand_dir / "gen1.bion" ).string();
        CHECK( t, write_bytes_file( gen0_path, gen0 ) );
        CHECK( t, write_bytes_file( gen1_path, gen1 ) );

        // Seed slot_A=gen0, slot_B=gen1.
        training::PromoteRequest req_a {};
        req_a.candidate_path = gen0_path;
        req_a.expected_sha256 = gen0_sha;
        req_a.slot_dir = slot_dir.string();
        req_a.allow_fresh_slots = true;
        training::PromoteResult res {};
        CHECK( t, training::promote_candidate_to_slot( req_a, res ).ok() );

        training::PromoteRequest req_b {};
        req_b.candidate_path = gen1_path;
        req_b.expected_sha256 = gen1_sha;
        req_b.slot_dir = slot_dir.string();
        CHECK( t, training::promote_candidate_to_slot( req_b, res ).ok() );

        // Without --quarantine-slots, restoring gen0 over gen1 must fail before any write.
        training::PromoteRequest req_no_q {};
        req_no_q.candidate_path = gen0_path;
        req_no_q.expected_sha256 = gen0_sha;
        req_no_q.slot_dir = slot_dir.string();
        CHECK_EQ( t, training::promote_candidate_to_slot( req_no_q, res ).code(), Errc::Invalid );

        // Quarantine dir inside slot_dir must be rejected.
        training::PromoteRequest req_bad_q = req_no_q;
        req_bad_q.quarantine_slots_dir = ( slot_dir / "nested_q" ).string();
        CHECK_EQ( t, training::promote_candidate_to_slot( req_bad_q, res ).code(), Errc::Invalid );

        // With --quarantine-slots outside slot_dir, gen0 restore succeeds without modifying generation_id.
        training::PromoteRequest req_q = req_no_q;
        req_q.quarantine_slots_dir = q_dir.string();
        CHECK( t, training::promote_candidate_to_slot( req_q, res ).ok() );
        CHECK_EQ( t, res.generation_id, 0uLL );
        CHECK_EQ( t, res.sha256, gen0_sha );
        CHECK( t, std::filesystem::exists( q_dir / "slot_A.bion" ) );
        CHECK( t, std::filesystem::exists( q_dir / "slot_B.bion" ) );
        CHECK( t, std::filesystem::exists( slot_dir / "slot_A.bion" ) );
        CHECK( t, !std::filesystem::exists( slot_dir / "slot_B.bion" ) );

        // Reusing an already-populated quarantine_dir must fail closed with Errc::Busy.
        CHECK_EQ( t, training::promote_candidate_to_slot( req_q, res ).code(), Errc::Busy );

        // Rollback on post-quarantine error (invalid audit_path parent) must restore slot_A.bion cleanly.
        const std::filesystem::path q_dir2 = tmp.path() / "quarantine_2";
        training::PromoteRequest req_rb = req_b;
        req_rb.quarantine_slots_dir = q_dir2.string();
        req_rb.audit_path = ( tmp.path() / "nonexistent_parent_dir" / "audit.log" ).string();
        CHECK( t, !training::promote_candidate_to_slot( req_rb, res ).ok() );
        std::vector<uint8_t> restored_slot;
        CHECK( t, core::read_file_bytes( ( slot_dir / "slot_A.bion" ).string(), restored_slot, bion::kHeaderBytes,
                                         training::kMaxBionFileBytes )
                      .ok() );
        CHECK_EQ( t, core::sha256_bytes_hex( restored_slot.data(), restored_slot.size() ), gen0_sha );
        CHECK( t, !std::filesystem::exists( q_dir2 / "slot_A.bion" ) );
    }

    bool extract_systemd_exec_start( const std::filesystem::path& unit_path,
                                     bool& out_had_reset,
                                     std::vector<std::string>& out_tokens )
    {
        out_had_reset = false;
        out_tokens.clear();
        std::ifstream ifs( unit_path );
        if ( !ifs.is_open() )
        {
            return false;
        }
        std::string line;
        std::string joined;
        bool in_exec = false;
        std::string last_exec_cmd;
        while ( std::getline( ifs, line ) )
        {
            if ( in_exec )
            {
                joined += " " + line;
                if ( !joined.empty() && ( joined.back() == '\\' ) )
                {
                    joined.pop_back();
                    continue;
                }
                last_exec_cmd = joined;
                in_exec = false;
                continue;
            }
            if ( line == "ExecStart=" )
            {
                out_had_reset = true;
                continue;
            }
            if ( line.rfind( "ExecStart=", 0u ) == 0u )
            {
                joined = line.substr( 10u );
                if ( !joined.empty() && ( joined.back() == '\\' ) )
                {
                    joined.pop_back();
                    in_exec = true;
                    continue;
                }
                last_exec_cmd = joined;
            }
        }
        if ( last_exec_cmd.empty() )
        {
            return false;
        }
        std::istringstream iss( last_exec_cmd );
        std::string tok;
        while ( iss >> tok )
        {
            out_tokens.push_back( tok );
        }
        return !out_tokens.empty();
    }

    std::string substitute_train_unit_token( const std::string& tok )
    {
        if ( tok == "${TRAIN_BASE_CRC32C}" )
        {
            return "12345678";
        }
        if ( tok == "${TRAIN_BASE_SHA256}" )
        {
            return std::string( 64u, 'a' );
        }
        if ( tok == "${TRAIN_MODE}" )
        {
            return "lesson";
        }
        if ( ( tok.size() >= 3u ) && ( tok.rfind( "${", 0u ) == 0u ) && ( tok.back() == '}' ) )
        {
            return "/tmp/unit_test_placeholder";
        }
        return tok;
    }

    void test_systemd_units_cli_contract( TestRun& t )
    {
        const std::filesystem::path systemd_dir =
            std::filesystem::path( LIGHT_AI_TEST_DATA_DIR ).parent_path().parent_path() / "config" / "systemd";

        // 1. aurora-train.service.example: binary path + real training::parse_training_cli validation.
        bool train_reset = false;
        std::vector<std::string> train_tokens;
        CHECK( t, extract_systemd_exec_start( systemd_dir / "aurora-train.service.example", train_reset,
                                              train_tokens ) );
        CHECK_EQ( t, train_tokens[0], std::string( "/opt/light_ai/bin/training_harness" ) );

        std::vector<std::string> subst;
        subst.reserve( train_tokens.size() );
        for ( const std::string& tok : train_tokens )
        {
            subst.push_back( substitute_train_unit_token( tok ) );
        }
        std::vector<const char*> argv;
        argv.reserve( subst.size() );
        for ( const std::string& s : subst )
        {
            argv.push_back( s.c_str() );
        }
        training::TrainingCliArgs parsed {};
        CHECK( t, training::parse_training_cli( static_cast<int>( argv.size() ), argv.data(), parsed ) );
        CHECK_EQ( t, parsed.guard_shm, std::string( ipc::kDefaultGuardShmName ) );
        CHECK_EQ( t, parsed.telemetry_shm, std::string( training::kDefaultTelemetryShmName ) );

        // Negative check: unknown flag must be rejected by parse_training_cli.
        std::vector<const char*> bad_argv = argv;
        bad_argv[1] = "--unknown-flag";
        training::TrainingCliArgs bad_parsed {};
        CHECK( t, !training::parse_training_cli( static_cast<int>( bad_argv.size() ), bad_argv.data(), bad_parsed ) );

        // Promote CLI check for --quarantine-slots.
        const std::string sha64( 64u, 'b' );
        const char* const prom_argv[] = {
            "training_harness", "--promote", "/tmp/c.bion", "--expected-sha256", sha64.c_str(),
            "--slot-dir",       "/tmp/s",    "--quarantine-slots", "/tmp/q",
        };
        training::TrainingCliArgs prom_parsed {};
        CHECK( t, training::parse_training_cli( 9, prom_argv, prom_parsed ) );
        CHECK_EQ( t, prom_parsed.quarantine_slots_dir, std::string( "/tmp/q" ) );

        // 2. 80-aurora-guard-train.conf.example: reset, binary path, --config (no --limits-ini), $AURORA_GUARD_EXTRA_ARGS.
        bool guard_reset = false;
        std::vector<std::string> guard_tokens;
        CHECK( t, extract_systemd_exec_start( systemd_dir / "80-aurora-guard-train.conf.example", guard_reset,
                                              guard_tokens ) );
        CHECK( t, guard_reset );
        CHECK_EQ( t, guard_tokens[0], std::string( "/opt/light_ai/bin/aurora-guard" ) );
        CHECK( t, std::find( guard_tokens.begin(), guard_tokens.end(), "--limits-ini" ) == guard_tokens.end() );
        CHECK( t, std::find( guard_tokens.begin(), guard_tokens.end(), "--config" ) != guard_tokens.end() );
        CHECK( t, std::find( guard_tokens.begin(), guard_tokens.end(), "--cgroup-dir" ) != guard_tokens.end() );
        CHECK( t, std::find( guard_tokens.begin(), guard_tokens.end(), "--core-comm" ) != guard_tokens.end() );
        CHECK( t, std::find( guard_tokens.begin(), guard_tokens.end(), "aurora-train" ) != guard_tokens.end() );
        CHECK( t, std::find( guard_tokens.begin(), guard_tokens.end(), "$AURORA_GUARD_EXTRA_ARGS" ) !=
                      guard_tokens.end() );
    }
    void test_quarantine_lock_release_and_rollback_failure_report( TestRun& t )
    {
        const ScopedPromoteTempDir tmp( "quarantine_lock" );
        const std::filesystem::path slot_dir = tmp.path() / "slots";
        const std::filesystem::path q_busy = tmp.path() / "q_busy";
        const std::filesystem::path q_ok = tmp.path() / "q_ok";
        const std::filesystem::path q_fail = tmp.path() / "q_fail";
        std::filesystem::create_directories( slot_dir );
        std::filesystem::create_directories( q_busy );

        std::vector<uint8_t> gen0;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, gen0, gres ).ok() );
        const std::string gen0_sha = core::sha256_bytes_hex( gen0.data(), gen0.size() );
        CHECK( t, write_bytes_file( slot_dir / "slot_A.bion", gen0 ) );
        CHECK( t, write_bytes_file( q_busy / "slot_A.bion", gen0 ) );

        biocore::BionAbConfig cfg {};
        cfg.state_dir = slot_dir.string();

        // 1. Failed quarantine (Errc::Busy on populated q_busy) must release lock_fd_ while w1 stays alive.
        biocore::BionAbWriter w1( cfg );
        biocore::BionQuarantinedSlots q_moved {};
        CHECK_EQ( t, w1.quarantine_existing_slots_and_arm_fresh( q_busy.string(), q_moved ).code(), Errc::Busy );
        {
            biocore::BionAbWriter w2( cfg );
            biocore::BionRecoveryResult rec {};
            CHECK( t, w2.recover_latest( rec ).ok() );
        }

        // 2. While quarantined under w1, w2 must see Errc::Busy; after rollback, slots are back and lock is released.
        CHECK( t, w1.quarantine_existing_slots_and_arm_fresh( q_ok.string(), q_moved ).ok() );
        CHECK( t, q_moved.moved_slot_a );
        {
            biocore::BionAbWriter w2( cfg );
            biocore::BionRecoveryResult rec {};
            CHECK_EQ( t, w2.recover_latest( rec ).code(), Errc::Busy );
        }
        CHECK( t, w1.rollback_quarantined_slots( q_moved, biocore::BionSlotId::None ).ok() );
        {
            biocore::BionAbWriter w2( cfg );
            biocore::BionRecoveryResult rec {};
            CHECK( t, w2.recover_latest( rec ).ok() );
            CHECK_EQ( t, core::sha256_bytes_hex( rec.bytes.data(), rec.bytes.size() ), gen0_sha );
        }

        // 3. Rollback failure must set out.rollback_failed and report exact quarantine paths.
        CHECK( t, w1.quarantine_existing_slots_and_arm_fresh( q_fail.string(), q_moved ).ok() );
        const std::filesystem::path moved_away = tmp.path() / "moved_away_slot_A.bion";
        std::filesystem::rename( q_moved.slot_a_quarantine_path, moved_away );
        training::PromoteRequest req {};
        req.quarantine_slots_dir = q_fail.string();
        training::PromoteResult res {};
        training::promote_detail::rollback_if_quarantined( req, w1, q_moved, biocore::BionSlotId::None, res );
        CHECK( t, res.rollback_failed );
        CHECK( t, res.rollback_quarantine_paths.find( q_fail.string() ) != std::string::npos );
        CHECK( t, res.rollback_quarantine_paths.find( "slot_A.bion" ) != std::string::npos );
    }

    bool path_contains( const char* const p, const char* const needle ) noexcept
    {
        return ( p != nullptr ) && ( std::strstr( p, needle ) != nullptr );
    }

    int fail_second_move_and_restore_rename( const char* const src, const char* const dst ) noexcept
    {
        // Fail moving slot_B into quarantine and fail restoring slot_A from quarantine.
        if ( path_contains( src, "slot_B.bion" ) && path_contains( dst, "q_fail" ) )
        {
            errno = EIO;
            return -1;
        }
        if ( path_contains( src, "q_fail" ) && path_contains( dst, "slot_A.bion" ) )
        {
            errno = EIO;
            return -1;
        }
        return ::rename( src, dst );
    }

    int fail_second_move_only_rename( const char* const src, const char* const dst ) noexcept
    {
        if ( path_contains( src, "slot_B.bion" ) && path_contains( dst, "q_restore_ok" ) )
        {
            errno = EIO;
            return -1;
        }
        return ::rename( src, dst );
    }

    class ScopedCwd
    {
    public:
        explicit ScopedCwd( const std::filesystem::path& target )
          : prev_( std::filesystem::current_path() )
        {
            std::filesystem::current_path( target );
        }
        ~ScopedCwd()
        {
            std::error_code ec;
            std::filesystem::current_path( prev_, ec );
        }

    private:
        std::filesystem::path prev_;
    };

    void check_promote_c1_refusals_and_quarantine( TestRun& t,
                                                   const std::filesystem::path& tmp_root,
                                                   const std::filesystem::path& slot_dir,
                                                   const std::string& gen0_path,
                                                   const std::string& gen0_sha,
                                                   const std::string& gen1_path,
                                                   const std::string& gen1_sha,
                                                   const std::string& gen1_diff_path,
                                                   const std::string& gen1_diff_sha )
    {
        training::PromoteResult res {};
        training::PromoteRequest req_diff {};
        req_diff.candidate_path = gen1_diff_path;
        req_diff.expected_sha256 = gen1_diff_sha;
        req_diff.slot_dir = slot_dir.string();
        CHECK_EQ( t, training::promote_candidate_to_slot( req_diff, res ).code(), Errc::Invalid );
        CHECK( t, !res.already_active );

        training::PromoteRequest req0 {};
        req0.candidate_path = gen0_path;
        req0.expected_sha256 = gen0_sha;
        req0.slot_dir = slot_dir.string();
        CHECK_EQ( t, training::promote_candidate_to_slot( req0, res ).code(), Errc::Invalid );
        CHECK( t, !res.already_active );

        training::PromoteRequest req1_q {};
        req1_q.candidate_path = gen1_path;
        req1_q.expected_sha256 = gen1_sha;
        req1_q.slot_dir = slot_dir.string();
        req1_q.quarantine_slots_dir = ( tmp_root / "q_same" ).string();
        CHECK( t, training::promote_candidate_to_slot( req1_q, res ).ok() );
        CHECK( t, !res.already_active );
        CHECK( t, std::filesystem::exists( tmp_root / "q_same" / "slot_A.bion" ) );
        CHECK( t, std::filesystem::exists( tmp_root / "q_same" / "slot_B.bion" ) );
    }

    void test_promote_idempotent_retry_c1( TestRun& t )
    {
        const ScopedPromoteTempDir tmp( "promote_c1" );
        const std::filesystem::path slot_dir = tmp.path() / "slots";
        const std::filesystem::path cand_dir = tmp.path() / "cands";
        std::filesystem::create_directories( slot_dir );
        std::filesystem::create_directories( cand_dir );

        std::vector<uint8_t> gen0;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, gen0, gres ).ok() );
        biocore::CpuNeonFp64Backend backend;
        CHECK( t, backend.import_bion_v15( gen0.data(), gen0.size() ).ok() );
        std::vector<uint8_t> gen1;
        std::vector<uint8_t> gen1_diff;
        CHECK( t, training::export_bion_v15_checked( backend, 1.0e-9, 1uLL, 2000000uLL, gen1 ).ok() );
        CHECK( t, training::export_bion_v15_checked( backend, 1.0e-9, 1uLL, 3000000uLL, gen1_diff ).ok() );

        const std::string gen0_sha = core::sha256_bytes_hex( gen0.data(), gen0.size() );
        const std::string gen1_sha = core::sha256_bytes_hex( gen1.data(), gen1.size() );
        const std::string gen1_diff_sha = core::sha256_bytes_hex( gen1_diff.data(), gen1_diff.size() );
        CHECK( t, gen1_sha != gen1_diff_sha );

        const std::string gen0_path = ( cand_dir / "gen0.bion" ).string();
        const std::string gen1_path = ( cand_dir / "gen1.bion" ).string();
        const std::string gen1_diff_path = ( cand_dir / "gen1_diff.bion" ).string();
        CHECK( t, write_bytes_file( gen0_path, gen0 ) );
        CHECK( t, write_bytes_file( gen1_path, gen1 ) );
        CHECK( t, write_bytes_file( gen1_diff_path, gen1_diff ) );

        // Initial gen0 -> SlotA, then idempotent retry without --quarantine-slots.
        training::PromoteRequest req0 {};
        req0.candidate_path = gen0_path;
        req0.expected_sha256 = gen0_sha;
        req0.slot_dir = slot_dir.string();
        req0.allow_fresh_slots = true;
        training::PromoteResult res {};
        CHECK( t, training::promote_candidate_to_slot( req0, res ).ok() );
        CHECK( t, !res.already_active );
        CHECK_EQ( t, res.slot_id, biocore::BionSlotId::SlotA );

        req0.allow_fresh_slots = false;
        CHECK( t, training::promote_candidate_to_slot( req0, res ).ok() );
        CHECK( t, res.already_active );
        CHECK_EQ( t, res.slot_id, biocore::BionSlotId::SlotA );
        CHECK_EQ( t, res.slot_path, ( slot_dir / "slot_A.bion" ).string() );
        CHECK( t, training::format_promote_ok_line( res ).find( " already_active=1" ) != std::string::npos );
        CHECK( t, !std::filesystem::exists( slot_dir / "slot_B.bion" ) );

        // Promote gen1 -> SlotB, then simulate failed audit-log followed by successful idempotent retry.
        training::PromoteRequest req1 {};
        req1.candidate_path = gen1_path;
        req1.expected_sha256 = gen1_sha;
        req1.slot_dir = slot_dir.string();
        CHECK( t, training::promote_candidate_to_slot( req1, res ).ok() );
        CHECK_EQ( t, res.slot_id, biocore::BionSlotId::SlotB );

        req1.audit_path = ( tmp.path() / "no_such_dir" / "audit.log" ).string();
        CHECK( t, !training::promote_candidate_to_slot( req1, res ).ok() );

        req1.audit_path = ( tmp.path() / "audit.log" ).string();
        CHECK( t, training::promote_candidate_to_slot( req1, res ).ok() );
        CHECK( t, res.already_active );
        CHECK_EQ( t, res.slot_id, biocore::BionSlotId::SlotB );
        CHECK_EQ( t, res.slot_path, ( slot_dir / "slot_B.bion" ).string() );
        CHECK( t, std::filesystem::exists( req1.audit_path ) );

        // Slots before and after retry must remain byte-for-byte identical.
        std::vector<uint8_t> slot_a_bytes;
        std::vector<uint8_t> slot_b_bytes;
        CHECK( t, core::read_file_bytes( ( slot_dir / "slot_A.bion" ).string(), slot_a_bytes, bion::kHeaderBytes,
                                         training::kMaxBionFileBytes )
                      .ok() );
        CHECK( t, core::read_file_bytes( ( slot_dir / "slot_B.bion" ).string(), slot_b_bytes, bion::kHeaderBytes,
                                         training::kMaxBionFileBytes )
                      .ok() );
        CHECK( t, slot_a_bytes == gen0 );
        CHECK( t, slot_b_bytes == gen1 );

        check_promote_c1_refusals_and_quarantine( t, tmp.path(), slot_dir, gen0_path, gen0_sha, gen1_path, gen1_sha,
                                                  gen1_diff_path, gen1_diff_sha );
    }

    void test_quarantine_second_move_and_restore_failure_c2( TestRun& t )
    {
        const ScopedPromoteTempDir tmp( "quarantine_c2" );
        const std::filesystem::path slot_dir = tmp.path() / "slots";
        const std::filesystem::path q_fail = tmp.path() / "q_fail_direct";
        const std::filesystem::path q_ok = tmp.path() / "q_restore_ok";
        std::filesystem::create_directories( slot_dir );

        std::vector<uint8_t> gen0;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, gen0, gres ).ok() );
        CHECK( t, write_bytes_file( slot_dir / "slot_A.bion", gen0 ) );
        CHECK( t, write_bytes_file( slot_dir / "slot_B.bion", gen0 ) );

        // 1. Second move fails AND restore fails: out_moved must retain slot_A path and lock must be released.
        biocore::BionAbConfig cfg_fail {};
        cfg_fail.state_dir = slot_dir.string();
        cfg_fail.rename_fn = &fail_second_move_and_restore_rename;
        biocore::BionAbWriter w1( cfg_fail );
        biocore::BionQuarantinedSlots q_moved {};
        CHECK( t, !w1.quarantine_existing_slots_and_arm_fresh( q_fail.string(), q_moved ).ok() );
        CHECK( t, q_moved.moved_slot_a );
        CHECK( t, !q_moved.moved_slot_b );
        CHECK_EQ( t, q_moved.quarantine_dir, q_fail.string() );
        CHECK_EQ( t, q_moved.slot_a_quarantine_path, ( q_fail / "slot_A.bion" ).string() );
        CHECK( t, q_moved.slot_b_quarantine_path.empty() );
        CHECK( t, std::filesystem::exists( q_moved.slot_a_quarantine_path ) );
        CHECK( t, !w1.ready_for_writes() );
        {
            biocore::BionAbConfig cfg_probe {};
            cfg_probe.state_dir = slot_dir.string();
            biocore::BionAbWriter w_probe( cfg_probe );
            biocore::BionRecoveryResult rec {};
            CHECK( t, w_probe.recover_latest( rec ).ok() );
        }

        // 2. Same failure via promote_candidate_to_slot must surface rollback_failed + CRITICAL paths.
        const std::filesystem::path slot_dir2 = tmp.path() / "slots2";
        const std::filesystem::path cand_dir = tmp.path() / "cands";
        const std::filesystem::path q_fail2 = tmp.path() / "q_fail_promote";
        std::filesystem::create_directories( slot_dir2 );
        std::filesystem::create_directories( cand_dir );
        CHECK( t, write_bytes_file( slot_dir2 / "slot_A.bion", gen0 ) );
        CHECK( t, write_bytes_file( slot_dir2 / "slot_B.bion", gen0 ) );
        const std::string cand_path = ( cand_dir / "gen0.bion" ).string();
        CHECK( t, write_bytes_file( cand_path, gen0 ) );
        training::PromoteRequest req {};
        req.candidate_path = cand_path;
        req.expected_sha256 = core::sha256_bytes_hex( gen0.data(), gen0.size() );
        req.slot_dir = slot_dir2.string();
        req.quarantine_slots_dir = q_fail2.string();
        req.rename_fn = &fail_second_move_and_restore_rename;
        training::PromoteResult res {};
        CHECK( t, !training::promote_candidate_to_slot( req, res ).ok() );
        CHECK( t, res.rollback_failed );
        CHECK( t, res.rollback_quarantine_paths.find( q_fail2.string() ) != std::string::npos );
        CHECK( t, res.rollback_quarantine_paths.find( "slot_A.bion" ) != std::string::npos );
        CHECK( t, res.rollback_quarantine_paths.find( "slot_B.bion" ) == std::string::npos );

        // 3. Second move fails and restore succeeds: slot_A restored, out_moved cleared.
        const std::filesystem::path slot_dir3 = tmp.path() / "slots3";
        std::filesystem::create_directories( slot_dir3 );
        CHECK( t, write_bytes_file( slot_dir3 / "slot_A.bion", gen0 ) );
        CHECK( t, write_bytes_file( slot_dir3 / "slot_B.bion", gen0 ) );
        biocore::BionAbConfig cfg_ok {};
        cfg_ok.state_dir = slot_dir3.string();
        cfg_ok.rename_fn = &fail_second_move_only_rename;
        biocore::BionAbWriter w3( cfg_ok );
        biocore::BionQuarantinedSlots q_ok_moved {};
        CHECK( t, !w3.quarantine_existing_slots_and_arm_fresh( q_ok.string(), q_ok_moved ).ok() );
        CHECK( t, !q_ok_moved.moved_slot_a );
        CHECK( t, !q_ok_moved.moved_slot_b );
        CHECK( t, std::filesystem::exists( slot_dir3 / "slot_A.bion" ) );
    }

    void test_rollback_unlink_error_and_relative_quarantine_path( TestRun& t )
    {
        const ScopedPromoteTempDir tmp( "unlink_relq" );
        const std::filesystem::path slot_dir = tmp.path() / "slots";
        const std::filesystem::path cand_dir = tmp.path() / "cands";
        std::filesystem::create_directories( slot_dir );
        std::filesystem::create_directories( cand_dir );

        std::vector<uint8_t> gen0;
        biocore::Gen0SeedResult gres {};
        CHECK( t, biocore::build_gen0_seed_bion( biocore::Gen0SeedConfig {}, gen0, gres ).ok() );
        CHECK( t, write_bytes_file( slot_dir / "slot_A.bion", gen0 ) );

        // 1. rollback_quarantined_slots: ENOENT on unlink is ignored; non-ENOENT (EISDIR) is returned.
        biocore::BionAbConfig cfg {};
        cfg.state_dir = slot_dir.string();
        biocore::BionAbWriter w( cfg );
        biocore::BionQuarantinedSlots q_enoent {};
        CHECK( t, w.quarantine_existing_slots_and_arm_fresh( ( tmp.path() / "q_enoent" ).string(), q_enoent ).ok() );
        CHECK( t, w.rollback_quarantined_slots( q_enoent, biocore::BionSlotId::SlotB ).ok() );
        CHECK( t, std::filesystem::exists( slot_dir / "slot_A.bion" ) );

        biocore::BionQuarantinedSlots q_eisdir {};
        CHECK( t, w.quarantine_existing_slots_and_arm_fresh( ( tmp.path() / "q_eisdir" ).string(), q_eisdir ).ok() );
        std::filesystem::create_directory( slot_dir / "slot_B.bion" );
        CHECK_EQ( t, w.rollback_quarantined_slots( q_eisdir, biocore::BionSlotId::SlotB ).code(), Errc::Failed );
        CHECK( t, std::filesystem::exists( slot_dir / "slot_A.bion" ) );
        std::filesystem::remove( slot_dir / "slot_B.bion" );

        // 2. Relative non-existent --quarantine-slots q5 outside absolute --slot-dir must be accepted.
        const std::string cand_path = ( cand_dir / "gen0.bion" ).string();
        CHECK( t, write_bytes_file( cand_path, gen0 ) );
        const std::string gen0_sha = core::sha256_bytes_hex( gen0.data(), gen0.size() );
        {
            const ScopedCwd cwd_guard( tmp.path() );
            CHECK( t, !training::promote_detail::dirs_overlap( "q5", slot_dir.string() ) );
            CHECK( t, training::promote_detail::dirs_overlap( "slots/q5", slot_dir.string() ) );
            training::PromoteRequest req {};
            req.candidate_path = cand_path;
            req.expected_sha256 = gen0_sha;
            req.slot_dir = slot_dir.string();
            req.quarantine_slots_dir = "q5";
            training::PromoteResult res {};
            CHECK( t, training::promote_candidate_to_slot( req, res ).ok() );
            CHECK( t, std::filesystem::exists( tmp.path() / "q5" / "slot_A.bion" ) );
        }
    }
}  // namespace

void test_training_promote_card( TestRun& t )
{
    test_sha256_nist_vectors_and_byte_check( t );
    test_session_card_parse_and_t19( t );
    test_lesson_session_writes_card_and_enforces_base_card( t );
    test_phase2_live_rejects_invalid_curator_class_id( t );
    test_promote_candidate_to_slot( t );
    test_t17_phase2_invariants_and_comm_limit( t );
    test_promote_quarantine_slots_and_rollback( t );
    test_systemd_units_cli_contract( t );
    test_quarantine_lock_release_and_rollback_failure_report( t );
    test_promote_idempotent_retry_c1( t );
    test_quarantine_second_move_and_restore_failure_c2( t );
    test_rollback_unlink_error_and_relative_quarantine_path( t );
}
