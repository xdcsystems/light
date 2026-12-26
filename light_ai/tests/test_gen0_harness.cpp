// SPDX-License-Identifier: MIT
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "biocore/bio_engine.hpp"
#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "biocore/gen0_seed.hpp"
#include "biocore/social_reward_bridge.hpp"
#include "core/audit_log.hpp"
#include "core/ipc_contracts.hpp"
#include "gen0_seed_card.hpp"
#include "gen0_seed_cli.hpp"
#include "training_session_card.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    struct CollectAuditCtx
    {
        std::vector<core::AuditRecord> recs {};
    };

    Status collect_audit_cb( void* const ctx, const core::AuditRecord& rec ) noexcept
    {
        auto* const out = static_cast<CollectAuditCtx*>( ctx );
        if ( out == nullptr )
        {
            return make_status( Errc::Invalid, "null ctx" );
        }
        out->recs.push_back( rec );
        return {};
    }

    biocore::BioBackendInitConfig make_small_bio_cfg() noexcept
    {
        biocore::BioBackendInitConfig cfg {};
        cfg.active_neurons = 16u;
        cfg.active_compartments = 48u;
        cfg.active_synapses = 64u;
        cfg.min_axonal_delay_ticks = 10u;
        return cfg;
    }

    void check_social_reward_decode_and_clamp( TestRun& t )
    {
        // Exact endpoints and interior value.
        const ipc::EventSocialReward ev_pos { 1000uLL, 7uLL, 16384, 3u };
        const auto r_pos = biocore::decode_social_reward_payload( ev_pos );
        CHECK( t, r_pos.ok );
        CHECK( t, !r_pos.clamped );
        CHECK_EQ( t, r_pos.da_delta, 0.25f );

        const ipc::EventSocialReward ev_neg { 1001uLL, 8uLL, -16384, 4u };
        const auto r_neg = biocore::decode_social_reward_payload( ev_neg );
        CHECK( t, r_neg.ok );
        CHECK( t, !r_neg.clamped );
        CHECK_EQ( t, r_neg.da_delta, -0.25f );

        // Saturation beyond +/-0.25 sets clamped = true.
        const ipc::EventSocialReward ev_hi { 1002uLL, 9uLL, 65536, 5u };
        const auto r_hi = biocore::decode_social_reward_payload( ev_hi );
        CHECK( t, r_hi.ok );
        CHECK( t, r_hi.clamped );
        CHECK_EQ( t, r_hi.da_delta, 0.25f );

        const ipc::EventSocialReward ev_lo { 1003uLL, 10uLL, -65536, 6u };
        const auto r_lo = biocore::decode_social_reward_payload( ev_lo );
        CHECK( t, r_lo.ok );
        CHECK( t, r_lo.clamped );
        CHECK_EQ( t, r_lo.da_delta, -0.25f );

        // INT32_MIN fails closed.
        const ipc::EventSocialReward ev_min { 1004uLL, 11uLL, std::numeric_limits<int32_t>::min(), 7u };
        const auto r_min = biocore::decode_social_reward_payload( ev_min );
        CHECK( t, !r_min.ok );
        CHECK_EQ( t, static_cast<uint8_t>( r_min.reject_reason ),
                  static_cast<uint8_t>( biocore::SocialRewardReject::kInt32Min ) );

        // Bad type, bad len, null buf fail closed.
        uint8_t buf[24] {};
        std::memcpy( buf, &ev_pos, sizeof( ev_pos ) );
        const auto bad_null =
            biocore::decode_event_social_reward( static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ),
                                                 24u, nullptr );
        CHECK( t, !bad_null.ok );
        const auto bad_type =
            biocore::decode_event_social_reward( static_cast<uint16_t>( ipc::VoiceToCoreType::EventBargeIn ), 24u, buf );
        CHECK( t, !bad_type.ok );
        const auto bad_len = biocore::decode_event_social_reward(
            static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ), 23u, buf );
        CHECK( t, !bad_len.ok );
    }

    void check_bio_engine_social_reward_bridge( TestRun& t )
    {
        const biocore::BioBackendInitConfig cfg = make_small_bio_cfg();

        biocore::CpuNeonFp64Backend be_bridge {};
        biocore::CpuNeonFp64Backend be_direct {};
        CHECK( t, be_bridge.init( cfg ).ok() );
        CHECK( t, be_direct.init( cfg ).ok() );

        biocore::BioEngine eng_bridge {};
        biocore::BioEngine eng_direct {};
        CHECK( t, eng_bridge.init( be_bridge, 32u, 96u, 128u ).ok() );
        CHECK( t, eng_direct.init( be_direct, 32u, 96u, 128u ).ok() );

        core::AuditLog audit {};
        eng_bridge.set_audit_log( &audit );

        // Push 1 valid + 1 INT32_MIN + 1 wrong-type into MpmcRing256<64>, bounded drain.
        ipc::MpmcRing256<64> ring {};
        ipc::ring_init( ring );
        const ipc::EventSocialReward good_ev { 5000uLL, 77uLL, 65536, 12u };  // +1.0 -> clamped +0.25
        const ipc::EventSocialReward bad_ev { 5001uLL, 78uLL, std::numeric_limits<int32_t>::min(), 13u };
        CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ), good_ev ) );
        CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ), bad_ev ) );
        const uint32_t dummy = 0x1234u;
        CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::EventBargeIn ), dummy ) );

        biocore::SocialRewardDrainStats stats {};
        const uint32_t popped = eng_bridge.drain_voice_social_rewards( ring, 8u, stats );
        CHECK_EQ( t, popped, 3u );
        CHECK_EQ( t, stats.accepted, 1u );
        CHECK_EQ( t, stats.clamped, 1u );
        CHECK_EQ( t, stats.rejected, 2u );
        CHECK( t, eng_bridge.has_pending_social_reward() );
        CHECK_EQ( t, eng_bridge.pending_social_reward_da(), 0.25f );

        // Step with QuietWatch (da_stdp_gate == 0): pending reward must stay latched and not fire STDP.
        biocore::FastStepConfig quiet_cfg {};
        quiet_cfg.da_stdp_gate = 0u;
        const biocore::SensorySpikeBatch empty_spikes {};
        biocore::FastStepMetrics m_quiet {};
        CHECK( t, eng_bridge.step_fused( quiet_cfg, empty_spikes, m_quiet ).ok() );
        CHECK( t, eng_bridge.has_pending_social_reward() );
        CHECK( t, eng_direct.step_fused( quiet_cfg, empty_spikes, m_quiet ).ok() );

        // Non-finite cfg.da_delta must fail closed without consuming pending_social_da_.
        biocore::FastStepConfig nan_cfg {};
        nan_cfg.da_stdp_gate = 1u;
        nan_cfg.da_delta = std::numeric_limits<float>::quiet_NaN();
        CHECK_EQ( t, eng_bridge.step_fused( nan_cfg, empty_spikes, m_quiet ).code(), Errc::Invalid );
        CHECK( t, eng_bridge.has_pending_social_reward() );

        // Awake step: bridge merges pending +0.25 and runs slow STDP, matching direct +0.25 bit-for-bit.
        biocore::FastStepConfig awake_bridge {};
        awake_bridge.da_stdp_gate = 1u;
        awake_bridge.run_slow_stdp = 0u;
        biocore::FastStepConfig awake_direct = awake_bridge;
        awake_direct.da_delta = 0.25f;
        awake_direct.run_slow_stdp = 1u;

        biocore::FastStepMetrics m_b {};
        biocore::FastStepMetrics m_d {};
        CHECK( t, eng_bridge.step_fused( awake_bridge, empty_spikes, m_b ).ok() );
        CHECK( t, eng_direct.step_fused( awake_direct, empty_spikes, m_d ).ok() );
        CHECK( t, !eng_bridge.has_pending_social_reward() );
        CHECK_EQ( t, be_bridge.compute_state_digest().fnv1a_64, be_direct.compute_state_digest().fnv1a_64 );

        // Verify audit log recorded 1 applied + 2 rejected records with unbroken CRC chain.
        CollectAuditCtx col {};
        CHECK( t, audit.flush( &collect_audit_cb, &col, 16u ).ok() );
        CHECK_EQ( t, col.recs.size(), 3u );
        CHECK( t, core::verify_audit_chain( col.recs.data(), col.recs.size(), 1uLL, 0u ) );
        CHECK_EQ( t, col.recs[0].kind, static_cast<uint16_t>( core::AuditEventKind::SocialRewardApplied ) );
        CHECK_EQ( t, col.recs[0].flags, core::kAuditFlagClamped );
        CHECK_EQ( t, col.recs[1].kind, static_cast<uint16_t>( core::AuditEventKind::SocialRewardRejected ) );
        CHECK_EQ( t, col.recs[2].kind, static_cast<uint16_t>( core::AuditEventKind::SocialRewardRejected ) );
    }

    void check_bounded_drain_and_cumulative_clamp( TestRun& t )
    {
        biocore::CpuNeonFp64Backend be {};
        CHECK( t, be.init( make_small_bio_cfg() ).ok() );
        biocore::BioEngine eng {};
        CHECK( t, eng.init( be, 32u, 96u, 128u ).ok() );

        core::AuditLog audit {};
        eng.set_audit_log( &audit );

        // Push two +0.20 (raw_q16 = 13107) rewards: neither individually clamped, cumulative hits +0.25.
        ipc::MpmcRing256<64> ring {};
        ipc::ring_init( ring );
        const ipc::EventSocialReward ev_a { 100uLL, 1uLL, 13107, 1u };
        const ipc::EventSocialReward ev_b { 101uLL, 2uLL, 13107, 2u };
        CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ), ev_a ) );
        CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ), ev_b ) );

        biocore::SocialRewardDrainStats cum_st {};
        CHECK_EQ( t, eng.drain_voice_social_rewards( ring, 8u, cum_st ), 2u );
        CHECK_EQ( t, cum_st.accepted, 2u );
        CHECK_EQ( t, cum_st.clamped, 1u );
        CHECK_EQ( t, eng.pending_social_reward_da(), 0.25f );

        // Bounded drain: fill all 64 slots, drain 5 first, then drain remaining 59 with cap > 64.
        for ( uint32_t i = 0u; i < 64u; ++i )
        {
            const ipc::EventSocialReward ev { 200uLL + i, i, 64, i };
            CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::EventSocialReward ), ev ) );
        }
        biocore::SocialRewardDrainStats partial_st {};
        CHECK_EQ( t, eng.drain_voice_social_rewards( ring, 5u, partial_st ), 5u );
        CHECK_EQ( t, partial_st.accepted, 5u );

        biocore::SocialRewardDrainStats rest_st {};
        CHECK_EQ( t, eng.drain_voice_social_rewards( ring, 200u, rest_st ), 59u );
        CHECK_EQ( t, rest_st.accepted, 59u );

        // Blow-up fault must clear pending_social_da_ and emit an InvariantAbort audit record.
        const std::array<uint16_t, 1u> idx = { { 2u } };
        const std::array<float, 1u> cur = { { 2000.0f } };
        const biocore::SensorySpikeBatch stiff { idx.data(), 1u, cur.data(), 1u };
        biocore::FastStepConfig fcfg {};
        fcfg.dt_ms = 0.025;
        fcfg.fused_k = 1u;
        biocore::FastStepMetrics metrics {};
        CHECK_EQ( t, eng.step_fused( fcfg, stiff, metrics ).code(), Errc::BlowUpDetected );
        CHECK( t, eng.faulted() );
        CHECK( t, !eng.has_pending_social_reward() );

        CollectAuditCtx col {};
        CHECK( t, audit.flush( &collect_audit_cb, &col, 256u ).ok() );
        CHECK_EQ( t, col.recs.size(), 67u );
        CHECK( t, core::verify_audit_chain( col.recs.data(), col.recs.size(), 1uLL, 0u ) );
        CHECK_EQ( t, col.recs.back().kind, static_cast<uint16_t>( core::AuditEventKind::InvariantAbort ) );
        CHECK_EQ( t, col.recs.back().payload_c, 6u );
    }

    void check_gen0_seed_roundtrip_and_ab_recovery( TestRun& t )
    {
        biocore::Gen0SeedConfig cfg {};
        cfg.seed = 0xCAFEBABE12345678uLL;
        cfg.timestamp_utc_ns = 0uLL;
        cfg.active_neurons = 256u;
        cfg.comps_per_neuron = 3u;
        cfg.active_synapses = 1024u;
        cfg.min_axonal_delay_ticks = 10u;

        std::vector<uint8_t> bytes_a;
        std::vector<uint8_t> bytes_b;
        biocore::Gen0SeedResult info_a {};
        biocore::Gen0SeedResult info_b {};
        CHECK( t, biocore::build_gen0_seed_bion( cfg, bytes_a, info_a ).ok() );
        CHECK( t, biocore::build_gen0_seed_bion( cfg, bytes_b, info_b ).ok() );
        CHECK( t, bytes_a == bytes_b );
        CHECK_EQ( t, info_a.state_digest, info_b.state_digest );
        CHECK_EQ( t, info_a.active_neurons, 256u );
        CHECK_EQ( t, info_a.rng_state.runtime_stochastic_enabled, 0u );

        // BionAbWriter seed & cold-boot recovery round-trip.
        const std::filesystem::path ab_dir =
            std::filesystem::path( "/tmp" ) /
            ( "light_ai_gen0_ab_" + std::to_string( static_cast<long>( ::getpid() ) ) );
        std::error_code ec;
        std::filesystem::remove_all( ab_dir, ec );
        std::filesystem::create_directories( ab_dir, ec );
        {
            biocore::BionAbConfig ab_cfg {};
            ab_cfg.state_dir = ab_dir.string();
            ab_cfg.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
            {
                biocore::BionAbWriter writer( ab_cfg );
                CHECK( t, writer.arm_fresh_state().ok() );
                biocore::BionSlotId slot = biocore::BionSlotId::None;
                CHECK( t, writer.write_next_slot( bytes_a.data(), static_cast<uint64_t>( bytes_a.size() ), slot ).ok() );
                CHECK_EQ( t, static_cast<uint8_t>( slot ), static_cast<uint8_t>( biocore::BionSlotId::SlotA ) );
            }

            biocore::BionAbWriter reader( std::move( ab_cfg ) );
            biocore::BionRecoveryResult rec {};
            CHECK( t, reader.recover_latest( rec ).ok() );
            CHECK_EQ( t, static_cast<uint8_t>( rec.active_slot ), static_cast<uint8_t>( biocore::BionSlotId::SlotA ) );
            CHECK_EQ( t, rec.generation_id, 0uLL );
            CHECK( t, rec.bytes == bytes_a );
            biocore::Gen0SeedResult loaded_info {};
            CHECK( t, biocore::verify_gen0_seed_bion( rec.bytes.data(), static_cast<uint64_t>( rec.bytes.size() ),
                                                      loaded_info )
                          .ok() );
        }
        std::filesystem::remove_all( ab_dir, ec );

        // Distinct seed changes RNG state while preserving valid .bion v15.
        cfg.seed = 0xDEADBEEF87654321uLL;
        std::vector<uint8_t> bytes_c;
        biocore::Gen0SeedResult info_c {};
        CHECK( t, biocore::build_gen0_seed_bion( cfg, bytes_c, info_c ).ok() );
        CHECK( t, bytes_c != bytes_a );
        CHECK( t, info_c.rng_state.s[0] != info_a.rng_state.s[0] );

        // Corrupt 1 byte -> verify_gen0_seed_bion must fail closed without mutating out_info.
        bytes_a[bytes_a.size() / 2u] ^= 0xFFu;
        biocore::Gen0SeedResult untouched {};
        untouched.active_neurons = 777u;
        CHECK( t, !biocore::verify_gen0_seed_bion( bytes_a.data(), static_cast<uint64_t>( bytes_a.size() ), untouched )
                       .ok() );
        CHECK_EQ( t, untouched.active_neurons, 777u );

        // Invalid config must fail closed without mutating out_bytes.
        biocore::Gen0SeedConfig bad_cfg = cfg;
        bad_cfg.active_neurons = 0u;
        const std::size_t prev_sz = bytes_c.size();
        CHECK( t, !biocore::build_gen0_seed_bion( bad_cfg, bytes_c, info_c ).ok() );
        CHECK_EQ( t, bytes_c.size(), prev_sz );
    }

    int run_gen0_cli_case( const std::initializer_list<const char*> raw_args, gen0_cli::CliArgs& out,
                           std::string& err )
    {
        std::vector<std::string> storage;
        storage.reserve( raw_args.size() + 1u );
        storage.emplace_back( "gen0_seed_writer" );
        for ( const char* const a : raw_args )
        {
            storage.emplace_back( a );
        }
        std::vector<char*> argv;
        argv.reserve( storage.size() );
        for ( std::string& item : storage )
        {
            argv.push_back( item.data() );
        }
        const int prc = gen0_cli::parse_cli( static_cast<int>( argv.size() ), argv.data(), out, err );
        if ( prc != gen0_cli::kExitOk )
        {
            return prc;
        }
        if ( out.help_requested )
        {
            return gen0_cli::kExitOk;
        }
        return gen0_cli::validate_cli( out, err );
    }

    void check_gen0_cli_fail_closed( TestRun& t )
    {
        // B2: --ab-dir "" must fail closed with exit code 2 (kExitBadCli).
        {
            gen0_cli::CliArgs args {};
            std::string err;
            const int rc = run_gen0_cli_case( { "--out", "/tmp/g.bion", "--ab-dir", "" }, args, err );
            CHECK_EQ( t, rc, gen0_cli::kExitBadCli );
            CHECK( t, args.seen_ab_dir );
            CHECK( t, !err.empty() );
        }
        // Valid --ab-dir (with or without trailing slash) passes validation.
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t, run_gen0_cli_case( { "--out", "/tmp/g.bion", "--ab-dir", "/tmp/ab_dir" }, args, err ),
                      gen0_cli::kExitOk );
            CHECK( t, args.seen_ab_dir );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t, run_gen0_cli_case( { "--out", "/tmp/g.bion", "--ab-dir", "/tmp/ab_dir/" }, args, err ),
                      gen0_cli::kExitOk );
        }
        // Empty string values for other path/numeric flags and duplicates must fail closed.
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t, run_gen0_cli_case( { "--out", "" }, args, err ), gen0_cli::kExitBadCli );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t, run_gen0_cli_case( { "--out", "/tmp/g.bion", "--audit-log", "" }, args, err ),
                      gen0_cli::kExitBadCli );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t, run_gen0_cli_case( { "--verify-only", "" }, args, err ), gen0_cli::kExitBadCli );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t, run_gen0_cli_case( { "--out", "/tmp/g.bion", "--seed", "" }, args, err ),
                      gen0_cli::kExitBadCli );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t,
                      run_gen0_cli_case( { "--out", "/tmp/g.bion", "--ab-dir", "/tmp/a", "--ab-dir", "/tmp/b" }, args,
                                         err ),
                      gen0_cli::kExitBadCli );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t, run_gen0_cli_case( { "--verify-only", "/tmp/g.bion", "--ab-dir", "/tmp/ab" }, args, err ),
                      gen0_cli::kExitBadCli );
        }
        CHECK( t, !gen0_cli::valid_dir_path( "" ) );
        CHECK( t, !gen0_cli::valid_dir_path( std::string_view( "a\0b", 3u ) ) );
        CHECK( t, gen0_cli::valid_dir_path( "/tmp/ab/" ) );
    }
    void check_gen0_card_cli_rules( TestRun& t )
    {
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t,
                      run_gen0_cli_case( { "--out", "/tmp/g.bion", "--card", "/tmp/g.bion.card" }, args, err ),
                      gen0_cli::kExitOk );
            CHECK( t, args.seen_card );
            CHECK_EQ( t, args.card_path, std::string( "/tmp/g.bion.card" ) );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t,
                      run_gen0_cli_case( { "--emit-card-existing", "/tmp/g.bion", "--card", "/tmp/g.bion.card",
                                           "--seed", "42" },
                                         args, err ),
                      gen0_cli::kExitOk );
            CHECK( t, args.seen_emit_card_existing );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t, run_gen0_cli_case( { "--emit-card-existing", "/tmp/g.bion" }, args, err ),
                      gen0_cli::kExitBadCli );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t,
                      run_gen0_cli_case( { "--emit-card-existing", "/tmp/g.bion", "--card", "/tmp/g.card",
                                           "--out", "/tmp/other.bion" },
                                         args, err ),
                      gen0_cli::kExitBadCli );
        }
        {
            gen0_cli::CliArgs args {};
            std::string err;
            CHECK_EQ( t,
                      run_gen0_cli_case( { "--verify-only", "/tmp/g.bion", "--card", "/tmp/g.card" }, args, err ),
                      gen0_cli::kExitBadCli );
        }
    }

    void check_gen0_card_t19_and_existing_mode( TestRun& t )
    {
        const std::filesystem::path dir =
            std::filesystem::temp_directory_path() / ( "aurora_gen0_card_b1_" + std::to_string( ::getpid() ) );
        std::error_code ec;
        std::filesystem::remove_all( dir, ec );
        std::filesystem::create_directories( dir, ec );

        biocore::Gen0SeedConfig cfg {};
        cfg.seed = 0x123456789ABCDEF0uLL;
        cfg.timestamp_utc_ns = 1700000000000000000uLL;
        cfg.active_neurons = 32u;
        cfg.comps_per_neuron = 3u;
        cfg.active_synapses = 64u;
        std::vector<uint8_t> bion_bytes;
        biocore::Gen0SeedResult info {};
        CHECK( t, biocore::build_gen0_seed_bion( cfg, bion_bytes, info ).ok() );

        const std::string bion_path = ( dir / "gen0.bion" ).string();
        const std::string card_path = ( dir / "gen0.bion.card" ).string();
        CHECK( t, gen0_cli::write_bytes_atomic( bion_path, bion_bytes.data(), bion_bytes.size() ).ok() );
        CHECK( t, gen0_cli::write_gen0_session_card_atomic( cfg, bion_bytes, info, card_path ).ok() );

        training::SessionCard verified {};
        CHECK( t, training::verify_genome_bytes_against_card( card_path, bion_bytes, verified ).ok() );
        CHECK_EQ( t, static_cast<int>( verified.kind ), static_cast<int>( training::SessionCardKind::Gen0 ) );
        CHECK_EQ( t, verified.result_generation, 0uLL );
        CHECK_EQ( t, verified.gen0_seed, cfg.seed );
        CHECK_EQ( t, verified.gen0_neurons, static_cast<uint32_t>( info.active_neurons ) );
        CHECK_EQ( t, verified.gen0_compartments, static_cast<uint32_t>( info.active_compartments ) );
        CHECK_EQ( t, verified.gen0_synapses, static_cast<uint32_t>( info.active_synapses ) );
        CHECK_EQ( t, verified.gen0_timestamp_ns, cfg.timestamp_utc_ns );

        biocore::Gen0SeedResult zero_syn_info = info;
        zero_syn_info.active_synapses = 0u;
        std::string ignored_text;
        CHECK_EQ( t, gen0_cli::format_gen0_session_card( cfg, bion_bytes, zero_syn_info, ignored_text ).code(),
                  Errc::Invalid );

        const std::string existing_card_path = ( dir / "existing.card" ).string();
        biocore::Gen0SeedResult emitted_info {};
        CHECK( t, gen0_cli::emit_gen0_card_for_existing_file( cfg, bion_path, existing_card_path, emitted_info ).ok() );
        training::SessionCard verified_existing {};
        CHECK( t, training::verify_genome_bytes_against_card( existing_card_path, bion_bytes, verified_existing ).ok() );

        biocore::Gen0SeedConfig wrong_cfg = cfg;
        wrong_cfg.seed += 1uLL;
        const std::string bad_seed_card = ( dir / "bad_seed.card" ).string();
        CHECK_EQ( t, gen0_cli::emit_gen0_card_for_existing_file( wrong_cfg, bion_path, bad_seed_card, emitted_info ).code(),
                  Errc::Invalid );
        CHECK( t, !std::filesystem::exists( bad_seed_card, ec ) );

        std::vector<uint8_t> tampered = bion_bytes;
        tampered.back() ^= 0x01u;
        const std::string tampered_path = ( dir / "tampered.bion" ).string();
        const std::string tampered_card = ( dir / "tampered.card" ).string();
        CHECK( t, gen0_cli::write_bytes_atomic( tampered_path, tampered.data(), tampered.size() ).ok() );
        CHECK_EQ( t, gen0_cli::emit_gen0_card_for_existing_file( cfg, tampered_path, tampered_card, emitted_info ).code(),
                  Errc::Invalid );
        CHECK( t, !std::filesystem::exists( tampered_card, ec ) );

        std::filesystem::remove_all( dir, ec );
    }
}  // namespace

void test_gen0_harness( TestRun& t )
{
    check_social_reward_decode_and_clamp( t );
    check_bio_engine_social_reward_bridge( t );
    check_bounded_drain_and_cumulative_clamp( t );
    check_gen0_seed_roundtrip_and_ab_recovery( t );
    check_gen0_cli_fail_closed( t );
    check_gen0_card_cli_rules( t );
    check_gen0_card_t19_and_existing_mode( t );
}
