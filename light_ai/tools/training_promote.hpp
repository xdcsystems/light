// SPDX-License-Identifier: MIT
// tools/training_promote.hpp
// T16 --promote atomic A/B slot promotion with byte-level SHA-256 verification, optional slot quarantine,
// and Linux comm helper.

#pragma once

#ifdef __linux__
#include <sys/prctl.h>
#endif

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "biocore/bion_ab_writer.hpp"
#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/audit_log.hpp"
#include "core/bion_format.hpp"
#include "core/crc32c.hpp"
#include "core/file_io.hpp"
#include "core/perf_clock.hpp"
#include "core/sha256.hpp"
#include "core/status.hpp"
#include "platform/audit_file_sink.hpp"
#include "training_harness_io.hpp"
#include "training_session_card.hpp"

namespace training
{
    // Linux /proc/<pid>/comm limit is TASK_COMM_LEN - 1 == 15 characters.
    // "training_harness" is 16 characters, so we set comm to "aurora-train" (12 chars)
    // so aurora-guard can match --core-comm=aurora-train cleanly without touching modules/guard.
    inline constexpr const char* kTrainingProcessComm = "aurora-train";
    inline constexpr std::size_t kLinuxTaskCommMaxLen = 15u;

    inline void set_training_process_comm() noexcept
    {
#ifdef __linux__
        static_cast<void>( ::prctl( PR_SET_NAME, kTrainingProcessComm, 0uL, 0uL, 0uL ) );
#endif
    }

    struct PromoteRequest
    {
        std::string candidate_path;
        std::string expected_sha256;
        std::string slot_dir;
        std::string quarantine_slots_dir;
        std::string session_card_path;
        std::string emmc_backup_dir;
        std::string audit_path;
        bool allow_fresh_slots = false;
        biocore::BionRenameFn rename_fn = nullptr;
    };

    struct PromoteResult
    {
        biocore::BionSlotId slot_id = biocore::BionSlotId::None;
        std::string slot_path;
        uint64_t generation_id = 0uLL;
        std::string sha256;
        uint32_t crc32c = 0u;
        bool already_active = false;
        bool rollback_failed = false;
        std::string rollback_quarantine_paths;
    };

    namespace promote_detail
    {
        inline bool normalize_abs_path( const std::string& raw, std::filesystem::path& out )
        {
            std::error_code ec;
            const std::filesystem::path abs_p = std::filesystem::absolute( raw, ec );
            if ( ec )
            {
                return false;
            }
            out = std::filesystem::weakly_canonical( abs_p, ec );
            if ( ec )
            {
                return false;
            }
            out = out.lexically_normal();
            return true;
        }

        inline bool is_candidate_inside_slot_dir( const std::string& candidate_path, const std::string& slot_dir )
        {
            std::filesystem::path p_cand;
            std::filesystem::path p_dir;
            if ( !normalize_abs_path( candidate_path, p_cand ) || !normalize_abs_path( slot_dir, p_dir ) )
            {
                return true;
            }
            const std::filesystem::path rel = p_cand.lexically_relative( p_dir );
            if ( rel.empty() )
            {
                return true;
            }
            const std::string rel_str = rel.generic_string();
            return ( rel_str != ".." ) && ( rel_str.rfind( "../", 0u ) != 0u );
        }

        inline bool dirs_overlap( const std::string& dir_a, const std::string& dir_b )
        {
            return is_candidate_inside_slot_dir( dir_a, dir_b ) || is_candidate_inside_slot_dir( dir_b, dir_a );
        }

        inline std::string slot_filename_for_id( const biocore::BionSlotId id )
        {
            if ( id == biocore::BionSlotId::SlotA )
            {
                return "slot_A.bion";
            }
            if ( id == biocore::BionSlotId::SlotB )
            {
                return "slot_B.bion";
            }
            return {};
        }

        inline Status verify_promoted_slot_sha256( const std::string& slot_path, const std::string& expected_sha256 )
        {
            std::vector<uint8_t> written_bytes;
            const Status rst =
                core::read_file_bytes( slot_path, written_bytes, bion::kHeaderBytes, kMaxBionFileBytes );
            if ( !rst.ok() )
            {
                return rst;
            }
            const std::string actual_sha = core::sha256_bytes_hex( written_bytes.data(), written_bytes.size() );
            if ( actual_sha != expected_sha256 )
            {
                return make_status( Errc::Failed, "promoted slot post-write SHA-256 verification failed" );
            }
            return {};
        }

        inline Status record_promote_audit_if_requested( const std::string& audit_path,
                                                         const uint64_t generation_id,
                                                         const uint32_t crc32c )
        {
            if ( audit_path.empty() )
            {
                return {};
            }
            core::AuditLog audit_log;
            light_ai::platform::AuditFileSink audit_sink;
            uint64_t last_seq = 0uLL;
            uint32_t last_crc = 0u;
            const Status ost = audit_sink.open( audit_path, last_seq, last_crc );
            if ( !ost.ok() )
            {
                return ost;
            }
            if ( last_seq > 0uLL )
            {
                audit_log.seed_chain( last_seq, last_crc );
            }
            const uint64_t now_ns = static_cast<uint64_t>( steady_now_us() ) * 1000uLL;
            const Status rst =
                record_checkpoint_saved_audit( &audit_log, &audit_sink, now_ns, generation_id, 0uLL, crc32c );
            const Status fst = audit_sink.close();
            return rst.ok() ? fst : rst;
        }

        inline bool is_active_nvme_slot_recovery( const biocore::BionRecoveryResult& rec ) noexcept
        {
            const bool is_a = ( rec.active_slot == biocore::BionSlotId::SlotA ) &&
                              ( rec.source == biocore::RecoverySource::SlotA );
            const bool is_b = ( rec.active_slot == biocore::BionSlotId::SlotB ) &&
                              ( rec.source == biocore::RecoverySource::SlotB );
            return is_a || is_b;
        }

        inline Status prepare_ab_writer( const PromoteRequest& req,
                                         const uint64_t cand_gen,
                                         const std::string& cand_sha,
                                         biocore::BionAbWriter& writer,
                                         biocore::BionQuarantinedSlots& out_quarantined,
                                         bool& out_already_active,
                                         biocore::BionSlotId& out_active_slot )
        {
            out_quarantined = {};
            out_already_active = false;
            out_active_slot = biocore::BionSlotId::None;
            if ( !req.quarantine_slots_dir.empty() )
            {
                return writer.quarantine_existing_slots_and_arm_fresh( req.quarantine_slots_dir, out_quarantined );
            }
            biocore::BionRecoveryResult rec {};
            const Status rst = writer.recover_latest( rec );
            if ( rst.ok() )
            {
                if ( ( cand_gen == rec.generation_id ) && is_active_nvme_slot_recovery( rec ) )
                {
                    const std::string active_sha = core::sha256_bytes_hex( rec.bytes.data(), rec.bytes.size() );
                    if ( active_sha == cand_sha )
                    {
                        out_already_active = true;
                        out_active_slot = rec.active_slot;
                        return {};
                    }
                }
                if ( cand_gen <= rec.generation_id )
                {
                    return make_status( Errc::Invalid,
                                        "candidate generation_id is not greater than active slot generation_id "
                                        "(pass --quarantine-slots <dir> to quarantine existing slots)" );
                }
                return {};
            }
            if ( !req.allow_fresh_slots )
            {
                return make_status( Errc::Invalid,
                                    "slot directory has no existing A/B slots (pass --allow-fresh-slots to initialize)" );
            }
            return writer.arm_fresh_state();
        }

        inline Status complete_already_active_promote( const PromoteRequest& req,
                                                       const biocore::BionSlotId active_slot,
                                                       const uint64_t cand_gen,
                                                       const std::string& actual_sha,
                                                       const uint32_t actual_crc,
                                                       PromoteResult& out )
        {
            const std::string slot_fname = slot_filename_for_id( active_slot );
            if ( slot_fname.empty() )
            {
                return make_status( Errc::Failed, "unexpected active slot id returned by BionAbWriter" );
            }
            const std::string slot_path = io_detail::join_dir_file( req.slot_dir, slot_fname );
            const Status ast = record_promote_audit_if_requested( req.audit_path, cand_gen, actual_crc );
            if ( !ast.ok() )
            {
                return ast;
            }
            out.slot_id = active_slot;
            out.slot_path = slot_path;
            out.generation_id = cand_gen;
            out.sha256 = actual_sha;
            out.crc32c = actual_crc;
            out.already_active = true;
            return {};
        }

        inline Status load_and_verify_promote_candidate( const PromoteRequest& req,
                                                         std::vector<uint8_t>& out_bytes,
                                                         uint64_t& out_gen,
                                                         std::string& out_sha,
                                                         uint32_t& out_crc )
        {
            if ( req.candidate_path.empty() || req.slot_dir.empty() )
            {
                return make_status( Errc::Invalid, "--promote requires candidate path and --slot-dir" );
            }
            if ( !is_valid_sha256_hex( req.expected_sha256 ) )
            {
                return make_status( Errc::Invalid, "--promote requires valid 64-hex --expected-sha256" );
            }
            if ( is_candidate_inside_slot_dir( req.candidate_path, req.slot_dir ) )
            {
                return make_status( Errc::Invalid, "--promote candidate must reside outside --slot-dir (T16)" );
            }
            if ( !req.quarantine_slots_dir.empty() && dirs_overlap( req.quarantine_slots_dir, req.slot_dir ) )
            {
                return make_status( Errc::Invalid, "--quarantine-slots must be strictly outside --slot-dir" );
            }
            const Status fst =
                core::read_file_bytes( req.candidate_path, out_bytes, bion::kHeaderBytes, kMaxBionFileBytes );
            if ( !fst.ok() )
            {
                return fst;
            }
            out_sha = core::sha256_bytes_hex( out_bytes.data(), out_bytes.size() );
            if ( out_sha != req.expected_sha256 )
            {
                return make_status( Errc::Invalid, "candidate byte-level SHA-256 mismatch (T16)" );
            }
            out_crc = core::crc32c( out_bytes.data(), out_bytes.size() );
            const Status gst = extract_bion_generation_id( out_bytes, out_gen );
            if ( !gst.ok() )
            {
                return gst;
            }
            biocore::CpuNeonFp64Backend validator_backend;
            const Status ist = validator_backend.import_bion_v15( out_bytes.data(), out_bytes.size() );
            if ( !ist.ok() )
            {
                return make_status( Errc::Invalid, "candidate .bion failed BioCore import validation" );
            }
            if ( !req.session_card_path.empty() )
            {
                SessionCard card {};
                return verify_genome_bytes_against_card( req.session_card_path, out_bytes, card );
            }
            return {};
        }

        inline std::string format_quarantine_locations( const biocore::BionQuarantinedSlots& q )
        {
            std::string loc = "dir=" + q.quarantine_dir;
            if ( q.moved_slot_a )
            {
                loc += " slot_A=" + q.slot_a_quarantine_path;
            }
            if ( q.moved_slot_b )
            {
                loc += " slot_B=" + q.slot_b_quarantine_path;
            }
            return loc;
        }

        inline void rollback_if_quarantined( const PromoteRequest& req,
                                             biocore::BionAbWriter& writer,
                                             const biocore::BionQuarantinedSlots& quarantined,
                                             const biocore::BionSlotId written_slot,
                                             PromoteResult& out )
        {
            if ( req.quarantine_slots_dir.empty() )
            {
                return;
            }
            const Status rb_st = writer.rollback_quarantined_slots( quarantined, written_slot );
            if ( !rb_st.ok() )
            {
                out.rollback_failed = true;
                out.rollback_quarantine_paths = format_quarantine_locations( quarantined );
            }
        }
    }  // namespace promote_detail

    // T16: Atomically promotes a verified candidate .bion file into the next inactive A/B slot.
    // Performs byte-level SHA-256 verification, full BioCore .bion import validation, optional T19 card check,
    // optional locked slot quarantine with rollback on failure, atomic BionAbWriter write, and post-write SHA-256 readback.
    inline Status promote_candidate_to_slot( const PromoteRequest& req, PromoteResult& out )
    {
        out = {};
        std::vector<uint8_t> cand_bytes;
        uint64_t cand_gen = 0uLL;
        std::string actual_sha;
        uint32_t actual_crc = 0u;
        const Status lst =
            promote_detail::load_and_verify_promote_candidate( req, cand_bytes, cand_gen, actual_sha, actual_crc );
        if ( !lst.ok() )
        {
            return lst;
        }
        biocore::BionAbConfig ab_cfg {};
        ab_cfg.state_dir = req.slot_dir;
        ab_cfg.emmc_backup_dir = req.emmc_backup_dir;
        ab_cfg.read_only_slots = false;
        ab_cfg.rename_fn = req.rename_fn;
        biocore::BionAbWriter writer( ab_cfg );
        biocore::BionQuarantinedSlots quarantined {};
        bool already_active = false;
        biocore::BionSlotId active_slot = biocore::BionSlotId::None;
        const Status pst = promote_detail::prepare_ab_writer( req, cand_gen, actual_sha, writer, quarantined,
                                                              already_active, active_slot );
        if ( !pst.ok() )
        {
            if ( quarantined.moved_slot_a || quarantined.moved_slot_b )
            {
                out.rollback_failed = true;
                out.rollback_quarantine_paths = promote_detail::format_quarantine_locations( quarantined );
            }
            return pst;
        }
        if ( already_active )
        {
            return promote_detail::complete_already_active_promote( req, active_slot, cand_gen, actual_sha,
                                                                    actual_crc, out );
        }
        biocore::BionSlotId written_slot = biocore::BionSlotId::None;
        const Status wst = writer.write_next_slot( cand_bytes.data(), cand_bytes.size(), written_slot );
        if ( !wst.ok() )
        {
            promote_detail::rollback_if_quarantined( req, writer, quarantined, biocore::BionSlotId::None, out );
            return wst;
        }
        const std::string slot_fname = promote_detail::slot_filename_for_id( written_slot );
        if ( slot_fname.empty() )
        {
            promote_detail::rollback_if_quarantined( req, writer, quarantined, written_slot, out );
            return make_status( Errc::Failed, "unexpected slot id returned by BionAbWriter" );
        }
        const std::string slot_path = io_detail::join_dir_file( req.slot_dir, slot_fname );
        const Status vst = promote_detail::verify_promoted_slot_sha256( slot_path, actual_sha );
        if ( !vst.ok() )
        {
            promote_detail::rollback_if_quarantined( req, writer, quarantined, written_slot, out );
            return vst;
        }
        const Status ast = promote_detail::record_promote_audit_if_requested( req.audit_path, cand_gen, actual_crc );
        if ( !ast.ok() )
        {
            promote_detail::rollback_if_quarantined( req, writer, quarantined, written_slot, out );
            return ast;
        }
        out.slot_id = written_slot;
        out.slot_path = slot_path;
        out.generation_id = cand_gen;
        out.sha256 = actual_sha;
        out.crc32c = actual_crc;
        return {};
    }

    inline std::string format_promote_ok_line( const PromoteResult& res )
    {
        const char* const slot_name = ( res.slot_id == biocore::BionSlotId::SlotA ) ? "A" : "B";
        std::string line = "PROMOTE_OK slot=" + std::string( slot_name ) +
                           " generation=" + std::to_string( res.generation_id ) + " sha256=" + res.sha256 +
                           " crc32c=" + card_detail::hex_u32_lower( res.crc32c ) + " path=" + res.slot_path;
        if ( res.already_active )
        {
            line += " already_active=1";
        }
        return line;
    }
}  // namespace training
