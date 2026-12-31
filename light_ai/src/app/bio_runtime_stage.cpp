// SPDX-License-Identifier: MIT
// src/app/bio_runtime_stage.cpp
// BioEngine A76 RT runtime stage: startup Recovery Ladder (.bion v15 & v16), POSIX SHM ABI v3
// telemetry writer, CoreIpcShm host, lock-free sensory spike & thermal handoff, SCHED_FIFO A76 loop,
// and deterministic shutdown checkpoint without v16->v15 downgrade.

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <fcntl.h>
#include <unistd.h>
#include <exception>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "app/bio_runtime_stage.hpp"
#include "biocore/basal_ganglia.hpp"
#include "core/crc32c.hpp"
#include "sys/cpu_affinity.hpp"
#include "sys/meminfo_preflight.hpp"

namespace light_ai::app
{
    namespace
    {
        constexpr std::size_t kTelemetryShmBytes = sizeof( ipc::SeqlockBox<ipc::TelemetrySnapshotShm> );
        constexpr std::size_t kExportReserveBytes = 256u * 1024u;
        constexpr uint64_t kNsPerMs = 1000000uLL;
        constexpr uint64_t kNsPerSec = 1000000000uLL;
        constexpr uint64_t kMaxSleepChunkMs = 20uLL;
        constexpr uint64_t kSlowStdpMinPeriodNs = 20uLL * kNsPerMs;  // 50 Hz max slow DA-STDP cadence
        constexpr uint64_t kWeightStatsPeriodNs = kNsPerSec;         // 1 Hz synapse weight stats (PR-GUARD-01a G10)
        constexpr int64_t kSecPerDay = 86400LL;
        constexpr uint16_t kDefaultBackupPagesPerStep = 64u;

        uint64_t now_mono_ns() noexcept
        {
            struct timespec ts {};
            if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 )
                return 0uLL;
            return static_cast<uint64_t>( ts.tv_sec ) * kNsPerSec + static_cast<uint64_t>( ts.tv_nsec );
        }

        uint64_t now_utc_ns() noexcept
        {
            struct timespec ts {};
            if ( ::clock_gettime( CLOCK_REALTIME, &ts ) != 0 )
                return 0uLL;
            return light_ai::app::validated_wall_clock_ns(
                static_cast<int64_t>( ts.tv_sec ), static_cast<int64_t>( ts.tv_nsec ) );
        }

        bool read_small_file_noexcept( const char* const path, char* const buf, const std::size_t cap, std::size_t& out_len ) noexcept
        {
            out_len = 0u;
            if ( path == nullptr || buf == nullptr || cap == 0u )
                return false;
            const ::light_ai::platform::UniqueFd fd( ::open( path, O_RDONLY | O_CLOEXEC ) );
            if ( !fd.valid() )
                return false;
            std::size_t total = 0u;
            while ( total < cap )
            {
                const ssize_t n = ::read( fd.get(), buf + total, cap - total );
                if ( n < 0 )
                    return false;
                if ( n == 0 )
                    break;
                total += static_cast<std::size_t>( n );
            }
            out_len = total;
            return total > 0u;
        }

        bool parse_u64_line( const std::string_view text, uint64_t& out_val ) noexcept
        {
            out_val = 0uLL;
            std::size_t start = 0u;
            while ( start < text.size() && ( text[start] == ' ' || text[start] == '\t' ) )
                ++start;
            std::size_t end = text.size();
            while ( end > start && ( text[end - 1u] == '\n' || text[end - 1u] == '\r' ||
                                     text[end - 1u] == ' ' || text[end - 1u] == '\t' ) )
                --end;
            if ( start >= end )
                return false;
            uint64_t val = 0uLL;
            const auto res = std::from_chars( text.data() + start, text.data() + end, val );
            if ( res.ec != std::errc {} || res.ptr != text.data() + end )
                return false;
            out_val = val;
            return true;
        }

        uint32_t read_cgroup_mem_kib_from_path( const char* const path ) noexcept
        {
            std::array<char, 64> buf {};
            std::size_t n = 0u;
            if ( !read_small_file_noexcept( path, buf.data(), buf.size(), n ) )
                return 0u;
            uint64_t bytes = 0uLL;
            if ( !parse_u64_line( std::string_view( buf.data(), n ), bytes ) )
                return 0u;
            const uint64_t kib = bytes / 1024uLL;
            return static_cast<uint32_t>( std::min<uint64_t>( kib, 0xFFFFFFFFuLL ) );
        }

        uint32_t read_self_cgroup_mem_kib( const std::string& override_path ) noexcept
        {
            if ( !override_path.empty() )
                return read_cgroup_mem_kib_from_path( override_path.c_str() );
            std::array<char, 512> cg_buf {};
            std::size_t n = 0u;
            if ( !read_small_file_noexcept( "/proc/self/cgroup", cg_buf.data(), cg_buf.size(), n ) )
                return 0u;
            const std::string_view text( cg_buf.data(), n );
            std::size_t line_start = std::string_view::npos;
            if ( text.size() >= 3u && text.substr( 0u, 3u ) == "0::" )
                line_start = 3u;
            if ( line_start == std::string_view::npos )
            {
                const std::size_t pos = text.find( "\n0::" );
                if ( pos != std::string_view::npos )
                    line_start = pos + 4u;
            }
            if ( line_start == std::string_view::npos )
                return 0u;
            const std::size_t nl = text.find( '\n', line_start );
            const std::string_view rel =
                ( nl == std::string_view::npos ) ? text.substr( line_start ) : text.substr( line_start, nl - line_start );
            if ( rel.empty() || rel.front() != '/' || rel == "/" || rel.size() >= 200u )
                return 0u;
            std::array<char, 256> full {};
            const std::string_view prefix = "/sys/fs/cgroup";
            const std::string_view suffix = "/memory.current";
            std::size_t out_pos = 0u;
            std::copy_n( prefix.data(), prefix.size(), full.data() + out_pos );
            out_pos += prefix.size();
            std::copy_n( rel.data(), rel.size(), full.data() + out_pos );
            out_pos += rel.size();
            std::copy_n( suffix.data(), suffix.size(), full.data() + out_pos );
            out_pos += suffix.size();
            full[out_pos] = '\0';
            return read_cgroup_mem_kib_from_path( full.data() );
        }

        biocore::BionAbConfig make_ab_config( const BioConfig& cfg )
        {
            biocore::BionAbConfig ab {};
            ab.state_dir = cfg.state_dir;
            ab.emmc_backup_dir = cfg.emmc_backup_dir;
            ab.seed_genome_path = cfg.seed_genome_path;
            ab.expected_schema_hash = biocore::kBioCoreSchemaHashV15;
            ab.min_free_margin_bytes = biocore::kBionMinFreeMarginBytes;
            ab.read_only_slots = ( cfg.guard_required != 0 );
            return ab;
        }

        uint32_t clamp_u32( const uint64_t v ) noexcept
        {
            const uint64_t hi = static_cast<uint64_t>( std::numeric_limits<uint32_t>::max() );
            return static_cast<uint32_t>( std::min( v, hi ) );
        }

        float finite_or_zero( const double v ) noexcept
        {
            const float f = static_cast<float>( v );
            return std::isfinite( f ) ? f : 0.0f;
        }

        float finite_or_zero_masked( const double v, const uint32_t bit, uint32_t& nonfinite_mask ) noexcept
        {
            const float f = static_cast<float>( v );
            if ( std::isfinite( f ) )
                return f;
            nonfinite_mask |= bit;
            return 0.0f;
        }

        void fill_cluster_spike_rates( const biocore::CpuNeonFp64Backend& backend,
                                       const uint16_t active_neurons,
                                       float ( &out_hz )[16],
                                       uint32_t& nonfinite_mask ) noexcept
        {
            std::fill_n( out_hz, 16u, 0.0f );
            if ( active_neurons == 0u )
                return;
            std::array<uint32_t, 16u> counts {};
            for ( uint16_t n = 0u; n < active_neurons; ++n )
            {
                const std::size_t bucket = ( static_cast<std::size_t>( n ) * 16u ) / static_cast<std::size_t>( active_neurons );
                const float ema = backend.firing_rate_ema( n );
                if ( !std::isfinite( ema ) )
                {
                    nonfinite_mask |= ipc::kNonFiniteClusterHz;
                    continue;
                }
                if ( bucket < 16u )
                {
                    out_hz[bucket] += ema;
                    ++counts[bucket];
                }
            }
            for ( std::size_t b = 0u; b < 16u; ++b )
            {
                if ( counts[b] > 0u )
                    out_hz[b] /= static_cast<float>( counts[b] );
            }
        }

        bool is_bg_conflict_brake( const biocore::BgState& bg ) noexcept
        {
            uint32_t above_thr = 0u;
            for ( std::size_t i = 0u; i < biocore::kBgChannelCount; ++i )
            {
                if ( !std::isfinite( bg.conflict_threshold ) || !std::isfinite( bg.go[i] ) || bg.go[i] > bg.conflict_threshold )
                    ++above_thr;
            }
            return above_thr >= 2u;
        }

        void fill_bg_and_curator_telemetry( const biocore::CpuNeonFp64Backend& backend,
                                            const bool arbiter_ok,
                                            const bool arbiter_failed,
                                            const bool arbiter_paused,
                                            const biocore::BgArbiterStepResult& arbiter_res,
                                            const ipc::CuratorDirectivePayload& curator_dir,
                                            ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            const biocore::BgState& bg = backend.bg_state();
            const bool conflict_brake =
                is_bg_conflict_brake( bg ) || arbiter_failed ||
                ( arbiter_ok && !arbiter_paused && arbiter_res.stn_brake_fired );
            const core::BgActionDirective action =
                ( arbiter_failed || arbiter_paused || !arbiter_ok )
                    ? core::BgActionDirective::kQuietWatch
                    : arbiter_res.directive;
            snap.bg_action = static_cast<uint8_t>( action );
            snap.bg_conflict_brake = conflict_brake ? 1u : 0u;
            snap.bg_rpe = finite_or_zero_masked( bg.rpe, ipc::kNonFiniteBg, snap.nonfinite_mask );
            snap.bg_theta_go = finite_or_zero_masked( bg.theta_go, ipc::kNonFiniteBg, snap.nonfinite_mask );
            snap.bg_stn_global =
                finite_or_zero_masked( bg.stn_gpe[biocore::kBgStnGlobalSlot], ipc::kNonFiniteBg, snap.nonfinite_mask );
            snap.bg_mean_go =
                finite_or_zero_masked( bg.stn_gpe[biocore::kBgMeanGoSlot], ipc::kNonFiniteBg, snap.nonfinite_mask );

            const biocore::CuratorVoiceState& cs = backend.curator().state();
            snap.curator_directive = curator_dir.directive;
            snap.curator_tone_tag = curator_dir.tone_tag;
            snap.curator_proactive_allowed = curator_dir.proactive_allowed;
            snap.curator_backoff_stage = static_cast<uint8_t>( std::min<uint32_t>( cs.backoff_stage, 255u ) );
            snap.curator_hourly_count = cs.hourly_count;
            snap.curator_daily_curiosity_count = cs.daily_curiosity_count;
            snap.curator_voice_energy =
                finite_or_zero_masked( cs.voice_energy, ipc::kNonFiniteCurator, snap.nonfinite_mask );
            snap.curator_cooldown_rem_ms = clamp_u32( cs.cooldown_remaining_ns / kNsPerMs );
        }

        void fill_neuromodulator_telemetry( const biocore::CpuNeonFp64Backend& backend,
                                            ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            const biocore::NeuromodulatorState& mods = backend.neuromodulators();
            snap.da_level = finite_or_zero_masked( mods.da, ipc::kNonFiniteNeuromod, snap.nonfinite_mask );
            snap.sht_level = finite_or_zero_masked( mods.sht, ipc::kNonFiniteNeuromod, snap.nonfinite_mask );
            snap.ne_level = finite_or_zero_masked( mods.ne, ipc::kNonFiniteNeuromod, snap.nonfinite_mask );
            snap.ach_level = finite_or_zero_masked( mods.ach, ipc::kNonFiniteNeuromod, snap.nonfinite_mask );
            snap.adenosine_level = finite_or_zero_masked( mods.adenosine, ipc::kNonFiniteNeuromod, snap.nonfinite_mask );
            snap.melatonin_level = finite_or_zero_masked( mods.melatonin, ipc::kNonFiniteNeuromod, snap.nonfinite_mask );
        }

        void fill_invariant_telemetry( const biocore::BioEngine& engine,
                                       ipc::TelemetrySnapshotShm& snap ) noexcept
        {
            const biocore::BioInvariantTelemetry inv = engine.last_invariant_telemetry();
            snap.inv_flags = inv.flags;
            snap.inv_fault_count = inv.fault_count;
            snap.inv_first_fault_comp = inv.first_fault_compartment;
            snap.inv_max_abs_vm = finite_or_zero_masked( inv.max_abs_vm, ipc::kNonFiniteInvariants, snap.nonfinite_mask );
            snap.inv_max_abs_dv_dt =
                finite_or_zero_masked( inv.max_abs_dv_dt, ipc::kNonFiniteInvariants, snap.nonfinite_mask );
            snap.inv_min_ion_conc =
                finite_or_zero_masked( inv.min_ion_conc, ipc::kNonFiniteInvariants, snap.nonfinite_mask );
        }
    }  // namespace

    bool is_wall_clock_synced( const int64_t epoch_sec ) noexcept
    {
        return epoch_sec >= kMinValidEpochSec;
    }

    bool allow_nightly_sleep_consolidation( const int64_t epoch_sec ) noexcept
    {
        return is_wall_clock_synced( epoch_sec );
    }

    float compute_biocore_time_scale( const biocore::FastStepConfig& step_cfg,
                                      const int wall_step_ms,
                                      const bool stopped ) noexcept
    {
        if ( stopped )
            return 0.0f;
        const double bio_dt_ms = step_cfg.dt_ms * static_cast<double>( step_cfg.fused_k );
        const double wall_ms = static_cast<double>( std::max( 1, wall_step_ms ) );
        if ( !std::isfinite( bio_dt_ms ) || bio_dt_ms <= 0.0 )
            return 0.0f;
        return finite_or_zero( bio_dt_ms / wall_ms );
    }

    uint64_t validated_wall_clock_ns( const int64_t tv_sec, const int64_t tv_nsec ) noexcept
    {
        if ( !is_wall_clock_synced( tv_sec ) || tv_nsec < 0 || tv_nsec >= static_cast<int64_t>( kNsPerSec ) )
            return 0uLL;
        const uint64_t sec_u64 = static_cast<uint64_t>( tv_sec );
        const uint64_t nsec_u64 = static_cast<uint64_t>( tv_nsec );
        const uint64_t max_sec = ( std::numeric_limits<uint64_t>::max() - nsec_u64 ) / kNsPerSec;
        if ( sec_u64 > max_sec )
            return 0uLL;
        return sec_u64 * kNsPerSec + nsec_u64;
    }

    bool is_in_nocturnal_window( const int64_t epoch_sec, const int start_hour_utc, const int end_hour_utc ) noexcept
    {
        if ( !is_wall_clock_synced( epoch_sec ) || start_hour_utc < 0 || start_hour_utc > 23 ||
             end_hour_utc < 0 || end_hour_utc > 23 )
            return false;
        const time_t raw_t = static_cast<time_t>( epoch_sec );
        struct tm utc_tm {};
        if ( ::gmtime_r( &raw_t, &utc_tm ) == nullptr )
            return false;
        const int hour = utc_tm.tm_hour;
        if ( start_hour_utc == end_hour_utc )
            return true;
        if ( start_hour_utc < end_hour_utc )
            return ( hour >= start_hour_utc ) && ( hour < end_hour_utc );
        return ( hour >= start_hour_utc ) || ( hour < end_hour_utc );
    }

    bool should_trigger_nightly_sleep( const int64_t epoch_sec,
                                       const uint64_t now_mono_ns,
                                       const uint64_t last_activity_mono_ns,
                                       const int64_t last_sleep_day_id,
                                       const BioConfig& cfg ) noexcept
    {
        if ( !cfg.sleep_scheduler_enabled )
            return false;
        if ( !is_in_nocturnal_window( epoch_sec, cfg.sleep_window_start_hour_utc, cfg.sleep_window_end_hour_utc ) )
            return false;
        const int64_t day_id = epoch_sec / kSecPerDay;
        if ( day_id <= last_sleep_day_id )
            return false;
        if ( now_mono_ns < last_activity_mono_ns )
            return false;
        const uint64_t min_idle_ns = static_cast<uint64_t>( cfg.sleep_min_inactivity_sec ) * kNsPerSec;
        return ( now_mono_ns - last_activity_mono_ns ) >= min_idle_ns;
    }

    namespace
    {
        void bion_ckpt_done_thunk( const BionCheckpointRequestMeta& meta,
                                   const Status& write_status,
                                   const biocore::BionSlotId written_slot,
                                   void* const user_ctx ) noexcept
        {
            if ( user_ctx == nullptr )
            {
                return;
            }
            static_cast<BioRuntimeStage*>( user_ctx )->handle_checkpoint_write_done( meta, write_status, written_slot );
        }

        bool allow_sleep_after_phase_capture( const void* const user_ctx ) noexcept
        {
            const auto* const self = static_cast<const BioRuntimeStage*>( user_ctx );
            if ( self == nullptr )
                return false;
            return !self->faulted() && !self->safe_hold_latched() && !self->guard_arming();
        }
    }  // namespace

    BioRuntimeStage::BioRuntimeStage( const BioConfig& cfg, const StopFlag& stop, const Log& log )
      : cfg_( cfg ), stop_( stop ), log_( log ), ab_writer_( make_ab_config( cfg ) )
    {
    }

    BioRuntimeStage::~BioRuntimeStage()
    {
        static_cast<void>( shutdown() );
    }

    bool BioRuntimeStage::stop_requested() const noexcept
    {
        return local_stop_.load( std::memory_order_acquire ) || stop_.requested();
    }

    Status BioRuntimeStage::open_telemetry_shm() noexcept
    {
        void* ptr = nullptr;
        platform::UniqueFd fd {};
        bool created = false;
        const Status st = sys::open_or_create_shm_rw(
            cfg_.shm_name, kTelemetryShmBytes, 0640u, ptr, fd, created, &log_ );
        if ( !st.ok() )
            return st;
        static_cast<void>( created );
        shm_map_ = ptr;
        shm_bytes_ = kTelemetryShmBytes;
        shm_fd_ = std::move( fd );
        return {};
    }

    void BioRuntimeStage::close_telemetry_shm() noexcept
    {
        sys::close_shm_mapping( shm_map_, shm_bytes_, shm_fd_, cfg_.shm_name, cfg_.unlink_shm_on_exit );
    }

    Status BioRuntimeStage::recover_bion_snapshot( const biocore::BionRecoveryResult& rec,
                                                   bool& out_has_horizon,
                                                   bion::BionHorizonContract& out_horizon )
    {
        out_has_horizon = false;
        out_horizon = bion::BionHorizonContract {};
        if ( rec.format_tag == bion::BionFormatTag::V16 )
        {
            std::vector<uint8_t> tier0_v15;
            std::array<std::vector<uint8_t>, 3> staged_t1 {};
            std::array<uint32_t, 3> staged_flags {};
            const Status ext_st = bion::extract_v16_tier0_as_v15(
                rec.bytes.data(), rec.bytes.size(), tier0_v15, staged_t1, staged_flags );
            if ( !ext_st.ok() )
                return ext_st;
            const Status hc_st = bion::extract_horizon_contract_v16(
                rec.bytes.data(), rec.bytes.size(), out_has_horizon, out_horizon );
            if ( !hc_st.ok() )
                return hc_st;
            const Status imp_st = backend_.import_bion_v15( tier0_v15.data(), tier0_v15.size() );
            if ( !imp_st.ok() )
                return imp_st;
            const std::size_t reserve_bytes = std::max<std::size_t>( kExportReserveBytes, rec.bytes.size() + 65536u );
            v16_reserve_bytes_ = reserve_bytes;
            tier1_raw_sections_ = std::move( staged_t1 );
            tier1_section_flags_ = staged_flags;
            active_bion_format_ = bion::BionFormatTag::V16;
            log_.info() << "bio: recovered .bion v16 generation " << rec.generation_id << " from " << rec.loaded_path << '\n';
            return {};
        }
        const Status hc_st = bion::extract_horizon_contract_v15(
            rec.bytes.data(), rec.bytes.size(), out_has_horizon, out_horizon );
        if ( !hc_st.ok() )
            return hc_st;
        const Status imp_st = backend_.import_bion_v15( rec.bytes.data(), rec.bytes.size() );
        if ( !imp_st.ok() )
            return imp_st;
        active_bion_format_ = bion::BionFormatTag::V15;
        log_.info() << "bio: recovered .bion v15 generation " << rec.generation_id << " from " << rec.loaded_path << '\n';
        return {};
    }

    Status BioRuntimeStage::arm_fresh_backend_state()
    {
        biocore::BioBackendInitConfig bcfg {};
        bcfg.active_neurons = static_cast<uint16_t>( cfg_.neurons );
        bcfg.active_compartments = static_cast<uint16_t>( cfg_.neurons * cfg_.comps_per_neuron );
        bcfg.active_synapses = static_cast<uint16_t>( cfg_.synapses );
        const Status init_st = backend_.init( bcfg );
        if ( !init_st.ok() )
            return init_st;
        const Status arm_st = ab_writer_.arm_fresh_state();
        if ( !arm_st.ok() )
            return arm_st;
        active_bion_format_ = bion::BionFormatTag::V15;
        log_.info() << "bio: armed fresh state_dir=" << cfg_.state_dir << " neurons=" << bcfg.active_neurons << '\n';
        return {};
    }

    Status BioRuntimeStage::load_or_arm_backend_state( bool& out_has_horizon,
                                                       bion::BionHorizonContract& out_horizon )
    {
        biocore::BionRecoveryResult rec {};
        const Status rec_st = ab_writer_.recover_latest( rec );
        if ( rec_st.ok() )
        {
            if ( cfg_.guard_required != 0 )
            {
                const uint32_t loaded_crc = core::crc32c( rec.bytes.data(), rec.bytes.size() );
                if ( cfg_.expected_genome_crc32c == 0u || loaded_crc != cfg_.expected_genome_crc32c )
                {
                    log_.error() << "bio_runtime: genome CRC32C mismatch (expected=" << cfg_.expected_genome_crc32c
                                 << " actual=" << loaded_crc << ")\n";
                    return make_status( Errc::Failed, "bio_runtime: genome CRC32C mismatch under guard_required" );
                }
            }
            return recover_bion_snapshot( rec, out_has_horizon, out_horizon );
        }
        if ( rec_st.code() != Errc::Absent )
            return rec_st;
        if ( cfg_.guard_required != 0 )
        {
            log_.error() << "bio_runtime: guard_required=1 forbids arming fresh state without genome\n";
            return make_status( Errc::Absent, "bio_runtime: guard_required forbids arming fresh state" );
        }
        if ( !cfg_.seed_genome_path.empty() )
        {
            log_.error() << "bio_runtime: bio_seed_genome not found: " << cfg_.seed_genome_path << '\n';
            return make_status( Errc::Absent, "bio_runtime: configured bio_seed_genome not found" );
        }
        return arm_fresh_backend_state();
    }

    Status BioRuntimeStage::init_backend_and_engine()
    {
        bool has_horizon = false;
        bion::BionHorizonContract horizon_contract {};
        const Status backend_st = load_or_arm_backend_state( has_horizon, horizon_contract );
        if ( !backend_st.ok() )
            return backend_st;

        const uint16_t cpn = std::max<uint16_t>( 1u, backend_.comps_per_neuron() );
        const uint16_t cap_by_comps = static_cast<uint16_t>( biocore::kBioEngineWorstComps / cpn );
        const uint16_t max_n = std::min<uint16_t>( biocore::kBioEngineWorstNeurons, cap_by_comps );
        const uint16_t max_c = static_cast<uint16_t>( max_n * cpn );
        const uint16_t max_s = biocore::kBioEngineWorstSynapses;
        const auto clear_loaded_bion = [this]() noexcept
        {
            active_bion_format_ = bion::BionFormatTag::Unknown;
            for ( auto& sec : tier1_raw_sections_ )
                sec.clear();
        };
        const Status eng_st = engine_.init( backend_, max_n, max_c, max_s );
        if ( !eng_st.ok() )
        {
            clear_loaded_bion();
            return eng_st;
        }
        if ( !has_horizon )
        {
            const Status mst = init_modular_cortex_if_enabled();
            if ( !mst.ok() )
                clear_loaded_bion();
            return mst;
        }
        const Status hz_st = engine_.configure_horizon( horizon_contract );
        if ( !hz_st.ok() )
        {
            clear_loaded_bion();
            return hz_st;
        }
        const Status mst = init_modular_cortex_if_enabled();
        if ( !mst.ok() )
            clear_loaded_bion();
        return mst;
    }

    Status BioRuntimeStage::init_modular_cortex_if_enabled() noexcept
    {
        modular_rt_.clear();
        modular_steps_completed_.store( 0uLL, std::memory_order_release );
        modular_last_spikes_.store( 0u, std::memory_order_release );
        if ( !cfg_.modular_cortex_enabled )
        {
            return {};
        }
        if ( !is_valid_modular_trace_mode( cfg_.modular_trace_mode ) )
        {
            return make_status( Errc::Invalid, "bio_runtime_stage: invalid modular_trace_mode" );
        }
        ModularCortexRuntimeConfig mcfg {};
        try
        {
            modular_rt_.emplace_back();
            mcfg.enabled = true;
            mcfg.use_opencl = cfg_.modular_use_opencl;
            mcfg.scale_divisor = cfg_.modular_scale_divisor;
            mcfg.enable_int16_delta = cfg_.modular_enable_int16_delta;
            mcfg.trace_mode = decode_modular_trace_mode( cfg_.modular_trace_mode );
            mcfg.trace_sr_seed = cfg_.modular_trace_sr_seed;
            mcfg.trainable_synapses = cfg_.modular_trainable_synapses;
            mcfg.sidecar_dir = cfg_.sidecar_dir;
            mcfg.emmc_backup_dir = cfg_.emmc_backup_dir;
            mcfg.meminfo_path = cfg_.meminfo_path;
            mcfg.require_cma = cfg_.modular_require_cma;
        }
        catch ( const std::bad_alloc& )
        {
            modular_rt_.clear();
            return make_status( Errc::NoMemory, "bio_runtime_stage: OOM preparing modular cortex config" );
        }
        const Status mst = modular_rt_[0].init( mcfg, backend_, log_ );
        if ( !mst.ok() )
        {
            modular_rt_.clear();
            return mst;
        }
        return {};
    }

    void BioRuntimeStage::reset_runtime_state( const uint64_t t_init ) noexcept
    {
        shutdown_done_ = false;
        consecutive_step_failures_ = 0u;
        faulted_.store( engine_.faulted(), std::memory_order_release );
        modular_steps_completed_.store( 0uLL, std::memory_order_release );
        modular_last_spikes_.store( 0u, std::memory_order_release );
        emergency_ckpt_req_seq_.store( 0uLL, std::memory_order_release );
        emergency_retry_needed_.store( false, std::memory_order_release );
        last_submitted_emergency_seq_ = 0uLL;
        emergency_ckpt_ack_.store( false, std::memory_order_release );
        voice_activity_.reset();
        last_seen_voice_epoch_.store( 0u, std::memory_order_release );
        local_stop_.store( false, std::memory_order_release );
        last_activity_mono_ns_.store( t_init, std::memory_order_release );
        last_periodic_ckpt_ns_ = t_init;
        last_slow_stdp_ns_ = 0uLL;
        last_da_stdp_gate_ = 0u;
        biocore::sbf_reset( sbf_timing_ );
        last_arbiter_input_ = {};
        last_arbiter_result_ = {};
        last_arbiter_ok_ = false;
        last_arbiter_failed_ = false;
        last_arbiter_paused_ = false;
        bg_arbiter_steps_.store( 0uLL, std::memory_order_release );
        last_bg_directive_.store( static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ), std::memory_order_release );
        last_stn_brake_.store( false, std::memory_order_release );
        last_speech_disinhibited_.store( false, std::memory_order_release );
        last_sbf_interval_ready_.store( false, std::memory_order_release );
        last_sbf_coincidence_.store( 0.0f, std::memory_order_release );
        last_sbf_cmd_seq_ = 0u;
        person_present_.store( false, std::memory_order_release );
        last_person_seen_ns_.store( 0uLL, std::memory_order_release );
        person_return_absence_ns_.store( 0uLL, std::memory_order_release );
        bg_task_switch_count_.store( 0uLL, std::memory_order_release );
        bg_pace_curiosity_count_.store( 0uLL, std::memory_order_release );
        curator_directives_pushed_.store( 0uLL, std::memory_order_release );
        last_curator_directive_ = ipc::CuratorDirectivePayload {};
        last_pushed_curator_dir_ = ipc::CuratorDirectivePayload {};
        last_curator_eval_ns_ = 0uLL;
        last_curator_push_ns_ = 0uLL;
        last_voice_active_ns_ = t_init;
        last_curator_voice_epoch_ = 0u;
        has_pushed_curator_dir_ = false;
        ipc::seqlock_write( bg_arbiter_box_, BgArbiterRuntimeInput {} );
        ipc::seqlock_write( sbf_cmd_box_, SbfCommandInput {} );
        reset_teacher_attention_state();
        periodic_ckpt_req_seq_.store( 0uLL, std::memory_order_release );
        periodic_ckpt_backup_req_.store( false, std::memory_order_release );
        periodic_retry_needed_.store( false, std::memory_order_release );
        last_submitted_periodic_seq_ = 0uLL;
        last_export_fail_mono_ns_ = 0uLL;
        (void)retina_tdiff_.init( kMaxSensorySpikes, biocore::RetinaTemporalDiffConfig {} );
        const uint64_t reset_epoch = ( foa_cd_state_.load( std::memory_order_acquire ) >> 1u ) + 1uLL;
        foa_cd_state_.store( reset_epoch << 1u, std::memory_order_release );
        foa_cd_events_.store( 0uLL, std::memory_order_release );
        retina_last_cd_epoch_ = reset_epoch;
        retina_y8_frames_.store( 0uLL, std::memory_order_release );
        reset_remap_guard_and_rate_state();
        initialized_ = true;
    }

    void BioRuntimeStage::reset_teacher_attention_state() noexcept
    {
        ipc::seqlock_write( teacher_episode_box_, TeacherEpisodeInput {} );
        teacher_attention_gate_.reset_nightly_quota();
        last_teacher_decision_ = {};
        has_teacher_decision_ = false;
        last_teacher_episode_seq_ = 0u;
    }

    void BioRuntimeStage::reset_remap_guard_and_rate_state() noexcept
    {
        {
            const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
            if ( !memory_bridge_.empty() )
                memory_bridge_[0].clear();
            staged_remap_count_ = 0u;
            committed_remap_count_ = 0u;
            committed_remap_gen_id_ = 0uLL;
            memory_bridge_ready_ = !memory_bridge_.empty();
            memory_remap_staged_ = false;
            remap_prep_seq_ = 0uLL;
            staged_remap_prep_seq_ = 0uLL;
        }
        last_remap_voice_epoch_.store( 0u, std::memory_order_release );
        remap_publish_pending_.store( false, std::memory_order_release );
        remap_has_committed_.store( false, std::memory_order_release );
        remap_commits_.store( 0uLL, std::memory_order_release );
        remap_publishes_.store( 0uLL, std::memory_order_release );
        remap_prep_seq_atomic_.store( 0uLL, std::memory_order_release );
        safe_hold_latched_.store( false, std::memory_order_release );
        safe_hold_reason_.store( 0u, std::memory_order_release );
        guard_session_id_.store( 0uLL, std::memory_order_release );
        guard_arming_.store( false, std::memory_order_release );
        ::sys::BioRateMonitorConfig rcfg {};
        rcfg.latch_on_trigger = ( cfg_.guard_required != 0 );
        rcfg.recover_windows = ::sys::kBioRateAbortWindows;
        rate_monitor_ = ::sys::BioRateMonitor( rcfg );
        last_rate_outcome_ = {};
        rate_stop_flag_.store( false, std::memory_order_release );
        rate_stop_reason_.store( 0u, std::memory_order_release );
        last_weight_stats_ns_ = 0uLL;
        cached_weight_stats_ = {};
        last_ion_drift_max_ = 0.0;
        cma_free_kib_.store( 0u, std::memory_order_release );
        mem_available_kib_.store( 0u, std::memory_order_release );
        cgroup_mem_kib_.store( 0u, std::memory_order_release );
        rate_stop_closures_.store( 0uLL, std::memory_order_release );
        rate_stop_log_reason_.store( 0u, std::memory_order_release );
        last_logged_rate_stop_closures_ = 0uLL;
    }

    void BioRuntimeStage::cleanup_init_resources() noexcept
    {
        guard_shm_.close();
        w_snap_buf_.clear();
        w_snap_active_.clear();
        w_cur_buf_.clear();
        w_baseline_.clear();
        w_base_active_.clear();
        w_scratch_.clear();
        cached_weight_stats_ = {};
        clear_memory_bridge_buffers();
        core_ipc_.close();
        close_telemetry_shm();
    }

    void BioRuntimeStage::reserve_checkpoint_buffers()
    {
        const std::size_t est_v15 = backend_.estimate_bion_v15_bytes( true );
        const std::size_t v15_bytes = std::max<std::size_t>( kExportReserveBytes, est_v15 );
        bion_export_buf_.reserve( v15_bytes );
        uint64_t v16_total = bion::kHeaderBytesV16;
        if ( est_v15 > bion::kHeaderBytes )
        {
            v16_total += static_cast<uint64_t>( est_v15 - bion::kHeaderBytes );
        }
        for ( const std::vector<uint8_t>& sec : tier1_raw_sections_ )
        {
            v16_total = bion::align_up_64( v16_total + static_cast<uint64_t>( sec.size() ) );
        }
        v16_reserve_bytes_ =
            std::max<std::size_t>( v16_reserve_bytes_, std::max<std::size_t>( v15_bytes, static_cast<std::size_t>( v16_total ) ) );
    }

    bool BioRuntimeStage::export_retry_due( const uint64_t now_mono_ns ) const noexcept
    {
        if ( last_export_fail_mono_ns_ == 0uLL )
        {
            return true;
        }
        if ( now_mono_ns < last_export_fail_mono_ns_ )
        {
            return false;
        }
        return ( now_mono_ns - last_export_fail_mono_ns_ ) >= test_ckpt_retry_interval_ns_;
    }

    Status BioRuntimeStage::start_checkpoint_worker()
    {
        BionCheckpointWorkerConfig wcfg {};
        wcfg.initial_buf_reserve_bytes = std::max<std::size_t>( kExportReserveBytes, bion_export_buf_.capacity() );
        wcfg.retry_min_interval_ns = test_ckpt_retry_interval_ns_;
        wcfg.v16_wrap.enabled = ( active_bion_format_ == bion::BionFormatTag::V16 );
        wcfg.v16_wrap.tier1_raw_sections = &tier1_raw_sections_;
        wcfg.v16_wrap.tier1_section_flags = tier1_section_flags_;
        wcfg.v16_wrap.v16_reserve_bytes = std::max<std::size_t>( kExportReserveBytes, v16_reserve_bytes_ );
        wcfg.write_fn = test_ckpt_write_fn_;
        wcfg.write_ctx = test_ckpt_write_ctx_;
        wcfg.done_fn = &bion_ckpt_done_thunk;
        wcfg.done_ctx = this;
        return ckpt_worker_.start( ab_writer_, wcfg, log_ );
    }

    Status BioRuntimeStage::init()
    {
        if ( !cfg_.enabled )
            return {};
        if ( initialized_ )
            return make_status( Errc::Busy, "bio_runtime: already initialized" );
        if ( cfg_.state_dir.empty() || cfg_.state_dir.size() > 1007u )
            return make_status( Errc::Invalid, "bio_runtime: invalid state_dir length" );
        std::error_code ec;
        std::filesystem::create_directories( cfg_.state_dir, ec );
        if ( ec )
            return errno_status( Errc::Failed, "bio_runtime: failed to create state_dir", ec.value() );

        const Status shm_st = open_telemetry_shm();
        if ( !shm_st.ok() )
            return shm_st;
        if ( !cfg_.core_ipc_shm_name.empty() )
        {
            const Status ipc_st = core_ipc_.open( cfg_.core_ipc_shm_name, cfg_.unlink_shm_on_exit, &log_ );
            if ( !ipc_st.ok() )
            {
                close_telemetry_shm();
                return ipc_st;
            }
        }
        try
        {
            init_memory_bridge();
            const Status eng_st = init_backend_and_engine();
            if ( !eng_st.ok() )
            {
                cleanup_init_resources();
                return eng_st;
            }
            reserve_checkpoint_buffers();
            init_weight_stats_buffers();
        }
        catch ( const std::exception& )
        {
            cleanup_init_resources();
            throw;
        }
        next_gen_id_.store( ab_writer_.active_generation_id(), std::memory_order_release );
        const Status wk_st = start_checkpoint_worker();
        if ( !wk_st.ok() )
        {
            cleanup_init_resources();
            return wk_st;
        }
        if ( cfg_.guard_required != 0 )
        {
            const Status g_st = guard_shm_.open_ro( cfg_.guard_shm_name.c_str() );
            if ( !g_st.ok() )
            {
                ckpt_worker_.stop();
                cleanup_init_resources();
                return g_st;
            }
        }
        static_cast<void>( refresh_wall_clock_gate() );
        const uint64_t t_init = now_mono_ns();
        reset_runtime_state( t_init );
        prime_guard_control_on_init();
        update_weight_stats_if_due( t_init );
        sample_guard_memory_once();
        publish_snapshot( t_init, 0uLL, 0.0f, 0u, biocore::FastStepConfig {} );
        return {};
    }

    Status BioRuntimeStage::start()
    {
        if ( !cfg_.enabled )
            return {};
        if ( !initialized_ )
            return make_status( Errc::Failed, "bio_runtime: start() called before init()" );
        if ( running_.load( std::memory_order_acquire ) )
            return make_status( Errc::Busy, "bio_runtime: already running" );
        local_stop_.store( false, std::memory_order_release );
        {
            const std::lock_guard<platform::PiMutex> lk( aux_mx_ );
            aux_stop_ = false;
        }
        running_.store( true, std::memory_order_release );
        try
        {
            aux_thread_.start( [this]() noexcept { run_aux_loop(); } );
            rt_thread_.start( [this]() noexcept { run_rt_loop(); } );
        }
        catch ( const std::exception& )
        {
            stop_aux_thread();
            running_.store( false, std::memory_order_release );
            throw;
        }
        return {};
    }

    void BioRuntimeStage::note_vision_frame( const uint64_t capture_mono_ns,
                                             const uint32_t dropped_frames,
                                             const uint32_t stale_frames,
                                             const float vision_to_brain_p99_ms,
                                             const uint32_t foa_clamp_events,
                                             const float vision_fps ) noexcept
    {
        if ( !cfg_.enabled )
            return;
        uint64_t effective_capture_ns = capture_mono_ns;
        if ( capture_mono_ns > 0uLL && capture_mono_ns < last_vision_capture_ns_ )
        {
            ++local_stale_frames_;
            effective_capture_ns = last_vision_capture_ns_;
        }
        if ( capture_mono_ns >= last_vision_capture_ns_ )
            last_vision_capture_ns_ = capture_mono_ns;
        VisionTelemetryInput in {};
        in.dropped_frames = dropped_frames;
        in.stale_frames = stale_frames + local_stale_frames_;
        in.vision_to_brain_p99_ms = std::isfinite( vision_to_brain_p99_ms ) ? vision_to_brain_p99_ms : 0.0f;
        in.foa_clamp_events = foa_clamp_events;
        in.vision_fps = std::isfinite( vision_fps ) ? vision_fps : 0.0f;
        in.capture_mono_ns = effective_capture_ns;
        ipc::seqlock_write( vision_box_, in );
    }

    void BioRuntimeStage::note_sensory_spikes( const uint64_t capture_mono_ns,
                                               const uint16_t* const neuron_indices,
                                               const float* const input_currents_na,
                                               const std::size_t count ) noexcept
    {
        if ( !cfg_.enabled )
            return;
        SensorySpikePayload payload {};
        payload.capture_mono_ns = capture_mono_ns;
        if ( neuron_indices != nullptr && input_currents_na != nullptr )
        {
            uint32_t out_n = 0u;
            for ( std::size_t i = 0u; i < count && out_n < kMaxSensorySpikes; ++i )
            {
                const uint16_t idx = neuron_indices[i];
                const float cur = input_currents_na[i];
                // Enforce strict BG motor-slice isolation: [208, 256) must remain 0.0f.
                if ( idx >= kMaxSensorySpikes || !std::isfinite( cur ) || cur == 0.0f )
                    continue;
                payload.neuron_indices[out_n] = idx;
                payload.input_currents_na[out_n] = cur;
                ++out_n;
            }
            payload.count = out_n;
        }
        ipc::seqlock_write( spike_box_, payload );
    }

    void BioRuntimeStage::notify_foa_corollary_discharge() noexcept
    {
        foa_cd_events_.fetch_add( 1uLL, std::memory_order_relaxed );
        uint64_t cur = foa_cd_state_.load( std::memory_order_acquire );
        for ( uint32_t tries = 0u; tries < 64u; ++tries )
        {
            const uint64_t desired = ( ( cur >> 1u ) + 1uLL ) << 1u;  // bump epoch, clear settled bit
            if ( foa_cd_state_.compare_exchange_weak(
                     cur, desired, std::memory_order_acq_rel, std::memory_order_acquire ) )
            {
                return;
            }
        }
        const uint64_t fallback = ( ( foa_cd_state_.load( std::memory_order_acquire ) >> 1u ) + 1uLL ) << 1u;
        foa_cd_state_.store( fallback, std::memory_order_release );
    }

    Status BioRuntimeStage::feed_retina_y8_frame( const uint64_t capture_mono_ns,
                                                  const uint8_t* const y8,
                                                  const biocore::RetinaGeometry& geo ) noexcept
    {
        if ( !cfg_.enabled || !initialized_ || !retina_tdiff_.initialized() )
            return make_status( Errc::Invalid, "bio: retina temporal diff not initialized" );
        const uint64_t cd_epoch = foa_cd_state_.load( std::memory_order_acquire ) >> 1u;
        if ( cd_epoch != retina_last_cd_epoch_ )
        {
            retina_tdiff_.reset_history();
            retina_last_cd_epoch_ = cd_epoch;
        }
        const Status st = retina_tdiff_.process_frame( y8, geo, kMaxSensorySpikes, retina_cur_scratch_.data() );
        if ( !st.ok() )
            return st;

        const uint64_t desired_bit = retina_tdiff_.settled() ? 1uLL : 0uLL;
        uint64_t expected = foa_cd_state_.load( std::memory_order_acquire );
        if ( ( expected >> 1u ) == retina_last_cd_epoch_ )
        {
            const uint64_t desired = ( retina_last_cd_epoch_ << 1u ) | desired_bit;
            (void)foa_cd_state_.compare_exchange_strong(
                expected, desired, std::memory_order_acq_rel, std::memory_order_acquire );
        }
        retina_y8_frames_.fetch_add( 1uLL, std::memory_order_relaxed );

        std::size_t out_n = 0u;
        for ( uint16_t i = 0u; i < static_cast<uint16_t>( kMaxSensorySpikes ); ++i )
        {
            const float cur = retina_cur_scratch_[i];
            if ( cur != 0.0f && std::isfinite( cur ) )
            {
                retina_idx_scratch_[out_n] = i;
                retina_val_scratch_[out_n] = cur;
                ++out_n;
            }
        }
        note_sensory_spikes( capture_mono_ns, retina_idx_scratch_.data(), retina_val_scratch_.data(), out_n );
        return {};
    }

    void BioRuntimeStage::note_activity( const uint64_t mono_ns ) noexcept
    {
        uint64_t prev = last_activity_mono_ns_.load( std::memory_order_acquire );
        while ( mono_ns > prev )
        {
            if ( last_activity_mono_ns_.compare_exchange_weak(
                     prev, mono_ns, std::memory_order_release, std::memory_order_acquire ) )
            {
                return;
            }
        }
    }

    void BioRuntimeStage::note_visual_presence( const bool person_present, const uint64_t mono_ns ) noexcept
    {
        const bool was_present = person_present_.exchange( person_present, std::memory_order_acq_rel );
        if ( person_present && mono_ns > 0uLL )
        {
            const uint64_t prev_seen = last_person_seen_ns_.exchange( mono_ns, std::memory_order_acq_rel );
            if ( !was_present && prev_seen > 0uLL && mono_ns > prev_seen )
                person_return_absence_ns_.store( mono_ns - prev_seen, std::memory_order_release );
            if ( was_present )
                person_return_absence_ns_.store( 0uLL, std::memory_order_release );
        }
    }

    void BioRuntimeStage::note_thermal_action( const core::ThermalAction& action,
                                               const core::ThermalSample& sample ) noexcept
    {
        if ( !cfg_.enabled )
            return;
        ThermalRuntimeInput in {};
        in.thermal_level = static_cast<uint8_t>( action.level );
        in.freeze_biocore_idle = action.freeze_biocore_idle ? 1u : 0u;
        in.pause_curiosity = action.ipc_update.pause_curiosity;
        in.pause_voice = action.ipc_update.pause_voice;
        in.temp_soc_c = finite_or_zero( sample.soc_c );
        in.temp_bigcore0_c = finite_or_zero( sample.bigcore0_c );
        in.temp_bigcore1_c = finite_or_zero( sample.bigcore1_c );
        in.temp_gpu_c = finite_or_zero( sample.gpu_c );
        in.temp_npu_c = finite_or_zero( sample.npu_c );
        in.t_policy_c = finite_or_zero( action.t_policy_c );
        ipc::seqlock_write( thermal_box_, in );
        thermal_level_.store( in.thermal_level, std::memory_order_release );
        thermal_freeze_idle_.store( action.freeze_biocore_idle, std::memory_order_release );
    }

    bool BioRuntimeStage::note_bg_arbiter_input( const std::array<double, biocore::kBgChannelCount>& eligibility,
                                                 const double acc_conflict,
                                                 const double pace_curiosity_drive,
                                                 const bool speech_inhibit,
                                                 const bool task_switch_requested ) noexcept
    {
        if ( !cfg_.enabled || !initialized_ )
            return false;
        const auto is_unit_finite = []( const double v ) noexcept { return std::isfinite( v ) && v >= 0.0 && v <= 1.0; };
        if ( !std::all_of( eligibility.begin(), eligibility.end(), is_unit_finite ) ||
             !is_unit_finite( acc_conflict ) || !is_unit_finite( pace_curiosity_drive ) )
        {
            return false;
        }
        BgArbiterRuntimeInput in {};
        in.speech_inhibit = speech_inhibit ? 1u : 0u;
        in.task_switch_requested = task_switch_requested ? 1u : 0u;
        in.acc_conflict = acc_conflict;
        in.pace_curiosity_drive = pace_curiosity_drive;
        in.eligibility = eligibility;
        ipc::seqlock_write( bg_arbiter_box_, in );
        return true;
    }

    bool BioRuntimeStage::note_teacher_episode( const core::TeacherAttentionInput& episode ) noexcept
    {
        if ( !cfg_.enabled || !initialized_ )
            return false;
        TeacherEpisodeInput in {};
        in.av_sync_score = episode.av_sync_score;
        in.dr_ratio_db = episode.dr_ratio_db;
        in.snr_db = episode.snr_db;
        in.present = 1u;
        in.explicit_lesson_marker = episode.explicit_lesson_marker ? 1u : 0u;
        ipc::seqlock_write( teacher_episode_box_, in );
        return true;
    }

    bool BioRuntimeStage::request_sbf_arm( const double target_ms, const double coincidence_threshold ) noexcept
    {
        if ( !cfg_.enabled || !initialized_ )
            return false;
        if ( !std::isfinite( target_ms ) || target_ms < biocore::kSbfMinTargetMs ||
             target_ms > biocore::kSbfMaxTargetMs || !std::isfinite( coincidence_threshold ) ||
             coincidence_threshold <= 0.0 || coincidence_threshold > 1.0 )
        {
            return false;
        }
        SbfCommandInput cmd {};
        cmd.op = 1u;
        cmd.target_ms = target_ms;
        cmd.coincidence_threshold = coincidence_threshold;
        ipc::seqlock_write( sbf_cmd_box_, cmd );
        return true;
    }

    bool BioRuntimeStage::request_sbf_reset() noexcept
    {
        if ( !cfg_.enabled || !initialized_ )
            return false;
        SbfCommandInput cmd {};
        cmd.op = 2u;
        ipc::seqlock_write( sbf_cmd_box_, cmd );
        return true;
    }

    void BioRuntimeStage::pause_bg_arbiter_state() noexcept
    {
        last_arbiter_paused_ = true;
        last_arbiter_result_.directive = core::BgActionDirective::kQuietWatch;
        last_arbiter_result_.speech_disinhibited = false;
        last_bg_directive_.store( static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ), std::memory_order_release );
        last_speech_disinhibited_.store( false, std::memory_order_release );
    }

    void BioRuntimeStage::commit_bg_arbiter_outcome( const Status& st,
                                                     const biocore::BgArbiterStepResult& res ) noexcept
    {
        if ( st.code() == Errc::Busy )
        {
            pause_bg_arbiter_state();
            return;
        }
        if ( !st.ok() )
        {
            last_arbiter_ok_ = false;
            last_arbiter_failed_ = true;
            last_arbiter_paused_ = false;
            last_bg_directive_.store( static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ), std::memory_order_release );
            last_stn_brake_.store( true, std::memory_order_release );
            last_speech_disinhibited_.store( false, std::memory_order_release );
            return;
        }
        last_arbiter_result_ = res;
        last_arbiter_ok_ = true;
        last_arbiter_failed_ = false;
        last_arbiter_paused_ = false;
        last_bg_directive_.store( static_cast<uint8_t>( res.directive ), std::memory_order_release );
        last_stn_brake_.store( res.stn_brake_fired, std::memory_order_release );
        last_speech_disinhibited_.store( res.speech_disinhibited, std::memory_order_release );
        last_sbf_coincidence_.store( finite_or_zero( res.sbf_coincidence ), std::memory_order_release );
        last_sbf_interval_ready_.store( res.sbf_interval_ready, std::memory_order_release );
        bg_arbiter_steps_.fetch_add( 1uLL, std::memory_order_release );
    }

    void BioRuntimeStage::enter_safe_hold( const uint32_t reason ) noexcept
    {
        const uint32_t eff_reason =
            ( reason != 0u ) ? reason : static_cast<uint32_t>( ipc::GuardStopReason::CorridorOther );
        uint32_t expected = 0u;
        safe_hold_reason_.compare_exchange_strong(
            expected, eff_reason, std::memory_order_acq_rel, std::memory_order_acquire );
        const bool newly_latched = !safe_hold_latched_.exchange( true, std::memory_order_seq_cst );
        if ( engine_.phase() != biocore::SleepPhase::kIdle )
            engine_.request_abort();
        engine_.clear_pending_social_da();
        if ( newly_latched )
            discard_memory_tier1_remap();
    }

    void BioRuntimeStage::poll_guard_control() noexcept
    {
        if ( !cfg_.guard_required )
            return;
        const ::sys::GuardPollOutcome out = guard_shm_.poll();
        if ( out.session_id != 0uLL && !safe_hold_latched() )
            guard_session_id_.store( out.session_id, std::memory_order_release );
        guard_arming_.store( out.arming, std::memory_order_seq_cst );
        if ( out.latch_safe_hold )
            enter_safe_hold( out.reason );
        if ( ( safe_hold_latched() || out.arming ) && engine_.phase() != biocore::SleepPhase::kIdle )
            engine_.request_abort();
    }

    void BioRuntimeStage::prime_guard_control_on_init() noexcept
    {
        if ( !cfg_.guard_required )
            return;
        const uint64_t start_ns = now_mono_ns();
        const uint64_t budget_ns = kGuardInitPrimeBudgetMs * kNsPerMs;
        const uint32_t hb_lost = static_cast<uint32_t>( ipc::GuardStopReason::GuardHeartbeatLost );
        const uint64_t max_attempts = kGuardInitPrimeBudgetMs + 16uLL;
        ::sys::GuardPollOutcome out {};
        uint64_t attempt = 0uLL;
        while ( attempt < max_attempts && !stop_requested() )
        {
            out = guard_shm_.poll();
            if ( !out.latch_safe_hold )
                break;
            if ( out.reason != hb_lost || !guard_shm_.is_open() )
                break;
            const uint64_t now_ns = now_mono_ns();
            if ( now_ns < start_ns || ( now_ns - start_ns ) >= budget_ns )
                break;
            const uint64_t remaining_ns = budget_ns - ( now_ns - start_ns );
            sleep_until_monotonic_ns( now_ns + std::min( kNsPerMs, remaining_ns ) );
            ++attempt;
        }
        if ( out.session_id != 0uLL && !safe_hold_latched() )
            guard_session_id_.store( out.session_id, std::memory_order_release );
        guard_arming_.store( out.arming, std::memory_order_seq_cst );
        if ( out.latch_safe_hold )
            enter_safe_hold( out.reason );
        if ( ( safe_hold_latched() || out.arming ) && engine_.phase() != biocore::SleepPhase::kIdle )
            engine_.request_abort();
    }

    void BioRuntimeStage::discard_voice_social_rewards( const uint64_t mono_ns,
                                                        const biocore::SocialRewardReject reason ) noexcept
    {
        if ( !core_ipc_.is_open() || core_ipc_.shm() == nullptr )
        {
            engine_.clear_pending_social_da();
            return;
        }
        biocore::SocialRewardDrainStats stats {};
        const uint32_t popped =
            engine_.discard_voice_social_rewards( core_ipc_.shm()->voice_to_core, 64u, mono_ns, reason, stats );
        sr_popped_ += popped;
        sr_rejected_ += stats.rejected;
    }

    void BioRuntimeStage::init_weight_stats_buffers()
    {
        w_snap_buf_.clear();
        w_snap_active_.clear();
        w_cur_buf_.clear();
        w_baseline_.clear();
        w_base_active_.clear();
        w_scratch_.clear();
        if ( cfg_.guard_required == 0 )
            return;
        const std::size_t n_syn = static_cast<std::size_t>( backend_.active_synapses() );
        w_snap_buf_.assign( n_syn, 0.0 );
        w_snap_active_.assign( n_syn, 0u );
        w_cur_buf_.assign( n_syn, 0.0 );
        w_baseline_.assign( n_syn, 0.0f );
        w_base_active_.assign( n_syn, 0.0f );
        w_scratch_.assign( n_syn, 0.0f );
        for ( std::size_t s = 0u; s < n_syn; ++s )
            w_baseline_[s] = static_cast<float>( backend_.synapse_weight( s ) );
    }

    void BioRuntimeStage::update_weight_stats_if_due( const uint64_t mono_ns ) noexcept
    {
        if ( cfg_.guard_required == 0 )
            return;
        if ( last_weight_stats_ns_ != 0uLL &&
             ( mono_ns < last_weight_stats_ns_ || ( mono_ns - last_weight_stats_ns_ ) < kWeightStatsPeriodNs ) )
            return;
        std::size_t total = 0u;
        if ( !engine_.try_snapshot_synapse_weights(
                 w_snap_buf_.data(), w_snap_active_.data(), w_snap_buf_.size(), total ) )
            return;
        std::size_t n_act = 0u;
        for ( std::size_t s = 0u; s < total; ++s )
        {
            if ( w_snap_active_[s] != 0u )
            {
                w_cur_buf_[n_act] = w_snap_buf_[s];
                w_base_active_[n_act] = w_baseline_[s];
                ++n_act;
            }
        }
        cached_weight_stats_ = ::sys::compute_bio_weight_stats(
            w_cur_buf_.data(), w_base_active_.data(), n_act, w_scratch_.data() );
        last_weight_stats_ns_ = mono_ns;
    }

    void BioRuntimeStage::debug_perturb_ion_for_test( const std::size_t comp,
                                                      const uint32_t ion,
                                                      const double delta_mol ) noexcept
    {
        if ( running_.load( std::memory_order_acquire ) )
            return;
        backend_.debug_perturb_ion( comp, ion, delta_mol );
    }

    void BioRuntimeStage::run_weight_stats_for_test( const uint64_t mono_ns ) noexcept
    {
        if ( running_.load( std::memory_order_acquire ) )
            return;
        update_weight_stats_if_due( mono_ns );
    }

    void BioRuntimeStage::sample_guard_memory_once() noexcept
    {
        if ( cfg_.guard_required == 0 )
            return;
        std::array<char, 8192> buf {};
        std::size_t n = 0u;
        const char* const mem_path = cfg_.meminfo_path.empty() ? "/proc/meminfo" : cfg_.meminfo_path.c_str();
        uint32_t avail_kib = 0u;
        uint32_t cma_kib = 0u;
        if ( read_small_file_noexcept( mem_path, buf.data(), buf.size(), n ) )
        {
            light_ai::sys::MeminfoSnapshot ms {};
            if ( light_ai::sys::parse_meminfo( std::string_view( buf.data(), n ), ms ).ok() )
            {
                if ( ms.has_mem_available )
                    avail_kib = static_cast<uint32_t>( std::min<uint64_t>( ms.mem_available_kib, 0xFFFFFFFFuLL ) );
                if ( ms.has_cma_free )
                    cma_kib = static_cast<uint32_t>( std::min<uint64_t>( ms.cma_free_kib, 0xFFFFFFFFuLL ) );
            }
        }
        mem_available_kib_.store( avail_kib, std::memory_order_release );
        cma_free_kib_.store( cma_kib, std::memory_order_release );
        cgroup_mem_kib_.store( read_self_cgroup_mem_kib( cfg_.cgroup_mem_path ), std::memory_order_release );
    }

    void BioRuntimeStage::flush_rate_stop_log() noexcept
    {
        const uint64_t cur = rate_stop_closures_.load( std::memory_order_acquire );
        if ( cur <= last_logged_rate_stop_closures_ )
            return;
        const uint32_t reason = rate_stop_log_reason_.load( std::memory_order_acquire );
        last_logged_rate_stop_closures_ = cur;
        try
        {
            log_.warn() << "bio_runtime: rate-stop gate closed (reason=" << reason << ", closures=" << cur << ")\n";
        }
        catch ( const std::exception& )
        {
        }
    }

    void BioRuntimeStage::run_aux_loop() noexcept
    {
        uint64_t last_mem_ns = now_mono_ns();
        bool stopping = false;
        while ( !stopping )
        {
            {
                std::unique_lock<platform::PiMutex> lk( aux_mx_ );
                aux_cv_.wait_for( lk, std::chrono::milliseconds( 100 ), [this]() noexcept { return aux_stop_; } );
                stopping = aux_stop_;
            }
            if ( stopping )
                break;
            flush_rate_stop_log();
            if ( cfg_.guard_required != 0 )
            {
                const uint64_t now_ns = now_mono_ns();
                if ( now_ns >= last_mem_ns && ( now_ns - last_mem_ns ) >= kNsPerSec )
                {
                    sample_guard_memory_once();
                    last_mem_ns = now_ns;
                }
            }
        }
        flush_rate_stop_log();
    }

    void BioRuntimeStage::stop_aux_thread() noexcept
    {
        {
            const std::lock_guard<platform::PiMutex> lk( aux_mx_ );
            aux_stop_ = true;
        }
        aux_cv_.notify_all();
        aux_thread_.join();
    }

    void BioRuntimeStage::handle_rate_observation( const biocore::FastStepConfig& step_cfg,
                                                   const uint32_t spike_count,
                                                   const bool had_stimulus ) noexcept
    {
        const double bio_dt_ms = step_cfg.dt_ms * static_cast<double>( step_cfg.fused_k );
        const ::sys::BioRateSample sample {
            bio_dt_ms,
            spike_count,
            static_cast<uint32_t>( engine_.active_counts().neurons ),
            had_stimulus,
        };
        last_rate_outcome_ = rate_monitor_.observe( sample );
        if ( cfg_.guard_required != 0 )
        {
            if ( !last_rate_outcome_.triggered )
                return;
            uint32_t expected = 0u;
            rate_stop_reason_.compare_exchange_strong(
                expected, last_rate_outcome_.reason, std::memory_order_acq_rel, std::memory_order_acquire );
            rate_stop_flag_.store( true, std::memory_order_release );
            enter_safe_hold( last_rate_outcome_.reason );
            return;
        }
        // G6: when guard_required == 0, gate closes during violation and reopens after 5 clean windows with spikes.
        const bool was_active = rate_stop_flag_.load( std::memory_order_acquire );
        const bool now_active = last_rate_outcome_.triggered;
        rate_stop_reason_.store( now_active ? last_rate_outcome_.reason : 0u, std::memory_order_release );
        rate_stop_flag_.store( now_active, std::memory_order_release );
        if ( now_active )
            engine_.clear_pending_social_da();
        if ( !was_active && now_active )
        {
            rate_stop_log_reason_.store( last_rate_outcome_.reason, std::memory_order_release );
            rate_stop_closures_.fetch_add( 1uLL, std::memory_order_acq_rel );
        }
    }

    void BioRuntimeStage::step_bg_arbiter_tick() noexcept
    {
        const bool frozen = thermal_freeze_idle_.load( std::memory_order_acquire );
        if ( frozen || faulted() || engine_.faulted() || safe_hold_latched() || guard_arming() ||
             ( engine_.phase() != biocore::SleepPhase::kIdle ) )
        {
            pause_bg_arbiter_state();
            return;
        }

        BgArbiterRuntimeInput ext_in {};
        if ( ipc::seqlock_read( bg_arbiter_box_, ext_in, 2u ) )
            last_arbiter_input_ = ext_in;

        SbfCommandInput sbf_cmd {};
        if ( ipc::seqlock_read( sbf_cmd_box_, sbf_cmd, 2u ) && sbf_cmd.seq != last_sbf_cmd_seq_ )
        {
            last_sbf_cmd_seq_ = sbf_cmd.seq;
            if ( sbf_cmd.op == 1u )
                static_cast<void>( biocore::sbf_arm( sbf_timing_, sbf_cmd.target_ms, sbf_cmd.coincidence_threshold ) );
            if ( sbf_cmd.op == 2u )
                biocore::sbf_reset( sbf_timing_ );
        }

        const bool self_voice =
            voice_alive_cached_ && ( last_voice_dialog_fsm_ == static_cast<uint32_t>( ipc::DialogFsmState::Speaking ) );
        const biocore::FastStepConfig default_step {};
        const double bio_dt_ms = default_step.dt_ms * static_cast<double>( default_step.fused_k );

        biocore::BgArbiterInput in {};
        in.eligibility = last_arbiter_input_.eligibility;
        in.rpe = 0.0;
        in.acc_conflict = last_arbiter_input_.acc_conflict;
        in.pace_curiosity_drive = last_arbiter_input_.pace_curiosity_drive;
        in.dt_ms = ( std::isfinite( bio_dt_ms ) && bio_dt_ms > 0.0 ) ? bio_dt_ms : 0.5;
        in.speech_inhibit = self_voice || ( last_arbiter_input_.speech_inhibit != 0u );
        in.task_switch_requested = ( last_arbiter_input_.task_switch_requested != 0u );

        biocore::BgArbiterStepResult res {};
        const Status st = engine_.step_bg_arbiter_locked( bg_arbiter_cfg_, in, sbf_timing_, res, true );
        commit_bg_arbiter_outcome( st, res );
    }

    void BioRuntimeStage::apply_bg_arbiter_directive( bool& out_wants_proactive,
                                                      bool& out_is_curiosity ) noexcept
    {
        out_wants_proactive = false;
        out_is_curiosity = false;
        if ( !last_arbiter_ok_ || last_arbiter_failed_ || last_arbiter_paused_ )
            return;
        switch ( last_arbiter_result_.directive )
        {
        case core::BgActionDirective::kChannel2:
            out_wants_proactive = last_arbiter_result_.speech_disinhibited;
            break;
        case core::BgActionDirective::kChannel3:
            bg_task_switch_count_.fetch_add( 1uLL, std::memory_order_release );
            break;
        case core::BgActionDirective::kChannel4:
            bg_pace_curiosity_count_.fetch_add( 1uLL, std::memory_order_release );
            out_is_curiosity = true;
            out_wants_proactive = last_arbiter_result_.speech_disinhibited;
            break;
        case core::BgActionDirective::kChannel0:
        case core::BgActionDirective::kChannel1:
        case core::BgActionDirective::kQuietWatch:
        case core::BgActionDirective::kNone:
            break;
        }
    }

    void BioRuntimeStage::maybe_push_curator_directive( const uint64_t mono_ns,
                                                        const ipc::CuratorDirectivePayload& dir ) noexcept
    {
        constexpr uint64_t curator_push_heartbeat_ns = 1000000000uLL;
        if ( !core_ipc_.is_open() || !voice_alive_cached_ )
            return;
        const uint32_t v_epoch = ipc::atomic_load_acquire( core_ipc_.shm()->ctrl.voice_epoch );
        const bool changed = !has_pushed_curator_dir_ || ( v_epoch != last_curator_voice_epoch_ ) ||
                             ( dir.directive != last_pushed_curator_dir_.directive ) ||
                             ( dir.tone_tag != last_pushed_curator_dir_.tone_tag ) ||
                             ( dir.proactive_allowed != last_pushed_curator_dir_.proactive_allowed );
        const bool hb_due =
            ( mono_ns >= last_curator_push_ns_ ) && ( ( mono_ns - last_curator_push_ns_ ) >= curator_push_heartbeat_ns );
        if ( !changed && !hb_due )
            return;
        if ( core_ipc_.push_curator_directive( dir ) )
        {
            last_pushed_curator_dir_ = dir;
            last_curator_push_ns_ = mono_ns;
            last_curator_voice_epoch_ = v_epoch;
            has_pushed_curator_dir_ = true;
            curator_directives_pushed_.fetch_add( 1uLL, std::memory_order_release );
        }
    }

    bool BioRuntimeStage::poll_teacher_episode( biocore::CuratorInputs& cin ) noexcept
    {
        TeacherEpisodeInput ep {};
        if ( !ipc::seqlock_read( teacher_episode_box_, ep, 2u ) || ( ep.present == 0u ) ||
             ( ep.seq == last_teacher_episode_seq_ ) )
        {
            return false;
        }
        last_teacher_episode_seq_ = ep.seq;
        cin.av_sync_score = ep.av_sync_score;
        cin.dr_ratio_db = ep.dr_ratio_db;
        cin.snr_db = ep.snr_db;
        cin.explicit_lesson_marker = ( ep.explicit_lesson_marker != 0u );
        return true;
    }

    void BioRuntimeStage::route_teacher_episode( const biocore::CuratorInputs& cin, const bool night_active ) noexcept
    {
        core::TeacherAttentionInput in {};
        in.av_sync_score = cin.av_sync_score;
        in.dr_ratio_db = cin.dr_ratio_db;
        in.snr_db = cin.snr_db;
        in.explicit_lesson_marker = cin.explicit_lesson_marker;
        last_teacher_decision_ = teacher_attention_gate_.evaluate( in );
        has_teacher_decision_ = true;
        // An invalid episode never takes a night slot. Nor does one that ends during the night: the slots belong to
        // the running night, and its reset would drop the count.
        if ( last_teacher_decision_.fail_closed || night_active )
            return;
        static_cast<void>( teacher_attention_gate_.try_admit_episode( last_teacher_decision_.mode ) );
    }

    // From a background (or invalid) episode until the next lesson one: no online plasticity, no RPE channel. Before
    // the first episode there is no teacher signal at all, and the awake path keeps its own gates only.
    bool BioRuntimeStage::teacher_background_active() const noexcept
    {
        return has_teacher_decision_ && ( last_teacher_decision_.mode == core::AttentionRoutingMode::kBackgroundMode );
    }

    void BioRuntimeStage::step_curator_voice_tick( const uint64_t mono_ns ) noexcept
    {
        bool wants_proactive = false;
        bool is_curiosity = false;
        apply_bg_arbiter_directive( wants_proactive, is_curiosity );

        const uint32_t fsm = last_voice_dialog_fsm_;
        const bool listening_or_thinking =
            voice_alive_cached_ &&
            ( fsm == static_cast<uint32_t>( ipc::DialogFsmState::Listening ) ||
              fsm == static_cast<uint32_t>( ipc::DialogFsmState::Thinking ) );
        const bool voice_busy =
            listening_or_thinking ||
            ( voice_alive_cached_ && fsm == static_cast<uint32_t>( ipc::DialogFsmState::Speaking ) );
        if ( voice_busy )
            last_voice_active_ns_ = mono_ns;

        const double dt_sec = ( last_curator_eval_ns_ > 0uLL && mono_ns > last_curator_eval_ns_ )
                                  ? std::min( static_cast<double>( mono_ns - last_curator_eval_ns_ ) / 1.0e9, 1.0 )
                                  : 0.0;
        last_curator_eval_ns_ = mono_ns;

        const bool frozen = thermal_freeze_idle_.load( std::memory_order_acquire );
        const biocore::NeuromodulatorState& mods = backend_.neuromodulators();
        biocore::CuratorInputs cin {};
        cin.now_ns = mono_ns;
        cin.bio_phase = frozen ? ipc::BioPhase::DegradedFreeze : static_cast<ipc::BioPhase>( engine_.phase() );
        cin.human_addressed = listening_or_thinking;
        cin.wants_proactive_speak = wants_proactive;
        cin.is_curiosity_candidate = is_curiosity;
        cin.person_present = person_present_.load( std::memory_order_acquire );
        cin.person_absence_before_return_ns = person_return_absence_ns_.load( std::memory_order_acquire );
        cin.vad_silence_ns = ( mono_ns >= last_voice_active_ns_ ) ? ( mono_ns - last_voice_active_ns_ ) : 0uLL;
        cin.da_level = std::isfinite( mods.da ) ? mods.da : 0.5;
        cin.ne_level = std::isfinite( mods.ne ) ? mods.ne : 0.5;
        cin.sht_level = std::isfinite( mods.sht ) ? mods.sht : 0.5;
        cin.gen_id = static_cast<uint32_t>( std::min<uint64_t>( ckpt_worker_.active_generation_id(), 0xFFFFFFFFuLL ) );

        // The phase first: a kIdle that ends a night then comes with the reset that this night has requested.
        const uint8_t sleep_phase_code = night_sleep_phase_.load( std::memory_order_acquire );
        const bool night_active = sleep_phase_code != static_cast<uint8_t>( light_ai::NightlySleepPhase::kIdle );
        if ( night_budget_reset_pending_.exchange( false, std::memory_order_acq_rel ) )
        {
            bg_autonomy_guard_.reset_night_budget();
            teacher_attention_gate_.reset_nightly_quota();
        }
        if ( poll_teacher_episode( cin ) )
            route_teacher_episode( cin, night_active );
        ipc::CuratorDirectivePayload dir = backend_.curator().evaluate( cin, dt_sec );
        if ( ( dir.proactive_allowed != 0u ) && night_active )
        {
            const bool wake_probe_passed = false;
            if ( !bg_autonomy_guard_.allow_night_vocalization( sleep_phase_code, cin.human_addressed,
                                                               wake_probe_passed ) )
            {
                dir.proactive_allowed = 0u;
            }
        }
        last_curator_directive_ = dir;
        maybe_push_curator_directive( mono_ns, dir );
    }

    std::size_t BioRuntimeStage::read_sanitized_spikes( const uint16_t active_neurons,
                                                        std::array<uint16_t, kMaxSensorySpikes>& out_idx,
                                                        std::array<float, kMaxSensorySpikes>& out_cur ) noexcept
    {
        if ( active_neurons == 0u )
            return 0u;
        SensorySpikePayload raw {};
        if ( !ipc::seqlock_read( spike_box_, raw, 3u ) )
            return 0u;
        if ( raw.capture_mono_ns == 0uLL || raw.capture_mono_ns <= last_consumed_spike_capture_ns_ )
            return 0u;
        last_consumed_spike_capture_ns_ = raw.capture_mono_ns;
        if ( raw.count == 0u )
            return 0u;
        const uint32_t limit = std::min<uint32_t>( raw.count, kMaxSensorySpikes );
        const uint16_t max_target = std::min<uint16_t>( active_neurons, static_cast<uint16_t>( kMaxSensorySpikes ) );
        std::array<float, kMaxSensorySpikes> accum {};
        for ( uint32_t i = 0u; i < limit; ++i )
        {
            const uint16_t idx = raw.neuron_indices[i];
            const float cur = raw.input_currents_na[i];
            if ( idx >= kMaxSensorySpikes || !std::isfinite( cur ) )
                continue;
            const uint16_t mapped = static_cast<uint16_t>( idx % max_target );
            const float next_val = accum[mapped] + cur;
            if ( std::isfinite( next_val ) )
                accum[mapped] = next_val;
        }
        std::size_t out_n = 0u;
        for ( uint16_t n = 0u; n < max_target; ++n )
        {
            if ( accum[n] != 0.0f && std::isfinite( accum[n] ) )
            {
                out_idx[out_n] = n;
                out_cur[out_n] = accum[n];
                ++out_n;
            }
        }
        return out_n;
    }

    void BioRuntimeStage::record_rt_jitter_ms( const float wake_jitter_ms ) noexcept
    {
        if ( !std::isfinite( wake_jitter_ms ) || wake_jitter_ms < 0.0f )
            return;
        jitter_ring_[jitter_head_] = wake_jitter_ms;
        jitter_head_ = ( jitter_head_ + 1u ) % kRtJitterWindow;
        if ( jitter_count_ < kRtJitterWindow )
            ++jitter_count_;
        if ( jitter_count_ == 0u )
            return;
        std::copy_n( jitter_ring_.data(), jitter_count_, jitter_scratch_.data() );
        const std::size_t p99_idx = std::min( jitter_count_ - 1u, ( jitter_count_ * 99u ) / 100u );
        std::nth_element( jitter_scratch_.data(), jitter_scratch_.data() + p99_idx,
                          jitter_scratch_.data() + jitter_count_ );
        cached_p99_jitter_ms_ = jitter_scratch_[p99_idx];
    }

    biocore::FastStepConfig BioRuntimeStage::make_tick_step_config( const uint64_t mono_ns,
                                                                    bool& out_slow_stdp_due ) const noexcept
    {
        biocore::FastStepConfig cfg {};
        out_slow_stdp_due = false;

        const bool frozen = thermal_freeze_idle_.load( std::memory_order_acquire );
        const bool engine_busy = ( engine_.phase() != biocore::SleepPhase::kIdle );
        const bool self_voice =
            voice_alive_cached_ && ( last_voice_dialog_fsm_ == static_cast<uint32_t>( ipc::DialogFsmState::Speaking ) );
        const biocore::BgState& bg = backend_.bg_state();
        const bool conflict_brake =
            is_bg_conflict_brake( bg ) || last_arbiter_failed_ || ( last_arbiter_ok_ && last_arbiter_result_.stn_brake_fired );
        // Also hold gate closed if the arbiter paused earlier on this tick (sleep/thermal exit race).
        const bool gate_open = !frozen && !faulted() && !engine_.faulted() && !safe_hold_latched() &&
                               !rate_stop_active() && !guard_arming() && !engine_busy && !self_voice &&
                               !conflict_brake && !last_arbiter_paused_ && !teacher_background_active();
        if ( !gate_open )
        {
            cfg.da_delta = 0.0f;
            cfg.da_stdp_gate = 0u;
            cfg.run_slow_stdp = 0u;
            return cfg;
        }

        // Single reward owner (PR-FIX-06c, H15): BioEngine::pending_social_da_ supplies step da_delta;
        // never feed bg.rpe back into FastStepConfig::da_delta.
        cfg.da_delta = 0.0f;
        cfg.da_stdp_gate = 1u;
        const bool cadence_due = ( last_slow_stdp_ns_ == 0uLL ) ||
                                 ( mono_ns >= last_slow_stdp_ns_ && ( mono_ns - last_slow_stdp_ns_ ) >= kSlowStdpMinPeriodNs );
        if ( cadence_due )
        {
            cfg.run_slow_stdp = 1u;
            out_slow_stdp_due = true;
        }
        return cfg;
    }

    void BioRuntimeStage::sync_voice_ipc_state( const uint64_t mono_ns ) noexcept
    {
        const bool guard_closed = safe_hold_latched() || guard_arming();
        const bool discard_rewards = guard_closed || teacher_background_active();
        if ( discard_rewards )
        {
            discard_voice_social_rewards( mono_ns, guard_closed ? biocore::SocialRewardReject::kGuardHeldOrArming
                                                                : biocore::SocialRewardReject::kTeacherBackground );
        }
        if ( !core_ipc_.is_voice_alive( mono_ns, kVoiceHeartbeatStaleNs ) )
            return;

        uint32_t dialog_fsm = 0u;
        uint32_t curio_en = 0u;
        uint32_t curio_facts = 0u;
        uint32_t barge_seq = 0u;
        uint32_t kws_seq = 0u;
        core_ipc_.read_voice_state( dialog_fsm, curio_en, curio_facts, barge_seq, kws_seq );
        voice_alive_cached_ = true;
        last_voice_dialog_fsm_ = dialog_fsm;
        VoiceActivityInput vin {};
        vin.voice_alive = true;
        vin.dialog_fsm = dialog_fsm;
        vin.barge_in_seq = barge_seq;
        vin.kws_wake_seq = kws_seq;
        const VoiceActivityResult vres = voice_activity_.observe( vin );
        if ( vres.update_last_activity )
            note_activity( mono_ns );
        if ( vres.interrupt_sleep && engine_.phase() != biocore::SleepPhase::kIdle )
            engine_.request_abort();

        if ( discard_rewards )
            return;
        biocore::SocialRewardDrainStats stats {};
        const uint32_t popped = engine_.drain_voice_social_rewards( core_ipc_.shm()->voice_to_core, 16u, stats );
        sr_popped_ += popped;
        sr_accepted_ += stats.accepted;
        sr_clamped_ += stats.clamped;
        sr_rejected_ += stats.rejected;
    }

    void BioRuntimeStage::push_thermal_policy_if_needed( const uint64_t mono_ns,
                                                         const uint8_t tlevel,
                                                         const uint32_t v_epoch ) noexcept
    {
        if ( tlevel == last_pushed_thermal_level_ &&
             v_epoch == last_seen_voice_epoch_.load( std::memory_order_acquire ) )
        {
            return;
        }
        ThermalRuntimeInput th {};
        ipc::ThermalPolicyUpdate upd {};
        upd.ts_mono_ns = mono_ns;
        upd.thermal_level = tlevel;
        if ( ipc::seqlock_read( thermal_box_, th, 2u ) )
        {
            upd.pause_curiosity = th.pause_curiosity;
            upd.pause_voice = th.pause_voice;
        }
        if ( upd.thermal_level != 0u )
            upd.pause_curiosity = 1u;
        if ( upd.thermal_level >= 3u )
            upd.pause_voice = 1u;
        if ( core_ipc_.push_thermal_policy( upd ) )
        {
            last_pushed_thermal_level_ = tlevel;
            last_seen_voice_epoch_.store( v_epoch, std::memory_order_release );
        }
    }

    void BioRuntimeStage::sync_core_ipc_tick( const uint64_t mono_ns ) noexcept
    {
        voice_alive_cached_ = false;
        last_voice_dialog_fsm_ = 0u;
        if ( !core_ipc_.is_open() )
            return;

        sync_voice_ipc_state( mono_ns );

        const bool frozen = thermal_freeze_idle_.load( std::memory_order_acquire );
        const uint32_t bio_phase = frozen
                                       ? static_cast<uint32_t>( ipc::BioPhase::DegradedFreeze )
                                       : static_cast<uint32_t>( engine_.phase() );
        const uint8_t tlevel = thermal_level_.load( std::memory_order_acquire );
        core_ipc_.publish_core_state( mono_ns, bio_phase, 0u, static_cast<uint32_t>( tlevel ) );

        const uint32_t v_epoch = ipc::atomic_load_acquire( core_ipc_.shm()->ctrl.voice_epoch );
        push_thermal_policy_if_needed( mono_ns, tlevel, v_epoch );
        poll_memory_remap_ipc( mono_ns, v_epoch );
    }

    void BioRuntimeStage::fill_ipc_and_vision_snapshot( ipc::TelemetrySnapshotShm& snap,
                                                        const uint64_t mono_ns,
                                                        const uint64_t brain_inject_ns,
                                                        const uint32_t da_stdp_gate,
                                                        uint32_t& ext_flags ) const noexcept
    {
        snap.da_stdp_gate_active = da_stdp_gate;
        if ( core_ipc_.is_open() )
        {
            uint32_t dialog_fsm = 0u;
            uint32_t curio_en = 0u;
            uint32_t curio_facts = 0u;
            uint32_t barge_seq = 0u;
            uint32_t kws_seq = 0u;
            if ( core_ipc_.is_voice_alive( mono_ns, kVoiceHeartbeatStaleNs ) )
                core_ipc_.read_voice_state( dialog_fsm, curio_en, curio_facts, barge_seq, kws_seq );
            snap.dialog_fsm = static_cast<uint8_t>( std::min<uint32_t>( dialog_fsm, 255u ) );
            snap.curiosity_enabled = curio_en;
            snap.curiosity_facts_today = curio_facts;
            snap.sr_popped = sr_popped_;
            snap.sr_accepted = sr_accepted_;
            snap.sr_clamped = sr_clamped_;
            snap.sr_rejected = sr_rejected_;
            snap.da_stdp_gate_active = da_stdp_gate;
            ext_flags |= ipc::kTelemExtSocialReward;
        }

        VisionTelemetryInput vis {};
        if ( ipc::seqlock_read( vision_box_, vis ) )
        {
            snap.vision_fps = vis.vision_fps;
            snap.vision_dropped_frames = vis.dropped_frames;
            snap.vision_stale_frames = vis.stale_frames;
            snap.vision_to_brain_p99_ms = vis.vision_to_brain_p99_ms;
            snap.foa_clamp_events = vis.foa_clamp_events;
            snap.vision_capture_mono_ns = vis.capture_mono_ns;
            snap.vision_brain_inject_mono_ns = ( vis.capture_mono_ns > 0uLL ) ? std::max( brain_inject_ns, vis.capture_mono_ns ) : 0uLL;
        }
    }

    void BioRuntimeStage::fill_thermal_snapshot( ipc::TelemetrySnapshotShm& snap ) noexcept
    {
        ThermalRuntimeInput th {};
        if ( ipc::seqlock_read( thermal_box_, th, 2u ) )
            last_thermal_input_ = th;
        const uint8_t atomic_tlevel = thermal_level_.load( std::memory_order_acquire );
        const uint8_t eff_tlevel = std::max( last_thermal_input_.thermal_level, atomic_tlevel );
        snap.thermal_level = eff_tlevel;
        snap.gov_state = eff_tlevel;
        snap.temp_soc_c = last_thermal_input_.temp_soc_c;
        snap.temp_gpu_c = last_thermal_input_.temp_gpu_c;
    }

    void BioRuntimeStage::fill_guard_and_training_snapshot( ipc::TelemetrySnapshotShm& snap,
                                                            uint32_t& ext_flags ) const noexcept
    {
        const bool held = safe_hold_latched();
        snap.train_session_id = guard_session_id_.load( std::memory_order_acquire );
        snap.safe_hold_reason = safe_hold_reason_.load( std::memory_order_acquire );
        snap.train_state = 0u;
        if ( cfg_.guard_required != 0 && !guard_arming() )
            snap.train_state = 1u;
        if ( held )
            snap.train_state = 2u;
        const uint64_t slow_runs = slow_stdp_runs_.load( std::memory_order_acquire );
        snap.slow_stdp_passes = static_cast<uint32_t>( std::min<uint64_t>( slow_runs, 0xFFFFFFFFuLL ) );
        snap.rewards_applied = sr_accepted_;
        snap.rewards_rejected = sr_rejected_;

        snap.rate_hz_win =
            finite_or_zero_masked( last_rate_outcome_.rate_hz_win, ipc::kNonFiniteRateHzWin, snap.nonfinite_mask );
        snap.silence_bio_sec = finite_or_zero_masked(
            last_rate_outcome_.silence_bio_sec, ipc::kNonFiniteSilenceBioSec, snap.nonfinite_mask );
        snap.high_hz_bio_sec = finite_or_zero_masked(
            last_rate_outcome_.high_hz_bio_sec, ipc::kNonFiniteHighHzBioSec, snap.nonfinite_mask );
        if ( rate_stop_active() )
            ext_flags |= ipc::kTelemExtRateStop;

        snap.w_curr_fnv1a = cached_weight_stats_.w_curr_fnv1a;
        snap.w_min = cached_weight_stats_.w_min;
        snap.w_p50 = cached_weight_stats_.w_p50;
        snap.w_max = cached_weight_stats_.w_max;
        snap.w_sat_frac = cached_weight_stats_.w_sat_frac;
        snap.dw_mean_rel = cached_weight_stats_.dw_mean_rel;
        snap.dw_max_abs = cached_weight_stats_.dw_max_abs;
        snap.nonfinite_mask |= cached_weight_stats_.nonfinite_mask;

        snap.ion_drift_max = finite_or_zero_masked(
            static_cast<float>( last_ion_drift_max_ ), ipc::kNonFiniteIonDriftMax, snap.nonfinite_mask );
        snap.last_da_applied = finite_or_zero_masked(
            engine_.last_da_applied(), ipc::kNonFiniteLastDaApplied, snap.nonfinite_mask );
        snap.cma_free_kib = cma_free_kib_.load( std::memory_order_acquire );
        snap.mem_available_kib = mem_available_kib_.load( std::memory_order_acquire );
        snap.cgroup_mem_kib = cgroup_mem_kib_.load( std::memory_order_acquire );
    }

    void BioRuntimeStage::publish_snapshot( const uint64_t mono_ns,
                                            const uint64_t brain_inject_ns,
                                            const float step_wall_ms,
                                            const uint32_t da_stdp_gate,
                                            const biocore::FastStepConfig& step_cfg ) noexcept
    {
        if ( shm_map_ == nullptr )
            return;
        ipc::TelemetrySnapshotShm snap {};
        snap.abi_magic = ipc::kTelemetryMagic;
        snap.abi_version = ipc::kTelemetryAbiVersion;
        snap.ts_mono_ns = mono_ns;
        fill_neuromodulator_telemetry( backend_, snap );

        const bool frozen = thermal_freeze_idle_.load( std::memory_order_acquire );
        const biocore::BioEngineCounts counts = engine_.active_counts();
        snap.bio_phase = frozen ? static_cast<uint8_t>( ipc::BioPhase::DegradedFreeze )
                                : static_cast<uint8_t>( engine_.phase() );
        snap.active_neurons = counts.neurons;
        snap.active_compartments = counts.comps;
        snap.active_synapses = counts.active_synapses;
        snap.w_hot_bytes = clamp_u32( engine_.last_w_hot_bytes() );
        snap.gpu_wall_ms = finite_or_zero_masked( step_wall_ms, ipc::kNonFinitePerf, snap.nonfinite_mask );
        snap.rt_p99_jitter_ms = finite_or_zero_masked( cached_p99_jitter_ms_, ipc::kNonFinitePerf, snap.nonfinite_mask );
        snap.rss_core_kib = rss_kib_.load( std::memory_order_acquire );
        const bool halted = faulted() || engine_.faulted() || frozen;
        snap.biocore_time_scale = compute_biocore_time_scale( step_cfg, cfg_.step_ms, halted );
        snap.bion_generation_id = ckpt_worker_.active_generation_id();
        fill_cluster_spike_rates( backend_, counts.neurons, snap.cluster_spike_hz, snap.nonfinite_mask );

        fill_thermal_snapshot( snap );
        fill_invariant_telemetry( engine_, snap );

        const bool arbiter_paused =
            last_arbiter_paused_ || halted || ( engine_.phase() != biocore::SleepPhase::kIdle );
        if ( arbiter_paused )
        {
            last_bg_directive_.store( static_cast<uint8_t>( core::BgActionDirective::kQuietWatch ),
                                      std::memory_order_release );
            last_speech_disinhibited_.store( false, std::memory_order_release );
        }
        fill_bg_and_curator_telemetry( backend_, last_arbiter_ok_, last_arbiter_failed_, arbiter_paused,
                                       last_arbiter_result_, last_curator_directive_, snap );

        snap.bion_active_slot = static_cast<uint8_t>( ckpt_worker_.active_slot() );
        if ( engine_.horizon_configured() )
            snap.bion_horizon_reason = static_cast<uint8_t>( std::min<uint32_t>( engine_.horizon_contract().snapshot_reason, 255u ) );


        uint32_t ext_flags = ipc::kTelemExtInvariants | ipc::kTelemExtBg | ipc::kTelemExtCurator |
                             ipc::kTelemExtBionSlot | ipc::kTelemExtVision | ipc::kTelemExtTraining;
        fill_guard_and_training_snapshot( snap, ext_flags );
        fill_ipc_and_vision_snapshot( snap, mono_ns, brain_inject_ns, da_stdp_gate, ext_flags );
        snap.ext_flags = ext_flags;
        auto* const box = static_cast<ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( shm_map_ );
        ipc::seqlock_write( *box, snap );
        snapshots_published_.fetch_add( 1uLL, std::memory_order_release );
    }

    void BioRuntimeStage::handle_checkpoint_write_done( const BionCheckpointRequestMeta& meta,
                                                        const Status& write_status,
                                                        const biocore::BionSlotId written_slot ) noexcept
    {
        static_cast<void>( written_slot );
        const bool ok = write_status.ok();
        commit_or_discard_memory_remap( ok, ok, meta.generation_id, now_mono_ns(), meta.remap_prep_seq );
        if ( !ok )
        {
            if ( meta.kind == BionCheckpointKind::Emergency )
                emergency_retry_needed_.store( true, std::memory_order_release );
            if ( meta.kind == BionCheckpointKind::Periodic )
            {
                if ( meta.run_emmc_backup )
                    periodic_ckpt_backup_req_.store( true, std::memory_order_release );
                periodic_retry_needed_.store( true, std::memory_order_release );
            }
            return;
        }
        if ( meta.kind == BionCheckpointKind::Emergency )
        {
            emergency_retry_needed_.store( false, std::memory_order_release );
            emergency_ckpt_ack_.store( true, std::memory_order_release );
            return;
        }
        if ( meta.kind != BionCheckpointKind::Periodic )
            return;
        if ( !periodic_ckpt_backup_req_.load( std::memory_order_acquire ) )
            periodic_retry_needed_.store( false, std::memory_order_release );
        if ( meta.run_emmc_backup && core_ipc_.is_open() && wall_clock_synced_.load( std::memory_order_acquire ) )
        {
            ipc::CmdConsolidateEpisodes cmd {};
            cmd.ts_mono_ns = now_mono_ns();
            cmd.bion_generation_id = meta.generation_id;
            cmd.backup_pages_per_step = kDefaultBackupPagesPerStep;
            cmd.run_emmc_backup = 1u;
            cmd.run_fts_optimize = 0u;
            static_cast<void>( core_ipc_.push_consolidate_episodes( cmd ) );
        }
        periodic_ckpt_count_.fetch_add( 1uLL, std::memory_order_release );
    }

    void BioRuntimeStage::submit_async_checkpoint( const BionCheckpointKind kind,
                                                   const uint64_t target_req_seq,
                                                   const bool consume_backup ) noexcept
    {
        if ( cfg_.guard_required != 0 || safe_hold_latched() || faulted() || engine_.faulted() ||
             !ckpt_worker_.ready_for_writes() )
        {
            return;
        }
        std::vector<uint8_t>* const stage_buf = ckpt_worker_.try_acquire_stage_buffer();
        if ( stage_buf == nullptr )
            return;
        const uint64_t gen_id = next_gen_id_.load( std::memory_order_acquire ) + 1uLL;
        const uint64_t remap_seq = remap_prep_seq_atomic_.load( std::memory_order_acquire );
        const uint64_t cap_mono = now_mono_ns();
        const uint64_t ts_utc_ns = now_utc_ns();
        const Status exp_st =
            ( test_ckpt_export_fn_ != nullptr )
                ? test_ckpt_export_fn_( gen_id, ts_utc_ns, *stage_buf, test_ckpt_export_ctx_ )
                : engine_.export_bion_v15_locked_noalloc( gen_id, ts_utc_ns, *stage_buf );
        if ( !exp_st.ok() )
        {
            last_export_fail_mono_ns_ = cap_mono;
            ckpt_worker_.cancel_staging();
            ckpt_worker_.record_export_failure( kind, gen_id, exp_st.code() );
            return;
        }
        last_export_fail_mono_ns_ = 0uLL;
        next_gen_id_.store( gen_id, std::memory_order_release );
        BionCheckpointRequestMeta meta {};
        meta.generation_id = gen_id;
        meta.request_seq = target_req_seq;
        meta.capture_mono_ns = cap_mono;
        meta.remap_prep_seq = remap_seq;
        meta.kind = kind;
        if ( kind == BionCheckpointKind::Emergency )
        {
            last_submitted_emergency_seq_ = target_req_seq;
            emergency_retry_needed_.store( false, std::memory_order_release );
        }
        if ( kind == BionCheckpointKind::Periodic )
        {
            last_submitted_periodic_seq_ = target_req_seq;
            periodic_retry_needed_.store( false, std::memory_order_release );
            meta.run_emmc_backup =
                consume_backup ? periodic_ckpt_backup_req_.exchange( false, std::memory_order_acq_rel ) : false;
        }
        ckpt_worker_.publish_staged( meta );
    }

    // Note: export_retry_due() applies a shared export-failure backoff; after an export error,
    // a subsequent emergency checkpoint request may wait up to retry_min_interval_ns before retrying.
    void BioRuntimeStage::service_async_checkpoint_requests() noexcept
    {
        const uint64_t now_ns = now_mono_ns();
        if ( !export_retry_due( now_ns ) )
        {
            return;
        }
        const uint64_t em_seq = emergency_ckpt_req_seq_.load( std::memory_order_acquire );
        const bool em_new = ( em_seq > last_submitted_emergency_seq_ );
        const bool em_retry = emergency_retry_needed_.load( std::memory_order_acquire );
        if ( em_new || ( em_retry && ckpt_worker_.retry_due( now_ns ) ) )
        {
            submit_async_checkpoint( BionCheckpointKind::Emergency, em_seq, false );
            return;
        }
        const uint64_t per_seq = periodic_ckpt_req_seq_.load( std::memory_order_acquire );
        const bool per_new = ( per_seq > last_submitted_periodic_seq_ );
        const bool per_retry = periodic_retry_needed_.load( std::memory_order_acquire );
        if ( per_new || ( per_retry && ckpt_worker_.retry_due( now_ns ) ) )
        {
            submit_async_checkpoint( BionCheckpointKind::Periodic, per_seq, true );
        }
    }

    float BioRuntimeStage::step_bio_once( const biocore::FastStepConfig& step_cfg,
                                          std::array<uint16_t, kMaxSensorySpikes>& idx_buf,
                                          std::array<float, kMaxSensorySpikes>& cur_buf,
                                          bool& out_step_ok,
                                          uint32_t& out_spike_count,
                                          bool& out_had_stimulus ) noexcept
    {
        float step_wall_ms = 0.0f;
        out_step_ok = false;
        out_spike_count = 0u;
        out_had_stimulus = false;
        const bool frozen = thermal_freeze_idle_.load( std::memory_order_acquire );
        if ( !faulted() && !engine_.faulted() && !frozen )
        {
            const bool held = safe_hold_latched();
            if ( held )
                engine_.clear_pending_social_da();
            const std::size_t n_spikes =
                held ? 0u : read_sanitized_spikes( engine_.active_counts().neurons, idx_buf, cur_buf );
            const bool has_spikes = ( n_spikes > 0u );
            const biocore::SensorySpikeBatch batch {
                has_spikes ? idx_buf.data() : nullptr,
                n_spikes,
                has_spikes ? cur_buf.data() : nullptr,
                n_spikes,
            };
            biocore::FastStepMetrics metrics {};
            const Status st = engine_.step_fused( step_cfg, batch, metrics );
            step_wall_ms = metrics.wall_time_ms;
            if ( st.ok() )
            {
                out_step_ok = true;
                out_spike_count = metrics.spike_count;
                out_had_stimulus = has_spikes;
                last_ion_drift_max_ = metrics.ion_drift_max;
                consecutive_step_failures_ = 0u;
                ticks_completed_.fetch_add( 1uLL, std::memory_order_release );
            }
            if ( !st.ok() && !engine_.faulted() )
            {
                ++consecutive_step_failures_;
                if ( consecutive_step_failures_ >= kMaxConsecutiveStepFailures )
                    faulted_.store( true, std::memory_order_release );
            }
        }
        if ( engine_.faulted() )
            faulted_.store( true, std::memory_order_release );
        service_async_checkpoint_requests();
        return step_wall_ms;
    }

    void BioRuntimeStage::sleep_until_monotonic_ns( const uint64_t target_ns ) noexcept
    {
        const uint64_t chunk_ns = kMaxSleepChunkMs * kNsPerMs;
        while ( !stop_requested() )
        {
            const uint64_t now_ns = now_mono_ns();
            if ( now_ns >= target_ns )
                return;
            const uint64_t wake_ns = std::min( target_ns, now_ns + chunk_ns );
            timespec ts {};
            ts.tv_sec = static_cast<time_t>( wake_ns / kNsPerSec );
            ts.tv_nsec = static_cast<long>( wake_ns % kNsPerSec );
            // Sleep: the absolute-time grid of the RT steps, in chunks so that stop is seen.
            static_cast<void>( ::clock_nanosleep( CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr ) );
        }
    }

    void BioRuntimeStage::poll_guard_and_abort_sleep() noexcept
    {
        poll_guard_control();
        if ( ( safe_hold_latched() || guard_arming() ) && engine_.phase() != biocore::SleepPhase::kIdle )
            engine_.request_abort();
    }

    float BioRuntimeStage::execute_rt_tick_step( const biocore::FastStepConfig& step_cfg,
                                                 const uint64_t tick_start_ns,
                                                 const bool slow_stdp_due,
                                                 std::array<uint16_t, kMaxSensorySpikes>& idx_buf,
                                                 std::array<float, kMaxSensorySpikes>& cur_buf,
                                                 bool& out_step_ok ) noexcept
    {
        uint32_t step_spikes = 0u;
        bool step_had_stim = false;
        float step_wall_ms = step_bio_once( step_cfg, idx_buf, cur_buf, out_step_ok, step_spikes, step_had_stim );
        if ( out_step_ok && !modular_rt_.empty() && modular_rt_[0].ready() )
        {
            biocore::AdexTier1StepConfig mod_cfg {};
            mod_cfg.write_gate = !safe_hold_latched();
            mod_cfg.recall_gate = true;
            mod_cfg.replay_gate = ( engine_.phase() != biocore::SleepPhase::kIdle );
            mod_cfg.run_plasticity = slow_stdp_due && !safe_hold_latched();
            biocore::AdexTier1StepMetrics mod_metrics {};
            const uint64_t mod_t0_ns = now_mono_ns();
            const Status mod_st = modular_rt_[0].step_noalloc( mod_cfg, mod_metrics );
            const uint64_t mod_t1_ns = now_mono_ns();
            if ( mod_t1_ns > mod_t0_ns )
            {
                step_wall_ms += static_cast<float>( mod_t1_ns - mod_t0_ns ) / static_cast<float>( kNsPerMs );
            }
            if ( !mod_st.ok() || ( mod_metrics.sat_flag != 0u ) )
            {
                out_step_ok = false;
                faulted_.store( true, std::memory_order_release );
            }
            if ( out_step_ok )
            {
                modular_last_spikes_.store( mod_metrics.spike_count, std::memory_order_release );
                modular_steps_completed_.fetch_add( 1uLL, std::memory_order_release );
            }
        }
        if ( out_step_ok )
            handle_rate_observation( step_cfg, step_spikes, step_had_stim );
        if ( slow_stdp_due && out_step_ok )
        {
            last_slow_stdp_ns_ = tick_start_ns;
            slow_stdp_runs_.fetch_add( 1uLL, std::memory_order_release );
        }
        return step_wall_ms;
    }

    void BioRuntimeStage::run_rt_loop() noexcept
    {
        prefault_current_thread_stack( kRtStackPrefaultBytes );
        pin_current_thread_rt( "bio_engine", cfg_.cpu, cfg_.rt_prio, log_ );

        const uint64_t period_ns = static_cast<uint64_t>( std::max( 1, cfg_.step_ms ) ) * kNsPerMs;
        std::array<uint16_t, kMaxSensorySpikes> spike_idx_buf {};
        std::array<float, kMaxSensorySpikes> spike_cur_buf {};
        uint64_t last_seen_capture_ns = 0uLL;
        uint64_t last_inject_ns = 0uLL;
        uint64_t expected_tick_ns = now_mono_ns();
        uint64_t rtc_check_tick = 0uLL;

        while ( !stop_requested() )
        {
            const uint64_t tick_start_ns = now_mono_ns();
            if ( !wall_clock_synced_.load( std::memory_order_acquire ) && ( ( rtc_check_tick % 100uLL ) == 0uLL ) )
                static_cast<void>( refresh_wall_clock_gate() );
            ++rtc_check_tick;
            const uint64_t jitter_ns = ( tick_start_ns >= expected_tick_ns )
                                           ? ( tick_start_ns - expected_tick_ns )
                                           : ( expected_tick_ns - tick_start_ns );
            record_rt_jitter_ms( static_cast<float>( jitter_ns ) / static_cast<float>( kNsPerMs ) );
            poll_guard_and_abort_sleep();
            sync_core_ipc_tick( tick_start_ns );
            step_bg_arbiter_tick();
            step_curator_voice_tick( tick_start_ns );
            bool slow_stdp_due = false;
            const biocore::FastStepConfig step_cfg = make_tick_step_config( tick_start_ns, slow_stdp_due );
            bool step_ok = false;
            const float step_wall_ms =
                execute_rt_tick_step( step_cfg, tick_start_ns, slow_stdp_due, spike_idx_buf, spike_cur_buf, step_ok );

            const uint64_t tick_done_ns = now_mono_ns();
            update_weight_stats_if_due( tick_done_ns );
            VisionTelemetryInput vis {};
            if ( ipc::seqlock_read( vision_box_, vis ) && vis.capture_mono_ns > last_seen_capture_ns )
            {
                last_seen_capture_ns = vis.capture_mono_ns;
                last_inject_ns = std::max( tick_done_ns, vis.capture_mono_ns );
            }
            const uint32_t reported_gate = ( step_ok && step_cfg.da_stdp_gate != 0u ) ? 1u : 0u;
            last_inject_ns_ = last_inject_ns;
            last_step_wall_ms_ = step_wall_ms;
            last_da_stdp_gate_ = reported_gate;
            publish_snapshot( tick_done_ns, last_inject_ns, step_wall_ms, reported_gate, step_cfg );
            expected_tick_ns += period_ns;
            if ( tick_done_ns > expected_tick_ns + period_ns )
                expected_tick_ns = tick_done_ns + period_ns;
            sleep_until_monotonic_ns( expected_tick_ns );
        }
        running_.store( false, std::memory_order_release );
    }

    bool BioRuntimeStage::refresh_wall_clock_gate() noexcept
    {
        struct timespec ts {};
        const bool synced = ( ::clock_gettime( CLOCK_REALTIME, &ts ) == 0 ) &&
                            ( validated_wall_clock_ns(
                                  static_cast<int64_t>( ts.tv_sec ), static_cast<int64_t>( ts.tv_nsec ) ) != 0uLL );
        if ( synced )
        {
            wall_clock_synced_.store( true, std::memory_order_release );
            sleep_deferred_rtc_.store( false, std::memory_order_release );
        }
        if ( !synced && !wall_clock_synced_.load( std::memory_order_acquire ) )
            sleep_deferred_rtc_.store( true, std::memory_order_release );
        return synced;
    }

    Status BioRuntimeStage::run_nightly_sleep_consolidation_at( const int64_t epoch_sec ) noexcept
    {
        if ( !initialized_ )
            return make_status( Errc::Invalid, "bio_runtime: not initialized" );
        if ( faulted() || engine_.faulted() || safe_hold_latched() || guard_arming() )
            return make_status( Errc::Failed, "bio_runtime: faulted, safe_hold, or arming; nightly sleep refused" );
        if ( !allow_nightly_sleep_consolidation( epoch_sec ) )
        {
            wall_clock_synced_.store( false, std::memory_order_release );
            sleep_deferred_rtc_.store( true, std::memory_order_release );
            return make_status( Errc::Busy, "bio_runtime: nightly sleep deferred until RTC/NTP >= 2026" );
        }
        wall_clock_synced_.store( true, std::memory_order_release );
        sleep_deferred_rtc_.store( false, std::memory_order_release );
        if ( !nightly_sleep_fsm_.start_cycle() )
        {
            return make_status( Errc::Busy, "bio_runtime: nightly sleep fsm cycle rejected" );
        }
        night_sleep_phase_.store( static_cast<uint8_t>( nightly_sleep_fsm_.phase() ), std::memory_order_release );
        const Status st = engine_.run_sleep_consolidation( &allow_sleep_after_phase_capture, this );
        if ( !st.ok() )
        {
            nightly_sleep_fsm_.reset_to_idle();
            night_sleep_phase_.store( static_cast<uint8_t>( light_ai::NightlySleepPhase::kIdle ),
                                      std::memory_order_release );
            discard_memory_tier1_remap();
            return st;
        }
        night_budget_reset_pending_.store( true, std::memory_order_release );
        nightly_sleep_fsm_.reset_to_idle();
        night_sleep_phase_.store( static_cast<uint8_t>( light_ai::NightlySleepPhase::kIdle ),
                                  std::memory_order_release );
        stage_live_sleep_tier1_remap();
        return st;
    }

    void BioRuntimeStage::stage_live_sleep_tier1_remap() noexcept
    {
        bool staged_ok = false;
        {
            const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
            if ( !memory_bridge_ready_ || memory_bridge_.empty() || memory_remap_staged_ ||
                 sleep_remap_scratch_.empty() )
            {
                return;
            }
            const std::size_t pair_count = memory_bridge_[0].collect_live_tier1_attrs(
                sleep_remap_scratch_.data(), sleep_remap_scratch_.size() );
            if ( pair_count == 0u )
                return;
            const uint64_t base_gen =
                std::max( next_gen_id_.load( std::memory_order_acquire ), ckpt_worker_.active_generation_id() );
            const uint64_t target_gen = base_gen + 1uLL;
            // PR-INT-05a live plumbing: identity-validated live Tier-1 map until sleep emits reassigned attr_ids.
            staged_ok = stage_memory_tier1_remap_locked(
                            sleep_remap_scratch_.data(), pair_count, target_gen, 1.0, true )
                            .ok();
        }
        if ( staged_ok && cfg_.guard_required == 0 )
            request_periodic_checkpoint( true );
    }

    Status BioRuntimeStage::run_nightly_sleep_consolidation() noexcept
    {
        struct timespec ts {};
        const int64_t sec = ( ::clock_gettime( CLOCK_REALTIME, &ts ) == 0 ) ? static_cast<int64_t>( ts.tv_sec ) : 0LL;
        return run_nightly_sleep_consolidation_at( sec );
    }

    void BioRuntimeStage::request_periodic_checkpoint( const bool run_emmc_backup ) noexcept
    {
        if ( run_emmc_backup )
            periodic_ckpt_backup_req_.store( true, std::memory_order_release );
        periodic_ckpt_req_seq_.fetch_add( 1uLL, std::memory_order_acq_rel );
    }

    bool BioRuntimeStage::poll_periodic_checkpoint_if_due( const uint64_t now_mono ) noexcept
    {
        if ( !initialized_ || cfg_.guard_required != 0 || safe_hold_latched() || cfg_.checkpoint_interval_sec == 0u ||
             faulted() || engine_.faulted() || thermal_frozen() )
        {
            return false;
        }
        const uint64_t interval_ns = static_cast<uint64_t>( cfg_.checkpoint_interval_sec ) * kNsPerSec;
        if ( now_mono < last_periodic_ckpt_ns_ || ( now_mono - last_periodic_ckpt_ns_ ) < interval_ns )
            return false;
        last_periodic_ckpt_ns_ = now_mono;
        request_periodic_checkpoint( true );
        return true;
    }

    bool BioRuntimeStage::poll_nightly_sleep_if_due( const int64_t epoch_sec, const uint64_t now_mono ) noexcept
    {
        if ( !initialized_ || safe_hold_latched() || guard_arming() || faulted() || engine_.faulted() || thermal_frozen() )
            return false;
        if ( !is_wall_clock_synced( epoch_sec ) )
        {
            wall_clock_synced_.store( false, std::memory_order_release );
            sleep_deferred_rtc_.store( true, std::memory_order_release );
            return false;
        }
        const uint64_t last_act = last_activity_mono_ns_.load( std::memory_order_acquire );
        const int64_t prev_day = last_sleep_day_id_.load( std::memory_order_acquire );
        if ( !should_trigger_nightly_sleep( epoch_sec, now_mono, last_act, prev_day, cfg_ ) )
            return false;
        engine_.clear_abort();
        const Status st = run_nightly_sleep_consolidation_at( epoch_sec );
        if ( !st.ok() )
            return false;
        last_sleep_day_id_.store( epoch_sec / kSecPerDay, std::memory_order_release );
        if ( cfg_.guard_required == 0 )
            request_periodic_checkpoint( true );
        return true;
    }

    Status BioRuntimeStage::write_final_checkpoint() noexcept
    {
        if ( cfg_.guard_required != 0 || safe_hold_latched() || faulted() || engine_.faulted() ||
             !ckpt_worker_.ready_for_writes() )
        {
            return {};
        }
        const uint64_t gen_id = std::max( next_gen_id_.load( std::memory_order_acquire ), ckpt_worker_.active_generation_id() ) + 1uLL;
        const uint64_t remap_seq = remap_prep_seq_atomic_.load( std::memory_order_acquire );
        const Status exp_st = engine_.export_bion_v15_locked( gen_id, now_utc_ns(), bion_export_buf_ );
        if ( !exp_st.ok() )
            return exp_st;
        next_gen_id_.store( gen_id, std::memory_order_release );
        BionCheckpointRequestMeta meta {};
        meta.generation_id = gen_id;
        meta.request_seq = 0uLL;
        meta.capture_mono_ns = now_mono_ns();
        meta.remap_prep_seq = remap_seq;
        meta.kind = BionCheckpointKind::Final;
        meta.run_emmc_backup = false;
        const Status wr_st = ckpt_worker_.submit_and_wait( meta, bion_export_buf_ );
        if ( !wr_st.ok() )
            return wr_st;
        publish_snapshot(
            now_mono_ns(), last_inject_ns_, last_step_wall_ms_, last_da_stdp_gate_, biocore::FastStepConfig {} );
        return {};
    }

    Status BioRuntimeStage::shutdown() noexcept
    {
        if ( !cfg_.enabled || !initialized_ || shutdown_done_ )
            return {};
        shutdown_done_ = true;

        // 1. Stop RT bio loop, then wait for any in-flight async checkpoint write to finish.
        local_stop_.store( true, std::memory_order_release );
        rt_thread_.join();
        running_.store( false, std::memory_order_release );
        stop_aux_thread();
        ckpt_worker_.wait_idle();

        // 2. Drain any staged quarantined post-mortem snapshot off the RT path.
        Status final_st {};
        if ( engine_.postmortem_slot_state() == biocore::kPmSlotReady )
        {
            std::string pm_path;
            const Status pm_st = engine_.drain_postmortem( cfg_.state_dir, pm_path );
            if ( pm_st.ok() )
            {
                try
                {
                    last_pm_path_ = pm_path;
                    log_.warn() << "bio: drained quarantined post-mortem to " << last_pm_path_ << '\n';
                }
                catch ( const std::exception& )
                {
                }
            }
            if ( !pm_st.ok() && final_st.ok() )
                final_st = pm_st;
        }

        // 3. Write final atomic .bion A/B checkpoint via worker (skipped if engine is faulted),
        //    then stop and join the checkpoint worker thread before closing IPC/SHM.
        const Status ckpt_st = write_final_checkpoint();
        if ( !ckpt_st.ok() && final_st.ok() )
            final_st = ckpt_st;
        ckpt_worker_.stop();

        // 4. Atomically mark bridge not ready, discard/clear under single lock, and close IPC/SHM.
        {
            const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
            memory_bridge_ready_ = false;
            if ( !memory_bridge_.empty() )
            {
                memory_bridge_[0].discard_tier1_remap();
                memory_bridge_[0].clear();
            }
            staged_remap_count_ = 0u;
            committed_remap_count_ = 0u;
            committed_remap_gen_id_ = 0uLL;
            memory_remap_staged_ = false;
        }
        remap_publish_pending_.store( false, std::memory_order_release );
        remap_has_committed_.store( false, std::memory_order_release );
        guard_shm_.close();
        core_ipc_.close();
        close_telemetry_shm();
        initialized_ = false;
        return final_st;
    }

    void BioRuntimeStage::init_memory_bridge()
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        if ( memory_bridge_.empty() )
        {
            std::vector<MemoryIndexBridge> tmp( 1u );
            memory_bridge_.swap( tmp );
        }
        staged_remap_ipc_buf_.assign( kMemoryBridgeCapacity, ipc::MemoryRemapEntry {} );
        committed_remap_ipc_buf_.assign( kMemoryBridgeCapacity, ipc::MemoryRemapEntry {} );
        sleep_remap_scratch_.assign( kMemoryBridgeCapacity, Tier1RemapPair {} );
    }

    void BioRuntimeStage::clear_memory_bridge_buffers() noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        std::vector<MemoryIndexBridge> empty_bridge {};
        memory_bridge_.swap( empty_bridge );
        std::vector<ipc::MemoryRemapEntry> empty_staged {};
        staged_remap_ipc_buf_.swap( empty_staged );
        std::vector<ipc::MemoryRemapEntry> empty_committed {};
        committed_remap_ipc_buf_.swap( empty_committed );
        std::vector<Tier1RemapPair> empty_scratch {};
        sleep_remap_scratch_.swap( empty_scratch );
        memory_bridge_ready_ = false;
        staged_remap_count_ = 0u;
        committed_remap_count_ = 0u;
        committed_remap_gen_id_ = 0uLL;
        memory_remap_staged_ = false;
    }

    Status BioRuntimeStage::register_memory_episode( const MemoryBridgeEntry& entry,
                                                     MemoryBridgeEntry& out_evicted,
                                                     bool& out_did_evict ) noexcept
    {
        out_did_evict = false;
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        if ( !memory_bridge_ready_ || memory_bridge_.empty() )
            return make_status( Errc::Invalid, "bio_runtime: memory bridge not initialized" );
        return memory_bridge_[0].insert_or_evict( entry, out_evicted, out_did_evict );
    }

    Status BioRuntimeStage::find_memory_episode_by_tier0_key( const uint64_t tier0_key,
                                                              MemoryBridgeEntry& out_entry ) const noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        if ( !memory_bridge_ready_ || memory_bridge_.empty() )
            return make_status( Errc::Invalid, "bio_runtime: memory bridge not initialized" );
        return memory_bridge_[0].find_by_tier0_key( tier0_key, out_entry );
    }

    Status BioRuntimeStage::find_trusted_memory_episode( const uint64_t tier0_key,
                                                         MemoryBridgeEntry& out_entry ) const noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        if ( !memory_bridge_ready_ || memory_bridge_.empty() )
            return make_status( Errc::Invalid, "bio_runtime: memory bridge not initialized" );
        return memory_bridge_[0].find_trusted_by_tier0_key( tier0_key, out_entry );
    }

    Status BioRuntimeStage::find_trusted_memory_episode_for_modality( const uint64_t tier0_key,
                                                                      const uint8_t modality,
                                                                      MemoryBridgeEntry& out_entry ) const noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        if ( !memory_bridge_ready_ || memory_bridge_.empty() )
            return make_status( Errc::Invalid, "bio_runtime: memory bridge not initialized" );
        return memory_bridge_[0].find_trusted_by_tier0_key_for_modality( tier0_key, modality, out_entry );
    }

    Status BioRuntimeStage::find_memory_episode_by_tier1_attr( const uint32_t tier1_attr_id,
                                                               MemoryBridgeEntry& out_entry ) const noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        if ( !memory_bridge_ready_ || memory_bridge_.empty() )
            return make_status( Errc::Invalid, "bio_runtime: memory bridge not initialized" );
        return memory_bridge_[0].find_by_tier1_attr( tier1_attr_id, out_entry );
    }

    Status BioRuntimeStage::stage_memory_tier1_remap( const Tier1RemapPair* const pairs,
                                                      const std::size_t count,
                                                      const uint64_t target_bion_gen_id,
                                                      const double jaccard_score,
                                                      const bool sleep_gate_passed ) noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        return stage_memory_tier1_remap_locked(
            pairs, count, target_bion_gen_id, jaccard_score, sleep_gate_passed );
    }

    Status BioRuntimeStage::stage_memory_tier1_remap_locked( const Tier1RemapPair* const pairs,
                                                             const std::size_t count,
                                                             const uint64_t target_bion_gen_id,
                                                             const double jaccard_score,
                                                             const bool sleep_gate_passed ) noexcept
    {
        if ( !memory_bridge_ready_ || memory_bridge_.empty() )
            return make_status( Errc::Invalid, "bio_runtime: memory bridge not initialized" );
        if ( faulted() || engine_.faulted() )
            return make_status( Errc::Failed, "bio_runtime: faulted; tier1 remap stage refused" );
        if ( !sleep_gate_passed )
            return make_status( Errc::Failed, "bio_runtime: sleep gate not passed" );
        if ( target_bion_gen_id == 0uLL || ( count > 0u && pairs == nullptr ) )
            return make_status( Errc::Invalid, "bio_runtime: invalid tier1 remap parameters" );
        if ( !std::isfinite( jaccard_score ) || jaccard_score < kMemoryBridgeMinJaccard || jaccard_score > 1.0 )
            return make_status( Errc::Invalid, "bio_runtime: tier1 remap jaccard below threshold" );
        if ( count > kMemoryBridgeCapacity || count > staged_remap_ipc_buf_.size() )
            return make_status( Errc::Invalid, "bio_runtime: tier1 remap count exceeds capacity" );
        const Status st = memory_bridge_[0].stage_tier1_remap(
            pairs, count, target_bion_gen_id, jaccard_score, sleep_gate_passed );
        if ( !st.ok() )
        {
            memory_bridge_[0].discard_tier1_remap();
            staged_remap_count_ = 0u;
            memory_remap_staged_ = false;
            return st;
        }
        for ( std::size_t i = 0u; i < count; ++i )
        {
            staged_remap_ipc_buf_[i].old_attr_id = pairs[i].old_attr_id;
            staged_remap_ipc_buf_[i].new_attr_id = pairs[i].new_attr_id;
        }
        staged_remap_count_ = static_cast<uint32_t>( count );
        memory_remap_staged_ = true;
        ++remap_prep_seq_;
        staged_remap_prep_seq_ = remap_prep_seq_;
        remap_prep_seq_atomic_.store( remap_prep_seq_, std::memory_order_release );
        return {};
    }

    void BioRuntimeStage::discard_memory_tier1_remap() noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        if ( !memory_bridge_.empty() )
            memory_bridge_[0].discard_tier1_remap();
        staged_remap_count_ = 0u;
        memory_remap_staged_ = false;
    }

    std::size_t BioRuntimeStage::memory_bridge_size() const noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        return memory_bridge_.empty() ? 0u : memory_bridge_[0].size();
    }

    uint64_t BioRuntimeStage::memory_bridge_last_committed_gen() const noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        return memory_bridge_.empty() ? 0uLL : memory_bridge_[0].last_committed_bion_gen_id();
    }

    bool BioRuntimeStage::publish_committed_memory_remap_locked( const uint64_t mono_ns ) noexcept
    {
        if ( !core_ipc_.is_open() || memory_bridge_.empty() )
            return false;
        if ( committed_remap_gen_id_ == 0uLL || committed_remap_count_ > committed_remap_ipc_buf_.size() )
            return false;
        const Status pub_st = core_ipc_.publish_remap_batch(
            mono_ns, committed_remap_gen_id_, committed_remap_ipc_buf_.data(), committed_remap_count_ );
        if ( !pub_st.ok() )
            return false;
        remap_publish_pending_.store( false, std::memory_order_release );
        remap_publishes_.fetch_add( 1uLL, std::memory_order_release );
        return true;
    }

    void BioRuntimeStage::commit_or_discard_memory_remap( const bool ckpt_ok,
                                                          const bool wrote,
                                                          const uint64_t gen_id,
                                                          const uint64_t mono_ns,
                                                          const uint64_t snap_remap_prep_seq ) noexcept
    {
        const std::lock_guard<std::mutex> lk( memory_bridge_mx_ );
        if ( memory_bridge_.empty() )
        {
            staged_remap_count_ = 0u;
            memory_remap_staged_ = false;
            return;
        }
        if ( !memory_remap_staged_ || snap_remap_prep_seq < staged_remap_prep_seq_ )
            return;
        if ( !ckpt_ok || !wrote )
        {
            memory_bridge_[0].discard_tier1_remap();
            staged_remap_count_ = 0u;
            memory_remap_staged_ = false;
            return;
        }
        bool notify_voice = false;
        const Status st = memory_bridge_[0].commit_tier1_remap( gen_id, true, notify_voice );
        if ( !st.ok() )
        {
            memory_bridge_[0].discard_tier1_remap();
            staged_remap_count_ = 0u;
            memory_remap_staged_ = false;
            return;
        }
        const uint32_t batch_count = staged_remap_count_;
        staged_remap_count_ = 0u;
        memory_remap_staged_ = false;
        remap_commits_.fetch_add( 1uLL, std::memory_order_release );
        if ( notify_voice )
        {
            std::copy_n( staged_remap_ipc_buf_.cbegin(), batch_count, committed_remap_ipc_buf_.begin() );
            committed_remap_count_ = batch_count;
            committed_remap_gen_id_ = gen_id;
            remap_has_committed_.store( true, std::memory_order_release );
            remap_publish_pending_.store( true, std::memory_order_release );
            if ( publish_committed_memory_remap_locked( mono_ns ) )
                last_remap_voice_epoch_.store( last_seen_voice_epoch_.load( std::memory_order_acquire ), std::memory_order_release );
        }
    }

    void BioRuntimeStage::poll_memory_remap_ipc( const uint64_t mono_ns, const uint32_t voice_epoch ) noexcept
    {
        const bool pending = remap_publish_pending_.load( std::memory_order_acquire );
        const uint32_t prev_epoch = last_remap_voice_epoch_.load( std::memory_order_acquire );
        const bool resync = remap_has_committed_.load( std::memory_order_acquire ) &&
                            ( voice_epoch != prev_epoch ) && core_ipc_.needs_remap_resync();
        if ( !pending && !resync )
            return;
        const std::unique_lock<std::mutex> lk( memory_bridge_mx_, std::try_to_lock );
        if ( !lk.owns_lock() )
            return;
        if ( publish_committed_memory_remap_locked( mono_ns ) )
            last_remap_voice_epoch_.store( voice_epoch, std::memory_order_release );
    }
}  // namespace light_ai::app
