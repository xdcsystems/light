// SPDX-License-Identifier: MIT
// tools/biocore_mali_bench.cpp -- PR-3A.4 CPU/Mali parity, fail-closed probes and fused-step latency bench.
// Usage: BUILD_ON_A76=1 bash scripts/a76_slot.sh ./build/biocore_mali_bench --cache-dir <ocl_cache_dir>
//   The cache dir holds the offline *.cl30.bin binaries written by ocl_precompile. Exit 0 = every hard assert held.
//   The latency gates assume one isolated A76 core (isolcpus=4-7): an unpinned run lands on an A55 and the
//   host-side enqueue cost alone pushes p50 past 0.70 ms.
//   Stage 2 drives the retina from real dma-bufs of /dev/dma_heap/system (never memfd) with an eventfd as the
//   producer's release fence, checks CPU/Mali parity on the same buffers, the fail-closed paths and a 10k-step soak.

#include <dirent.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <sched.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "bench_stats.hpp"
#include "biocore/bio_backend.hpp"
#include "biocore/bio_invariant_telemetry.hpp"
#include "biocore/hines_cn_sg.hpp"
#include "biocore/hybrid_bridge.hpp"
#include "biocore/retina_y8.hpp"
#include "core/status.hpp"
#include "dd_math/dd_oracle_vectors.hpp"
#include "media/dma_heap.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitFail = 1;
    constexpr int kExitBadCli = 2;
    constexpr uint16_t kNeurons = 256U;
    constexpr uint16_t kCompartments = 1280U;
    constexpr uint16_t kSynapses = 10240U;
    constexpr uint16_t kMinDelayTicks = 10U;
    constexpr uint32_t kFusedK = 10U;
    constexpr double kDtMs = 0.05;
    constexpr int kParitySteps = 100;
    constexpr int kWarmupMinSteps = 200;
    constexpr int kWarmupMaxSteps = 4000;
    constexpr double kWarmupMinMs = 150.0;
    constexpr std::size_t kLatencySteps = 200U;
    constexpr std::size_t kSlowStdpPeriod = 40U;
    constexpr std::size_t kInputNeurons = 64U;
    constexpr double kIonDriftLimit = 1.0e-9;
    constexpr double kIonDriftInvestigate = 1.0e-12;
    constexpr double kVmParityLimitMv = 1.0e-3;
    constexpr double kRoundTripLimitMv = 1.0e-9;
    constexpr double kUnderflowDtMs = 1.0e-60;
    constexpr double kIonRelDendLimit = 1.0e-7;
    constexpr double kIonRelSomaLimit = 1.0e-6;
    constexpr double kIonDeltaFromRestMinMol = 1.0e-6;
    constexpr double kStateFieldLimit = 1.0e-5;
    // Stage 2 parity snapshot: quiescent steps (no sensory spikes, no retina) after the driven run. The GPU HH gates are fp32,
    // so mid-action-potential vm differs by up to ~1.6e-3 mV (Stage 1 too, steps 6-9); the gap contracts once the cells rest.
    constexpr int kStage2SettleSteps = 60;
    constexpr double kNeuromodLimit = 1.0e-12;
    constexpr double kP50LimitMs = 0.70;  // Option (B): k=10 ticks/step on Mali-G610 MC4
    constexpr double kP99LimitMs = 1.00;
    // Stage 2 retina path: one extra Mali dispatch (biocore_retina_y8_inject) per step; Alex decision 2026-12-18.
    constexpr double kRetinaP50LimitMs = 0.80;
    constexpr uint32_t kRetinaWidth = 640U;
    constexpr uint32_t kRetinaHeight = 480U;
    constexpr uint32_t kRetinaStride = 704U;  // padded row pitch, as an ISP/RGA plane would have
    constexpr std::size_t kRetinaBytes = std::size_t { kRetinaStride } * kRetinaHeight;
    constexpr std::size_t kRetinaBuffers = 4U;  // rotating producer buffers == kMaliRetinaImportSlots: no re-import
    constexpr std::size_t kSmallBufBytes = 4096U;
    constexpr std::size_t kStage2WarmupSteps = 400U;
    constexpr std::size_t kSoakSteps = 10000U;
    constexpr double kRetinaEffectMinMv = 1.0e-6;
    constexpr const char* kDmaHeapPath = "/dev/dma_heap/system";
    constexpr uint32_t kHybridParityT1Neurons = 4096U;
    constexpr uint32_t kHybridSoakT1Neurons = 15000U;
    constexpr uint32_t kHybridT1Fanout = 32U;
    constexpr float kHybridParityT1IextPa = 600.0F;
    constexpr float kHybridT1IextPa = 320.0F;
    constexpr std::size_t kHybridParitySteps = 40U;
    constexpr std::size_t kHybridDt10Steps = 1000U;
    constexpr std::size_t kHybridMaxT1MemBytes = 8U * 1024U * 1024U;
    constexpr uint32_t kHybridMaxWHotBytes = 786432U;

    using Clock = std::chrono::steady_clock;
    using Samples = std::array<double, kLatencySteps>;

    struct Stimulus
    {
        std::array<uint16_t, kInputNeurons> idx {};
        std::array<float, kInputNeurons> cur {};
        biocore::SensorySpikeBatch batch {};
    };

    struct ParityTally
    {
        uint64_t cpu_spikes = 0U;
        uint64_t gpu_spikes = 0U;
        int first_mismatch_step = -1;
        double cpu_drift_max = 0.0;
        double gpu_drift_max = 0.0;
        int failures = 0;
    };

    struct LatencyStats
    {
        double p50 = 0.0;
        double p95 = 0.0;
        double p99 = 0.0;
        double max = 0.0;
        long minflt = 0;
        long majflt = 0;
    };

    struct RetinaBuf
    {
        int fd = -1;
        uint8_t* map = nullptr;  // MAP_SHARED view the producer writes, pre-faulted at setup
    };

    // The bench owns every fd here; the backends only borrow them per step_fused call.
    struct RetinaRig
    {
        std::array<RetinaBuf, kRetinaBuffers> bufs {};
        int fence = -1;  // eventfd standing in for the producer's release sync_file (sw_sync is root-only)
        biocore::RetinaGeometry geo {};
    };

    struct SoakProbe
    {
        long rss_kb = 0;
        long open_fds = 0;
        rusage ru {};         // whole process, including the Mali driver's own worker threads
        rusage ru_thread {};  // the calling thread only: producer writes + step_fused (the hot path under test)
    };

    bool expect( const bool cond, const char* what, int& failures )
    {
        std::cout << ( cond ? "  PASS " : "  FAIL " ) << what << '\n';
        failures += cond ? 0 : 1;
        return cond;
    }

    // Deterministic, non-quiescent drive: 64 neurons per step, rotating over the population.
    void fill_stimulus( Stimulus& s, const uint32_t step ) noexcept
    {
        for ( std::size_t i = 0U; i < kInputNeurons; ++i )
        {
            s.idx[i] = static_cast<uint16_t>( ( i * 4U + step ) % kNeurons );
            s.cur[i] = 10.0F + 2.0F * static_cast<float>( ( i + step ) % 4U );
        }
        s.batch.neuron_indices = s.idx.data();
        s.batch.neuron_count = kInputNeurons;
        s.batch.input_currents_na = s.cur.data();
        s.batch.current_count = kInputNeurons;
    }

    biocore::BioBackendInitConfig make_init_config( const std::string& cache_dir ) noexcept
    {
        biocore::BioBackendInitConfig cfg {};
        cfg.active_neurons = kNeurons;
        cfg.active_compartments = kCompartments;
        cfg.active_synapses = kSynapses;
        cfg.min_axonal_delay_ticks = kMinDelayTicks;
        cfg.ocl_cache_dir = cache_dir.c_str();
        return cfg;
    }

    biocore::FastStepConfig make_step_config( const uint8_t run_slow_stdp ) noexcept
    {
        biocore::FastStepConfig cfg {};
        cfg.dt_ms = kDtMs;
        cfg.fused_k = kFusedK;
        cfg.da_delta = 0.25F;
        cfg.da_stdp_gate = 1U;
        cfg.run_slow_stdp = run_slow_stdp;
        return cfg;
    }

    void print_status( const char* what, const Status& st )
    {
        std::cout << "  " << what << ": " << ( st.ok() ? "ok" : st.what() ) << '\n';
    }

    void report_step_error( const char* what, const Status& st )
    {
        if ( !st.ok() )
        {
            print_status( what, st );
        }
    }

    // NaN-propagating max: once either side is NaN the result stays NaN, so every later `<=` gate fails closed.
    double max_nan( const double a, const double b ) noexcept
    {
        return ( std::isnan( a ) || std::isnan( b ) ) ? std::numeric_limits<double>::quiet_NaN() : std::max( a, b );
    }

    void tally_step( ParityTally& t,
                     const int step,
                     const biocore::FastStepMetrics& mc,
                     const biocore::FastStepMetrics& mg ) noexcept
    {
        t.cpu_spikes += mc.spike_count;
        t.gpu_spikes += mg.spike_count;
        const bool mismatch = mc.spike_count != mg.spike_count && t.first_mismatch_step < 0;
        t.first_mismatch_step = mismatch ? step : t.first_mismatch_step;
        t.cpu_drift_max = max_nan( t.cpu_drift_max, mc.ion_drift_max );
        t.gpu_drift_max = max_nan( t.gpu_drift_max, mg.ion_drift_max );
        const bool bad = mc.nan_inf_detected != 0U || mg.nan_inf_detected != 0U || !( mg.ion_drift_max <= kIonDriftLimit ) ||
                         !( mc.ion_drift_max <= kIonDriftLimit );
        t.failures += bad ? 1 : 0;
    }

    int run_parity_steps( biocore::CpuNeonFp64Backend& cpu, biocore::MaliOpenCl3Backend& gpu )
    {
        ParityTally t {};
        Stimulus s {};
        const biocore::FastStepConfig cfg = make_step_config( 1U );
        int step = 0;
        bool ok = true;
        while ( ok && step < kParitySteps )
        {
            fill_stimulus( s, static_cast<uint32_t>( step ) );
            biocore::FastStepMetrics mc {};
            biocore::FastStepMetrics mg {};
            const Status sc = cpu.step_fused( cfg, s.batch, -1, -1, mc );
            const Status sg = gpu.step_fused( cfg, s.batch, -1, -1, mg );
            ok = sc.ok() && sg.ok();
            report_step_error( "cpu step", sc );
            report_step_error( "gpu step", sg );
            if ( ok )
            {
                tally_step( t, step, mc, mg );
            }
            ++step;
        }
        int failures = ok ? 0 : 1;
        std::cout << std::setprecision( 3 ) << std::scientific;
        std::cout << "  spikes cpu=" << t.cpu_spikes << " gpu=" << t.gpu_spikes << " first_mismatch_step=" << t.first_mismatch_step
                  << " ion_drift_max cpu=" << t.cpu_drift_max << " gpu=" << t.gpu_drift_max << '\n';
        std::cout << std::defaultfloat;
        expect( t.cpu_spikes > 0U, "cpu_spike_count > 0", failures );
        expect( t.gpu_spikes == t.cpu_spikes && t.first_mismatch_step < 0, "gpu_spike_count == cpu_spike_count (every step)", failures );
        expect( t.failures == 0, "nan_inf_detected == 0 and ion_drift_max <= 1e-9 on every step", failures );
        expect( t.gpu_drift_max < kIonDriftInvestigate, "gpu ion_drift_max < 1e-12 (investigate otherwise)", failures );
        return failures;
    }

    int check_vm_parity( const biocore::CpuNeonFp64Backend& cpu, biocore::MaliOpenCl3Backend& gpu )
    {
        std::vector<double> vc( kCompartments, 0.0 );
        std::vector<double> vg( kCompartments, 0.0 );
        int failures = 0;
        const bool pulled = cpu.pull_dirty_for_sleep( vc.data(), vc.size() ).ok() && gpu.pull_dirty_for_sleep( vg.data(), vg.size() ).ok();
        expect( pulled, "pull_dirty_for_sleep cpu + gpu", failures );
        double max_abs = pulled ? 0.0 : HUGE_VAL;
        double sum_sq = 0.0;
        std::size_t worst = 0U;
        for ( std::size_t i = 0U; i < vc.size(); ++i )
        {
            const double d = std::fabs( vc[i] - vg[i] );
            worst = ( d > std::fabs( vc[worst] - vg[worst] ) ) ? i : worst;
            max_abs = max_nan( max_abs, d );
            sum_sq += d * d;
        }
        const double rms = std::sqrt( sum_sq / static_cast<double>( vc.size() ) );
        std::cout << std::setprecision( 3 ) << std::scientific << "  vm max_abs_diff=" << max_abs << " mV rms=" << rms << " mV\n"
                  << std::defaultfloat;
        // Worst compartment and its membrane potential: a large diff at a depolarized vm points at action-potential phase.
        std::cout << "  vm worst compartment=" << worst << " cpu=" << vc[worst] << " mV gpu=" << vg[worst] << " mV\n";
        expect( max_abs <= kVmParityLimitMv, "max_abs_vm_diff <= 1.0e-3 mV", failures );

        // Round trip: the CPU state pushed into the GPU must read back unchanged (DD split of each fp64).
        const bool pushed = gpu.push_consolidated_topology_sync( vc.data(), vc.size() ).ok() &&
                            gpu.pull_dirty_for_sleep( vg.data(), vg.size() ).ok();
        double rt_max = pushed ? 0.0 : HUGE_VAL;
        for ( std::size_t i = 0U; i < vc.size(); ++i )
        {
            rt_max = max_nan( rt_max, std::fabs( vc[i] - vg[i] ) );
        }
        std::cout << std::setprecision( 3 ) << std::scientific << "  push/pull round-trip max_abs=" << rt_max << " mV\n"
                  << std::defaultfloat;
        expect( pushed && rt_max <= kRoundTripLimitMv, "push_consolidated_topology_sync round-trip <= 1e-9 mV", failures );
        return failures;
    }

    int check_fail_closed( biocore::CpuNeonFp64Backend& cpu, biocore::MaliOpenCl3Backend& gpu, const std::string& cache_dir )
    {
        int failures = 0;
        Stimulus s {};
        fill_stimulus( s, 0U );
        s.batch.current_count = kInputNeurons - 1U;
        biocore::FastStepMetrics m {};
        const Status malformed = gpu.step_fused( make_step_config( 0U ), s.batch, -1, -1, m );
        expect( malformed.code() == Errc::Invalid, "malformed batch -> Errc::Invalid", failures );

        fill_stimulus( s, 0U );
        biocore::FastStepConfig under = make_step_config( 0U );
        under.dt_ms = kUnderflowDtMs;
        const Status underflow = gpu.step_fused( under, s.batch, -1, -1, m );
        expect( underflow.code() == Errc::Invalid, "dt_ms float underflow -> Errc::Invalid", failures );

        const biocore::BioBackendInitConfig icfg = make_init_config( cache_dir );
        expect( gpu.holds_production_state() && gpu.init( icfg ).code() == Errc::Busy,
                "gpu holds_production_state -> init Busy",
                failures );
        expect( cpu.holds_production_state() && cpu.init( icfg ).code() == Errc::Busy,
                "cpu holds_production_state -> init Busy",
                failures );
        expect( gpu.initialized() && gpu.step_fused( make_step_config( 0U ), s.batch, -1, -1, m ).ok(),
                "gpu still steps after the rejected calls",
                failures );
        return failures;
    }

    using bench::nearest_rank;

    // Steps the backend kLatencySteps times with no output in the loop; slow_period 0 = fast path only.
    template <typename Backend>
    bool measure_latency( Backend& be, const std::size_t slow_period, LatencyStats& out )
    {
        Samples samples {};
        std::fill( samples.begin(), samples.end(), 0.0 );
        Stimulus s {};
        const biocore::FastStepConfig fast = make_step_config( 0U );
        const biocore::FastStepConfig slow = make_step_config( 1U );
        rusage ru_before {};
        rusage ru_after {};
        ::getrusage( RUSAGE_SELF, &ru_before );
        bool ok = true;
        std::size_t i = 0U;
        while ( ok && i < kLatencySteps )
        {
            const bool run_slow = slow_period != 0U && ( i + 1U ) % slow_period == 0U;
            fill_stimulus( s, static_cast<uint32_t>( i ) );  // varied drive per step, prepared outside the timed region
            biocore::FastStepMetrics m {};
            const auto t0 = Clock::now();
            ok = be.step_fused( run_slow ? slow : fast, s.batch, -1, -1, m ).ok() && m.nan_inf_detected == 0U;
            samples[i] = std::chrono::duration<double, std::milli>( Clock::now() - t0 ).count();
            ok = ok && m.ion_drift_max <= kIonDriftLimit;
            ++i;
        }
        ::getrusage( RUSAGE_SELF, &ru_after );
        if ( !ok )
        {
            return false;
        }
        std::sort( samples.begin(), samples.end() );
        out.p50 = nearest_rank( samples, 0.50 );
        out.p95 = nearest_rank( samples, 0.95 );
        out.p99 = nearest_rank( samples, 0.99 );
        out.max = samples.back();
        out.minflt = ru_after.ru_minflt - ru_before.ru_minflt;
        out.majflt = ru_after.ru_majflt - ru_before.ru_majflt;
        return true;
    }

    // At least kWarmupMinSteps fused steps and kWarmupMinMs of wall time, slow_stdp every kSlowStdpPeriod steps (as measured).
    template <typename Backend>
    bool warm_up( Backend& be, int& steps_out, double& ms_out )
    {
        Stimulus s {};
        const biocore::FastStepConfig fast = make_step_config( 0U );
        const biocore::FastStepConfig slow = make_step_config( 1U );
        const auto t0 = Clock::now();
        double elapsed_ms = 0.0;
        bool ok = true;
        int i = 0;
        while ( ok && i < kWarmupMaxSteps && ( i < kWarmupMinSteps || elapsed_ms < kWarmupMinMs ) )
        {
            const bool run_slow = ( static_cast<std::size_t>( i ) + 1U ) % kSlowStdpPeriod == 0U;
            fill_stimulus( s, static_cast<uint32_t>( i ) );
            biocore::FastStepMetrics m {};
            ok = be.step_fused( run_slow ? slow : fast, s.batch, -1, -1, m ).ok() && m.nan_inf_detected == 0U;
            ++i;
            elapsed_ms = std::chrono::duration<double, std::milli>( Clock::now() - t0 ).count();
        }
        steps_out = i;
        ms_out = elapsed_ms;
        return ok && i >= kWarmupMinSteps && elapsed_ms >= kWarmupMinMs;
    }

    std::string read_sysfs_line( const char* path )
    {
        std::ifstream in( path );
        std::string line;
        return std::getline( in, line ) ? line : std::string( "n/a" );
    }

    void print_environment()
    {
        cpu_set_t set;
        CPU_ZERO( &set );
        std::cout << "[env] sched_getaffinity cpus:";
        if ( ::sched_getaffinity( 0, sizeof( set ), &set ) == 0 )
        {
            for ( int c = 0; c < CPU_SETSIZE; ++c )
            {
                std::cout << ( CPU_ISSET( c, &set ) ? " " + std::to_string( c ) : std::string() );
            }
        }
        else
        {
            std::cout << " n/a";
        }
        std::cout << "\n[env] gpu devfreq governor=" << read_sysfs_line( "/sys/class/devfreq/fb000000.gpu/governor" )
                  << " cur_freq=" << read_sysfs_line( "/sys/class/devfreq/fb000000.gpu/cur_freq" ) << '\n'
                  << "[env] cpu4 cpufreq governor=" << read_sysfs_line( "/sys/devices/system/cpu/cpu4/cpufreq/scaling_governor" )
                  << " cur_freq=" << read_sysfs_line( "/sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq" ) << '\n';
    }

    void print_latency_row( const char* label, const LatencyStats& st )
    {
        std::cout << std::fixed << std::setprecision( 3 ) << "  | " << std::left << std::setw( 26 ) << label << std::right << " | "
                  << std::setw( 7 ) << st.p50 << " | " << std::setw( 7 ) << st.p95 << " | " << std::setw( 7 ) << st.p99 << " | "
                  << std::setw( 7 ) << st.max << " | " << std::setw( 6 ) << st.minflt << " | " << std::setw( 6 ) << st.majflt << " |\n"
                  << std::defaultfloat;
    }

    // Mixed error: absolute below magnitude 1, relative above. NaN on an empty vector, a size mismatch or a non-finite value.
    double max_mixed_diff( const std::vector<double>& a, const std::vector<double>& b ) noexcept
    {
        double m = ( !a.empty() && a.size() == b.size() ) ? 0.0 : std::numeric_limits<double>::quiet_NaN();
        for ( std::size_t i = 0U; i < std::min( a.size(), b.size() ); ++i )
        {
            m = max_nan( m, std::fabs( a[i] - b[i] ) / std::max( 1.0, std::fabs( a[i] ) ) );
        }
        return m;
    }

    // NaN on an empty vector or a size mismatch, so an absent field can never pass as "moved".
    double max_abs_delta( const std::vector<double>& a, const std::vector<double>& b ) noexcept
    {
        double m = ( !a.empty() && a.size() == b.size() ) ? 0.0 : std::numeric_limits<double>::quiet_NaN();
        for ( std::size_t i = 0U; i < std::min( a.size(), b.size() ); ++i )
        {
            m = max_nan( m, std::fabs( a[i] - b[i] ) );
        }
        return m;
    }

    struct IonDiff
    {
        double rel_dend = 0.0;
        double rel_soma = 0.0;
        double dend_delta_from_rest = 0.0;
    };

    // Per-compartment relative ion error (soma = local compartment 0) and the CPU dendrite excursion from the rest state.
    void diff_ions( const std::vector<double>& cpu,
                    const std::vector<double>& gpu,
                    const std::vector<double>& rest,
                    const uint16_t cpn,
                    IonDiff& out ) noexcept
    {
        const bool sized = cpn != 0U && cpu.size() == gpu.size() && cpu.size() == rest.size() &&
                           cpu.size() == static_cast<std::size_t>( kCompartments ) * biocore::kIonCount;
        const double init = sized ? 0.0 : std::numeric_limits<double>::quiet_NaN();
        out.rel_dend = init;
        out.rel_soma = init;
        out.dend_delta_from_rest = init;
        for ( std::size_t i = 0U; sized && i < cpu.size(); ++i )
        {
            const bool soma = ( i / biocore::kIonCount ) % cpn == 0U;
            const double denom = std::max( std::fabs( cpu[i] ), std::numeric_limits<double>::min() );
            const double rel = std::fabs( cpu[i] - gpu[i] ) / denom;
            out.rel_soma = soma ? max_nan( out.rel_soma, rel ) : out.rel_soma;
            out.rel_dend = soma ? out.rel_dend : max_nan( out.rel_dend, rel );
            const double moved = std::fabs( cpu[i] - rest[i] );
            out.dend_delta_from_rest = soma ? out.dend_delta_from_rest : max_nan( out.dend_delta_from_rest, moved );
        }
    }

    double neuromod_diff( const biocore::NeuromodulatorState& a, const biocore::NeuromodulatorState& b ) noexcept
    {
        const std::array<double, 6> d { a.da - b.da, a.sht - b.sht, a.ne - b.ne,
                                        a.ach - b.ach, a.adenosine - b.adenosine, a.melatonin - b.melatonin };
        double m = 0.0;
        for ( const double x : d )
        {
            m = max_nan( m, std::fabs( x ) );
        }
        return m;
    }

    void print_field( const char* name, const double v )
    {
        std::cout << std::setprecision( 3 ) << std::scientific << "  " << name << '=' << v << '\n' << std::defaultfloat;
    }

    int check_state_fields( const biocore::BiocoreParityState& c, const biocore::BiocoreParityState& g )
    {
        int failures = 0;
        const std::array<const char*, 10> names { "w_curr", "w_late", "e_ij", "pre_trace", "post_trace",
                                                  "firing_rate_ema", "gate_m", "gate_h", "gate_n", "comp_i_syn" };
        const std::array<double, 10> diffs { max_mixed_diff( c.w_curr, g.w_curr ),
                                             max_mixed_diff( c.w_late, g.w_late ),
                                             max_mixed_diff( c.e_ij, g.e_ij ),
                                             max_mixed_diff( c.pre_trace, g.pre_trace ),
                                             max_mixed_diff( c.post_trace, g.post_trace ),
                                             max_mixed_diff( c.firing_rate_ema, g.firing_rate_ema ),
                                             max_mixed_diff( c.gate_m, g.gate_m ),
                                             max_mixed_diff( c.gate_h, g.gate_h ),
                                             max_mixed_diff( c.gate_n, g.gate_n ),
                                             max_mixed_diff( c.comp_i_syn, g.comp_i_syn ) };
        bool fields_ok = true;
        for ( std::size_t i = 0U; i < names.size(); ++i )
        {
            print_field( names[i], diffs[i] );
            fields_ok = fields_ok && diffs[i] <= kStateFieldLimit;
        }
        expect( fields_ok, "synapse / neuron / gate state max diff <= 1e-5 (abs below 1, rel above)", failures );
        const double mods = neuromod_diff( c.mods, g.mods );
        print_field( "neuromodulators", mods );
        expect( mods <= kNeuromodLimit, "neuromodulators max_abs_diff <= 1e-12", failures );
        const double c_curr_moved = max_abs_delta( c.w_curr, c.w_init );
        const double c_late_moved = max_abs_delta( c.w_late, c.w_init );
        const double g_curr_moved = max_abs_delta( g.w_curr, g.w_init );
        const double g_late_moved = max_abs_delta( g.w_late, g.w_init );
        print_field( "cpu max|w_curr-w_init|", c_curr_moved );
        print_field( "cpu max|w_late-w_init|", c_late_moved );
        print_field( "gpu max|w_curr-w_init|", g_curr_moved );
        print_field( "gpu max|w_late-w_init|", g_late_moved );
        expect( c_curr_moved > 0.0 && c_late_moved > 0.0 && g_curr_moved > 0.0 && g_late_moved > 0.0,
                "plasticity non-trivial: w_curr and w_late moved off w_init on cpu and gpu",
                failures );
        expect( c.d_ring == g.d_ring && c.delay_ring_cursor == g.delay_ring_cursor && !c.d_ring.empty(),
                "d_ring bitwise equal (and same cursor)",
                failures );
        return failures;
    }

    // Full-state parity after the parity steps: per-compartment ions, plasticity, traces, gates, neuromodulators, delay ring.
    int check_full_state( const biocore::CpuNeonFp64Backend& cpu,
                          const biocore::MaliOpenCl3Backend& gpu,
                          const biocore::BiocoreParityState& rest )
    {
        int failures = 0;
        biocore::BiocoreParityState c {};
        biocore::BiocoreParityState g {};
        const Status sc = cpu.export_parity_state( c );
        const Status sg = gpu.export_parity_state( g );
        print_status( "cpu export_parity_state", sc );
        print_status( "gpu export_parity_state", sg );
        if ( !expect( sc.ok() && sg.ok() && c.comps_per_neuron == g.comps_per_neuron, "export_parity_state cpu + gpu", failures ) )
        {
            return failures;
        }
        IonDiff intra {};
        IonDiff extra {};
        diff_ions( c.ion_intra, g.ion_intra, rest.ion_intra, c.comps_per_neuron, intra );
        diff_ions( c.ion_extra, g.ion_extra, rest.ion_extra, c.comps_per_neuron, extra );
        print_field( "ion_intra rel dend", intra.rel_dend );
        print_field( "ion_intra rel soma", intra.rel_soma );
        print_field( "ion_extra rel dend", extra.rel_dend );
        print_field( "ion_extra rel soma", extra.rel_soma );
        print_field( "max dend ion delta from rest (intra)", intra.dend_delta_from_rest );
        print_field( "max dend ion delta from rest (extra)", extra.dend_delta_from_rest );
        expect( intra.rel_dend <= kIonRelDendLimit && extra.rel_dend <= kIonRelDendLimit, "dendrite ion rel err <= 1e-7", failures );
        expect( intra.rel_soma <= kIonRelSomaLimit && extra.rel_soma <= kIonRelSomaLimit, "soma ion rel err <= 1e-6", failures );
        expect( max_nan( intra.dend_delta_from_rest, extra.dend_delta_from_rest ) > kIonDeltaFromRestMinMol,
                "dendrite ions non-trivial: max delta from rest > 1e-6 mol",
                failures );
        return failures + check_state_fields( c, g );
    }

    int check_latency_gate( const LatencyStats& fast, const LatencyStats& slow )
    {
        int failures = 0;
        expect( fast.p50 <= kP50LimitMs, "mali run_slow_stdp=0 p50 <= 0.70 ms (Option B, k=10)", failures );
        expect( fast.p99 <= kP99LimitMs, "mali run_slow_stdp=0 p99 <= 1.00 ms", failures );
        expect( slow.p99 <= kP99LimitMs, "mali run_slow_stdp=1 /40 p99 <= 1.00 ms", failures );
        expect( fast.minflt == 0 && fast.majflt == 0 && slow.minflt == 0 && slow.majflt == 0,
                "mali page faults 0/0 in the measured loops",
                failures );
        return failures;
    }

    int run_latency( biocore::CpuNeonFp64Backend& cpu, biocore::MaliOpenCl3Backend& gpu )
    {
        int failures = 0;
        LatencyStats g_fast {};
        LatencyStats g_slow {};
        LatencyStats c_fast {};
        int g_warm_steps = 0;
        int c_warm_steps = 0;
        double g_warm_ms = 0.0;
        double c_warm_ms = 0.0;
        const bool ok = warm_up( gpu, g_warm_steps, g_warm_ms ) && measure_latency( gpu, 0U, g_fast ) &&
                        measure_latency( gpu, kSlowStdpPeriod, g_slow ) && warm_up( cpu, c_warm_steps, c_warm_ms ) &&
                        measure_latency( cpu, 0U, c_fast );
        std::cout << std::fixed << std::setprecision( 1 ) << "  warm-up mali " << g_warm_steps << " steps / " << g_warm_ms << " ms, cpu "
                  << c_warm_steps << " steps / " << c_warm_ms << " ms\n"
                  << std::defaultfloat;
        expect( ok, "warm-up + latency runs completed without error, NaN or ion drift > 1e-9", failures );
        std::cout << "  | backend / mode (ms per fused step k=10) |  p50  |  p95  |  p99  |  max  | minflt | majflt |\n";
        print_latency_row( "mali run_slow_stdp=0", g_fast );
        print_latency_row( "mali run_slow_stdp=1 /40", g_slow );
        print_latency_row( "cpu  run_slow_stdp=0", c_fast );
        return failures + ( ok ? check_latency_gate( g_fast, g_slow ) : 1 );
    }

    // ---- Stage 2: retina Y8 dma-buf + release fence ----

    biocore::BioBackendInitConfig make_retina_init_config( const std::string& cache_dir ) noexcept
    {
        biocore::BioBackendInitConfig cfg = make_init_config( cache_dir );
        cfg.retina_width = static_cast<uint16_t>( kRetinaWidth );
        cfg.retina_height = static_cast<uint16_t>( kRetinaHeight );
        cfg.retina_stride_bytes = kRetinaStride;
        return cfg;
    }

    bool signal_fence( const int fd ) noexcept
    {
        const uint64_t one = 1U;
        return ::write( fd, &one, sizeof one ) == static_cast<ssize_t>( sizeof one );
    }

    bool drain_fence( const int fd ) noexcept
    {
        uint64_t value = 0U;
        return ::read( fd, &value, sizeof value ) == static_cast<ssize_t>( sizeof value );
    }

    bool cpu_write_bracket( const int fd, const uint64_t phase ) noexcept
    {
        return biocore::dma_buf_cpu_sync( fd, phase | DMA_BUF_SYNC_WRITE ).ok();
    }

    // Allocates and pre-faults the rotating Y8 planes; any failure leaves partial handles for release_rig.
    bool open_rig( RetinaRig& rig ) noexcept
    {
        bool ok = biocore::make_retina_geometry( kRetinaWidth, kRetinaHeight, kRetinaStride, kNeurons, rig.geo ).ok();
        for ( RetinaBuf& b : rig.bufs )
        {
            b.fd = ok ? dma::alloc_dma_heap_fd( kDmaHeapPath, kRetinaBytes ) : -1;
            // MAP_FAILED is ((void *) -1); spelled out because the macro's C-style cast trips the cstyle-cast check.
            void* const p = b.fd >= 0 ? ::mmap( nullptr, kRetinaBytes, PROT_READ | PROT_WRITE, MAP_SHARED, b.fd, 0 ) : nullptr;
            b.map = ( p == nullptr || p == reinterpret_cast<void*>( -1 ) ) ? nullptr : static_cast<uint8_t*>( p );
            ok = ok && b.map != nullptr && cpu_write_bracket( b.fd, DMA_BUF_SYNC_START );
            if ( ok )
            {
                std::memset( b.map, 0, kRetinaBytes );
                ok = cpu_write_bracket( b.fd, DMA_BUF_SYNC_END );
            }
        }
        rig.fence = ok ? ::eventfd( 0U, EFD_CLOEXEC | EFD_NONBLOCK ) : -1;
        return ok && rig.fence >= 0;
    }

    void release_rig( RetinaRig& rig ) noexcept
    {
        for ( RetinaBuf& b : rig.bufs )
        {
            if ( b.map != nullptr )
            {
                ::munmap( b.map, kRetinaBytes );
            }
            if ( b.fd >= 0 )
            {
                ::close( b.fd );
            }
            b = RetinaBuf {};
        }
        if ( rig.fence >= 0 )
        {
            ::close( rig.fence );
        }
        rig.fence = -1;
    }

    int frame_fd( const RetinaRig& rig, const uint32_t step ) noexcept
    {
        return rig.bufs[step % kRetinaBuffers].fd;
    }

    // Producer side of one frame: rewrites every sampled patch row of buffer step % 4 inside a
    // DMA_BUF_IOCTL_SYNC START/END|WRITE bracket, then signals the release fence.
    bool produce_frame( const RetinaRig& rig, const uint32_t step ) noexcept
    {
        const RetinaBuf& b = rig.bufs[step % kRetinaBuffers];
        const uint32_t grid_y = ( kNeurons + biocore::kRetinaGridX - 1U ) / biocore::kRetinaGridX;
        bool ok = cpu_write_bracket( b.fd, DMA_BUF_SYNC_START );
        for ( uint32_t row = 0U; ok && row < grid_y * biocore::kRetinaPatch; ++row )
        {
            const uint32_t y = ( row / biocore::kRetinaPatch ) * rig.geo.cell_h + rig.geo.off_y + row % biocore::kRetinaPatch;
            uint8_t* const line = b.map + std::size_t { y } * kRetinaStride;
            for ( uint32_t x = 0U; x < kRetinaWidth; ++x )
            {
                line[x] = static_cast<uint8_t>( ( x * 7U + y * 13U + step * 29U ) & 0xFFU );
            }
        }
        ok = cpu_write_bracket( b.fd, DMA_BUF_SYNC_END ) && ok;
        return ok && signal_fence( rig.fence );
    }

    int check_retina_effect( const biocore::CpuNeonFp64Backend& with, const biocore::CpuNeonFp64Backend& without )
    {
        std::vector<double> va( kCompartments, 0.0 );
        std::vector<double> vb( kCompartments, 0.0 );
        int failures = 0;
        const bool pulled = with.pull_dirty_for_sleep( va.data(), va.size() ).ok() &&
                            without.pull_dirty_for_sleep( vb.data(), vb.size() ).ok();
        double max_abs = 0.0;
        for ( std::size_t i = 0U; i < va.size(); ++i )
        {
            max_abs = max_nan( max_abs, std::fabs( va[i] - vb[i] ) );
        }
        std::cout << std::setprecision( 3 ) << std::scientific << "  retina on vs off: vm max_abs_diff=" << max_abs << " mV\n"
                  << std::defaultfloat;
        expect( pulled && max_abs > kRetinaEffectMinMv, "retina input changes the cpu trajectory (vm diff > 1e-6 mV)", failures );
        return failures;
    }

    // CPU reads each plane through its own mmap, Mali imports the same dma-buf; the retina-off CPU twin shows the input mattered.
    int run_retina_parity( biocore::CpuNeonFp64Backend& cpu,
                           biocore::MaliOpenCl3Backend& gpu,
                           biocore::CpuNeonFp64Backend& plain,
                           const RetinaRig& rig )
    {
        ParityTally t {};
        Stimulus s {};
        const biocore::FastStepConfig cfg = make_step_config( 1U );
        int step = 0;
        bool ok = true;
        bool ring_checked = false;
        bool ring_ok = false;
        while ( ok && step < kParitySteps )
        {
            const auto u = static_cast<uint32_t>( step );
            fill_stimulus( s, u );
            biocore::FastStepMetrics mc {};
            biocore::FastStepMetrics mg {};
            biocore::FastStepMetrics mp {};
            ok = produce_frame( rig, u );
            const Status sc = cpu.step_fused( cfg, s.batch, frame_fd( rig, u ), rig.fence, mc );
            const Status sg = gpu.step_fused( cfg, s.batch, frame_fd( rig, u ), rig.fence, mg );
            const Status sp = plain.step_fused( cfg, s.batch, -1, -1, mp );
            ok = ok && sc.ok() && sg.ok() && sp.ok() && drain_fence( rig.fence );
            report_step_error( "cpu retina step", sc );
            report_step_error( "gpu retina step", sg );
            report_step_error( "cpu plain step", sp );
            tally_step( t, step, mc, mg );
            if ( ok && !ring_checked && mc.spike_count > 0U )
            {
                biocore::BiocoreParityState rc {};
                biocore::BiocoreParityState rg {};
                const bool ex = cpu.export_parity_state( rc ).ok() && gpu.export_parity_state( rg ).ok();
                const bool nz = std::any_of( rc.d_ring.begin(), rc.d_ring.end(), []( const uint64_t w ) { return w != 0ULL; } );
                ring_ok = ex && nz && rc.d_ring == rg.d_ring && rc.delay_ring_cursor == rg.delay_ring_cursor;
                ring_checked = true;
                std::cout << "  mid-run d_ring check step=" << step << " spikes=" << mc.spike_count << " nonzero=" << nz
                          << " eq=" << ( rc.d_ring == rg.d_ring ) << " cursor_eq=" << ( rc.delay_ring_cursor == rg.delay_ring_cursor )
                          << '\n';
            }
            ++step;
        }
        int failures = ok ? 0 : 1;
        expect( ring_checked && ring_ok, "stage2 mid-run d_ring non-zero and bitwise equal on a spiking step", failures );
        std::cout << std::setprecision( 3 ) << std::scientific;
        std::cout << "  spikes cpu=" << t.cpu_spikes << " gpu=" << t.gpu_spikes << " first_mismatch_step=" << t.first_mismatch_step
                  << " ion_drift_max cpu=" << t.cpu_drift_max << " gpu=" << t.gpu_drift_max << '\n';
        std::cout << std::defaultfloat;
        expect( ok, "producer + cpu/gpu/plain retina steps all ok", failures );
        expect( t.gpu_spikes == t.cpu_spikes && t.first_mismatch_step < 0,
                "retina gpu_spike_count == cpu_spike_count (every step)",
                failures );
        expect( t.failures == 0 && t.gpu_drift_max < kIonDriftInvestigate, "retina nan_inf == 0 and gpu ion_drift_max < 1e-12", failures );
        return failures + check_retina_effect( cpu, plain );
    }

    double vm_max_abs_diff( const biocore::CpuNeonFp64Backend& cpu, const biocore::MaliOpenCl3Backend& gpu )
    {
        std::vector<double> vc( kCompartments, 0.0 );
        std::vector<double> vg( kCompartments, 0.0 );
        const bool pulled = cpu.pull_dirty_for_sleep( vc.data(), vc.size() ).ok() && gpu.pull_dirty_for_sleep( vg.data(), vg.size() ).ok();
        double max_abs = pulled ? 0.0 : HUGE_VAL;
        for ( std::size_t i = 0U; i < vc.size(); ++i )
        {
            max_abs = max_nan( max_abs, std::fabs( vc[i] - vg[i] ) );
        }
        return max_abs;
    }

    // Verify non-tautological live delay-ring spike bits and un-decayed traces/weights before quiescent settle.
    int check_stage2_driven_state( const biocore::CpuNeonFp64Backend& cpu, const biocore::MaliOpenCl3Backend& gpu )
    {
        int failures = 0;
        biocore::BiocoreParityState c {};
        biocore::BiocoreParityState g {};
        const Status sc = cpu.export_parity_state( c );
        const Status sg = gpu.export_parity_state( g );
        if ( !expect( sc.ok() && sg.ok(), "stage2 pre-settle export_parity_state cpu + gpu", failures ) )
        {
            return failures;
        }
        const bool ring_nonzero =
            std::any_of( c.d_ring.begin(), c.d_ring.end(), []( const uint64_t w ) { return w != 0ULL; } );
        const bool ring_eq = ( c.d_ring == g.d_ring ) && ( c.delay_ring_cursor == g.delay_ring_cursor ) && !c.d_ring.empty();
        std::cout << "  pre-settle d_ring nonzero=" << ring_nonzero << " eq=" << ( c.d_ring == g.d_ring )
                  << " cursor_eq=" << ( c.delay_ring_cursor == g.delay_ring_cursor ) << '\n';
        expect( ring_eq, "stage2 pre-settle d_ring bitwise equal (same cursor)", failures );
        const std::array<double, 6> diffs { max_mixed_diff( c.w_curr, g.w_curr ),
                                            max_mixed_diff( c.w_late, g.w_late ),
                                            max_mixed_diff( c.e_ij, g.e_ij ),
                                            max_mixed_diff( c.pre_trace, g.pre_trace ),
                                            max_mixed_diff( c.post_trace, g.post_trace ),
                                            max_mixed_diff( c.firing_rate_ema, g.firing_rate_ema ) };
        const bool traces_ok =
            std::all_of( diffs.begin(), diffs.end(), []( const double d ) { return d <= kStateFieldLimit; } );
        expect( traces_ok, "stage2 pre-settle weights / traces / firing_rate_ema max diff <= 1e-5", failures );
        return failures;
    }

    // Spike bit-parity stays mandatory through the settle window; the tolerances are unchanged.
    int run_quiescent_settle( biocore::CpuNeonFp64Backend& cpu, biocore::MaliOpenCl3Backend& gpu )
    {
        const double driven = vm_max_abs_diff( cpu, gpu );
        ParityTally t {};
        const biocore::SensorySpikeBatch empty {};
        const biocore::FastStepConfig cfg = make_step_config( 0U );
        int step = 0;
        bool ok = true;
        while ( ok && step < kStage2SettleSteps )
        {
            biocore::FastStepMetrics mc {};
            biocore::FastStepMetrics mg {};
            const Status sc = cpu.step_fused( cfg, empty, -1, -1, mc );
            const Status sg = gpu.step_fused( cfg, empty, -1, -1, mg );
            ok = sc.ok() && sg.ok();
            report_step_error( "cpu settle step", sc );
            report_step_error( "gpu settle step", sg );
            tally_step( t, step, mc, mg );
            ++step;
        }
        int failures = 0;
        std::cout << std::setprecision( 3 ) << std::scientific << "  vm max_abs_diff at end of driven run (informational)=" << driven
                  << " mV\n  settle spikes cpu=" << t.cpu_spikes << " gpu=" << t.gpu_spikes << '\n' << std::defaultfloat;
        expect( ok && t.failures == 0, "quiescent settle steps all ok, no NaN/Inf", failures );
        expect( t.gpu_spikes == t.cpu_spikes && t.first_mismatch_step < 0,
                "settle gpu_spike_count == cpu_spike_count (every step)",
                failures );
        return failures;
    }

    bool fd_open( const int fd ) noexcept
    {
        return ::fcntl( fd, F_GETFD ) >= 0;
    }

    int check_small_buffer( biocore::MaliOpenCl3Backend& gpu, const Stimulus& s )
    {
        int failures = 0;
        biocore::FastStepMetrics m {};
        const int small = dma::alloc_dma_heap_fd( kDmaHeapPath, kSmallBufBytes );
        const Status st = small >= 0 ? gpu.step_fused( make_step_config( 0U ), s.batch, small, -1, m ) : Status {};
        expect( small >= 0 && st.code() == Errc::Invalid, "dma-buf smaller than stride * height -> Errc::Invalid", failures );
        expect( small >= 0 && fd_open( small ), "rejected dma-buf fd left open (borrowed)", failures );
        if ( small >= 0 )
        {
            ::close( small );
        }
        return failures;
    }

    int check_retina_fail_closed( biocore::MaliOpenCl3Backend& gpu_off, biocore::MaliOpenCl3Backend& gpu, const RetinaRig& rig )
    {
        int failures = 0;
        Stimulus s {};
        fill_stimulus( s, 0U );
        const biocore::FastStepConfig cfg = make_step_config( 0U );
        biocore::FastStepMetrics m {};
        const int fd = frame_fd( rig, 0U );
        expect( gpu.step_fused( cfg, s.batch, -1, rig.fence, m ).code() == Errc::Invalid,
                "fence without a Y8 dma-buf -> Errc::Invalid",
                failures );
        expect( gpu_off.step_fused( cfg, s.batch, fd, -1, m ).code() == Errc::Invalid,
                "Y8 dma-buf on a retina-disabled backend -> Errc::Invalid",
                failures );
        expect( gpu.step_fused( cfg, s.batch, rig.fence, -1, m ).code() == Errc::Invalid,
                "non-dma-buf fd (eventfd) as Y8 plane -> Errc::Invalid",
                failures );
        failures += check_small_buffer( gpu, s );
        const auto t0 = Clock::now();
        const Status unsignalled = gpu.step_fused( cfg, s.batch, fd, rig.fence, m );
        const double waited_ms = std::chrono::duration<double, std::milli>( Clock::now() - t0 ).count();
        std::cout << std::fixed << std::setprecision( 2 ) << "  unsignalled fence waited " << waited_ms << " ms\n" << std::defaultfloat;
        expect( unsignalled.code() == Errc::Timeout && waited_ms >= biocore::kRetinaFenceTimeoutMs - 1,
                "unsignalled release fence -> Errc::Timeout after the 20 ms deadline",
                failures );
        expect( fd_open( fd ) && fd_open( rig.fence ), "borrowed Y8 + fence fds left open by the backend", failures );
        const bool off_steps = gpu_off.initialized() && gpu_off.step_fused( cfg, s.batch, -1, -1, m ).ok();
        const bool on_steps = gpu.initialized() && produce_frame( rig, 0U ) && gpu.step_fused( cfg, s.batch, fd, rig.fence, m ).ok() &&
                              drain_fence( rig.fence );
        expect( off_steps && on_steps, "both mali backends still step after the rejected calls", failures );
        return failures;
    }

    long read_rss_kb()
    {
        std::ifstream in( "/proc/self/statm" );
        long size_pages = 0;
        long rss_pages = -1;
        in >> size_pages >> rss_pages;
        return rss_pages < 0 ? -1 : rss_pages * ( ::sysconf( _SC_PAGESIZE ) / 1024L );
    }

    long count_open_fds() noexcept
    {
        DIR* const dir = ::opendir( "/proc/self/fd" );
        long n = 0;
        const dirent* e = dir != nullptr ? ::readdir( dir ) : nullptr;
        while ( e != nullptr )
        {
            n += e->d_name[0] == '.' ? 0 : 1;
            e = ::readdir( dir );
        }
        if ( dir != nullptr )
        {
            ::closedir( dir );
        }
        return dir != nullptr ? n : -1;
    }

    // The /proc reads allocate (ifstream, opendir) and may fault, so the rusage snapshot brackets only the loop:
    // taken last before it (before_loop) and first after it, or the probe's own faults would count as soak faults.
    SoakProbe take_probe( const bool before_loop )
    {
        SoakProbe p {};
        if ( !before_loop )
        {
            ::getrusage( RUSAGE_THREAD, &p.ru_thread );
            ::getrusage( RUSAGE_SELF, &p.ru );
        }
        p.rss_kb = read_rss_kb();
        p.open_fds = count_open_fds();
        if ( before_loop )
        {
            ::getrusage( RUSAGE_SELF, &p.ru );
            ::getrusage( RUSAGE_THREAD, &p.ru_thread );
        }
        return p;
    }

    // One producer frame + one timed Mali step per sample; slow_stdp every kSlowStdpPeriod; no output, no allocation.
    bool run_retina_loop( biocore::MaliOpenCl3Backend& gpu, const RetinaRig& rig, std::vector<double>& samples, double& drift_max ) noexcept
    {
        Stimulus s {};
        const biocore::FastStepConfig fast = make_step_config( 0U );
        const biocore::FastStepConfig slow = make_step_config( 1U );
        bool ok = true;
        std::size_t i = 0U;
        while ( ok && i < samples.size() )
        {
            const auto u = static_cast<uint32_t>( i );
            const bool run_slow = ( i + 1U ) % kSlowStdpPeriod == 0U;
            fill_stimulus( s, u );
            ok = produce_frame( rig, u );
            biocore::FastStepMetrics m {};
            const auto t0 = Clock::now();
            const bool stepped = gpu.step_fused( run_slow ? slow : fast, s.batch, frame_fd( rig, u ), rig.fence, m ).ok();
            samples[i] = std::chrono::duration<double, std::milli>( Clock::now() - t0 ).count();
            const bool clean = biocore::invariant_telemetry_clean( gpu.last_invariant_telemetry() );
            ok = ok && stepped && clean && m.nan_inf_detected == 0U && drain_fence( rig.fence );
            drift_max = max_nan( drift_max, m.ion_drift_max );
            ++i;
        }
        return ok;
    }

    int check_soak_gate( const LatencyStats& st, const SoakProbe& a, const SoakProbe& b, const double drift_max )
    {
        int failures = 0;
        std::cout << "  rss_kb " << a.rss_kb << " -> " << b.rss_kb << ", open fds " << a.open_fds << " -> " << b.open_fds << '\n';
        std::cout << std::setprecision( 3 ) << std::scientific << "  soak ion_drift_max=" << drift_max << '\n' << std::defaultfloat;
        expect( a.rss_kb > 0 && b.rss_kb == a.rss_kb, "soak RSS growth == 0", failures );
        expect( a.open_fds > 0 && b.open_fds == a.open_fds, "soak /proc/self/fd growth == 0", failures );
        expect( st.minflt == 0 && st.majflt == 0, "soak page faults 0/0 on the stepping thread (producer + mali step)", failures );
        expect( drift_max < kIonDriftInvestigate, "soak ion_drift_max < 1e-12 and no NaN/Inf", failures );
        expect( st.p50 <= kRetinaP50LimitMs, "mali retina p50 <= 0.80 ms (separate inject kernel, k=10)", failures );
        expect( st.p99 <= kP99LimitMs, "mali retina p99 <= 1.00 ms", failures );
        return failures;
    }

    int run_soak( biocore::MaliOpenCl3Backend& gpu, const RetinaRig& rig )
    {
        std::vector<double> warm( kStage2WarmupSteps, 0.0 );
        std::vector<double> samples( kSoakSteps, 0.0 );
        double warm_drift = 0.0;
        double drift_max = 0.0;
        const bool warm_ok = run_retina_loop( gpu, rig, warm, warm_drift );
        const SoakProbe before = take_probe( true );
        const bool ok = warm_ok && run_retina_loop( gpu, rig, samples, drift_max );
        const SoakProbe after = take_probe( false );
        int failures = 0;
        expect( warm_ok && ok, "retina warm-up + soak completed without error or NaN/Inf", failures );
        std::sort( samples.begin(), samples.end() );
        LatencyStats st {};
        st.p50 = nearest_rank( samples, 0.50 );
        st.p95 = nearest_rank( samples, 0.95 );
        st.p99 = nearest_rank( samples, 0.99 );
        st.max = samples.back();
        st.minflt = after.ru_thread.ru_minflt - before.ru_thread.ru_minflt;
        st.majflt = after.ru_thread.ru_majflt - before.ru_thread.ru_majflt;
        std::cout << "  | backend / mode (ms per fused step k=10) |  p50  |  p95  |  p99  |  max  | minflt | majflt |\n";
        print_latency_row( "mali retina soak 10k slow /40", st );
        std::cout << "  page faults: calling thread minflt=" << st.minflt << " majflt=" << st.majflt
                  << "; whole process (incl. driver threads, informational) minflt=" << ( after.ru.ru_minflt - before.ru.ru_minflt )
                  << " majflt=" << ( after.ru.ru_majflt - before.ru.ru_majflt ) << '\n';
        return failures + check_soak_gate( st, before, after, max_nan( drift_max, warm_drift ) );
    }

    // ---- CL_QUEUE_PROFILING_ENABLE breakdown (diagnostics only, not part of the latency gates) ----
    constexpr std::size_t kProfileSteps = 300U;
    constexpr std::size_t kProfileWarmupSteps = 50U;

    // Device-time samples (us) of one retina mode; fast steps only, so the slow STDP slot stays empty.
    struct ProfileSamples
    {
        std::array<std::vector<double>, biocore::kMaliProfCommands> exec_us;
        std::vector<double> upload_end_to_tick_start_us;
        std::vector<double> tick_end_to_readback_start_us;
        std::vector<double> span_us;
        std::vector<double> host_us;
    };

    struct ProfileMedians
    {
        std::array<double, biocore::kMaliProfCommands> exec_us {};
        double upload_end_to_tick_start_us = 0.0;
        double tick_end_to_readback_start_us = 0.0;
        double span_us = 0.0;
        double host_us = 0.0;
    };

    double ns_to_us( const uint64_t from, const uint64_t to ) noexcept
    {
        return to >= from ? static_cast<double>( to - from ) / 1000.0 : std::numeric_limits<double>::quiet_NaN();
    }

    double median_us( std::vector<double>& v )
    {
        if ( v.empty() )
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
        std::sort( v.begin(), v.end() );
        return nearest_rank( v, 0.50 );
    }

    void record_profile( const biocore::MaliStepProfile& p, ProfileSamples& out )
    {
        for ( std::size_t c = 0U; c < biocore::kMaliProfCommands; ++c )
        {
            if ( p.valid[c] != 0U )
            {
                out.exec_us[c].push_back( ns_to_us( p.start_ns[c], p.end_ns[c] ) );
            }
        }
        const bool have_up = p.valid[biocore::kMaliProfUpload] != 0U;
        if ( have_up && p.valid[biocore::kMaliProfTick] != 0U )
        {
            out.upload_end_to_tick_start_us.push_back(
                ns_to_us( p.end_ns[biocore::kMaliProfUpload], p.start_ns[biocore::kMaliProfTick] ) );
        }
        if ( p.valid[biocore::kMaliProfTick] != 0U && p.valid[biocore::kMaliProfReadback] != 0U )
        {
            out.tick_end_to_readback_start_us.push_back(
                ns_to_us( p.end_ns[biocore::kMaliProfTick], p.start_ns[biocore::kMaliProfReadback] ) );
        }
        if ( have_up && p.valid[biocore::kMaliProfReadback] != 0U )
        {
            out.span_us.push_back( ns_to_us( p.start_ns[biocore::kMaliProfUpload], p.end_ns[biocore::kMaliProfReadback] ) );
        }
    }

    // Steps the profiling backend with (retina) or without (fds -1) the Y8 inject; records only after the warm-up.
    bool profile_mode( biocore::MaliOpenCl3Backend& gpu, const RetinaRig& rig, const bool retina, ProfileSamples& out )
    {
        Stimulus s {};
        const biocore::FastStepConfig fast = make_step_config( 0U );
        bool ok = true;
        for ( std::size_t i = 0U; ok && i < kProfileWarmupSteps + kProfileSteps; ++i )
        {
            const auto u = static_cast<uint32_t>( i );
            fill_stimulus( s, u );
            ok = !retina || produce_frame( rig, u );
            biocore::FastStepMetrics m {};
            const auto t0 = Clock::now();
            const bool stepped = gpu.step_fused( fast, s.batch, retina ? frame_fd( rig, u ) : -1, retina ? rig.fence : -1, m ).ok();
            const double host = std::chrono::duration<double, std::micro>( Clock::now() - t0 ).count();
            ok = ok && stepped && m.nan_inf_detected == 0U && ( !retina || drain_fence( rig.fence ) );
            if ( ok && i >= kProfileWarmupSteps )
            {
                out.host_us.push_back( host );
                record_profile( gpu.last_step_profile(), out );
            }
        }
        return ok;
    }

    ProfileMedians reduce_profile( ProfileSamples& s )
    {
        ProfileMedians m {};
        for ( std::size_t c = 0U; c < biocore::kMaliProfCommands; ++c )
        {
            m.exec_us[c] = median_us( s.exec_us[c] );
        }
        m.upload_end_to_tick_start_us = median_us( s.upload_end_to_tick_start_us );
        m.tick_end_to_readback_start_us = median_us( s.tick_end_to_readback_start_us );
        m.span_us = median_us( s.span_us );
        m.host_us = median_us( s.host_us );
        return m;
    }

    void print_profile_row( const char* label, const double off, const double on )
    {
        std::cout << "  | " << std::left << std::setw( 44 ) << label << std::right << " | " << std::setw( 8 ) << off << " | "
                  << std::setw( 8 ) << on << " | " << std::setw( 8 ) << ( on - off ) << " |\n";
    }

    void print_profile( const ProfileMedians& off, const ProfileMedians& on )
    {
        std::cout << std::fixed << std::setprecision( 1 );
        std::cout << "  | median, us (fast steps, k=10, " << kProfileSteps << " samples)   |  no retina |   retina |    delta |\n";
        print_profile_row( "upload exec (sensory write, CL_FALSE)", off.exec_us[biocore::kMaliProfUpload],
                           on.exec_us[biocore::kMaliProfUpload] );
        print_profile_row( "retina_y8_inject exec (START..END)", 0.0, on.exec_us[biocore::kMaliProfRetina] );
        print_profile_row( "tick_neuron exec (START..END)", off.exec_us[biocore::kMaliProfTick], on.exec_us[biocore::kMaliProfTick] );
        print_profile_row( "readback exec (CL_FALSE)", off.exec_us[biocore::kMaliProfReadback], on.exec_us[biocore::kMaliProfReadback] );
        print_profile_row(
            "upload END -> tick START (inject + dispatch)", off.upload_end_to_tick_start_us, on.upload_end_to_tick_start_us );
        print_profile_row( "tick END -> readback START (completion wake)",
                           off.tick_end_to_readback_start_us,
                           on.tick_end_to_readback_start_us );
        print_profile_row( "device span upload START -> readback END", off.span_us, on.span_us );
        print_profile_row( "host step_fused wall (profiling on)", off.host_us, on.host_us );
        print_profile_row( "host - device span (import, fence, enqueue)", off.host_us - off.span_us, on.host_us - on.span_us );
        std::cout << std::defaultfloat;
    }

    // Informational: attributes the retina step-time delta to Mali commands. Event profiling adds its own small overhead,
    // so the absolute numbers are not comparable with the gated latency rows; only the on/off deltas matter.
    int run_profile_breakdown( const std::string& cache_dir, const RetinaRig& rig )
    {
        biocore::MaliOpenCl3Backend gpu;
        biocore::BioBackendInitConfig pcfg = make_retina_init_config( cache_dir );
        pcfg.ocl_profiling = true;
        const Status si = gpu.init( pcfg );
        print_status( "gpu profiling init", si );
        int failures = 0;
        ProfileSamples off {};
        ProfileSamples on {};
        const bool ok = si.ok() && profile_mode( gpu, rig, false, off ) && profile_mode( gpu, rig, true, on );
        expect( ok, "profiling run completed (retina off then on) without error or NaN/Inf", failures );
        expect( ok && on.exec_us[biocore::kMaliProfRetina].size() == kProfileSteps && off.exec_us[biocore::kMaliProfRetina].empty(),
                "profiling events: inject recorded only when a Y8 dma-buf is given", failures );
        if ( ok )
        {
            print_profile( reduce_profile( off ), reduce_profile( on ) );
        }
        return failures;
    }

    int run_stage2_body( const std::string& cache_dir, biocore::MaliOpenCl3Backend& gpu_off, const RetinaRig& rig )
    {
        biocore::CpuNeonFp64Backend cpu;
        biocore::MaliOpenCl3Backend gpu;
        biocore::CpuNeonFp64Backend plain;
        const biocore::BioBackendInitConfig rcfg = make_retina_init_config( cache_dir );
        const Status sc = cpu.init( rcfg );
        const Status sg = gpu.init( rcfg );
        const Status sp = plain.init( make_init_config( cache_dir ) );
        print_status( "cpu retina init", sc );
        print_status( "gpu retina init", sg );
        print_status( "cpu plain init", sp );
        biocore::BiocoreParityState rest {};
        const Status sr = sc.ok() ? cpu.export_parity_state( rest ) : sc;
        if ( !sc.ok() || !sg.ok() || !sp.ok() || !sr.ok() )
        {
            return 1;
        }
        std::cout << "[stage2 retina parity] " << kRetinaWidth << "x" << kRetinaHeight << " stride " << kRetinaStride << ", "
                  << kRetinaBuffers << " rotating dma-bufs, " << kParitySteps << " fused steps\n";
        int failures = run_retina_parity( cpu, gpu, plain, rig );
        std::cout << "[stage2 driven pre-settle d_ring + traces parity]\n";
        failures += check_stage2_driven_state( cpu, gpu );
        std::cout << "[stage2 quiescent settle] " << kStage2SettleSteps << " steps, no sensory spikes, no retina\n";
        failures += run_quiescent_settle( cpu, gpu );
        std::cout << "[stage2 full-state parity]\n";
        failures += check_full_state( cpu, gpu, rest );
        std::cout << "[stage2 vm parity + round-trip]\n";
        failures += check_vm_parity( cpu, gpu );
        std::cout << "[stage2 fail-closed]\n";
        failures += check_retina_fail_closed( gpu_off, gpu, rig );
        std::cout << "[stage2 soak] warm-up " << kStage2WarmupSteps << " steps, then " << kSoakSteps << " timed retina steps\n";
        failures += run_soak( gpu, rig );
        std::cout << "[stage2 profiling breakdown] CL_QUEUE_PROFILING_ENABLE, " << kProfileWarmupSteps << " warm-up + "
                  << kProfileSteps << " steps per mode (informational)\n";
        failures += run_profile_breakdown( cache_dir, rig );
        return failures;
    }

    int run_stage2( const std::string& cache_dir, biocore::MaliOpenCl3Backend& gpu_off )
    {
        RetinaRig rig {};
        int failures = 0;
        const bool rig_ok = open_rig( rig );
        expect( rig_ok, "4 Y8 dma-bufs from /dev/dma_heap/system mapped + eventfd fence (no memfd fallback)", failures );
        failures += rig_ok ? run_stage2_body( cache_dir, gpu_off, rig ) : 0;
        release_rig( rig );
        return failures;
    }

    // ---- PR-VERIFY-1: inline invariant telemetry (CPU fp64 reference vs Mali DD kernel) ----

    constexpr uint32_t kInvSpikeSentinel = 0xC0FFEEU;  // a failed step must leave the caller's metrics untouched

    void print_telemetry( const char* side, const biocore::BioInvariantTelemetry& tel, const Status& st )
    {
        std::cout << "    " << side << ": status=" << ( st.ok() ? "ok" : st.what() ) << " flags=0x" << std::hex << tel.flags << std::dec
                  << " fault_count=" << tel.fault_count << " max_abs_vm=" << std::setprecision( 9 ) << tel.max_abs_vm
                  << std::defaultfloat << " mV\n";
    }

    bool max_vm_parity( const biocore::BioInvariantTelemetry& c, const biocore::BioInvariantTelemetry& g ) noexcept
    {
        return std::fabs( static_cast<double>( c.max_abs_vm ) - static_cast<double>( g.max_abs_vm ) ) <= kVmParityLimitMv;
    }

    int check_invariant_healthy( const biocore::CpuNeonFp64Backend& cpu, const biocore::MaliOpenCl3Backend& gpu )
    {
        const biocore::BioInvariantTelemetry c = cpu.last_invariant_telemetry();
        const biocore::BioInvariantTelemetry g = gpu.last_invariant_telemetry();
        print_telemetry( "cpu", c, Status {} );
        print_telemetry( "gpu", g, Status {} );
        int failures = 0;
        expect( c.flags == 0U && c.fault_count == 0U && g.flags == 0U && g.fault_count == 0U,
                "healthy window: flags == 0 and fault_count == 0 (cpu + gpu)", failures );
        expect( g.max_abs_vm > 1.0F && max_vm_parity( c, g ), "max_abs_vm cpu vs gpu <= 1e-3 mV", failures );
        return failures;
    }

    // Expectation for one injected fault: `want` bits must be raised on both sides; `exact` also pins the whole
    // mask, and a non-zero `count` pins fault_count. CPU and Mali must always agree on flags, fault_count and status.
    struct InvariantCase
    {
        const char* label;
        uint32_t want;
        bool exact;
        uint32_t count;
    };

    int check_invariant_outcome( const InvariantCase& ic,
                                 const Status& sc,
                                 const Status& sg,
                                 const biocore::BioInvariantTelemetry& c,
                                 const biocore::BioInvariantTelemetry& g )
    {
        int failures = 0;
        expect( ( c.flags & ic.want ) == ic.want && ( g.flags & ic.want ) == ic.want, "expected bits raised (cpu + gpu)", failures );
        expect( !ic.exact || c.flags == ic.want, "cpu flags exact", failures );
        expect( ic.count == 0U || c.fault_count == ic.count, "cpu fault_count exact", failures );
        expect( c.flags == g.flags && c.fault_count == g.fault_count, "gpu flags/fault_count == cpu", failures );
        expect( sc.code() == sg.code(), "gpu step status == cpu step status", failures );
        const bool cpu_nf = ( c.flags & biocore::kInvNonFinite ) != 0U;
        expect( sc.ok() != cpu_nf, "Errc::Failed exactly when kInvNonFinite is raised", failures );
        expect( max_vm_parity( c, g ), "max_abs_vm cpu vs gpu <= 1e-3 mV", failures );
        return failures;
    }

    template <typename Inject>
    int run_invariant_case( const std::string& cache_dir, const InvariantCase& ic, const Inject& inject )
    {
        std::cout << "  case: " << ic.label << '\n';
        biocore::CpuNeonFp64Backend cpu;
        biocore::MaliOpenCl3Backend gpu;
        const biocore::BioBackendInitConfig icfg = make_init_config( cache_dir );
        int failures = 0;
        const bool ready = cpu.init( icfg ).ok() && gpu.init( icfg ).ok() && inject( cpu, gpu );
        expect( ready, "init + fault injection (cpu + gpu)", failures );
        if ( !ready )
        {
            return failures;
        }
        biocore::FastStepConfig cfg = make_step_config( 0U );
        cfg.fused_k = 1U;
        biocore::FastStepMetrics mc {};
        biocore::FastStepMetrics mg {};
        mc.spike_count = kInvSpikeSentinel;
        mg.spike_count = kInvSpikeSentinel;
        const Status sc = cpu.step_fused( cfg, biocore::SensorySpikeBatch {}, -1, -1, mc );
        const Status sg = gpu.step_fused( cfg, biocore::SensorySpikeBatch {}, -1, -1, mg );
        const biocore::BioInvariantTelemetry c = cpu.last_invariant_telemetry();
        const biocore::BioInvariantTelemetry g = gpu.last_invariant_telemetry();
        print_telemetry( "cpu", c, sc );
        print_telemetry( "gpu", g, sg );
        failures += check_invariant_outcome( ic, sc, sg, c, g );
        expect( sg.ok() || ( mg.spike_count == kInvSpikeSentinel && gpu.tick_count() == 0U ),
                "gpu failed step leaves out + tick_count untouched", failures );
        expect( sc.ok() || ( mc.spike_count == kInvSpikeSentinel && cpu.tick_count() == 0U ),
                "cpu failed step leaves out + tick_count untouched", failures );
        return failures;
    }

    int run_invariant_ion_cases( const std::string& cache_dir )
    {
        int failures = 0;
        const std::array<const char*, biocore::kIonCount> labels = { { "ion swap Na", "ion swap K", "ion swap Ca", "ion swap Cl" } };
        for ( uint32_t ion = 0U; ion < biocore::kIonCount; ++ion )
        {
            // Opposite-sign move between compartments 0 and 1: the pool total is conserved, so only the sign check sees it.
            const double move = biocore::kRestIntraMol[ion] + 0.5;
            const InvariantCase ic { labels[ion], biocore::kInvIonNegFirst << ion, true, 1U };
            failures += run_invariant_case(
                cache_dir, ic, [ion, move]( biocore::CpuNeonFp64Backend& c, biocore::MaliOpenCl3Backend& g ) {
                    c.debug_perturb_ion_dd( 0U, ion, -move, 0.0 );
                    c.debug_perturb_ion_dd( 1U, ion, move, 0.0 );
                    return g.debug_perturb_ion_dd( 0U, ion, -move, 0.0 ).ok() && g.debug_perturb_ion_dd( 1U, ion, move, 0.0 ).ok();
                } );
        }
        // Only the low word negative on the device: hi = float(rest) - float(rest) == 0 exactly, lo < 0. A sign test
        // on hi alone would miss it; the CPU holds the same canonical value (-1e-9 mol) in fp64.
        const double rest_ca = biocore::kRestIntraMol[biocore::kIonCa];
        const double rest_ca_hi = static_cast<double>( static_cast<float>( rest_ca ) );
        const InvariantCase lo_only { "ion dd lo-only negative (Ca)", biocore::kInvIonNegCa, true, 1U };
        failures += run_invariant_case(
            cache_dir, lo_only, [rest_ca, rest_ca_hi]( biocore::CpuNeonFp64Backend& c, biocore::MaliOpenCl3Backend& g ) {
                c.debug_perturb_ion_dd( 2U, biocore::kIonCa, -rest_ca, -1.0e-9 );
                return g.debug_perturb_ion_dd( 2U, biocore::kIonCa, -rest_ca_hi, -1.0e-9 ).ok();
            } );
        return failures;
    }

    int run_invariant_range_cases( const std::string& cache_dir )
    {
        int failures = 0;
        const std::array<double, 2> gates = { { -0.01, 1.05 } };
        const std::array<const char*, 2> labels = { { "gate -0.01 x3 + grn < 0", "gate 1.05 x3 + grn > 1" } };
        for ( std::size_t i = 0U; i < gates.size(); ++i )
        {
            const double v = gates[i];
            // Three distinct soma compartments; the GRN fault raises its bit but never adds to fault_count.
            const uint32_t expected_flags =
                ( v > 1.0 ) ? ( biocore::kInvGateRange | biocore::kInvGrnNeg | biocore::kInvDvDtStiff )
                            : ( biocore::kInvGateRange | biocore::kInvGrnNeg );
            const InvariantCase ic { labels[i], expected_flags, true, 3U };
            failures += run_invariant_case( cache_dir, ic, [v]( biocore::CpuNeonFp64Backend& c, biocore::MaliOpenCl3Backend& g ) {
                c.debug_set_gate( 0U, 1U, v );
                c.debug_set_gate( 2U, 0U, v );
                c.debug_set_gate( 3U, 2U, v );
                c.debug_set_grn( 0U, 2.0 * v );
                return g.debug_set_gate( 0U, 1U, v ).ok() && g.debug_set_gate( 2U, 0U, v ).ok() && g.debug_set_gate( 3U, 2U, v ).ok() &&
                       g.debug_set_grn( 0U, 2.0 * v ).ok();
            } );
        }
        const InvariantCase vm_hi { "|V_m| = 300 mV", biocore::kInvVmBound, true, 1U };
        failures += run_invariant_case( cache_dir, vm_hi, []( biocore::CpuNeonFp64Backend& c, biocore::MaliOpenCl3Backend& g ) {
            c.debug_set_vm( 4U, -300.0 );
            return g.debug_set_vm( 4U, -300.0 ).ok();
        } );
        const InvariantCase vm_nan { "V_m = NaN", biocore::kInvNonFinite, true, 1U };
        const double nan = std::numeric_limits<double>::quiet_NaN();
        failures += run_invariant_case( cache_dir, vm_nan, [nan]( biocore::CpuNeonFp64Backend& c, biocore::MaliOpenCl3Backend& g ) {
            c.debug_set_vm( 1U, nan );
            return g.debug_set_vm( 1U, nan ).ok();
        } );
        return failures;
    }

    int check_blowup_stiff_case( const biocore::BioBackendInitConfig& icfg )
    {
        biocore::CpuNeonFp64Backend cpu;
        biocore::MaliOpenCl3Backend gpu;
        const bool init_ok = cpu.init( icfg ).ok() && gpu.init( icfg ).ok();
        const std::array<uint16_t, 1u> idx = { { 3u } };
        const std::array<float, 1u> cur = { { 2000.0f } };
        const biocore::SensorySpikeBatch spk { idx.data(), 1u, cur.data(), 1u };
        biocore::FastStepConfig fcfg {};
        fcfg.dt_ms = 0.025;
        fcfg.fused_k = 1u;
        fcfg.run_slow_stdp = 0u;
        biocore::FastStepMetrics mc {};
        biocore::FastStepMetrics mg {};
        const bool step_ok =
            init_ok && cpu.step_fused( fcfg, spk, -1, -1, mc ).ok() && gpu.step_fused( fcfg, spk, -1, -1, mg ).ok();
        const biocore::BioInvariantTelemetry tc = cpu.last_invariant_telemetry();
        const biocore::BioInvariantTelemetry tg = gpu.last_invariant_telemetry();
        const bool ok = step_ok && ( ( tc.flags & biocore::kInvDvDtStiff ) != 0u ) &&
                        ( ( tc.flags & ( biocore::kInvNonFinite | biocore::kInvVmBound ) ) == 0u ) &&
                        ( tc.flags == tg.flags ) && ( tc.first_fault_compartment == 15u ) &&
                        ( tg.first_fault_compartment == 15u ) && std::isfinite( tc.max_abs_dv_dt ) &&
                        ( tc.max_abs_dv_dt > biocore::kMaxDvDtMvPerMs ) && std::isfinite( tg.max_abs_dv_dt ) &&
                        ( tg.max_abs_dv_dt > biocore::kMaxDvDtMvPerMs );
        std::cout << "  [blowup stiff dV/dt] " << ( ok ? "PASS" : "FAIL" ) << " cpu_flags=0x" << std::hex << tc.flags
                  << " gpu_flags=0x" << tg.flags << std::dec << " first_comp=" << tc.first_fault_compartment << '/'
                  << tg.first_fault_compartment << " max_dvdt=" << tc.max_abs_dv_dt << '/' << tg.max_abs_dv_dt << '\n';
        return ok ? 0 : 1;
    }

    int check_blowup_ion_floor_case( const biocore::BioBackendInitConfig& icfg )
    {
        biocore::CpuNeonFp64Backend cpu;
        biocore::MaliOpenCl3Backend gpu;
        const double delta = -( biocore::kRestIntraMol[biocore::kIonCa] - ( 0.5 * biocore::kMinPositiveIonMm ) );
        const bool init_ok =
            cpu.init( icfg ).ok() && gpu.init( icfg ).ok() && gpu.debug_perturb_ion_dd( 2u, biocore::kIonCa, delta, 0.0 ).ok();
        cpu.debug_perturb_ion_dd( 2u, biocore::kIonCa, delta, 0.0 );
        const biocore::SensorySpikeBatch spk {};
        biocore::FastStepConfig fcfg {};
        fcfg.dt_ms = 0.025;
        fcfg.fused_k = 1u;
        fcfg.run_slow_stdp = 0u;
        biocore::FastStepMetrics mc {};
        biocore::FastStepMetrics mg {};
        const bool step_ok =
            init_ok && cpu.step_fused( fcfg, spk, -1, -1, mc ).ok() && gpu.step_fused( fcfg, spk, -1, -1, mg ).ok();
        const biocore::BioInvariantTelemetry tc = cpu.last_invariant_telemetry();
        const biocore::BioInvariantTelemetry tg = gpu.last_invariant_telemetry();
        const bool ok = step_ok && ( tc.flags == biocore::kInvIonMinFloor ) && ( tg.flags == biocore::kInvIonMinFloor ) &&
                        ( tc.first_fault_compartment == 2u ) && ( tg.first_fault_compartment == 2u ) &&
                        ( tc.min_ion_conc > 0.0f ) && ( tc.min_ion_conc < biocore::kMinPositiveIonMm ) &&
                        ( tg.min_ion_conc > 0.0f ) && ( tg.min_ion_conc < biocore::kMinPositiveIonMm );
        std::cout << "  [blowup ion floor]   " << ( ok ? "PASS" : "FAIL" ) << " cpu_flags=0x" << std::hex << tc.flags
                  << " gpu_flags=0x" << tg.flags << std::dec << " min_ion=" << tc.min_ion_conc << '/' << tg.min_ion_conc
                  << '\n';
        return ok ? 0 : 1;
    }

    int check_blowup_weight_case( const biocore::BioBackendInitConfig& icfg )
    {
        biocore::CpuNeonFp64Backend cpu;
        biocore::MaliOpenCl3Backend gpu;
        const bool init_ok = cpu.init( icfg ).ok() && gpu.init( icfg ).ok() && gpu.debug_set_synapse_weight_raw( 0u, 5.0f ).ok();
        cpu.debug_set_synapse_weight_raw( 0u, 5.0 );
        const biocore::SensorySpikeBatch spk {};
        biocore::FastStepConfig fcfg {};
        fcfg.dt_ms = 0.025;
        fcfg.fused_k = 1u;
        fcfg.run_slow_stdp = 1u;
        fcfg.da_stdp_gate = 1u;
        fcfg.da_delta = 0.1f;
        biocore::FastStepMetrics mc {};
        biocore::FastStepMetrics mg {};
        const bool step_ok =
            init_ok && cpu.step_fused( fcfg, spk, -1, -1, mc ).ok() && gpu.step_fused( fcfg, spk, -1, -1, mg ).ok();
        const biocore::BioInvariantTelemetry tc = cpu.last_invariant_telemetry();
        const biocore::BioInvariantTelemetry tg = gpu.last_invariant_telemetry();
        const bool ok = step_ok && ( ( tc.flags & biocore::kInvWeightBound ) != 0u ) &&
                        ( ( tg.flags & biocore::kInvWeightBound ) != 0u ) &&
                        ( ( tc.flags & biocore::kInvNonFinite ) == 0u ) &&
                        ( ( tg.flags & biocore::kInvNonFinite ) == 0u );
        std::cout << "  [blowup weight]      " << ( ok ? "PASS" : "FAIL" ) << " cpu_flags=0x" << std::hex << tc.flags
                  << " gpu_flags=0x" << tg.flags << std::dec << '\n';
        return ok ? 0 : 1;
    }

    int run_blowup_sentinel_cases( const std::string& cache_dir )
    {
        const biocore::BioBackendInitConfig icfg { 16u, 80u, 64u, 10u, cache_dir.c_str() };
        return check_blowup_stiff_case( icfg ) + check_blowup_ion_floor_case( icfg ) + check_blowup_weight_case( icfg );
    }

    int run_blowup_canary_mode( const std::string& cache_dir )
    {
        print_environment();
        std::cout << "[blowup-canary] CPU FP64 vs Mali DD pre-NaN blow-up sentinel parity\n";
        const int failures = run_blowup_sentinel_cases( cache_dir );
        std::cout << "RESULT: " << ( failures == 0 ? "PASS" : "FAIL" ) << " blowup_canary\n";
        return failures == 0 ? kExitOk : kExitFail;
    }

    // ---- silicon DD oracle (--verify-dd-oracle) ----------------------------------------------------------------------
    // Ground truth: tools/dd_math/dd_oracle_vectors.hpp (mpmath, 256-bit; regenerate/verify with gen_mpfr_vectors.py).

    struct OracleOpStats
    {
        std::size_t count = 0u;
        std::size_t fails = 0u;
        double max_rel_u2 = 0.0;   // max |err| / |exp| in units of u^2 = 2^-48 (the DD ulp), relative-dominated vectors
        double max_abs_fu = 0.0;   // max |err| in units of 2^-126, vectors whose tolerance is floor-dominated (or exp == 0)
        std::size_t floor_n = 0u;  // count of those floor-dominated vectors
        double max_err_tol = 0.0;  // max |err| / tol over kBound vectors
    };

    struct OracleTally
    {
        std::array<OracleOpStats, dd_oracle::kNumDdOps> ops {};
        std::size_t ftz_vectors = 0u;  // kExactOrFtz vectors
        std::size_t ftz_flushes = 0u;  // of those, lo returned as +-0 instead of the subnormal residual
        std::size_t non_finite = 0u;
    };

    constexpr double kU2 = 0x1p-48;
    constexpr double kFloorUnit = 0x1p-126;

    void print_fp_config( const uint64_t cfg )
    {
        const auto bit = [cfg]( const uint64_t b ) noexcept {
            return ( cfg & b ) != 0u ? "yes" : "no";
        };
        std::cout << "  CL_DEVICE_SINGLE_FP_CONFIG=0x" << std::hex << cfg << std::dec
                  << " ROUND_TO_NEAREST=" << bit( biocore::kClFpRoundToNearest ) << " INF_NAN=" << bit( biocore::kClFpInfNan )
                  << " DENORM=" << bit( biocore::kClFpDenorm ) << " FMA=" << bit( biocore::kClFpFma )
                  << " CORRECTLY_ROUNDED_DIVIDE_SQRT=" << bit( biocore::kClFpCorrectlyRoundedDivideSqrt ) << '\n';
    }

    // Checks one device result against the mpmath truth; returns true on pass and updates `t`.
    bool check_oracle_vector( const dd_oracle::DdOracleVector& v, const float hi, const float lo, const bool denorm, OracleTally& t )
    {
        OracleOpStats& s = t.ops[static_cast<std::size_t>( v.op )];
        ++s.count;
        if ( !std::isfinite( hi ) || !std::isfinite( lo ) )
        {
            ++t.non_finite;
            return false;
        }
        const double err = std::fabs( ( static_cast<double>( hi ) - v.exp_hi ) + ( static_cast<double>( lo ) - v.exp_lo ) );
        const double mag = std::fabs( v.exp_hi );
        const double rel_tol = v.tol_u2 * kU2 * mag;
        const double floor_tol = static_cast<double>( v.floor_units ) * kFloorUnit;
        const bool floor_dominated = mag == 0.0 || ( v.check == dd_oracle::DdCheck::kBound && floor_tol > rel_tol );
        s.floor_n += floor_dominated ? 1u : 0u;
        s.max_abs_fu = floor_dominated ? std::max( s.max_abs_fu, err / kFloorUnit ) : s.max_abs_fu;
        s.max_rel_u2 = floor_dominated ? s.max_rel_u2 : std::max( s.max_rel_u2, err / ( mag * kU2 ) );
        const bool hi_exact = hi == static_cast<float>( v.exp_hi );
        const bool lo_exact = lo == static_cast<float>( v.exp_lo );
        if ( v.check == dd_oracle::DdCheck::kExact )
        {
            return hi_exact && lo_exact;
        }
        if ( v.check == dd_oracle::DdCheck::kExactOrFtz )
        {
            ++t.ftz_vectors;
            const bool flushed = hi_exact && !lo_exact && lo == 0.0f && !denorm;
            t.ftz_flushes += flushed ? 1u : 0u;
            return hi_exact && ( lo_exact || flushed );
        }
        const double tol = rel_tol + floor_tol;
        s.max_err_tol = std::max( s.max_err_tol, err / tol );
        return err <= tol;
    }

    int report_oracle( const OracleTally& t, const bool denorm )
    {
        std::size_t fails = 0u;
        std::cout << std::setprecision( 3 ) << std::scientific;
        for ( std::size_t i = 0u; i < dd_oracle::kNumDdOps; ++i )
        {
            const OracleOpStats& s = t.ops[i];
            fails += s.fails;
            std::cout << "  " << std::left << std::setw( 14 ) << dd_oracle::kDdOpNames[i] << std::right << " n=" << std::setw( 3 )
                      << s.count << " fail=" << s.fails << " max_rel_err=" << s.max_rel_u2 << " u^2 (" << s.max_rel_u2 * kU2
                      << ") floor_dominated=" << s.floor_n << " max_abs_err=" << s.max_abs_fu << " x2^-126 max_err/tol=" << s.max_err_tol
                      << '\n';
        }
        std::cout << std::defaultfloat;
        // FTZ must be all-or-nothing across the subnormal-residual vectors, and absent when the device reports DENORM.
        const bool ftz_consistent = t.ftz_flushes == 0u || ( t.ftz_flushes == t.ftz_vectors && !denorm );
        std::cout << "  ftz: subnormal-residual vectors=" << t.ftz_vectors << " flushed_to_zero=" << t.ftz_flushes
                  << " behaviour=" << ( t.ftz_flushes == 0u ? "gradual underflow (subnormal lo preserved)" : "flush-to-zero" ) << '\n';
        int failures = 0;
        expect( ftz_consistent, "FTZ behaviour consistent (all-or-none, none when DENORM reported)", failures );
        expect( t.non_finite == 0u, "no NaN/Inf in oracle outputs", failures );
        expect( fails == 0u, "all DD oracle vectors within exact/bounded tolerance", failures );
        return failures;
    }

    int run_dd_oracle_mode( const std::string& cache_dir )
    {
        biocore::MaliOpenCl3Backend gpu;
        const Status sg = gpu.init( make_init_config( cache_dir ) );
        print_status( "gpu init (FP config gate: ROUND_TO_NEAREST | INF_NAN)", sg );
        if ( !sg.ok() )
        {
            return kExitFail;
        }
        const uint64_t cfg = gpu.single_fp_config();
        const bool denorm = ( cfg & biocore::kClFpDenorm ) != 0u;
        std::cout << "[dd oracle] " << dd_oracle::kDdOracleVectors.size() << " vectors, biocore_dd_oracle from the production program\n";
        print_fp_config( cfg );
        const std::size_t n = dd_oracle::kDdOracleVectors.size();
        std::vector<uint32_t> ops( n );
        std::vector<float> in4( n * 4u );
        std::vector<float> out2( n * 2u, std::numeric_limits<float>::quiet_NaN() );
        for ( std::size_t i = 0u; i < n; ++i )
        {
            const dd_oracle::DdOracleVector& v = dd_oracle::kDdOracleVectors[i];
            ops[i] = static_cast<uint32_t>( v.op );
            in4[4u * i] = v.a_hi;
            in4[4u * i + 1u] = v.a_lo;
            in4[4u * i + 2u] = v.b_hi;
            in4[4u * i + 3u] = v.b_lo;
        }
        const Status so = gpu.run_dd_oracle( ops.data(), in4.data(), n, out2.data() );
        print_status( "oracle kernel run", so );
        if ( !so.ok() )
        {
            return kExitFail;
        }
        OracleTally t {};
        for ( std::size_t i = 0u; i < n; ++i )
        {
            const dd_oracle::DdOracleVector& v = dd_oracle::kDdOracleVectors[i];
            if ( !check_oracle_vector( v, out2[2u * i], out2[2u * i + 1u], denorm, t ) )
            {
                ++t.ops[static_cast<std::size_t>( v.op )].fails;
                std::cout << std::hexfloat << "  MISMATCH #" << i << ' ' << dd_oracle::kDdOpNames[static_cast<std::size_t>( v.op )]
                          << " a=(" << v.a_hi << ',' << v.a_lo << ") b=(" << v.b_hi << ',' << v.b_lo << ") got=(" << out2[2u * i] << ','
                          << out2[2u * i + 1u] << ") exp=(" << v.exp_hi << ',' << v.exp_lo << ")\n"
                          << std::defaultfloat;
            }
        }
        const int failures = report_oracle( t, denorm );
        std::cout << "RESULT: " << ( failures == 0 ? "PASS" : "FAIL" ) << " dd_oracle\n";
        return failures == 0 ? kExitOk : kExitFail;
    }

    biocore::AdexTier1Config make_hybrid_t1_cfg( const uint32_t n_t1,
                                                 const float dt_t1,
                                                 const std::string& cache_dir,
                                                 const biocore::MaliOclSharedContext* shared ) noexcept
    {
        biocore::AdexTier1Config cfg {};
        cfg.n_neurons = n_t1;
        cfg.dt_ms = dt_t1;
        cfg.ocl_cache_dir = cache_dir.c_str();
        if ( shared != nullptr )
        {
            cfg.shared_ocl_device = shared->device;
            cfg.shared_ocl_context = shared->context;
            cfg.shared_ocl_queue = shared->queue;
        }
        return cfg;
    }

    biocore::HybridStepConfig make_hybrid_step_cfg( const std::size_t step_idx ) noexcept
    {
        biocore::HybridStepConfig cfg {};
        const bool slow = ( ( step_idx + 1U ) % kSlowStdpPeriod ) == 0U;
        cfg.t0_cfg = make_step_config( slow ? 1U : 0U );
        cfg.write_gate = ( ( step_idx % 4U ) != 0U );
        cfg.recall_gate = ( ( step_idx % 5U ) != 0U );
        cfg.replay_gate = ( ( step_idx % 7U ) == 0U );
        cfg.run_t1_plasticity = slow;
        cfg.force_t1_quantize = slow;
        return cfg;
    }

    bool verify_hybrid_weight_parity( const biocore::AdexTier1Backend& cpu_t1,
                                      const biocore::AdexTier1Backend& gpu_t1,
                                      const std::vector<uint32_t>& initial_csr,
                                      std::size_t& out_changed,
                                      std::size_t& out_mismatches )
    {
        out_changed = 0U;
        out_mismatches = 0U;
        biocore::AdexTier1StateSnapshot snap_cpu {};
        biocore::AdexTier1StateSnapshot snap_gpu {};
        if ( !cpu_t1.read_snapshot( snap_cpu ).ok() || !gpu_t1.read_snapshot( snap_gpu ).ok() ||
             ( snap_cpu.csr_syn_packed.size() != initial_csr.size() ) ||
             ( snap_gpu.csr_syn_packed.size() != initial_csr.size() ) )
        {
            return false;
        }
        for ( std::size_t e = 0U; e < initial_csr.size(); ++e )
        {
            out_mismatches += ( snap_cpu.csr_syn_packed[e] != snap_gpu.csr_syn_packed[e] ) ? 1U : 0U;
            out_changed += ( snap_gpu.csr_syn_packed[e] != initial_csr[e] ) ? 1U : 0U;
        }
        return true;
    }

    bool check_hybrid_init( const char* what, const Status& st )
    {
        if ( !st.ok() )
        {
            print_status( what, st );
            return false;
        }
        return true;
    }

    struct HybridParityStats
    {
        uint64_t t0_cpu_spk = 0U;
        uint64_t t0_gpu_spk = 0U;
        uint64_t t1_cpu_spk = 0U;
        uint64_t t1_gpu_spk = 0U;
        uint32_t t1_steps = 0U;
        uint32_t max_sat = 0U;
        double gpu_drift = 0.0;
        std::size_t w_changed = 0U;
        std::size_t w_mismatches = 0U;
        bool steps_ok = true;
    };

    void run_hybrid_parity_steps( biocore::HybridBridge& br_cpu,
                                  biocore::HybridBridge& br_gpu,
                                  HybridParityStats& out ) noexcept
    {
        Stimulus s {};
        for ( std::size_t i = 0U; out.steps_ok && ( i < kHybridParitySteps ); ++i )
        {
            fill_stimulus( s, static_cast<uint32_t>( i ) );
            const biocore::HybridStepConfig scfg = make_hybrid_step_cfg( i );
            biocore::HybridStepMetrics mc {};
            biocore::HybridStepMetrics mg {};
            out.steps_ok =
                br_cpu.step( scfg, s.batch, -1, -1, mc ).ok() && br_gpu.step( scfg, s.batch, -1, -1, mg ).ok();
            if ( out.steps_ok )
            {
                out.t0_cpu_spk += mc.t0.spike_count;
                out.t0_gpu_spk += mg.t0.spike_count;
                out.t1_cpu_spk += mc.t1.spike_count;
                out.t1_gpu_spk += mg.t1.spike_count;
                out.t1_steps += mg.t1_stepped ? 1U : 0U;
                out.max_sat = std::max( out.max_sat, mg.t1.sat_flag );
                out.gpu_drift = max_nan( out.gpu_drift, mg.t0.ion_drift_max );
                out.steps_ok = ( mc.t1_stepped == mg.t1_stepped ) && ( mc.t0.spike_count == mg.t0.spike_count ) &&
                               ( mc.t1.spike_count == mg.t1.spike_count );
            }
        }
    }

    int run_hybrid_parity_case( const std::string& cache_dir, const float dt_t1 )
    {
        biocore::AdexTier1Topology topo {};
        if ( !biocore::build_balanced_kwta_topology( kHybridParityT1Neurons, kHybridT1Fanout, kHybridParityT1IextPa, topo ) )
        {
            return 1;
        }
        biocore::CpuNeonFp64Backend cpu_t0;
        biocore::MaliOpenCl3Backend gpu_t0;
        const biocore::BioBackendInitConfig icfg = make_init_config( cache_dir );
        if ( !check_hybrid_init( "hybrid parity cpu_t0.init", cpu_t0.init( icfg ) ) ||
             !check_hybrid_init( "hybrid parity gpu_t0.init", gpu_t0.init( icfg ) ) )
        {
            return 1;
        }
        const biocore::MaliOclSharedContext shared = gpu_t0.shared_ocl_context();
        biocore::AdexTier1Backend cpu_t1( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Backend gpu_t1( biocore::AdexBackendKind::MaliOpenCl3 );
        if ( !check_hybrid_init( "hybrid parity cpu_t1.init",
                                 cpu_t1.init( make_hybrid_t1_cfg( kHybridParityT1Neurons, dt_t1, cache_dir, nullptr ), topo ) ) ||
             !check_hybrid_init( "hybrid parity gpu_t1.init",
                                 gpu_t1.init( make_hybrid_t1_cfg( kHybridParityT1Neurons, dt_t1, cache_dir, &shared ), topo ) ) )
        {
            return 1;
        }
        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = dt_t1;
        biocore::HybridBridge br_cpu;
        biocore::HybridBridge br_gpu;
        if ( !check_hybrid_init( "hybrid parity br_cpu.init_cpu", br_cpu.init_cpu( bcfg, cpu_t0, cpu_t1 ) ) ||
             !check_hybrid_init( "hybrid parity br_gpu.init_mali", br_gpu.init_mali( bcfg, gpu_t0, gpu_t1 ) ) )
        {
            return 1;
        }

        HybridParityStats st {};
        run_hybrid_parity_steps( br_cpu, br_gpu, st );
        const bool snap_ok =
            verify_hybrid_weight_parity( cpu_t1, gpu_t1, topo.csr_syn_packed, st.w_changed, st.w_mismatches );
        int failures = 0;
        std::cout << "  dt_T1=" << dt_t1 << " ms: t0_spk cpu=" << st.t0_cpu_spk << " gpu=" << st.t0_gpu_spk
                  << " t1_spk cpu=" << st.t1_cpu_spk << " gpu=" << st.t1_gpu_spk << " t1_steps=" << st.t1_steps
                  << " w_chg=" << st.w_changed << " w_mis=" << st.w_mismatches << " sat=" << st.max_sat
                  << " gpu_drift=" << std::scientific << std::setprecision( 3 ) << st.gpu_drift << std::defaultfloat
                  << '\n';
        expect( st.steps_ok && ( st.t0_cpu_spk > 0U ) && ( st.t1_cpu_spk > 0U ) &&
                    ( st.t0_cpu_spk == st.t0_gpu_spk ) && ( st.t1_cpu_spk == st.t1_gpu_spk ),
                "hybrid CPU<->Mali spike parity", failures );
        expect( snap_ok && ( st.w_changed > 0U ) && ( st.w_mismatches == 0U ), "hybrid CPU<->Mali quantized weight parity",
                failures );
        expect( ( st.max_sat == 0U ) && ( st.gpu_drift < kIonDriftInvestigate ),
                "hybrid parity sat_flag==0 and drift < 1e-12", failures );
        return failures;
    }

    bool run_hybrid_retina_loop( biocore::HybridBridge& bridge,
                                 const biocore::MaliOpenCl3Backend& gpu_t0,
                                 const RetinaRig& rig,
                                 std::vector<double>& samples,
                                 double& drift_max,
                                 uint32_t& sat_max ) noexcept
    {
        Stimulus s {};
        bool ok = true;
        std::size_t i = 0U;
        while ( ok && i < samples.size() )
        {
            const auto u = static_cast<uint32_t>( i );
            const bool slow = ( ( i + 1U ) % kSlowStdpPeriod ) == 0U;
            const bool pos_rpe = ( ( i / kSlowStdpPeriod ) % 2U ) == 0U;
            biocore::HybridStepConfig scfg {};
            scfg.t0_cfg = make_step_config( slow ? 1U : 0U );
            // Alternate zero-mean RPE (+0.25 / -0.25) across plasticity windows so the 10k hybrid soak
            // exercises balanced 3-factor DA-STDP instead of driving excitatory weights into saturation.
            scfg.t0_cfg.da_delta = pos_rpe ? 0.25F : -0.25F;
            scfg.write_gate = true;
            scfg.recall_gate = true;
            scfg.replay_gate = false;
            scfg.run_t1_plasticity = slow;
            scfg.force_t1_quantize = slow;
            fill_stimulus( s, u );
            ok = produce_frame( rig, u );
            biocore::HybridStepMetrics m {};
            const auto t0 = Clock::now();
            const bool stepped = bridge.step( scfg, s.batch, frame_fd( rig, u ), rig.fence, m ).ok();
            samples[i] = std::chrono::duration<double, std::milli>( Clock::now() - t0 ).count();
            const bool clean = biocore::invariant_telemetry_clean( gpu_t0.last_invariant_telemetry() );
            ok = ok && stepped && clean && ( m.t0.nan_inf_detected == 0U ) && ( m.t1.sat_flag == 0U ) &&
                 drain_fence( rig.fence );
            drift_max = max_nan( drift_max, m.t0.ion_drift_max );
            sat_max = std::max( sat_max, m.t1.sat_flag );
            ++i;
        }
        return ok;
    }

    struct HybridSoakResult
    {
        LatencyStats lat {};
        SoakProbe before {};
        SoakProbe after {};
        double mean_ms = 0.0;
        double drift_max = 0.0;
        uint32_t sat_max = 0U;
        uint32_t w_hot_bytes = 0U;
        std::size_t t1_bytes = 0U;
        bool loop_ok = false;
    };

    int report_hybrid_soak( const HybridSoakResult& r,
                            const float dt_t1,
                            const std::size_t steps,
                            const bool enforce_soak_resources )
    {
        const double t1_mib = static_cast<double>( r.t1_bytes ) / ( 1024.0 * 1024.0 );
        std::cout << "  [hybrid dt_T1=" << dt_t1 << " ms, steps=" << steps << ", T1=" << kHybridSoakT1Neurons
                  << "N, T1_mem=" << std::fixed << std::setprecision( 3 ) << t1_mib << " MiB, W_hot="
                  << r.w_hot_bytes << " B]\n";
        print_latency_row( dt_t1 == biocore::kAdexDt05Ms ? "hybrid T0+Ret+15K dt=0.5" : "hybrid T0+Ret+15K dt=1.0",
                           r.lat );
        std::cout << "  mean_ms=" << r.mean_ms << " (" << ( r.mean_ms * 10.0 ) << "% @ 100 Hz), rss_kb "
                  << r.before.rss_kb << " -> " << r.after.rss_kb << ", fds " << r.before.open_fds << " -> "
                  << r.after.open_fds << ", sat_flag=" << r.sat_max << ", ion_drift_max=" << std::scientific
                  << r.drift_max << std::defaultfloat << '\n';

        int failures = 0;
        expect( r.loop_ok, "hybrid warm-up + soak completed without error", failures );
        expect( r.sat_max == 0U, "hybrid sat_flag == 0", failures );
        expect( r.drift_max < kIonDriftInvestigate, "hybrid ion_drift_max < 1e-12", failures );
        expect( r.w_hot_bytes <= kHybridMaxWHotBytes, "hybrid W_hot <= 768 KiB", failures );
        expect( r.t1_bytes <= kHybridMaxT1MemBytes, "hybrid T1 device memory <= 8.0 MiB", failures );
        if ( enforce_soak_resources )
        {
            expect( r.before.rss_kb > 0 && r.after.rss_kb == r.before.rss_kb, "hybrid soak RSS growth == 0", failures );
            expect( r.before.open_fds > 0 && r.after.open_fds == r.before.open_fds, "hybrid soak FD growth == 0",
                    failures );
            expect( r.lat.minflt == 0 && r.lat.majflt == 0, "hybrid soak page faults 0/0 on calling thread", failures );
        }
        return failures;
    }

    int run_hybrid_soak_case( const std::string& cache_dir,
                              const RetinaRig& rig,
                              const float dt_t1,
                              const std::size_t steps,
                              const bool enforce_soak_resources )
    {
        biocore::AdexTier1Topology topo {};
        if ( !biocore::build_balanced_kwta_topology( kHybridSoakT1Neurons, kHybridT1Fanout, kHybridT1IextPa, topo ) )
        {
            return 1;
        }
        const biocore::BioBackendInitConfig icfg = make_retina_init_config( cache_dir );
        biocore::MaliOpenCl3Backend gpu_t0;
        if ( !check_hybrid_init( "hybrid soak gpu_t0.init", gpu_t0.init( icfg ) ) )
        {
            return 1;
        }
        const biocore::MaliOclSharedContext shared = gpu_t0.shared_ocl_context();
        biocore::AdexTier1Backend gpu_t1( biocore::AdexBackendKind::MaliOpenCl3 );
        if ( !check_hybrid_init( "hybrid soak gpu_t1.init",
                                 gpu_t1.init( make_hybrid_t1_cfg( kHybridSoakT1Neurons, dt_t1, cache_dir, &shared ), topo ) ) )
        {
            return 1;
        }
        biocore::HybridBridgeConfig bcfg {};
        bcfg.t1_dt_ms = dt_t1;
        biocore::HybridBridge bridge;
        if ( !check_hybrid_init( "hybrid soak bridge.init_mali", bridge.init_mali( bcfg, gpu_t0, gpu_t1 ) ) )
        {
            return 1;
        }

        std::vector<double> warm( kStage2WarmupSteps, 0.0 );
        std::vector<double> samples( steps, 0.0 );
        std::fill( samples.begin(), samples.end(), -1.0 );
        if ( enforce_soak_resources )
        {
            // Lock resident pages before warm-up so any one-time driver page fault settles prior to measurement.
            static_cast<void>( ::mlockall( MCL_CURRENT ) );
        }
        double warm_drift = 0.0;
        double drift_max = 0.0;
        uint32_t warm_sat = 0U;
        uint32_t sat_max = 0U;
        const bool warm_ok = run_hybrid_retina_loop( bridge, gpu_t0, rig, warm, warm_drift, warm_sat );
        HybridSoakResult r {};
        r.before = take_probe( true );
        r.loop_ok = warm_ok && run_hybrid_retina_loop( bridge, gpu_t0, rig, samples, drift_max, sat_max );
        r.after = take_probe( false );
        if ( enforce_soak_resources )
        {
            static_cast<void>( ::munlockall() );
        }

        double sum_ms = 0.0;
        for ( const double v : samples )
        {
            sum_ms += v;
        }
        r.mean_ms = samples.empty() ? 0.0 : ( sum_ms / static_cast<double>( samples.size() ) );
        std::sort( samples.begin(), samples.end() );
        r.lat.p50 = nearest_rank( samples, 0.50 );
        r.lat.p95 = nearest_rank( samples, 0.95 );
        r.lat.p99 = nearest_rank( samples, 0.99 );
        r.lat.max = samples.back();
        r.lat.minflt = r.after.ru_thread.ru_minflt - r.before.ru_thread.ru_minflt;
        r.lat.majflt = r.after.ru_thread.ru_majflt - r.before.ru_thread.ru_majflt;
        r.drift_max = max_nan( drift_max, warm_drift );
        r.sat_max = std::max( sat_max, warm_sat );
        r.w_hot_bytes = gpu_t0.w_hot_bytes();
        r.t1_bytes = gpu_t1.total_device_bytes();
        return report_hybrid_soak( r, dt_t1, steps, enforce_soak_resources );
    }

    int run_hybrid_mode( const std::string& cache_dir )
    {
        print_environment();
        std::cout << "[hybrid parity] 256N T0 <-> 4096N T1 (shared cl_context + in-order queue)\n";
        int failures = run_hybrid_parity_case( cache_dir, biocore::kAdexDt05Ms );
        failures += run_hybrid_parity_case( cache_dir, biocore::kAdexDt10Ms );

        RetinaRig rig {};
        if ( !open_rig( rig ) )
        {
            release_rig( rig );
            std::cerr << "  FAIL hybrid retina dma-buf rig setup failed\n";
            return kExitFail;
        }
        std::cout << "[hybrid soak] 256N T0 + Retina Y8 dma-buf + 15000N trainable T1 (10k soak dt_T1=0.5 ms)\n";
        failures += run_hybrid_soak_case( cache_dir, rig, biocore::kAdexDt05Ms, kSoakSteps, true );
        std::cout << "[hybrid dt_T1=1.0 ms] 256N T0 + Retina Y8 dma-buf + 15000N trainable T1 (1k timed)\n";
        failures += run_hybrid_soak_case( cache_dir, rig, biocore::kAdexDt10Ms, kHybridDt10Steps, false );
        release_rig( rig );
        std::cout << "RESULT: " << ( failures == 0 ? "PASS" : "FAIL" ) << " hybrid failures=" << failures << '\n';
        return failures == 0 ? kExitOk : kExitFail;
    }


    double max_abs_vec( const std::vector<double>& v ) noexcept
    {
        double m = 0.0;
        for ( const double x : v )
        {
            const double a = std::abs( x );
            if ( a > m )
            {
                m = a;
            }
        }
        return m;
    }

    int check_variant_c_fail_closed( biocore::MaliOpenCl3Backend& gpu )
    {
        int failures = 0;
        biocore::MaliOpenCl3Backend uninit_gpu {};
        expect( !uninit_gpu.set_axial_conductance( 1.0 ).ok(), "variant C: uninit mali set_axial_conductance fails", failures );
        expect( !uninit_gpu.apply_variant_c_synapse_profile().ok(), "variant C: uninit mali apply_variant_c fails", failures );
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        const double inf_v = std::numeric_limits<double>::infinity();
        expect( !gpu.set_synaptic_decay_tau_ms( -1.0 ).ok(), "variant C: negative tau_syn rejected", failures );
        expect( !gpu.set_synaptic_decay_tau_ms( nan_v ).ok(), "variant C: NaN tau_syn rejected", failures );
        expect( !gpu.set_synaptic_decay_tau_ms( inf_v ).ok(), "variant C: Inf tau_syn rejected", failures );
        expect( !gpu.set_axial_conductance( 0.0 ).ok(), "variant C: zero g_axial rejected", failures );
        expect( !gpu.set_axial_conductance( -0.5 ).ok(), "variant C: negative g_axial rejected", failures );
        expect( !gpu.set_axial_conductance( nan_v ).ok(), "variant C: NaN g_axial rejected", failures );
        expect( !gpu.set_axial_conductance( inf_v ).ok(), "variant C: Inf g_axial rejected", failures );
        expect( gpu.synaptic_decay_tau_ms() == biocore::kVariantCTauSynMs, "variant C: tau_syn unchanged on error", failures );
        expect( gpu.axial_conductance() == biocore::kVariantCAxialConductance, "variant C: g_axial unchanged on error", failures );
        return failures;
    }

    int run_variant_c_quiescent_stability( biocore::CpuNeonFp64Backend& cpu,
                                           biocore::MaliOpenCl3Backend& gpu,
                                           const double peak_isyn_cpu )
    {
        constexpr int stability_steps = 200;
        const biocore::FastStepConfig qcfg { kDtMs, kFusedK, 0.0f, 0U, 0U };
        const biocore::SensorySpikeBatch empty_batch {};
        ParityTally t {};
        bool ok = true;
        int step = 0;
        while ( ok && step < stability_steps )
        {
            biocore::FastStepMetrics cm {};
            biocore::FastStepMetrics gm {};
            const Status sc = cpu.step_fused( qcfg, empty_batch, -1, -1, cm );
            const Status sg = gpu.step_fused( qcfg, empty_batch, -1, -1, gm );
            ok = expect( sc.ok() && sg.ok(), "variant C quiescent step_fused ok", t.failures );
            if ( ok )
            {
                tally_step( t, step, cm, gm );
            }
            ++step;
        }
        int failures = t.failures;
        expect( t.first_mismatch_step < 0 && t.cpu_spikes == t.gpu_spikes, "variant C quiescent spike parity", failures );
        expect( t.cpu_drift_max <= kIonDriftLimit && t.gpu_drift_max <= kIonDriftLimit,
                "variant C quiescent ion drift <= 1e-9", failures );
        failures += check_invariant_healthy( cpu, gpu );
        biocore::BiocoreParityState c_end {};
        biocore::BiocoreParityState g_end {};
        const bool ex_ok = cpu.export_parity_state( c_end ).ok() && gpu.export_parity_state( g_end ).ok();
        if ( expect( ex_ok, "variant C quiescent export_parity_state ok", failures ) )
        {
            const double end_isyn_cpu = max_abs_vec( c_end.comp_i_syn );
            const double end_isyn_gpu = max_abs_vec( g_end.comp_i_syn );
            const double isyn_diff = max_mixed_diff( c_end.comp_i_syn, g_end.comp_i_syn );
            print_field( "variant_c_peak_isyn_cpu", peak_isyn_cpu );
            print_field( "variant_c_end_isyn_cpu", end_isyn_cpu );
            print_field( "variant_c_end_isyn_gpu", end_isyn_gpu );
            print_field( "variant_c_end_isyn_diff", isyn_diff );
            expect( isyn_diff <= kStateFieldLimit, "variant C quiescent comp_i_syn parity <= 1e-5", failures );
            expect( peak_isyn_cpu > 0.0 && end_isyn_cpu < peak_isyn_cpu && end_isyn_gpu < peak_isyn_cpu,
                    "variant C comp_i_syn decays without runaway", failures );
        }
        failures += check_vm_parity( cpu, gpu );
        return failures;
    }

    int run_variant_c_parity_and_stability( const std::string& cache_dir )
    {
        std::cout << "[variant C parity + stability] tau_syn=" << biocore::kVariantCTauSynMs
                  << " ms, g_axial=" << biocore::kVariantCAxialConductance
                  << ", I_syn=" << biocore::kSynapticCurrentScaleNa << " nA\n";
        biocore::CpuNeonFp64Backend cpu {};
        biocore::MaliOpenCl3Backend gpu {};
        const biocore::BioBackendInitConfig icfg = make_init_config( cache_dir );
        int failures = 0;
        if ( !expect( cpu.init( icfg ).ok() && gpu.init( icfg ).ok(), "variant C cpu+gpu init", failures ) )
        {
            return failures;
        }
        const Status sc = cpu.apply_variant_c_synapse_profile();
        const Status sg = gpu.apply_variant_c_synapse_profile();
        if ( !expect( sc.ok() && sg.ok(), "variant C apply_variant_c_synapse_profile", failures ) )
        {
            return failures;
        }
        expect( gpu.w_hot_bytes() <= kHybridMaxWHotBytes, "variant C gpu W_hot <= 768 KiB", failures );
        failures += check_variant_c_fail_closed( gpu );
        biocore::BiocoreParityState rest {};
        if ( !expect( cpu.export_parity_state( rest ).ok(), "variant C rest export", failures ) )
        {
            return failures;
        }
        failures += run_parity_steps( cpu, gpu );
        failures += check_invariant_healthy( cpu, gpu );
        biocore::BiocoreParityState driven_c {};
        biocore::BiocoreParityState driven_g {};
        double peak_isyn = 0.0;
        if ( expect( cpu.export_parity_state( driven_c ).ok() && gpu.export_parity_state( driven_g ).ok(),
                     "variant C driven export_parity_state", failures ) )
        {
            peak_isyn = max_abs_vec( driven_c.comp_i_syn );
            const double driven_isyn_diff = max_mixed_diff( driven_c.comp_i_syn, driven_g.comp_i_syn );
            print_field( "variant_c_driven_isyn_diff", driven_isyn_diff );
            expect( peak_isyn > 0.0, "variant C driven comp_i_syn non-zero", failures );
            expect( driven_isyn_diff <= kStateFieldLimit, "variant C driven comp_i_syn parity <= 1e-5", failures );
        }
        failures += check_full_state( cpu, gpu, rest );
        failures += run_variant_c_quiescent_stability( cpu, gpu, peak_isyn );
        return failures;
    }

    int run_variant_c_mode( const std::string& cache_dir )
    {
        print_environment();
        const int failures = run_variant_c_parity_and_stability( cache_dir );
        std::cout << "RESULT: " << ( failures == 0 ? "PASS" : "FAIL" ) << " variant_c failures=" << failures << '\n';
        return failures == 0 ? kExitOk : kExitFail;
    }

    constexpr int kVariantCLongDefaultSteps = 2000;
    constexpr int kVariantCLongMinSteps = 1000;
    constexpr int kVariantCLongMaxSteps = 50000;
    constexpr double kVariantCLongMinDeltaW = 1.0e-3;
    // Relative tolerance for long CPU (fp64) vs Mali (fp32) Variant C plasticity parity:
    // FP32 EMA decay quantization (float(0.999) - 0.999 = +1.2875e-8) produces ~1.5% estimated relative
    // bias at |delta_w_late| = 1e-3 (abs up to ~2.8e-5 vs 3e-5 floor); 2.0e-2 (2%) covers this bound.
    constexpr double kVariantCLongRelTol = 2.0e-2;
    constexpr double kVariantCLongAbsTol = 3.0e-5;
    constexpr double kVariantCLongSignFloor = 1.0e-4;
    constexpr double kVariantCLongRelEps = 1.0e-12;

    bool parse_positive_int_strict( const std::string_view text, int& out ) noexcept
    {
        if ( text.empty() )
        {
            return false;
        }
        int parsed = 0;
        const char* const begin = text.data();
        const char* const end = begin + text.size();
        const auto res = std::from_chars( begin, end, parsed );
        if ( ( res.ec != std::errc {} ) || ( res.ptr != end ) || ( parsed <= 0 ) )
        {
            return false;
        }
        out = parsed;
        return true;
    }

    struct LongDeltaSummary
    {
        double max_cpu_abs = 0.0;
        double max_gpu_abs = 0.0;
        double argmax_rel_err = 0.0;
        double max_rel_err_over_floor = 0.0;
        double max_abs_err_over_floor = 0.0;
        std::size_t argmax_idx = 0U;
        std::size_t checked_count = 0U;
        std::size_t sign_mismatches = 0U;
        std::size_t tol_violations = 0U;
        bool argmax_sign_match = false;
        bool has_nan = false;
    };

    LongDeltaSummary make_nan_long_delta_summary( const bool fill_max_abs ) noexcept
    {
        LongDeltaSummary out {};
        out.has_nan = true;
        out.argmax_rel_err = std::numeric_limits<double>::quiet_NaN();
        out.max_rel_err_over_floor = std::numeric_limits<double>::quiet_NaN();
        if ( fill_max_abs )
        {
            out.max_cpu_abs = std::numeric_limits<double>::quiet_NaN();
            out.max_gpu_abs = std::numeric_limits<double>::quiet_NaN();
        }
        return out;
    }

    void accumulate_long_delta_over_floor( const double dc,
                                           const double dg,
                                           const double ac,
                                           LongDeltaSummary& out ) noexcept
    {
        if ( ac < kVariantCLongSignFloor )
        {
            return;
        }
        const double abs_diff = std::fabs( dg - dc );
        const double rel = abs_diff / std::max( ac, kVariantCLongRelEps );
        const double allowed = std::max( kVariantCLongAbsTol, kVariantCLongRelTol * ac );
        out.max_abs_err_over_floor = max_nan( out.max_abs_err_over_floor, abs_diff );
        out.max_rel_err_over_floor = max_nan( out.max_rel_err_over_floor, rel );
        ++out.checked_count;
        if ( abs_diff > allowed )
        {
            ++out.tol_violations;
        }
        const bool pos_flip = ( dc > 0.0 ) && ( dg <= 0.0 );
        const bool neg_flip = ( dc < 0.0 ) && ( dg >= 0.0 );
        if ( pos_flip || neg_flip )
        {
            ++out.sign_mismatches;
        }
    }

    void finalize_long_delta_argmax( const double dc_top,
                                     const double dg_top,
                                     LongDeltaSummary& out ) noexcept
    {
        out.argmax_rel_err = std::fabs( dg_top - dc_top ) / std::max( std::fabs( dc_top ), kVariantCLongRelEps );
        const bool both_pos = ( dc_top > 0.0 ) && ( dg_top > 0.0 );
        const bool both_neg = ( dc_top < 0.0 ) && ( dg_top < 0.0 );
        out.argmax_sign_match = both_pos || both_neg;
    }

    LongDeltaSummary analyze_long_delta_w( const std::vector<double>& cpu_w,
                                           const std::vector<double>& gpu_w,
                                           const std::vector<double>& w_init ) noexcept
    {
        const bool sized = !cpu_w.empty() && ( cpu_w.size() == gpu_w.size() ) && ( cpu_w.size() == w_init.size() );
        if ( !sized )
        {
            return make_nan_long_delta_summary( false );
        }
        LongDeltaSummary out {};
        for ( std::size_t i = 0U; i < cpu_w.size(); ++i )
        {
            const double dc = cpu_w[i] - w_init[i];
            const double dg = gpu_w[i] - w_init[i];
            const double ac = std::fabs( dc );
            const double ag = std::fabs( dg );
            if ( std::isnan( ac ) || std::isnan( ag ) )
            {
                return make_nan_long_delta_summary( true );
            }
            if ( ac > out.max_cpu_abs )
            {
                out.max_cpu_abs = ac;
                out.argmax_idx = i;
            }
            out.max_gpu_abs = max_nan( out.max_gpu_abs, ag );
            accumulate_long_delta_over_floor( dc, dg, ac, out );
        }
        const double dc_top = cpu_w[out.argmax_idx] - w_init[out.argmax_idx];
        const double dg_top = gpu_w[out.argmax_idx] - w_init[out.argmax_idx];
        finalize_long_delta_argmax( dc_top, dg_top, out );
        return out;
    }

    int check_variant_c_long_delta_summary( const biocore::BiocoreParityState& c,
                                            const biocore::BiocoreParityState& g,
                                            const biocore::BiocoreParityState& rest )
    {
        int failures = 0;
        const LongDeltaSummary curr_sum = analyze_long_delta_w( c.w_curr, g.w_curr, rest.w_init );
        const LongDeltaSummary late_sum = analyze_long_delta_w( c.w_late, g.w_late, rest.w_init );
        print_field( "long_w_curr_max_cpu_delta", curr_sum.max_cpu_abs );
        print_field( "long_w_curr_max_gpu_delta", curr_sum.max_gpu_abs );
        print_field( "long_w_curr_argmax_rel_err", curr_sum.argmax_rel_err );
        print_field( "long_w_curr_max_rel_err_over_floor", curr_sum.max_rel_err_over_floor );
        print_field( "long_w_curr_max_abs_err_over_floor", curr_sum.max_abs_err_over_floor );
        print_field( "long_w_late_max_cpu_delta", late_sum.max_cpu_abs );
        print_field( "long_w_late_max_gpu_delta", late_sum.max_gpu_abs );
        print_field( "long_w_late_argmax_rel_err", late_sum.argmax_rel_err );
        print_field( "long_w_late_max_rel_err_over_floor", late_sum.max_rel_err_over_floor );
        print_field( "long_w_late_max_abs_err_over_floor", late_sum.max_abs_err_over_floor );
        std::cout << "  long_w_late checked=" << late_sum.checked_count
                  << " sign_mismatches=" << late_sum.sign_mismatches
                  << " tol_violations=" << late_sum.tol_violations << '\n';
        std::cout << "  long_w_curr checked=" << curr_sum.checked_count
                  << " sign_mismatches=" << curr_sum.sign_mismatches
                  << " tol_violations=" << curr_sum.tol_violations << '\n';

        expect( !curr_sum.has_nan && !late_sum.has_nan, "variant C long delta_w has zero NaN", failures );
        expect( late_sum.max_cpu_abs >= kVariantCLongMinDeltaW,
                "variant C long max|delta_w_late_cpu| >= 1e-3 (above FP32 1-ULP floor)",
                failures );
        expect( late_sum.argmax_sign_match && ( late_sum.sign_mismatches == 0U ),
                "variant C long delta_w_late sign matches CPU on argmax and all |delta_w| >= 1e-4",
                failures );
        expect( curr_sum.argmax_sign_match && ( curr_sum.sign_mismatches == 0U ),
                "variant C long delta_w_curr sign matches CPU on argmax and all |delta_w| >= 1e-4",
                failures );
        expect( ( late_sum.argmax_rel_err <= kVariantCLongRelTol ) && ( late_sum.tol_violations == 0U ),
                "variant C long delta_w_late: argmax <= 2.0e-2 and |dg-dc| <= max(3e-5, 0.02*|dc|)",
                failures );
        expect( ( curr_sum.argmax_rel_err <= kVariantCLongRelTol ) && ( curr_sum.tol_violations == 0U ),
                "variant C long delta_w_curr: argmax <= 2.0e-2 and |dg-dc| <= max(3e-5, 0.02*|dc|)",
                failures );
        return failures;
    }

    bool init_variant_c_long_backends( const std::string& cache_dir,
                                       biocore::CpuNeonFp64Backend& cpu,
                                       biocore::MaliOpenCl3Backend& gpu,
                                       biocore::BiocoreParityState& rest,
                                       int& failures )
    {
        const biocore::BioBackendInitConfig icfg = make_init_config( cache_dir );
        const Status sc_init = cpu.init( icfg );
        const Status sg_init = gpu.init( icfg );
        report_step_error( "variant C long cpu init", sc_init );
        report_step_error( "variant C long gpu init", sg_init );
        if ( !expect( sc_init.ok() && sg_init.ok(), "variant C long cpu+gpu init", failures ) )
        {
            return false;
        }
        const Status sc_prof = cpu.apply_variant_c_synapse_profile();
        const Status sg_prof = gpu.apply_variant_c_synapse_profile();
        report_step_error( "variant C long cpu apply_variant_c_synapse_profile", sc_prof );
        report_step_error( "variant C long gpu apply_variant_c_synapse_profile", sg_prof );
        if ( !expect( sc_prof.ok() && sg_prof.ok(), "variant C long apply_variant_c_synapse_profile", failures ) )
        {
            return false;
        }
        const Status s_rest = cpu.export_parity_state( rest );
        report_step_error( "variant C long rest export", s_rest );
        return expect( s_rest.ok(), "variant C long rest export", failures );
    }

    int run_variant_c_long_parity( const std::string& cache_dir, const int steps )
    {
        const biocore::FastStepConfig cfg = make_step_config( 1U );
        std::cout << "[variant C long training parity] steps=" << steps
                  << " da_delta=" << cfg.da_delta
                  << " tau_syn=" << biocore::kVariantCTauSynMs
                  << " ms, g_axial=" << biocore::kVariantCAxialConductance
                  << ", rel_tol=" << kVariantCLongRelTol << '\n';
        biocore::CpuNeonFp64Backend cpu {};
        biocore::MaliOpenCl3Backend gpu {};
        biocore::BiocoreParityState rest {};
        int failures = 0;
        expect( cfg.da_delta != 0.0F, "variant C long da_delta != 0 (avoids da_delta==0 e_ij divergence)", failures );
        if ( !init_variant_c_long_backends( cache_dir, cpu, gpu, rest, failures ) )
        {
            return failures;
        }
        ParityTally t {};
        Stimulus s {};
        bool ok = true;
        int step = 0;
        while ( ok && step < steps )
        {
            fill_stimulus( s, static_cast<uint32_t>( step ) );
            biocore::FastStepMetrics mc {};
            biocore::FastStepMetrics mg {};
            const Status sc = cpu.step_fused( cfg, s.batch, -1, -1, mc );
            const Status sg = gpu.step_fused( cfg, s.batch, -1, -1, mg );
            ok = sc.ok() && sg.ok();
            report_step_error( "cpu long step", sc );
            report_step_error( "gpu long step", sg );
            if ( ok )
            {
                tally_step( t, step, mc, mg );
            }
            ++step;
        }
        failures += ok ? 0 : 1;
        std::cout << std::setprecision( 3 ) << std::scientific;
        std::cout << "  long spikes cpu=" << t.cpu_spikes << " gpu=" << t.gpu_spikes
                  << " ion_drift_max cpu=" << t.cpu_drift_max << " gpu=" << t.gpu_drift_max << '\n'
                  << std::defaultfloat;
        expect( t.cpu_spikes > 0U && t.gpu_spikes > 0U, "variant C long spikes > 0", failures );
        expect( t.failures == 0, "variant C long nan_inf == 0 and ion_drift_max <= 1e-9", failures );
        failures += check_invariant_healthy( cpu, gpu );

        biocore::BiocoreParityState c {};
        biocore::BiocoreParityState g {};
        const Status sc_exp = cpu.export_parity_state( c );
        const Status sg_exp = gpu.export_parity_state( g );
        report_step_error( "variant C long cpu export_parity_state", sc_exp );
        report_step_error( "variant C long gpu export_parity_state", sg_exp );
        if ( !expect( sc_exp.ok() && sg_exp.ok(), "variant C long export_parity_state", failures ) )
        {
            return failures;
        }
        failures += check_variant_c_long_delta_summary( c, g, rest );
        return failures;
    }

    int run_variant_c_long_mode( const std::string& cache_dir, const int steps )
    {
        print_environment();
        const int failures = run_variant_c_long_parity( cache_dir, steps );
        std::cout << "RESULT: " << ( failures == 0 ? "PASS" : "FAIL" )
                  << " variant_c_long steps=" << steps << " failures=" << failures << '\n';
        return failures == 0 ? kExitOk : kExitFail;
    }

    struct MaliRepeatPassResult
    {
        std::vector<double> vm {};
        biocore::BiocoreParityState state {};
        std::vector<uint32_t> spikes_per_step {};
        uint64_t total_spikes = 0U;
        int metric_failures = 0;
        bool ok = false;
    };

    bool all_doubles_finite( const std::vector<double>& v ) noexcept
    {
        for ( const double x : v )
        {
            if ( !std::isfinite( x ) )
            {
                return false;
            }
        }
        return true;
    }

    void log_double_vec_mismatch( const char* label,
                                  const std::vector<double>& a,
                                  const std::vector<double>& b,
                                  const bool finite )
    {
        if ( !finite || ( a.size() != b.size() ) )
        {
            std::cout << "  [FAIL] repeat_det field=" << label
                      << " size_a=" << a.size() << " size_b=" << b.size()
                      << " finite=" << ( finite ? 1 : 0 )
                      << " mismatches=0 first_idx=" << a.size()
                      << " max_abs_diff=" << 0.0 << '\n';
            return;
        }
        std::size_t mismatch_count = 0U;
        std::size_t first_idx = a.size();
        double max_abs_diff = 0.0;
        for ( std::size_t i = 0U; i < a.size(); ++i )
        {
            if ( std::memcmp( &a[i], &b[i], sizeof( double ) ) == 0 )
            {
                continue;
            }
            if ( mismatch_count == 0U )
            {
                first_idx = i;
            }
            ++mismatch_count;
            max_abs_diff = std::max( max_abs_diff, std::fabs( a[i] - b[i] ) );
        }
        std::cout << "  [FAIL] repeat_det field=" << label
                  << " size_a=" << a.size() << " size_b=" << b.size()
                  << " finite=1 mismatches=" << mismatch_count
                  << " first_idx=" << first_idx
                  << " max_abs_diff=" << max_abs_diff << '\n';
    }

    // Bit-exact comparison via std::memcmp intentionally distinguishes -0.0 from +0.0.
    bool compare_double_vec_bitexact( const char* label,
                                      const std::vector<double>& a,
                                      const std::vector<double>& b )
    {
        const bool same_size = !a.empty() && ( a.size() == b.size() );
        const bool finite = same_size && all_doubles_finite( a ) && all_doubles_finite( b );
        const bool bit_eq = finite && ( std::memcmp( a.data(), b.data(), a.size() * sizeof( double ) ) == 0 );
        if ( !bit_eq )
        {
            log_double_vec_mismatch( label, a, b, finite );
        }
        return bit_eq;
    }

    bool compare_double_scalar_bitexact( const char* label, const double a, const double b )
    {
        const bool finite = std::isfinite( a ) && std::isfinite( b );
        const bool bit_eq = finite && ( std::memcmp( &a, &b, sizeof( double ) ) == 0 );
        if ( !bit_eq )
        {
            std::cout << "  [FAIL] repeat_det scalar=" << label
                      << " finite=" << ( finite ? 1 : 0 )
                      << " abs_diff=" << ( finite ? std::fabs( a - b ) : -1.0 ) << '\n';
        }
        return bit_eq;
    }

    bool compare_u64_vec_bitexact( const char* label,
                                   const std::vector<uint64_t>& a,
                                   const std::vector<uint64_t>& b )
    {
        const bool same_size = !a.empty() && ( a.size() == b.size() );
        const bool bit_eq = same_size && ( std::memcmp( a.data(), b.data(), a.size() * sizeof( uint64_t ) ) == 0 );
        if ( !bit_eq )
        {
            std::cout << "  [FAIL] repeat_det u64=" << label
                      << " size_a=" << a.size() << " size_b=" << b.size() << '\n';
        }
        return bit_eq;
    }

    int compare_parity_state_bitexact( const biocore::BiocoreParityState& a,
                                       const biocore::BiocoreParityState& b )
    {
        int failures = 0;
        failures += static_cast<int>( !compare_double_vec_bitexact( "gate_m", a.gate_m, b.gate_m ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "gate_h", a.gate_h, b.gate_h ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "gate_n", a.gate_n, b.gate_n ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "ion_intra", a.ion_intra, b.ion_intra ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "ion_extra", a.ion_extra, b.ion_extra ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "w_curr", a.w_curr, b.w_curr ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "w_late", a.w_late, b.w_late ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "w_init", a.w_init, b.w_init ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "e_ij", a.e_ij, b.e_ij ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "pre_trace", a.pre_trace, b.pre_trace ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "post_trace", a.post_trace, b.post_trace ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "firing_rate_ema", a.firing_rate_ema, b.firing_rate_ema ) );
        failures += static_cast<int>( !compare_double_vec_bitexact( "comp_i_syn", a.comp_i_syn, b.comp_i_syn ) );
        failures += static_cast<int>( !compare_u64_vec_bitexact( "d_ring", a.d_ring, b.d_ring ) );
        failures += static_cast<int>( !compare_double_scalar_bitexact( "mods.da", a.mods.da, b.mods.da ) );
        failures += static_cast<int>( !compare_double_scalar_bitexact( "mods.sht", a.mods.sht, b.mods.sht ) );
        failures += static_cast<int>( !compare_double_scalar_bitexact( "mods.ne", a.mods.ne, b.mods.ne ) );
        failures += static_cast<int>( !compare_double_scalar_bitexact( "mods.ach", a.mods.ach, b.mods.ach ) );
        failures += static_cast<int>( !compare_double_scalar_bitexact( "mods.adenosine", a.mods.adenosine, b.mods.adenosine ) );
        failures += static_cast<int>( !compare_double_scalar_bitexact( "mods.melatonin", a.mods.melatonin, b.mods.melatonin ) );
        expect( a.delay_ring_cursor == b.delay_ring_cursor, "repeat_det delay_ring_cursor exact", failures );
        expect( a.comps_per_neuron == b.comps_per_neuron, "repeat_det comps_per_neuron exact", failures );
        return failures;
    }

    int find_first_spike_mismatch( const std::vector<uint32_t>& a, const std::vector<uint32_t>& b ) noexcept
    {
        if ( a.size() != b.size() )
        {
            return 0;
        }
        for ( std::size_t i = 0U; i < a.size(); ++i )
        {
            if ( a[i] != b[i] )
            {
                return static_cast<int>( i );
            }
        }
        return -1;
    }

    // Sequential pass: MaliOpenCl3Backend is destroyed on return so pass A frees all
    // OpenCL buffers/context before pass B starts (halves peak VRAM/CMA on 4 GB CoolPi).
    MaliRepeatPassResult run_mali_repeat_pass( const std::string& cache_dir, const int steps, const char* tag )
    {
        MaliRepeatPassResult out {};
        biocore::MaliOpenCl3Backend gpu {};
        const biocore::BioBackendInitConfig icfg = make_init_config( cache_dir );
        const Status s_init = gpu.init( icfg );
        report_step_error( tag, s_init );
        if ( !s_init.ok() )
        {
            return out;
        }
        const Status s_prof = gpu.apply_variant_c_synapse_profile();
        report_step_error( tag, s_prof );
        if ( !s_prof.ok() )
        {
            return out;
        }
        out.spikes_per_step.reserve( static_cast<std::size_t>( steps ) );
        const biocore::FastStepConfig cfg = make_step_config( 1U );
        Stimulus s {};
        for ( int step = 0; step < steps; ++step )
        {
            fill_stimulus( s, static_cast<uint32_t>( step ) );
            biocore::FastStepMetrics m {};
            const Status st = gpu.step_fused( cfg, s.batch, -1, -1, m );
            if ( !st.ok() )
            {
                report_step_error( tag, st );
                return out;
            }
            out.spikes_per_step.push_back( m.spike_count );
            out.total_spikes += m.spike_count;
            const bool bad = ( m.nan_inf_detected != 0U ) || !( m.ion_drift_max <= kIonDriftLimit );
            out.metric_failures += bad ? 1 : 0;
        }
        out.vm.assign( kCompartments, 0.0 );
        const Status s_vm = gpu.pull_dirty_for_sleep( out.vm.data(), out.vm.size() );
        report_step_error( tag, s_vm );
        const Status s_exp = s_vm.ok() ? gpu.export_parity_state( out.state ) : s_vm;
        if ( s_vm.ok() )
        {
            report_step_error( tag, s_exp );
        }
        out.ok = s_vm.ok() && s_exp.ok();
        return out;
    }

    int run_mali_repeat_det_mode( const std::string& cache_dir, const int steps )
    {
        print_environment();
        std::cout << "[diag mali repeat-determinism] steps=" << steps << '\n';
        int failures = 0;
        const MaliRepeatPassResult pass_a = run_mali_repeat_pass( cache_dir, steps, "repeat_det pass_a" );
        if ( !expect( pass_a.ok, "repeat_det pass_a init/step/export ok", failures ) )
        {
            std::cout << "RESULT: FAIL diag_mali_repeat_det steps=" << steps << " failures=" << failures << '\n';
            return kExitFail;
        }
        const MaliRepeatPassResult pass_b = run_mali_repeat_pass( cache_dir, steps, "repeat_det pass_b" );
        if ( !expect( pass_b.ok, "repeat_det pass_b init/step/export ok", failures ) )
        {
            std::cout << "RESULT: FAIL diag_mali_repeat_det steps=" << steps << " failures=" << failures << '\n';
            return kExitFail;
        }
        const int first_mismatch = find_first_spike_mismatch( pass_a.spikes_per_step, pass_b.spikes_per_step );
        expect( first_mismatch == -1, "repeat_det per-step spike_count exact", failures );
        expect( pass_a.total_spikes > 0U && pass_a.total_spikes == pass_b.total_spikes,
                "repeat_det total spikes > 0 and exact",
                failures );
        expect( pass_a.metric_failures == 0 && pass_b.metric_failures == 0,
                "repeat_det nan_inf == 0 and ion_drift_max <= 1e-9",
                failures );
        failures += static_cast<int>( !compare_double_vec_bitexact( "v_m", pass_a.vm, pass_b.vm ) );
        failures += compare_parity_state_bitexact( pass_a.state, pass_b.state );
        std::cout << "  diag_mali_repeat_det spikes_a=" << pass_a.total_spikes
                  << " spikes_b=" << pass_b.total_spikes
                  << " first_spike_mismatch=" << first_mismatch << '\n';
        std::cout << "RESULT: " << ( failures == 0 ? "PASS" : "FAIL" )
                  << " diag_mali_repeat_det steps=" << steps << " failures=" << failures << '\n';
        return failures == 0 ? kExitOk : kExitFail;
    }

    int run_bench( const std::string& cache_dir )
    {
        print_environment();
        biocore::CpuNeonFp64Backend cpu;
        biocore::MaliOpenCl3Backend gpu;
        const biocore::BioBackendInitConfig icfg = make_init_config( cache_dir );
        const Status sc = cpu.init( icfg );
        const Status sg = gpu.init( icfg );
        print_status( "cpu init", sc );
        print_status( "gpu init", sg );
        biocore::BiocoreParityState rest {};
        const Status sr = sc.ok() ? cpu.export_parity_state( rest ) : sc;
        print_status( "cpu rest-state export", sr );
        if ( !sc.ok() || !sg.ok() || !sr.ok() )
        {
            return kExitFail;
        }
        std::cout << "[parity] " << kNeurons << "N/" << kCompartments << "C/" << kSynapses << "S, " << kParitySteps
                  << " fused steps, fused_k=" << kFusedK << ", dt_ms=" << kDtMs << '\n';
        int failures = run_parity_steps( cpu, gpu );
        std::cout << "[invariant parity] last window telemetry\n";
        failures += check_invariant_healthy( cpu, gpu );
        std::cout << "[full-state parity]\n";
        failures += check_full_state( cpu, gpu, rest );
        std::cout << "[vm parity + round-trip]\n";
        failures += check_vm_parity( cpu, gpu );
        std::cout << "[fail-closed]\n";
        failures += check_fail_closed( cpu, gpu, cache_dir );
        std::cout << "[invariants] inline telemetry: healthy window, injected faults, cpu vs gpu agreement\n";
        failures += run_invariant_ion_cases( cache_dir );
        failures += run_invariant_range_cases( cache_dir );
        failures += run_blowup_sentinel_cases( cache_dir );
        std::cout << "[latency] warm-up >= " << kWarmupMinSteps << " steps and >= " << kWarmupMinMs << " ms, " << kLatencySteps
                  << " fused steps\n";
        failures += run_latency( cpu, gpu );
        failures += run_stage2( cache_dir, gpu );
        failures += run_variant_c_parity_and_stability( cache_dir );
        std::cout << "RESULT: " << ( failures == 0 ? "PASS" : "FAIL" ) << " failures=" << failures << '\n';
        return failures == 0 ? kExitOk : kExitFail;
    }
    enum class BenchCliMode
    {
        Invalid,
        Default,
        DdOracle,
        BlowupCanary,
        Hybrid,
        VariantC,
        VariantCLong,
        DiagMaliRepeatDet
    };

    struct BenchCliOptions
    {
        BenchCliMode mode = BenchCliMode::Invalid;
        std::string cache_dir;
        int long_steps = kVariantCLongDefaultSteps;
    };

    BenchCliMode parse_four_arg_mode( const std::string& flag ) noexcept
    {
        if ( flag == "--verify-dd-oracle" )
        {
            return BenchCliMode::DdOracle;
        }
        if ( flag == "--verify-blowup-canary" )
        {
            return BenchCliMode::BlowupCanary;
        }
        if ( flag == "--hybrid" )
        {
            return BenchCliMode::Hybrid;
        }
        if ( flag == "--verify-variant-c" )
        {
            return BenchCliMode::VariantC;
        }
        if ( flag == "--verify-variant-c-long" )
        {
            return BenchCliMode::VariantCLong;
        }
        if ( flag == "--diag-mali-repeat-det" )
        {
            return BenchCliMode::DiagMaliRepeatDet;
        }
        return BenchCliMode::Invalid;
    }

    BenchCliOptions parse_bench_cli( const std::vector<std::string>& args )
    {
        // Exactly: --cache-dir <dir> [--verify-dd-oracle | --verify-blowup-canary | --hybrid |
        // --verify-variant-c | --verify-variant-c-long [--steps N] | --diag-mali-repeat-det [--steps N]]; else fails closed.
        BenchCliOptions opts {};
        if ( ( args.size() < 3U ) || ( args[1] != "--cache-dir" ) || args[2].empty() )
        {
            return opts;
        }
        opts.cache_dir = args[2];
        if ( args.size() == 3U )
        {
            opts.mode = BenchCliMode::Default;
            return opts;
        }
        if ( args.size() == 4U )
        {
            opts.mode = parse_four_arg_mode( args[3] );
            return opts;
        }
        const BenchCliMode stepped_mode = ( args.size() == 6U ) ? parse_four_arg_mode( args[3] ) : BenchCliMode::Invalid;
        const bool accepts_steps = ( stepped_mode == BenchCliMode::VariantCLong ) ||
                                   ( stepped_mode == BenchCliMode::DiagMaliRepeatDet );
        const bool valid_steps = accepts_steps && ( args[4] == "--steps" ) &&
                                 parse_positive_int_strict( args[5], opts.long_steps ) &&
                                 ( opts.long_steps >= kVariantCLongMinSteps ) &&
                                 ( opts.long_steps <= kVariantCLongMaxSteps );
        if ( valid_steps )
        {
            opts.mode = stepped_mode;
        }
        return opts;
    }

    int dispatch_bench_mode( const BenchCliOptions& opts )
    {
        switch ( opts.mode )
        {
            case BenchCliMode::Default:
                return run_bench( opts.cache_dir );
            case BenchCliMode::DdOracle:
                return run_dd_oracle_mode( opts.cache_dir );
            case BenchCliMode::BlowupCanary:
                return run_blowup_canary_mode( opts.cache_dir );
            case BenchCliMode::Hybrid:
                return run_hybrid_mode( opts.cache_dir );
            case BenchCliMode::VariantC:
                return run_variant_c_mode( opts.cache_dir );
            case BenchCliMode::VariantCLong:
                return run_variant_c_long_mode( opts.cache_dir, opts.long_steps );
            case BenchCliMode::DiagMaliRepeatDet:
                return run_mali_repeat_det_mode( opts.cache_dir, opts.long_steps );
            case BenchCliMode::Invalid:
                break;
        }
        std::cerr << "Usage: biocore_mali_bench --cache-dir <ocl_cache_dir> "
                     "[--verify-dd-oracle|--verify-blowup-canary|--hybrid|--verify-variant-c|"
                     "--verify-variant-c-long [--steps N]|--diag-mali-repeat-det [--steps N]]\n";
        return kExitBadCli;
    }
}  // namespace

int main( int argc, char** argv )
{
    try
    {
        const std::vector<std::string> args( argv, argv + argc );
        const BenchCliOptions opts = parse_bench_cli( args );
        return dispatch_bench_mode( opts );
    }
    catch ( const std::exception& e )
    {
        std::cerr << "biocore_mali_bench: " << e.what() << '\n';
        return kExitFail;
    }
}
