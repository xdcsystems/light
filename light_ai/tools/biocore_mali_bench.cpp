// SPDX-License-Identifier: MIT
// tools/biocore_mali_bench.cpp -- PR-3A.4 CPU/Mali parity, fail-closed probes and fused-step latency bench.
// Usage: taskset -c 4-7 ./build/biocore_mali_bench --cache-dir <ocl_cache_dir>
//   The cache dir holds the offline *.cl30.bin binaries written by ocl_precompile. Exit 0 = every hard assert held.

#include <sched.h>
#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "biocore/bio_backend.hpp"
#include "core/status.hpp"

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
    constexpr double kNeuromodLimit = 1.0e-12;
    constexpr double kP50LimitMs = 0.70;  // Option (B): k=10 ticks/step on Mali-G610 MC4
    constexpr double kP99LimitMs = 1.00;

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
        for ( std::size_t i = 0U; i < vc.size(); ++i )
        {
            const double d = std::fabs( vc[i] - vg[i] );
            max_abs = max_nan( max_abs, d );
            sum_sq += d * d;
        }
        const double rms = std::sqrt( sum_sq / static_cast<double>( vc.size() ) );
        std::cout << std::setprecision( 3 ) << std::scientific << "  vm max_abs_diff=" << max_abs << " mV rms=" << rms << " mV\n"
                  << std::defaultfloat;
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

    double nearest_rank( const Samples& sorted, const double p ) noexcept
    {
        const auto rank = static_cast<std::size_t>( std::ceil( p * static_cast<double>( sorted.size() ) ) );
        return sorted[std::min( sorted.size(), std::max<std::size_t>( rank, 1U ) ) - 1U];
    }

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
        const std::array<const char*, 9> names { "w_curr", "w_late",   "e_ij",   "pre_trace", "post_trace",
                                                 "firing_rate_ema", "gate_m", "gate_h", "gate_n" };
        const std::array<double, 9> diffs { max_mixed_diff( c.w_curr, g.w_curr ),
                                            max_mixed_diff( c.w_late, g.w_late ),
                                            max_mixed_diff( c.e_ij, g.e_ij ),
                                            max_mixed_diff( c.pre_trace, g.pre_trace ),
                                            max_mixed_diff( c.post_trace, g.post_trace ),
                                            max_mixed_diff( c.firing_rate_ema, g.firing_rate_ema ),
                                            max_mixed_diff( c.gate_m, g.gate_m ),
                                            max_mixed_diff( c.gate_h, g.gate_h ),
                                            max_mixed_diff( c.gate_n, g.gate_n ) };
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
        std::cout << "[full-state parity]\n";
        failures += check_full_state( cpu, gpu, rest );
        std::cout << "[vm parity + round-trip]\n";
        failures += check_vm_parity( cpu, gpu );
        std::cout << "[fail-closed]\n";
        failures += check_fail_closed( cpu, gpu, cache_dir );
        std::cout << "[latency] warm-up >= " << kWarmupMinSteps << " steps and >= " << kWarmupMinMs << " ms, " << kLatencySteps
                  << " fused steps\n";
        failures += run_latency( cpu, gpu );
        std::cout << "RESULT: " << ( failures == 0 ? "PASS" : "FAIL" ) << " failures=" << failures << '\n';
        return failures == 0 ? kExitOk : kExitFail;
    }
}  // namespace

int main( int argc, char** argv )
{
    try
    {
        const std::vector<std::string> args( argv, argv + argc );
        const bool shape_ok = args.size() == 3U;
        const std::string flag = shape_ok ? args[1] : std::string();
        const std::string cache_dir = shape_ok ? args[2] : std::string();
        if ( flag != "--cache-dir" || cache_dir.empty() )
        {
            std::cerr << "Usage: biocore_mali_bench --cache-dir <ocl_cache_dir>\n";
            return kExitBadCli;
        }
        return run_bench( cache_dir );
    }
    catch ( const std::exception& e )
    {
        std::cerr << "biocore_mali_bench: " << e.what() << '\n';
        return kExitFail;
    }
}
