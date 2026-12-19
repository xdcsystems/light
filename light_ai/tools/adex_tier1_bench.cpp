// SPDX-License-Identifier: MIT
// tools/adex_tier1_bench.cpp -- Trainable Tier 1 AdEx Mali-G610 benchmark & verification tool.
// Plain OpenCL 3.0 in-order queue via biocore::AdexTier1Backend.
// Verifies CPU/Mali parity (state + shadow_w + csr_syn_packed), write_gate learning (dw != 0 vs dw == 0),
// fast k-WTA sparsity, saturation latch, and latency/memory budgets.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "biocore/adex_tier1_backend.hpp"
#include "core/status.hpp"

namespace
{
    constexpr int kExitOk = 0;
    constexpr int kExitFail = 1;
    constexpr int kExitBadCli = 2;

    constexpr uint32_t kDefaultNeurons = 15000u;
    constexpr uint32_t kDefaultFanout = 40u;
    constexpr float kDefaultIextPa = 600.0f;
    constexpr uint32_t kParityNeurons = 4096u;
    constexpr std::size_t kParitySteps = 32u;
    constexpr std::size_t kGateCheckSteps = 24u;
    constexpr float kParityVmLimitMv = 1.0e-3f;
    constexpr float kParityWLimitPa = 1.0e-2f;
    constexpr float kParityShadowLimitPa = 1.0e-4f;
    constexpr double kKwtaMaxRatePct = 15.0;
    constexpr std::size_t kSlowPlastPeriod = 40u;
    constexpr std::array<uint32_t, 3> kSweepCounts = { 4096u, 8192u, 15000u };

    using Clock = std::chrono::steady_clock;

    struct CliOptions
    {
        std::string cache_dir = "build/biocore_ocl_cache";
        std::string kernel_path = "kernels/adex_tier1.cl";
        uint32_t n_neurons = kDefaultNeurons;
        float dt_ms = biocore::kAdexDt05Ms;
        std::size_t warmup_steps = 100u;
        std::size_t measure_steps = 1000u;
        bool use_uq64 = false;
        bool run_sweep = false;
        bool help = false;
    };

    struct LatencyStats
    {
        double p50_ms = 0.0;
        double p95_ms = 0.0;
        double p99_ms = 0.0;
        double max_ms = 0.0;
    };

    void print_usage()
    {
        std::cerr << "Usage: adex_tier1_bench [options]\n"
                  << "  --cache-dir <dir>   OpenCL binary cache dir (default: build/biocore_ocl_cache)\n"
                  << "  --kernel <path>     OpenCL kernel path (default: kernels/adex_tier1.cl)\n"
                  << "  --neurons <N>       Tier 1 neuron count (default: 15000)\n"
                  << "  --dt <0.5|1.0>      Tier 1 step dt in ms (default: 0.5; 2.0 rejected)\n"
                  << "  --steps <N>         Measured steps (default: 1000)\n"
                  << "  --warmup <N>        Warmup steps (default: 100)\n"
                  << "  --scatter <mode>    uq32 (default) or uq64\n"
                  << "  --sweep             Also sweep N1 in {4096, 8192, 15000}\n";
    }

    bool parse_u32( const std::string& s, uint32_t& out ) noexcept
    {
        if ( s.empty() )
        {
            return false;
        }
        uint64_t val = 0uLL;
        for ( const char ch : s )
        {
            if ( ( ch < '0' ) || ( ch > '9' ) )
            {
                return false;
            }
            val = ( val * 10uLL ) + static_cast<uint64_t>( ch - '0' );
            if ( val > 0xFFFFFFFFuLL )
            {
                return false;
            }
        }
        out = static_cast<uint32_t>( val );
        return true;
    }

    bool parse_u32_opt( const std::string& arg, const std::string& val, CliOptions& opt ) noexcept
    {
        uint32_t n = 0u;
        if ( !parse_u32( val, n ) )
        {
            return false;
        }
        if ( arg == "--neurons" )
        {
            if ( ( n == 0u ) || ( n > biocore::kAdexMaxNeurons ) )
            {
                return false;
            }
            opt.n_neurons = n;
            return true;
        }
        if ( arg == "--steps" )
        {
            if ( n == 0u )
            {
                return false;
            }
            opt.measure_steps = n;
            return true;
        }
        if ( arg == "--warmup" )
        {
            opt.warmup_steps = n;
            return true;
        }
        return false;
    }

    bool parse_str_opt( const std::string& arg, const std::string& val, CliOptions& opt )
    {
        if ( arg == "--cache-dir" )
        {
            opt.cache_dir = val;
            return true;
        }
        if ( arg == "--kernel" )
        {
            opt.kernel_path = val;
            return true;
        }
        if ( arg == "--dt" )
        {
            if ( val == "0.5" )
            {
                opt.dt_ms = biocore::kAdexDt05Ms;
                return true;
            }
            if ( val == "1.0" )
            {
                opt.dt_ms = biocore::kAdexDt10Ms;
                return true;
            }
            return false;
        }
        if ( arg == "--scatter" )
        {
            if ( val == "uq32" )
            {
                opt.use_uq64 = false;
                return true;
            }
            if ( val == "uq64" )
            {
                opt.use_uq64 = true;
                return true;
            }
            return false;
        }
        return parse_u32_opt( arg, val, opt );
    }

    bool parse_cli( const std::vector<std::string>& args, CliOptions& opt )
    {
        for ( std::size_t i = 1u; i < args.size(); ++i )
        {
            const std::string& arg = args[i];
            if ( ( arg == "--help" ) || ( arg == "-h" ) )
            {
                opt.help = true;
                return true;
            }
            if ( arg == "--sweep" )
            {
                opt.run_sweep = true;
                continue;
            }
            if ( ( i + 1u ) >= args.size() )
            {
                return false;
            }
            ++i;
            if ( !parse_str_opt( arg, args[i], opt ) )
            {
                return false;
            }
        }
        return true;
    }

    LatencyStats compute_stats( std::vector<double> samples )
    {
        LatencyStats st {};
        if ( samples.empty() )
        {
            return st;
        }
        std::sort( samples.begin(), samples.end() );
        const auto pick = [&samples]( const double q ) -> double {
            const std::size_t idx =
                std::min( samples.size() - 1u, static_cast<std::size_t>( q * static_cast<double>( samples.size() ) ) );
            return samples[idx];
        };
        st.p50_ms = pick( 0.50 );
        st.p95_ms = pick( 0.95 );
        st.p99_ms = pick( 0.99 );
        st.max_ms = samples.back();
        return st;
    }

    biocore::AdexTier1Config make_cfg( const CliOptions& opt, const uint32_t n_neurons ) noexcept
    {
        biocore::AdexTier1Config cfg {};
        cfg.n_neurons = n_neurons;
        cfg.dt_ms = opt.dt_ms;
        cfg.lr_da = 4.0f;
        cfg.w_max_pa = biocore::kAdexMaxWeightPa;
        cfg.use_uq64 = opt.use_uq64;
        cfg.kernel_path = opt.kernel_path.c_str();
        cfg.ocl_cache_dir = opt.cache_dir.c_str();
        return cfg;
    }

    biocore::AdexTier1StepConfig make_parity_step_cfg( const std::size_t step_idx ) noexcept
    {
        biocore::AdexTier1StepConfig sc {};
        sc.da_delta = ( ( ( step_idx / 4u ) % 2u ) == 0u ) ? 0.20f : -0.10f;
        sc.write_gate = ( ( step_idx % 5u ) != 2u );
        sc.recall_gate = ( ( step_idx % 6u ) != 1u );
        sc.replay_gate = ( ( step_idx % 5u ) == 2u );
        sc.run_plasticity = ( ( step_idx % 4u ) == 3u );
        sc.force_quantize = ( step_idx == ( kParitySteps - 2u ) );
        return sc;
    }

    bool check_parity_snapshots( const biocore::AdexTier1Topology& topo,
                                 const biocore::AdexTier1StateSnapshot& s_cpu,
                                 const biocore::AdexTier1StateSnapshot& s_gpu,
                                 const std::string& device_name )
    {
        float max_dv = 0.0f;
        float max_dw = 0.0f;
        float max_dsyn = 0.0f;
        for ( std::size_t i = 0u; i < kParityNeurons; ++i )
        {
            max_dv = std::max( max_dv, std::fabs( s_cpu.v[i] - s_gpu.v[i] ) );
            max_dw = std::max( max_dw, std::fabs( s_cpu.w[i] - s_gpu.w[i] ) );
            max_dsyn = std::max( max_dsyn, std::fabs( s_cpu.i_exc[i] - s_gpu.i_exc[i] ) );
            max_dsyn = std::max( max_dsyn, std::fabs( s_cpu.i_inh[i] - s_gpu.i_inh[i] ) );
            max_dsyn = std::max( max_dsyn, std::fabs( s_cpu.post_trace[i] - s_gpu.post_trace[i] ) );
        }
        float max_dshadow = 0.0f;
        float max_delig = 0.0f;
        uint32_t packed_mismatch = 0u;
        uint32_t changed_weights = 0u;
        for ( std::size_t e = 0u; e < s_cpu.shadow_w.size(); ++e )
        {
            max_dshadow = std::max( max_dshadow, std::fabs( s_cpu.shadow_w[e] - s_gpu.shadow_w[e] ) );
            max_delig = std::max( max_delig, std::fabs( s_cpu.e_ij[e] - s_gpu.e_ij[e] ) );
            packed_mismatch += ( s_cpu.csr_syn_packed[e] != s_gpu.csr_syn_packed[e] ) ? 1u : 0u;
            changed_weights += ( s_gpu.shadow_w[e] != topo.shadow_w[e] ) ? 1u : 0u;
        }

        const bool ok = ( max_dv <= kParityVmLimitMv ) && ( max_dw <= kParityWLimitPa ) &&
                        ( max_dsyn <= kParityWLimitPa ) && ( max_dshadow <= kParityShadowLimitPa ) &&
                        ( max_delig <= kParityShadowLimitPa ) && ( packed_mismatch == 0u ) &&
                        ( changed_weights > 0u ) && ( s_gpu.sat_flag == 0u );
        std::cout << ( ok ? "  PASS" : "  FAIL" ) << " CPU<->Mali parity (" << device_name
                  << "): max_dv=" << std::scientific << std::setprecision( 3 ) << max_dv << " mV, max_dw=" << max_dw
                  << " pA, max_dshadow=" << max_dshadow << " pA, changed=" << changed_weights
                  << ", packed_mismatch=" << packed_mismatch << ", sat=" << s_gpu.sat_flag << std::fixed << '\n';
        return ok;
    }

    bool verify_cpu_mali_parity( const CliOptions& opt )
    {
        biocore::AdexTier1Topology topo {};
        if ( !biocore::build_balanced_kwta_topology( kParityNeurons, kDefaultFanout, kDefaultIextPa, topo ) )
        {
            return false;
        }
        const biocore::AdexTier1Config cfg = make_cfg( opt, kParityNeurons );
        biocore::AdexTier1Backend cpu( biocore::AdexBackendKind::CpuFp32 );
        biocore::AdexTier1Backend gpu( biocore::AdexBackendKind::MaliOpenCl3 );
        if ( !cpu.init( cfg, topo ).ok() || !gpu.init( cfg, topo ).ok() )
        {
            std::cerr << "  FAIL parity init\n";
            return false;
        }

        for ( std::size_t s = 0u; s < kParitySteps; ++s )
        {
            const biocore::AdexTier1StepConfig sc = make_parity_step_cfg( s );
            biocore::AdexTier1StepMetrics m_cpu {};
            biocore::AdexTier1StepMetrics m_gpu {};
            if ( !cpu.step( sc, m_cpu ).ok() || !gpu.step( sc, m_gpu ).ok() )
            {
                std::cerr << "  FAIL parity step " << s << '\n';
                return false;
            }
            if ( ( m_cpu.spike_count != m_gpu.spike_count ) || ( m_gpu.sat_flag != 0u ) )
            {
                std::cerr << "  FAIL parity spikes/sat at step " << s << " cpu=" << m_cpu.spike_count
                          << " gpu=" << m_gpu.spike_count << " sat=" << m_gpu.sat_flag << '\n';
                return false;
            }
        }

        biocore::AdexTier1StateSnapshot s_cpu {};
        biocore::AdexTier1StateSnapshot s_gpu {};
        if ( !cpu.read_snapshot( s_cpu ).ok() || !gpu.read_snapshot( s_gpu ).ok() )
        {
            return false;
        }
        return check_parity_snapshots( topo, s_cpu, s_gpu, gpu.device_name() );
    }

    bool verify_learning_gates_and_kwta( const CliOptions& opt )
    {
        biocore::AdexTier1Topology topo {};
        if ( !biocore::build_balanced_kwta_topology( kParityNeurons, kDefaultFanout, kDefaultIextPa, topo ) )
        {
            return false;
        }
        const biocore::AdexTier1Config cfg = make_cfg( opt, kParityNeurons );
        biocore::AdexTier1Backend gpu_write( biocore::AdexBackendKind::MaliOpenCl3 );
        biocore::AdexTier1Backend gpu_nowrite( biocore::AdexBackendKind::MaliOpenCl3 );
        if ( !gpu_write.init( cfg, topo ).ok() || !gpu_nowrite.init( cfg, topo ).ok() )
        {
            return false;
        }

        double rate_sum = 0.0;
        for ( std::size_t s = 0u; s < kGateCheckSteps; ++s )
        {
            biocore::AdexTier1StepConfig sc_w {};
            sc_w.da_delta = 0.25f;
            sc_w.write_gate = true;
            sc_w.run_plasticity = ( ( s % 4u ) == 3u );

            biocore::AdexTier1StepConfig sc_nw {};
            sc_nw.da_delta = 0.25f;
            sc_nw.write_gate = false;
            sc_nw.run_plasticity = ( ( s % 4u ) == 3u );

            biocore::AdexTier1StepMetrics mw {};
            biocore::AdexTier1StepMetrics mnw {};
            if ( !gpu_write.step( sc_w, mw ).ok() || !gpu_nowrite.step( sc_nw, mnw ).ok() )
            {
                return false;
            }
            rate_sum += mw.firing_rate_pct;
            if ( ( mw.sat_flag != 0u ) || ( mnw.sat_flag != 0u ) )
            {
                return false;
            }
        }

        biocore::AdexTier1StateSnapshot sw {};
        biocore::AdexTier1StateSnapshot snw {};
        if ( !gpu_write.read_snapshot( sw ).ok() || !gpu_nowrite.read_snapshot( snw ).ok() )
        {
            return false;
        }

        uint32_t changed_write = 0u;
        uint32_t changed_nowrite = 0u;
        for ( std::size_t e = 0u; e < topo.shadow_w.size(); ++e )
        {
            if ( sw.shadow_w[e] != topo.shadow_w[e] )
            {
                ++changed_write;
            }
            if ( ( snw.shadow_w[e] != topo.shadow_w[e] ) || ( snw.csr_syn_packed[e] != topo.csr_syn_packed[e] ) )
            {
                ++changed_nowrite;
            }
        }
        const double mean_rate = rate_sum / static_cast<double>( kGateCheckSteps );
        const bool ok = ( changed_write > 0u ) && ( changed_nowrite == 0u ) && ( mean_rate > 0.0 ) &&
                        ( mean_rate <= kKwtaMaxRatePct );
        std::cout << ( ok ? "  PASS" : "  FAIL" ) << " Learning gates & k-WTA: changed(write_gate=1)=" << changed_write
                  << ", changed(write_gate=0)=" << changed_nowrite << ", mean_rate=" << std::fixed
                  << std::setprecision( 2 ) << mean_rate << "% (cap " << kKwtaMaxRatePct << "%)\n";
        return ok;
    }

    bool verify_sat_latch( const CliOptions& opt )
    {
        if ( opt.use_uq64 )
        {
            std::cout << "  SKIP sat_flag wrap latch (uq64 mode: 64-bit accumulator headroom)\n";
            return true;
        }
        biocore::AdexTier1Topology topo {};
        const uint32_t n = 256u;
        const uint32_t fanout = 600u;
        topo.n_neurons = n;
        topo.csr_row_ptr.resize( static_cast<std::size_t>( n ) + 1u );
        topo.csr_syn_packed.resize( static_cast<std::size_t>( n ) * fanout );
        topo.shadow_w.assign( topo.csr_syn_packed.size(), biocore::kAdexMaxWeightPa );
        topo.i_ext.assign( n, 20000.0f );
        for ( uint32_t src = 0u; src < n; ++src )
        {
            topo.csr_row_ptr[src] = src * fanout;
            for ( uint32_t k = 0u; k < fanout; ++k )
            {
                const std::size_t edge = ( static_cast<std::size_t>( src ) * fanout ) + k;
                topo.csr_syn_packed[edge] =
                    biocore::pack_adex_synapse( 0u, biocore::kAdexMaxWeightPa, false, biocore::kAdexMaxWeightPa );
            }
        }
        topo.csr_row_ptr[n] = static_cast<uint32_t>( topo.csr_syn_packed.size() );

        biocore::AdexTier1Backend gpu( biocore::AdexBackendKind::MaliOpenCl3 );
        const biocore::AdexTier1Config cfg = make_cfg( opt, n );
        if ( !gpu.init( cfg, topo ).ok() )
        {
            return false;
        }
        const biocore::AdexTier1StepConfig sc {};
        biocore::AdexTier1StepMetrics m {};
        for ( int s = 0; s < 3; ++s )
        {
            if ( !gpu.step( sc, m ).ok() )
            {
                return false;
            }
        }
        const bool ok = ( ( m.sat_flag & 1u ) != 0u );
        std::cout << ( ok ? "  PASS" : "  FAIL" ) << " sat_flag uq32 wrap latch: sat_flag=" << m.sat_flag << '\n';
        return ok;
    }

    bool run_timed_bench( const CliOptions& opt, const uint32_t n_neurons )
    {
        biocore::AdexTier1Topology topo {};
        if ( !biocore::build_balanced_kwta_topology( n_neurons, kDefaultFanout, kDefaultIextPa, topo ) )
        {
            return false;
        }
        biocore::AdexTier1Backend gpu( biocore::AdexBackendKind::MaliOpenCl3 );
        const biocore::AdexTier1Config cfg = make_cfg( opt, n_neurons );
        if ( !gpu.init( cfg, topo ).ok() )
        {
            std::cerr << "  FAIL bench init N=" << n_neurons << '\n';
            return false;
        }

        for ( std::size_t s = 0u; s < opt.warmup_steps; ++s )
        {
            biocore::AdexTier1StepConfig sc {};
            sc.da_delta = 0.05f * static_cast<float>( s % 4u );
            sc.write_gate = true;
            sc.run_plasticity = ( ( s % kSlowPlastPeriod ) == ( kSlowPlastPeriod - 1u ) );
            biocore::AdexTier1StepMetrics m {};
            if ( !gpu.step( sc, m ).ok() )
            {
                return false;
            }
        }

        std::vector<double> samples( opt.measure_steps, 0.0 );
        uint64_t total_spikes = 0uLL;
        uint32_t last_sat = 0u;
        for ( std::size_t s = 0u; s < opt.measure_steps; ++s )
        {
            biocore::AdexTier1StepConfig sc {};
            sc.da_delta = 0.05f * static_cast<float>( s % 4u );
            sc.write_gate = true;
            sc.run_plasticity = ( ( s % kSlowPlastPeriod ) == ( kSlowPlastPeriod - 1u ) );
            biocore::AdexTier1StepMetrics m {};
            const auto t0 = Clock::now();
            if ( !gpu.step( sc, m ).ok() )
            {
                return false;
            }
            samples[s] = std::chrono::duration<double, std::milli>( Clock::now() - t0 ).count();
            total_spikes += m.spike_count;
            last_sat = m.sat_flag;
        }

        const LatencyStats st = compute_stats( samples );
        const double mem_mib = static_cast<double>( gpu.total_device_bytes() ) / ( 1024.0 * 1024.0 );
        const double rate_pct =
            ( 100.0 * static_cast<double>( total_spikes ) ) /
            ( static_cast<double>( opt.measure_steps ) * static_cast<double>( n_neurons ) );
        const bool mem_ok = ( n_neurons > kDefaultNeurons ) || ( gpu.total_device_bytes() <= ( 8u * 1024u * 1024u ) );
        const bool ok = ( last_sat == 0u ) && mem_ok;
        std::cout << ( ok ? "  PASS" : "  FAIL" ) << " N=" << std::setw( 5 ) << n_neurons << " dt=" << std::fixed
                  << std::setprecision( 1 ) << opt.dt_ms << "ms steps=" << opt.measure_steps
                  << " | p50=" << std::setprecision( 3 ) << st.p50_ms << " ms p95=" << st.p95_ms
                  << " ms p99=" << st.p99_ms << " ms max=" << st.max_ms << " ms | rate=" << std::setprecision( 2 )
                  << rate_pct << "% | mem=" << std::setprecision( 3 ) << mem_mib << " MiB | sat=" << last_sat << '\n';
        return ok;
    }
}  // namespace

int main( int argc, char** argv )
{
    CliOptions opt {};
    if ( !parse_cli( std::vector<std::string>( argv, argv + argc ), opt ) )
    {
        print_usage();
        return kExitBadCli;
    }
    if ( opt.help )
    {
        print_usage();
        return kExitOk;
    }

    int failures = 0;
    std::cout << "=== Section 1: Trainable Tier 1 AdEx Parity, Learning Gates & Saturation ===\n";
    if ( !verify_cpu_mali_parity( opt ) )
    {
        ++failures;
    }
    if ( !verify_learning_gates_and_kwta( opt ) )
    {
        ++failures;
    }
    if ( !verify_sat_latch( opt ) )
    {
        ++failures;
    }

    std::cout << "=== Section 2: Tier 1 AdEx Mali-G610 Latency & Memory Budget ===\n";
    if ( opt.run_sweep )
    {
        for ( const uint32_t n1 : kSweepCounts )
        {
            if ( !run_timed_bench( opt, n1 ) )
            {
                ++failures;
            }
        }
    }
    if ( !opt.run_sweep )
    {
        if ( !run_timed_bench( opt, opt.n_neurons ) )
        {
            ++failures;
        }
    }

    std::cout << "RESULT: " << ( ( failures == 0 ) ? "PASS" : "FAIL" ) << " failures=" << failures << '\n';
    return ( failures == 0 ) ? kExitOk : kExitFail;
}
