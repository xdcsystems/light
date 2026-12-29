// SPDX-License-Identifier: MIT
// src/app/modular_cortex_runtime.cpp
// PR-INT-09: Fail-closed preflight, post-init int16_delta/traces (Q1.14 RTN, Q2.13 SR, FP32),
// .bion v16r3 sidecar, and zero-alloc ModularOclStepFn runtime for BioRuntimeStage.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <new>
#include <vector>

#include "app/modular_cortex_runtime.hpp"

namespace light_ai::app
{
    namespace
    {
        inline constexpr double kInt16MinF64 = -32768.0;
        inline constexpr double kInt16MaxF64 = 32767.0;
        inline constexpr double kInvTwoPow53 = 1.0 / 9007199254740992.0;

        uint64_t splitmix64_mix( const uint64_t input ) noexcept
        {
            uint64_t x = input + 0x9E3779B97F4A7C15uLL;
            x = ( x ^ ( x >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
            x = ( x ^ ( x >> 27u ) ) * 0x94D049BB133111EBuLL;
            return x ^ ( x >> 31u );
        }

        int16_t clamp_i32_to_i16( const int32_t value ) noexcept
        {
            const int32_t clamped = std::clamp<int32_t>( value, -32768, 32767 );
            return static_cast<int16_t>( clamped );
        }

        Status build_scaled_profile_a1_registry( const uint32_t scale_divisor,
                                                 biocore::AreaRegistry& out_reg,
                                                 uint32_t& out_fanout,
                                                 uint32_t& out_ec_modules,
                                                 uint32_t& out_ec_fanout ) noexcept
        {
            if ( scale_divisor == 0u )
            {
                return make_status( Errc::Invalid, "modular_cortex: scale_divisor must be >= 1" );
            }
            if ( scale_divisor == 1u )
            {
                out_fanout = biocore::kModularDefaultFanout;
                out_ec_modules = biocore::kEcScaleDefaultModules;
                out_ec_fanout = biocore::kEcScaleDefaultFanout;
                return out_reg.init_profile_a1();
            }
            const auto base_specs = biocore::make_profile_a1_specs();
            std::array<biocore::AreaSpec, biocore::kAreaRegistryCount> scaled = base_specs;
            for ( std::size_t i = 0u; i < biocore::kAreaRegistryCount; ++i )
            {
                const uint32_t raw_n = base_specs[i].n_neurons / scale_divisor;
                const uint32_t aligned_n = std::max<uint32_t>( 16u, ( raw_n / 16u ) * 16u );
                scaled[i].n_neurons = aligned_n;
                scaled[i].n_exc = ( aligned_n * 4u ) / 5u;
                scaled[i].n_inh = aligned_n - scaled[i].n_exc;
                scaled[i].nvme_blocks = ( aligned_n + 599u ) / 600u;
            }
            out_fanout = std::max<uint32_t>( 2u, biocore::kModularDefaultFanout / scale_divisor );
            out_ec_modules = std::max<uint32_t>( 4u, biocore::kEcScaleDefaultModules / scale_divisor );
            out_ec_fanout = std::max<uint32_t>( 2u, biocore::kEcScaleDefaultFanout / scale_divisor );
            return out_reg.init_custom( scaled, out_fanout, out_ec_modules, out_ec_fanout );
        }

        bool compute_plastic_bytes( const ModularCortexRuntimeConfig& cfg,
                                    const uint64_t total_edges,
                                    uint64_t& out_trainable,
                                    uint64_t& out_delta_bytes,
                                    uint64_t& out_trace_bytes ) noexcept
        {
            const uint64_t max_7pct = ( total_edges * static_cast<uint64_t>( kModularMaxTrainablePct ) ) / 100uLL;
            const uint64_t cap = std::min<uint64_t>( max_7pct, kModularMaxTrainableSynapses );
            const uint64_t req = ( cfg.trainable_synapses == 0uLL ) ? cap : cfg.trainable_synapses;
            if ( req > cap )
            {
                return false;
            }
            if ( req > ( std::numeric_limits<uint64_t>::max() / 8uLL ) )
            {
                return false;
            }
            out_trainable = req;
            out_delta_bytes = cfg.enable_int16_delta ? ( req * sizeof( int16_t ) ) : 0uLL;
            switch ( cfg.trace_mode )
            {
                case ModularTraceMode::None:
                    out_trace_bytes = 0uLL;
                    return true;
                case ModularTraceMode::Int16:
                case ModularTraceMode::Int16Q213Sr:
                    out_trace_bytes = req * 2uLL * sizeof( int16_t );
                    return true;
                case ModularTraceMode::Fp32:
                    out_trace_bytes = req * 2uLL * sizeof( float );
                    return true;
            }
            return false;
        }

        biocore::ModularCortexConfig make_engine_config( const biocore::AreaRegistry& reg,
                                                         const uint32_t fanout,
                                                         const uint32_t ec_modules,
                                                         const uint32_t ec_fanout ) noexcept
        {
            biocore::ModularCortexConfig eng_cfg {};
            eng_cfg.num_columns = static_cast<uint32_t>( biocore::kAreaRegistryCount );
            eng_cfg.fanout_per_neuron = fanout;
            eng_cfg.ec_modules = ec_modules;
            eng_cfg.ec_fanout = ec_fanout;
            eng_cfg.use_per_column_formats = true;
            for ( uint32_t c = 0u; c < eng_cfg.num_columns; ++c )
            {
                const biocore::AreaSpec& sp = reg.areas()[c];
                eng_cfg.col_neurons[c] = sp.n_neurons;
                eng_cfg.col_formats[c] = sp.syn_format;
            }
            return eng_cfg;
        }
    }  // namespace

    uint64_t modular_trace_sr_hash( const uint64_t seed, const uint64_t step, const uint64_t idx ) noexcept
    {
        const uint64_t h0 = splitmix64_mix( seed ^ ( step * 0x9E3779B97F4A7C15uLL ) );
        return splitmix64_mix( h0 ^ ( idx + 0xD1B54A32D192ED03uLL ) );
    }

    double modular_trace_sr_unit_u53( const uint64_t seed, const uint64_t step, const uint64_t idx ) noexcept
    {
        const uint64_t bits = modular_trace_sr_hash( seed, step, idx ) >> 11u;
        return static_cast<double>( bits ) * kInvTwoPow53;
    }

    int16_t quantize_trace_q114_rtn( const double value ) noexcept
    {
        if ( std::isnan( value ) )
        {
            return static_cast<int16_t>( 0 );
        }
        const double clamped = std::clamp( value * kModularTraceQ114Scale, -32766.0, 32766.0 );
        const double rounded = std::round( clamped );
        return clamp_i32_to_i16( static_cast<int32_t>( rounded ) );
    }

    double dequantize_trace_q114( const int16_t raw ) noexcept
    {
        return static_cast<double>( raw ) / kModularTraceQ114Scale;
    }

    int16_t quantize_trace_q213_sr( const double value,
                                    const uint64_t seed,
                                    const uint64_t step,
                                    const uint64_t idx ) noexcept
    {
        if ( std::isnan( value ) )
        {
            return static_cast<int16_t>( 0 );
        }
        const double clamped = std::clamp( value * kModularTraceQ213Scale, kInt16MinF64, kInt16MaxF64 );
        const double lo = std::floor( clamped );
        const double frac = clamped - lo;
        const int32_t base_q = static_cast<int32_t>( lo );
        if ( frac <= 0.0 )
        {
            return clamp_i32_to_i16( base_q );
        }
        const double u = modular_trace_sr_unit_u53( seed, step, idx );
        const int32_t bump = ( u < frac ) ? 1 : 0;
        return clamp_i32_to_i16( base_q + bump );
    }

    double dequantize_trace_q213( const int16_t raw ) noexcept
    {
        return static_cast<double>( raw ) / kModularTraceQ213Scale;
    }

    void update_trace_q213_sr( int16_t& slot,
                               const double delta,
                               const uint64_t seed,
                               const uint64_t step,
                               const uint64_t idx ) noexcept
    {
        if ( !std::isfinite( delta ) )
        {
            return;
        }
        const double next_val = dequantize_trace_q213( slot ) + delta;
        slot = quantize_trace_q213_sr( next_val, seed, step, idx );
    }

    Status modular_engine_step_fn( void* const user_ctx,
                                   const biocore::AdexTier1StepConfig& step_cfg,
                                   biocore::AdexTier1StepMetrics& out_metrics ) noexcept
    {
        auto* const eng = static_cast<biocore::ModularCortexEngine*>( user_ctx );
        if ( ( eng == nullptr ) || !eng->is_initialized() )
        {
            return make_status( Errc::Invalid, "modular_engine_step_fn: uninitialized engine" );
        }
        biocore::ModularCortexStepMetrics m {};
        const Status st = eng->step( step_cfg, m );
        if ( !st.ok() )
        {
            return st;
        }
        out_metrics = biocore::AdexTier1StepMetrics {};
        out_metrics.spike_count = m.total_spikes;
        out_metrics.sat_flag = m.sat_flag_or;
        return {};
    }

    Status preflight_modular_cortex_budget_from_snapshot( const ModularCortexRuntimeConfig& cfg,
                                                          const sys::MeminfoSnapshot& mem,
                                                          ModularCortexBudgetReport& out_report ) noexcept
    {
        sys::MeminfoThresholds thr {};
        thr.min_mem_available_kib = sys::kDefaultMinMemAvailableKiB;
        thr.min_cma_free_kib = sys::kDefaultMinCmaFreeKiB;
        thr.require_cma = cfg.require_cma;
        const Status mst = sys::check_meminfo_thresholds( mem, thr );
        if ( !mst.ok() )
        {
            return mst;
        }

        biocore::AreaRegistry reg {};
        uint32_t fanout = 0u;
        uint32_t ec_modules = 0u;
        uint32_t ec_fanout = 0u;
        const Status rst = build_scaled_profile_a1_registry( cfg.scale_divisor, reg, fanout, ec_modules, ec_fanout );
        if ( !rst.ok() )
        {
            return rst;
        }
        const biocore::DerivedAreaBudgets& db = reg.budgets();
        if ( db.cold_budget.total_with_ec_bytes > cfg.max_cortex_bytes )
        {
            return make_status( Errc::NoMemory, "modular_cortex: cortex budget exceeds 890 MiB cap" );
        }

        uint64_t trainable = 0uLL;
        uint64_t delta_b = 0uLL;
        uint64_t trace_b = 0uLL;
        if ( !compute_plastic_bytes( cfg, db.cold_budget.total_edges, trainable, delta_b, trace_b ) )
        {
            return make_status( Errc::Invalid, "modular_cortex: trainable synapses exceed 7% / 21M cap" );
        }
        const uint64_t plastic_b = delta_b + trace_b;
        if ( ( plastic_b > cfg.max_total_bytes ) ||
             ( db.cold_budget.total_with_ec_bytes > ( cfg.max_total_bytes - plastic_b ) ) )
        {
            return make_status( Errc::NoMemory, "modular_cortex: total cortex + deltas + traces exceeds 1000 MiB" );
        }

        ModularCortexBudgetReport rep {};
        rep.total_neurons = db.total_neurons;
        rep.total_edges = db.cold_budget.total_edges;
        rep.trainable_synapses = trainable;
        rep.cortex_with_ec_bytes = db.cold_budget.total_with_ec_bytes;
        rep.delta_int16_bytes = delta_b;
        rep.traces_bytes = trace_b;
        rep.total_with_plastic_bytes = db.cold_budget.total_with_ec_bytes + plastic_b;
        rep.mem_available_bytes = mem.mem_available_kib * 1024uLL;
        rep.cma_free_bytes = mem.cma_free_kib * 1024uLL;
        rep.preflight_ok = true;
        out_report = rep;
        return {};
    }

    Status preflight_modular_cortex_budget( const ModularCortexRuntimeConfig& cfg,
                                            const Log& log,
                                            ModularCortexBudgetReport& out_report ) noexcept
    {
        sys::MeminfoThresholds thr {};
        thr.min_mem_available_kib = sys::kDefaultMinMemAvailableKiB;
        thr.min_cma_free_kib = sys::kDefaultMinCmaFreeKiB;
        thr.require_cma = cfg.require_cma;
        sys::MeminfoSnapshot mem {};
        try
        {
            const Status mst = sys::preflight_meminfo( log, cfg.meminfo_path, thr, &mem );
            if ( !mst.ok() )
            {
                return mst;
            }
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "modular_cortex: preflight meminfo alloc failed" );
        }
        return preflight_modular_cortex_budget_from_snapshot( cfg, mem, out_report );
    }

    void ModularCortexRuntime::release_plastic_buffers() noexcept
    {
        std::vector<int16_t> {}.swap( delta_int16_ );
        std::vector<int16_t> {}.swap( traces_i16_ );
        std::vector<float> {}.swap( traces_f32_ );
    }

    Status ModularCortexRuntime::allocate_post_init_plastic_buffers(
        const ModularCortexRuntimeConfig& cfg ) noexcept
    {
        const uint64_t count = budget_.trainable_synapses;
        release_plastic_buffers();
        try
        {
            if ( cfg.enable_int16_delta && ( count > 0uLL ) )
            {
                delta_int16_.assign( static_cast<std::size_t>( count ), static_cast<int16_t>( 0 ) );
            }
            const std::size_t trace_elems = static_cast<std::size_t>( count ) * 2u;
            const bool is_i16_trace =
                ( cfg.trace_mode == ModularTraceMode::Int16 ) || ( cfg.trace_mode == ModularTraceMode::Int16Q213Sr );
            if ( is_i16_trace && ( trace_elems > 0u ) )
            {
                traces_i16_.assign( trace_elems, static_cast<int16_t>( 0 ) );
            }
            if ( ( cfg.trace_mode == ModularTraceMode::Fp32 ) && ( trace_elems > 0u ) )
            {
                traces_f32_.assign( trace_elems, 0.0f );
            }
        }
        catch ( const std::bad_alloc& )
        {
            release_plastic_buffers();
            return make_status( Errc::NoMemory, "modular_cortex: failed allocating post-init deltas/traces" );
        }
        trace_mode_ = cfg.trace_mode;
        trace_sr_seed_ = cfg.trace_sr_seed;
        trace_update_seq_ = 0uLL;
        return {};
    }

    Status ModularCortexRuntime::init_sidecar_if_configured( const ModularCortexRuntimeConfig& cfg,
                                                             ModularCortexBudgetReport& rep ) noexcept
    {
        if ( cfg.sidecar_dir.empty() )
        {
            return {};
        }
        biocore::BionSidecarStoreConfig scfg {};
        try
        {
            scfg.nvme_sidecar_dir = cfg.sidecar_dir;
            scfg.emmc_backup_dir = cfg.emmc_backup_dir;
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "modular_cortex: OOM copying sidecar paths" );
        }
        const Status sc_st = sidecar_store_.init( scfg );
        if ( !sc_st.ok() )
        {
            return sc_st;
        }
        sidecar_ready_ = true;
        rep.sidecar_active = true;
        return {};
    }

    Status ModularCortexRuntime::init( const ModularCortexRuntimeConfig& cfg,
                                       biocore::CpuNeonFp64Backend& t0_backend,
                                       const Log& log ) noexcept
    {
        if ( cfg.use_opencl )
        {
            return make_status( Errc::Invalid,
                                "modular_cortex: use_opencl requires init_opencl with MaliOpenCl3Backend" );
        }
        ModularCortexBudgetReport rep {};
        const Status pre_st = preflight_modular_cortex_budget( cfg, log, rep );
        if ( !pre_st.ok() )
        {
            return pre_st;
        }
        reset();
        uint32_t fanout = 0u;
        uint32_t ec_modules = 0u;
        uint32_t ec_fanout = 0u;
        const Status reg_st =
            build_scaled_profile_a1_registry( cfg.scale_divisor, registry_, fanout, ec_modules, ec_fanout );
        if ( !reg_st.ok() )
        {
            return reg_st;
        }
        const biocore::ModularCortexConfig eng_cfg = make_engine_config( registry_, fanout, ec_modules, ec_fanout );
        std::vector<biocore::AdexTier1Topology> topos;
        std::vector<uint32_t> ec_row_ptr;
        const std::vector<uint64_t> ec_entries {};
        try
        {
            topos.resize( eng_cfg.num_columns );
            for ( uint32_t c = 0u; c < eng_cfg.num_columns; ++c )
            {
                if ( !biocore::build_balanced_kwta_topology( eng_cfg.col_neurons[c], fanout, 0.0f, topos[c] ) )
                {
                    return make_status( Errc::NoMemory, "modular_cortex: failed building column topology" );
                }
            }
            ec_row_ptr.assign( static_cast<std::size_t>( rep.total_neurons ) + 1u, 0u );
        }
        catch ( const std::bad_alloc& )
        {
            return make_status( Errc::NoMemory, "modular_cortex: OOM preparing cortex topologies" );
        }
        biocore::RuntimeMemorySnapshot mem_snap {};
        mem_snap.mem_available_bytes = rep.mem_available_bytes;
        mem_snap.cma_free_bytes = rep.cma_free_bytes;
        const Status eng_st = engine_.init( eng_cfg, topos, ec_row_ptr, ec_entries, &mem_snap );
        topos.clear();
        topos.shrink_to_fit();
        if ( !eng_st.ok() )
        {
            reset();
            return eng_st;
        }
        const biocore::HybridBridgeConfig hcfg {};
        const Status br_st = bridge_.init_cpu_modular( hcfg, t0_backend, engine_, registry_ );
        if ( !br_st.ok() )
        {
            reset();
            return br_st;
        }
        const Status sc_st = init_sidecar_if_configured( cfg, rep );
        if ( !sc_st.ok() )
        {
            reset();
            return sc_st;
        }
        // Allocate int16_delta and training traces strictly AFTER cortex initialization.
        budget_ = rep;
        const Status pl_st = allocate_post_init_plastic_buffers( cfg );
        if ( !pl_st.ok() )
        {
            reset();
            return pl_st;
        }
        ready_ = true;
        return {};
    }

#if defined(BIOCORE_ENABLE_OPENCL) && (BIOCORE_ENABLE_OPENCL != 0)
    Status ModularCortexRuntime::init_opencl( const ModularCortexRuntimeConfig& cfg,
                                              biocore::MaliOpenCl3Backend& t0_ocl,
                                              const biocore::ModularOclSlabBuffers& slab,
                                              const Log& log ) noexcept
    {
        if ( !cfg.use_opencl )
        {
            return make_status( Errc::Invalid,
                                "modular_cortex: init_opencl requires cfg.use_opencl = true" );
        }
        if ( slab.step_fn == nullptr )
        {
            return make_status( Errc::Invalid,
                                "modular_cortex: init_opencl requires non-null slab.step_fn" );
        }
        ModularCortexBudgetReport rep {};
        const Status pre_st = preflight_modular_cortex_budget( cfg, log, rep );
        if ( !pre_st.ok() )
        {
            return pre_st;
        }
        reset();
        uint32_t fanout = 0u;
        uint32_t ec_modules = 0u;
        uint32_t ec_fanout = 0u;
        const Status reg_st =
            build_scaled_profile_a1_registry( cfg.scale_divisor, registry_, fanout, ec_modules, ec_fanout );
        if ( !reg_st.ok() )
        {
            return reg_st;
        }
        const biocore::HybridBridgeConfig hcfg {};
        const Status br_st = bridge_.init_mali_modular( hcfg, t0_ocl, slab, registry_ );
        if ( !br_st.ok() )
        {
            reset();
            return br_st;
        }
        ocl_step_fn_ = slab.step_fn;
        ocl_step_ctx_ = slab.step_user_ctx;
        rep.opencl_active = true;
        const Status sc_st = init_sidecar_if_configured( cfg, rep );
        if ( !sc_st.ok() )
        {
            reset();
            return sc_st;
        }
        budget_ = rep;
        const Status pl_st = allocate_post_init_plastic_buffers( cfg );
        if ( !pl_st.ok() )
        {
            reset();
            return pl_st;
        }
        ready_ = true;
        return {};
    }
#endif

    Status ModularCortexRuntime::step_noalloc( const biocore::AdexTier1StepConfig& step_cfg,
                                               biocore::AdexTier1StepMetrics& out_metrics ) noexcept
    {
        if ( !ready_ || faulted_ )
        {
            return make_status( Errc::Absent, "modular_cortex: runtime not ready or faulted" );
        }
        biocore::AdexTier1StepMetrics local_metrics {};
        Status st {};
        if ( budget_.opencl_active )
        {
            if ( ocl_step_fn_ == nullptr )
            {
                faulted_ = true;
                return make_status( Errc::Invalid, "modular_cortex: OpenCL step callback unavailable" );
            }
            st = ocl_step_fn_( ocl_step_ctx_, step_cfg, local_metrics );
        }
        if ( !budget_.opencl_active )
        {
            st = modular_engine_step_fn( &engine_, step_cfg, local_metrics );
        }
        if ( !st.ok() )
        {
            faulted_ = true;
            return st;
        }
        if ( local_metrics.sat_flag != 0u )
        {
            faulted_ = true;
            return make_status( Errc::Failed, "modular_cortex: sat_flag != 0 (fail-closed)" );
        }
        out_metrics = local_metrics;
        ++step_count_;
        return {};
    }

    Status ModularCortexRuntime::update_trace_noalloc( const std::size_t idx, const double delta ) noexcept
    {
        if ( !ready_ || faulted_ )
        {
            return make_status( Errc::Absent, "modular_cortex: runtime not ready or faulted" );
        }
        if ( !std::isfinite( delta ) )
        {
            return make_status( Errc::Invalid, "modular_cortex: non-finite trace delta" );
        }
        switch ( trace_mode_ )
        {
            case ModularTraceMode::None:
                return make_status( Errc::Invalid, "modular_cortex: traces disabled" );
            case ModularTraceMode::Int16:
            {
                if ( idx >= traces_i16_.size() )
                {
                    return make_status( Errc::Invalid, "modular_cortex: trace index out of range" );
                }
                const double next_val = dequantize_trace_q114( traces_i16_[idx] ) + delta;
                traces_i16_[idx] = quantize_trace_q114_rtn( next_val );
                ++trace_update_seq_;
                return {};
            }
            case ModularTraceMode::Int16Q213Sr:
            {
                if ( idx >= traces_i16_.size() )
                {
                    return make_status( Errc::Invalid, "modular_cortex: trace index out of range" );
                }
                const uint64_t sr_step = splitmix64_mix( step_count_ ^ ( trace_update_seq_ * 0xD1B54A32D192ED03uLL ) );
                update_trace_q213_sr(
                    traces_i16_[idx], delta, trace_sr_seed_, sr_step, static_cast<uint64_t>( idx ) );
                ++trace_update_seq_;
                return {};
            }
            case ModularTraceMode::Fp32:
            {
                if ( idx >= traces_f32_.size() )
                {
                    return make_status( Errc::Invalid, "modular_cortex: trace index out of range" );
                }
                const double next_val = static_cast<double>( traces_f32_[idx] ) + delta;
                const double max_f32 = static_cast<double>( std::numeric_limits<float>::max() );
                traces_f32_[idx] = static_cast<float>( std::clamp( next_val, -max_f32, max_f32 ) );
                ++trace_update_seq_;
                return {};
            }
        }
        return make_status( Errc::Invalid, "modular_cortex: unknown trace mode" );
    }

    double ModularCortexRuntime::read_trace_noalloc( const std::size_t idx ) const noexcept
    {
        switch ( trace_mode_ )
        {
            case ModularTraceMode::None:
                return 0.0;
            case ModularTraceMode::Int16:
                return ( idx < traces_i16_.size() ) ? dequantize_trace_q114( traces_i16_[idx] ) : 0.0;
            case ModularTraceMode::Int16Q213Sr:
                return ( idx < traces_i16_.size() ) ? dequantize_trace_q213( traces_i16_[idx] ) : 0.0;
            case ModularTraceMode::Fp32:
                return ( idx < traces_f32_.size() ) ? static_cast<double>( traces_f32_[idx] ) : 0.0;
        }
        return 0.0;
    }

    std::size_t ModularCortexRuntime::trace_count() const noexcept
    {
        switch ( trace_mode_ )
        {
            case ModularTraceMode::None:
                return 0u;
            case ModularTraceMode::Int16:
            case ModularTraceMode::Int16Q213Sr:
                return traces_i16_.size();
            case ModularTraceMode::Fp32:
                return traces_f32_.size();
        }
        return 0u;
    }

    void ModularCortexRuntime::reset() noexcept
    {
        ready_ = false;
        faulted_ = false;
        sidecar_ready_ = false;
        trace_mode_ = ModularTraceMode::None;
        trace_sr_seed_ = kModularTraceDefaultSrSeed;
        step_count_ = 0uLL;
        trace_update_seq_ = 0uLL;
        ocl_step_fn_ = nullptr;
        ocl_step_ctx_ = nullptr;
        budget_ = ModularCortexBudgetReport {};
        bridge_.reset();
        engine_.reset();
        release_plastic_buffers();
    }
}  // namespace light_ai::app
