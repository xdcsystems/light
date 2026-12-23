// SPDX-License-Identifier: MIT
// kernels/adex_tier1.cl -- Trainable Tier 1 AdEx OpenCL 3.0 kernels for Mali-G610.
// Deterministic FP32 ODE (FP_CONTRACT OFF), fast k-WTA inhibition (tau_inh = 2.5 ms),
// event-driven sparse CSR scatter (uq32/uq64), and dedicated 3-factor DA plasticity +
// deterministic shadow-weight quantization strictly outside adex_tier1_scatter.

#pragma OPENCL FP_CONTRACT OFF

#ifdef ADEX_USE_UQ64
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
typedef ulong adex_acc_t;
#define ADEX_ACC_MAX 0xFFFFFFFFFFFFFFFFUL
#else
typedef uint adex_acc_t;
#define ADEX_ACC_MAX 0xFFFFFFFFU
#endif

// Biophysical cortical RS AdEx constants (Brette & Gerstner 2005).
// Supported dt_ms values: 0.5f or 1.0f (host rejects 2.0f and all other values).
#define ADEX_INV_CM         ( 1.0f / 200.0f )
#define ADEX_GL             10.0f
#define ADEX_EL_MV          ( -70.0f )
#define ADEX_VT_MV          ( -50.0f )
#define ADEX_DELTA_T_MV     2.0f
#define ADEX_INV_DELTA_T    0.5f
#define ADEX_A_NS           2.0f
#define ADEX_INV_TAU_W      ( 1.0f / 120.0f )
#define ADEX_B_PA           60.0f
#define ADEX_V_RESET_MV     ( -58.0f )
#define ADEX_V_PEAK_MV      20.0f
#define ADEX_V_MIN_MV       ( -120.0f )
#define ADEX_EXP_LO         ( -20.0f )
#define ADEX_EXP_HI         10.0f
// Fixed-point synaptic weight scale: 128 units per pA (1/128 pA resolution; 15-bit packed weight <= 255.9921875 pA).
#define ADEX_Q_SCALE        128.0f
#define ADEX_INV_Q_SCALE    ( 1.0f / 128.0f )
#define ADEX_WQ_MAX_F       32767.0f
// Tonic DA modulation gain (pA per unit da_delta) and G5-aligned clamp |da_delta| <= 0.25.
#define ADEX_DA_GAIN_PA     20.0f
#define ADEX_DA_CLAMP       0.25f
#define ADEX_TRACE_MAX      8.0f
#define ADEX_ELIG_MAX       4.0f
#define ADEX_PRE_BASE_ELIG  0.25f
#define ADEX_REPLAY_EXT_K   0.25f

// Plasticity/operating gate bitmask (gates_mask).
#define ADEX_GATE_WRITE     1U
#define ADEX_GATE_RECALL    2U  // Gates recurrent synaptic scatter (host skips adex_tier1_scatter when clear).
#define ADEX_GATE_REPLAY    4U

// Packed 32-bit CSR synapse layout:
//   bits [15:0]  = dst neuron index (0..65535)
//   bits [30:16] = quantized unsigned weight w_q (0..32767)
//   bit  [31]    = sign (0 = excitatory, 1 = inhibitory)
#define ADEX_SYN_DST_MASK   0xFFFFU
#define ADEX_SYN_WQ_SHIFT   16U
#define ADEX_SYN_WQ_MASK    0x7FFFU
#define ADEX_SYN_INH_SHIFT  31U

// Kernel 0 (1 arg; gws=1, lws=1): reset per-step spike counter before adex_tier1_step.
// Preserves sticky sat_flag[0] until host inspects or resets state.
__kernel void adex_zero_spike_count( __global uint* spike_count )
{
    if ( get_global_id( 0 ) == 0U )
    {
        spike_count[0] = 0U;
    }
}

// Kernel 1 (18 args; gws=N1_padded, lws=64): advance AdEx state by dt_ms in {0.5, 1.0},
// consume and zero synaptic accumulators, update post_trace, and emit spike_list.
__kernel void adex_tier1_step(
    __global float* v_arr,
    __global float* w_arr,
    __global float* i_exc_arr,
    __global float* i_inh_arr,
    __global const float* i_ext_arr,
    __global adex_acc_t* i_exc_q,
    __global adex_acc_t* i_inh_q,
    __global float* post_trace,
    __global const float* da_delta_buf,
    __global uint* spike_list,
    __global uint* spike_count,
    __global uint* sat_flag,
    const float dt_ms,
    const float decay_exc,
    const float decay_inh,
    const float decay_post,
    const uint gates_mask,
    const uint n_neurons )
{
    const uint idx = (uint)get_global_id( 0 );
    if ( idx >= n_neurons )
    {
        return;
    }

    const adex_acc_t q_exc = i_exc_q[idx];
    const adex_acc_t q_inh = i_inh_q[idx];
    i_exc_q[idx] = (adex_acc_t)0U;
    i_inh_q[idx] = (adex_acc_t)0U;

    float i_exc = ( i_exc_arr[idx] * decay_exc ) + ( (float)q_exc * ADEX_INV_Q_SCALE );
    float i_inh = ( i_inh_arr[idx] * decay_inh ) + ( (float)q_inh * ADEX_INV_Q_SCALE );

    const float da_raw = da_delta_buf[0];
    const float da_clamped = isfinite( da_raw ) ? clamp( da_raw, -ADEX_DA_CLAMP, ADEX_DA_CLAMP ) : 0.0f;
    const float ext_scale = ( ( gates_mask & ADEX_GATE_REPLAY ) != 0U ) ? ADEX_REPLAY_EXT_K : 1.0f;
    const float i_ext_raw = i_ext_arr[idx];
    const float i_ext_safe = isfinite( i_ext_raw ) ? ( i_ext_raw * ext_scale ) : 0.0f;
    const float i_total = i_ext_safe + ( da_clamped * ADEX_DA_GAIN_PA ) + i_exc - i_inh;

    float v = v_arr[idx];
    float w = w_arr[idx];

    const float exp_arg = clamp( ( v - ADEX_VT_MV ) * ADEX_INV_DELTA_T, ADEX_EXP_LO, ADEX_EXP_HI );
    const float i_exp = ADEX_GL * ADEX_DELTA_T_MV * exp( exp_arg );
    const float dv = ( ( -ADEX_GL * ( v - ADEX_EL_MV ) ) + i_exp - w + i_total ) * ADEX_INV_CM;
    const float dw = ( ( ADEX_A_NS * ( v - ADEX_EL_MV ) ) - w ) * ADEX_INV_TAU_W;

    v = v + ( dt_ms * dv );
    w = w + ( dt_ms * dw );

    if ( !isfinite( v ) || !isfinite( w ) )
    {
        atomic_or( &sat_flag[0], 2U );
        v = ADEX_EL_MV;
        w = 0.0f;
        if ( !isfinite( i_exc ) )
        {
            i_exc = 0.0f;
        }
        if ( !isfinite( i_inh ) )
        {
            i_inh = 0.0f;
        }
    }

    uint spiked = 0U;
    if ( v >= ADEX_V_PEAK_MV )
    {
        v = ADEX_V_RESET_MV;
        w = w + ADEX_B_PA;
        spiked = 1U;
        const uint slot = atomic_inc( &spike_count[0] );
        if ( slot < n_neurons )
        {
            spike_list[slot] = idx;
        }
    }
    if ( v < ADEX_V_MIN_MV )
    {
        v = ADEX_V_MIN_MV;
    }

    const float pt_prev = post_trace[idx];
    const float pt_base = isfinite( pt_prev ) ? ( pt_prev * decay_post ) : 0.0f;
    post_trace[idx] = clamp( pt_base + ( ( spiked != 0U ) ? 1.0f : 0.0f ), 0.0f, ADEX_TRACE_MAX );

    v_arr[idx] = v;
    w_arr[idx] = w;
    i_exc_arr[idx] = i_exc;
    i_inh_arr[idx] = i_inh;
}

// Kernel 2 (8 args; gws = scatter_wgs * 64, lws = 64): pure read-only sparse CSR scatter.
// Strictly performs zero plasticity updates and zero weight quantization.
__kernel void adex_tier1_scatter(
    __global const uint* spike_list,
    __global const uint* spike_count,
    __global const uint* csr_row_ptr,
    __global const uint* csr_syn_packed,
    __global adex_acc_t* i_exc_q,
    __global adex_acc_t* i_inh_q,
    __global uint* sat_flag,
    const uint n_neurons )
{
    const uint raw_spikes = spike_count[0];
    const uint n_spikes = ( raw_spikes < n_neurons ) ? raw_spikes : n_neurons;
    const uint wg_id = (uint)get_group_id( 0 );
    const uint num_wgs = (uint)get_num_groups( 0 );
    const uint lid = (uint)get_local_id( 0 );
    const uint lsz = (uint)get_local_size( 0 );

    for ( uint s = wg_id; s < n_spikes; s += num_wgs )
    {
        const uint src = spike_list[s];
        if ( src >= n_neurons )
        {
            continue;
        }
        const uint row_begin = csr_row_ptr[src];
        const uint row_end = csr_row_ptr[src + 1U];
        for ( uint edge = row_begin + lid; edge < row_end; edge += lsz )
        {
            const uint packed = csr_syn_packed[edge];
            const uint dst = packed & ADEX_SYN_DST_MASK;
            const uint w_q = ( packed >> ADEX_SYN_WQ_SHIFT ) & ADEX_SYN_WQ_MASK;
            const uint is_inh = ( packed >> ADEX_SYN_INH_SHIFT ) & 1U;
            if ( ( dst >= n_neurons ) || ( w_q == 0U ) )
            {
                continue;
            }
            if ( is_inh != 0U )
            {
#ifdef ADEX_USE_UQ64
                const ulong old_v = atom_add( &i_inh_q[dst], (ulong)w_q );
                if ( old_v > ( ADEX_ACC_MAX - (ulong)w_q ) )
                {
                    atomic_or( &sat_flag[0], 1U );
                }
#else
                const uint old_v = atomic_add( &i_inh_q[dst], w_q );
                if ( old_v > ( ADEX_ACC_MAX - w_q ) )
                {
                    atomic_or( &sat_flag[0], 1U );
                }
#endif
            }
            else
            {
#ifdef ADEX_USE_UQ64
                const ulong old_v = atom_add( &i_exc_q[dst], (ulong)w_q );
                if ( old_v > ( ADEX_ACC_MAX - (ulong)w_q ) )
                {
                    atomic_or( &sat_flag[0], 1U );
                }
#else
                const uint old_v = atomic_add( &i_exc_q[dst], w_q );
                if ( old_v > ( ADEX_ACC_MAX - w_q ) )
                {
                    atomic_or( &sat_flag[0], 1U );
                }
#endif
            }
        }
    }
}

// Kernel 3 (8 args; gws = trace_wgs * 64, lws = 64): event-driven pre-post eligibility tag update.
// Touches only outgoing excitatory edges of spiking neurons when write_gate or replay_gate is active.
__kernel void adex_tier1_trace_update(
    __global const uint* spike_list,
    __global const uint* spike_count,
    __global const uint* csr_row_ptr,
    __global const uint* csr_syn_packed,
    __global const float* post_trace,
    __global float* e_ij,
    const uint gates_mask,
    const uint n_neurons )
{
    if ( ( gates_mask & ( ADEX_GATE_WRITE | ADEX_GATE_REPLAY ) ) == 0U )
    {
        return;
    }
    const uint raw_spikes = spike_count[0];
    const uint n_spikes = ( raw_spikes < n_neurons ) ? raw_spikes : n_neurons;
    const uint wg_id = (uint)get_group_id( 0 );
    const uint num_wgs = (uint)get_num_groups( 0 );
    const uint lid = (uint)get_local_id( 0 );
    const uint lsz = (uint)get_local_size( 0 );

    for ( uint s = wg_id; s < n_spikes; s += num_wgs )
    {
        const uint src = spike_list[s];
        if ( src >= n_neurons )
        {
            continue;
        }
        const uint row_begin = csr_row_ptr[src];
        const uint row_end = csr_row_ptr[src + 1U];
        for ( uint edge = row_begin + lid; edge < row_end; edge += lsz )
        {
            const uint packed = csr_syn_packed[edge];
            const uint dst = packed & ADEX_SYN_DST_MASK;
            const uint is_inh = ( packed >> ADEX_SYN_INH_SHIFT ) & 1U;
            if ( ( is_inh != 0U ) || ( dst >= n_neurons ) )
            {
                continue;
            }
            const float pt = post_trace[dst];
            const float inc = ADEX_PRE_BASE_ELIG + ( isfinite( pt ) ? pt : 0.0f );
            const float prev_e = e_ij[edge];
            const float base_e = isfinite( prev_e ) ? prev_e : 0.0f;
            e_ij[edge] = clamp( base_e + inc, 0.0f, ADEX_ELIG_MAX );
        }
    }
}

// Kernel 4 (12 args; gws = n_edges_padded, lws = 64): dedicated 3-factor DA plasticity (decay_e applied per call) and
// strictly deterministic round-half-up shadow_w_fp32 -> csr_syn_packed quantization.
// Runs strictly outside adex_tier1_scatter; zero stochastic rounding (runtime_stochastic_enabled == 0).
__kernel void adex_tier1_plasticity_quantize(
    __global float* e_ij,
    __global float* shadow_w,
    __global uint* csr_syn_packed,
    __global const float* da_delta_buf,
    __global uint* sat_flag,
    const float decay_e,
    const float lr_da,
    const float w_max_pa,
    const uint gates_mask,
    const uint n_edges,
    const uint n_neurons,
    const uint force_quantize )
{
    const uint edge = (uint)get_global_id( 0 );
    if ( edge >= n_edges )
    {
        return;
    }

    const uint packed = csr_syn_packed[edge];
    const uint dst = packed & ADEX_SYN_DST_MASK;
    const uint is_inh = ( packed >> ADEX_SYN_INH_SHIFT ) & 1U;
    if ( ( is_inh != 0U ) || ( dst >= n_neurons ) )
    {
        return;
    }

    const float raw_e = e_ij[edge];
    float e = isfinite( raw_e ) ? ( raw_e * decay_e ) : 0.0f;

    const float da_raw = da_delta_buf[0];
    const float da = isfinite( da_raw ) ? clamp( da_raw, -ADEX_DA_CLAMP, ADEX_DA_CLAMP ) : 0.0f;
    const uint write_active = ( ( gates_mask & ADEX_GATE_WRITE ) != 0U ) ? 1U : 0U;

    uint need_quantize = ( force_quantize != 0U ) ? 1U : 0U;
    float w = shadow_w[edge];
    if ( !isfinite( w ) )
    {
        atomic_or( &sat_flag[0], 2U );
        w = 0.0f;
        shadow_w[edge] = 0.0f;
        need_quantize = 1U;
    }

    if ( ( write_active != 0U ) && ( da != 0.0f ) && ( e > 0.0f ) )
    {
        w = clamp( w + ( lr_da * da * e ), 0.0f, w_max_pa );
        e = 0.0f;
        if ( !isfinite( w ) )
        {
            atomic_or( &sat_flag[0], 2U );
            w = 0.0f;
        }
        shadow_w[edge] = w;
        need_quantize = 1U;
    }

    if ( need_quantize != 0U )
    {
        const float w_clamped = clamp( w, 0.0f, w_max_pa );
        const uint w_q = (uint)clamp( floor( ( w_clamped * ADEX_Q_SCALE ) + 0.5f ), 0.0f, ADEX_WQ_MAX_F );
        csr_syn_packed[edge] = dst | ( w_q << ADEX_SYN_WQ_SHIFT );
    }

    e_ij[edge] = isfinite( e ) ? e : 0.0f;
}

// Tier 0 <-> Tier 1 fixed-mapping bridge constants (256N Tier 0 <-> 4K..15K Tier 1 without re-partitioning 256N;
// 48N Basal Ganglia cognitive/gating slice [208, 256) is strictly excluded from Tier 1 coupling).
#define ADEX_BRIDGE_T0_CORTICAL   208U
#define ADEX_BRIDGE_T0_RING_TILES 24U

// Kernel 5 (8 args; gws=N1_padded, lws=64): zero-copy Tier 0 delay-ring -> Tier 1 i_exc_q bridge.
// Each work-item idx owns t1_i_exc_q[idx] exclusively (zero atomics, deterministic saturating accumulate).
__kernel void adex_bridge_t0_to_t1(
    __global const ushort* t0_d_ring,
    __global adex_acc_t* t1_i_exc_q,
    __global uint* t1_sat_flag,
    const uint base_cursor,
    const uint tick_count,
    const uint ring_depth,
    const uint gain_q,
    const uint n_t1 )
{
    const uint idx = (uint)get_global_id( 0 );
    if ( ( idx >= n_t1 ) || ( ring_depth == 0U ) || ( gain_q == 0U ) || ( tick_count == 0U ) )
    {
        return;
    }

    const uint t0_n = idx % ADEX_BRIDGE_T0_CORTICAL;
    const uint tile = t0_n >> 4U;
    const uint bit = t0_n & 15U;
    const uint ring_mask = ring_depth - 1U;

    uint spk_sum = 0U;
    for ( uint t = 0U; t < tick_count; ++t )
    {
        const uint slot = ( base_cursor + t ) & ring_mask;
        const uint word = (uint)t0_d_ring[( slot * ADEX_BRIDGE_T0_RING_TILES ) + tile];
        spk_sum += ( word >> bit ) & 1U;
    }
    if ( spk_sum == 0U )
    {
        return;
    }

    const ulong delta_u64 = (ulong)spk_sum * (ulong)gain_q;
    const adex_acc_t cur = t1_i_exc_q[idx];
    const ulong max_u64 = (ulong)ADEX_ACC_MAX;
    if ( ( delta_u64 > max_u64 ) || ( (ulong)cur > ( max_u64 - delta_u64 ) ) )
    {
        t1_i_exc_q[idx] = ADEX_ACC_MAX;
        atomic_or( t1_sat_flag, 1U );
    }
    else
    {
        t1_i_exc_q[idx] = (adex_acc_t)( (ulong)cur + delta_u64 );
    }
}

// Kernel 6 (6 args; gws=64, lws=64): zero-copy Tier 1 spike_list -> Tier 0 cortical [0, 208) feedback reduction.
// Uses workgroup-local histogram (832 B) for zero global atomics; BG slice [208, 256) is never written.
__kernel void adex_bridge_t1_to_t0(
    __global const uint* t1_spike_list,
    __global const uint* t1_spike_count,
    __global float* out_t0_fb_na,
    const float fb_gain_na,
    const float max_fb_na,
    const uint n_t1 )
{
    __local uint l_counts[ADEX_BRIDGE_T0_CORTICAL];
    const uint lid = (uint)get_local_id( 0 );
    const uint lsz = (uint)get_local_size( 0 );

    for ( uint i = lid; i < ADEX_BRIDGE_T0_CORTICAL; i += lsz )
    {
        l_counts[i] = 0U;
    }
    barrier( CLK_LOCAL_MEM_FENCE );

    const uint raw_cnt = t1_spike_count[0];
    const uint cnt = ( raw_cnt < n_t1 ) ? raw_cnt : n_t1;
    for ( uint i = lid; i < cnt; i += lsz )
    {
        const uint id = t1_spike_list[i];
        if ( id < n_t1 )
        {
            atomic_inc( &l_counts[id % ADEX_BRIDGE_T0_CORTICAL] );
        }
    }
    barrier( CLK_LOCAL_MEM_FENCE );

    for ( uint n = lid; n < ADEX_BRIDGE_T0_CORTICAL; n += lsz )
    {
        const float cur = (float)l_counts[n] * fb_gain_na;
        out_t0_fb_na[n] = fmin( cur, max_fb_na );
    }
}

#define ADEX_BRIDGE_MAX_COLS 16U
#define ADEX_BRIDGE_DESC_OFF 0U
#define ADEX_BRIDGE_DESC_LEN 16U
#define ADEX_BRIDGE_DESC_SB  32U
#define ADEX_BRIDGE_DESC_SE  48U

// Kernel 7 (10 args; gws=total_neurons_padded, lws=64): zero-copy Tier 0 delay-ring ->
// 300K modular slab i_exc_q bridge. Reads strictly from Tier 0 cortical [0, 208);
// 48N Basal Ganglia slice [208, 256) is never read.
__kernel void adex_bridge_t0_to_modular(
    __global const ushort* t0_d_ring,
    __global const uint* desc_u32,
    __global adex_acc_t* mod_i_exc_q,
    __global uint* mod_sat_flag,
    const uint base_cursor,
    const uint tick_count,
    const uint ring_depth,
    const uint gain_q,
    const uint total_neurons,
    const uint num_columns )
{
    const uint idx = (uint)get_global_id( 0 );
    if ( ( idx >= total_neurons ) || ( ring_depth == 0U ) || ( gain_q == 0U ) ||
         ( tick_count == 0U ) || ( num_columns == 0U ) || ( num_columns > ADEX_BRIDGE_MAX_COLS ) )
    {
        return;
    }

    uint col = ADEX_BRIDGE_MAX_COLS;
    uint col_off = 0U;
    for ( uint c = 0U; c < num_columns; ++c )
    {
        const uint off = desc_u32[ADEX_BRIDGE_DESC_OFF + c];
        const uint len = desc_u32[ADEX_BRIDGE_DESC_LEN + c];
        if ( ( idx >= off ) && ( ( idx - off ) < len ) )
        {
            col = c;
            col_off = off;
            break;
        }
    }
    if ( col >= num_columns )
    {
        return;
    }

    const uint sb = desc_u32[ADEX_BRIDGE_DESC_SB + col];
    const uint se = desc_u32[ADEX_BRIDGE_DESC_SE + col];
    if ( ( sb >= se ) || ( se > ADEX_BRIDGE_T0_CORTICAL ) )
    {
        return;
    }

    const uint t0_n = sb + ( ( idx - col_off ) % ( se - sb ) );
    const uint tile = t0_n >> 4U;
    const uint bit = t0_n & 15U;
    const uint ring_mask = ring_depth - 1U;

    uint spk_sum = 0U;
    for ( uint t = 0U; t < tick_count; ++t )
    {
        const uint slot = ( base_cursor + t ) & ring_mask;
        const uint word = (uint)t0_d_ring[( slot * ADEX_BRIDGE_T0_RING_TILES ) + tile];
        spk_sum += ( word >> bit ) & 1U;
    }
    if ( spk_sum == 0U )
    {
        return;
    }

    const ulong delta_u64 = (ulong)spk_sum * (ulong)gain_q;
    const adex_acc_t cur = mod_i_exc_q[idx];
    const ulong max_u64 = (ulong)ADEX_ACC_MAX;
    if ( ( delta_u64 > max_u64 ) || ( (ulong)cur > ( max_u64 - delta_u64 ) ) )
    {
        mod_i_exc_q[idx] = ADEX_ACC_MAX;
        atomic_or( mod_sat_flag, 1U );
    }
    else
    {
        mod_i_exc_q[idx] = (adex_acc_t)( (ulong)cur + delta_u64 );
    }
}

// Kernel 8 (8 args; gws=64, lws=64): zero-copy 300K modular spike_list -> Tier 0 cortical [0, 208)
// feedback reduction. Uses 832 B local histogram (zero global atomics); BG [208, 256) never written.
__kernel void adex_bridge_modular_to_t0(
    __global const uint* mod_spike_list,
    __global const uint* mod_spike_count,
    __global const uint* desc_u32,
    __global float* out_t0_fb_na,
    const float fb_gain_na,
    const float max_fb_na,
    const uint total_neurons,
    const uint num_columns )
{
    __local uint l_counts[ADEX_BRIDGE_T0_CORTICAL];
    const uint lid = (uint)get_local_id( 0 );
    const uint lsz = (uint)get_local_size( 0 );

    for ( uint i = lid; i < ADEX_BRIDGE_T0_CORTICAL; i += lsz )
    {
        l_counts[i] = 0U;
    }
    barrier( CLK_LOCAL_MEM_FENCE );

    const uint valid_cols = ( num_columns <= ADEX_BRIDGE_MAX_COLS ) ? num_columns : 0U;
    const uint raw_cnt = mod_spike_count[0];
    const uint cnt = ( raw_cnt < total_neurons ) ? raw_cnt : total_neurons;
    for ( uint i = lid; i < cnt; i += lsz )
    {
        const uint id = mod_spike_list[i];
        if ( id >= total_neurons )
        {
            continue;
        }
        for ( uint c = 0U; c < valid_cols; ++c )
        {
            const uint off = desc_u32[ADEX_BRIDGE_DESC_OFF + c];
            const uint len = desc_u32[ADEX_BRIDGE_DESC_LEN + c];
            if ( ( id >= off ) && ( ( id - off ) < len ) )
            {
                const uint sb = desc_u32[ADEX_BRIDGE_DESC_SB + c];
                const uint se = desc_u32[ADEX_BRIDGE_DESC_SE + c];
                if ( ( sb < se ) && ( se <= ADEX_BRIDGE_T0_CORTICAL ) )
                {
                    const uint t0_n = sb + ( ( id - off ) % ( se - sb ) );
                    atomic_inc( &l_counts[t0_n] );
                }
                break;
            }
        }
    }
    barrier( CLK_LOCAL_MEM_FENCE );

    for ( uint n = lid; n < ADEX_BRIDGE_T0_CORTICAL; n += lsz )
    {
        const float cur = (float)l_counts[n] * fb_gain_na;
        out_t0_fb_na[n] = fmin( cur, max_fb_na );
    }
}
