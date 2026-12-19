// SPDX-License-Identifier: MIT
// kernels/adex_tier1.cl -- Tier 1 Adaptive Exponential Integrate-and-Fire (AdEx) GPU kernels for Mali-G610.
// Deterministic FP32 ODE (FP_CONTRACT OFF) + event-driven sparse CSR scatter with fixed-point uq32/uq64 accumulators.
// All kernel arguments are static buffers (da_delta lives in a 1-float device buffer) for cl_khr_command_buffer 0.9.0.

#pragma OPENCL FP_CONTRACT OFF

#ifdef ADEX_USE_UQ64
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
typedef ulong adex_acc_t;
#define ADEX_ACC_MAX 0xFFFFFFFFFFFFFFFFUL
#else
typedef uint adex_acc_t;
#define ADEX_ACC_MAX 0xFFFFFFFFU
#endif

// Biophysical cortical RS AdEx constants (Brette & Gerstner 2005), dt = 0.5 ms per Tier 0 fused macro-step.
#define ADEX_DT_MS          0.5f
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
// Exact single-precision decay factors: exp(-0.5 / 5.0) and exp(-0.5 / 10.0).
#define ADEX_DECAY_EXC      0.90483743f
#define ADEX_DECAY_INH      0.95122945f
// Fixed-point synaptic weight scale: 128 units per pA (1/128 pA resolution; 15-bit packed weight <= 255.99 pA).
#define ADEX_INV_Q_SCALE    ( 1.0f / 128.0f )
// Tonic DA modulation gain (pA per unit da_delta, clamped to [-1, 1]).
#define ADEX_DA_GAIN_PA     20.0f

// Packed 32-bit CSR synapse layout:
//   bits [15:0]  = dst neuron index (0..65535)
//   bits [30:16] = quantized unsigned weight w_q (0..32767)
//   bit  [31]    = sign (0 = excitatory, 1 = inhibitory)
#define ADEX_SYN_DST_MASK   0xFFFFU
#define ADEX_SYN_WQ_SHIFT   16U
#define ADEX_SYN_WQ_MASK    0x7FFFU
#define ADEX_SYN_INH_SHIFT  31U

// Kernel 0 (gws=1, lws=1): reset per-step spike counter before adex_tier1_step.
// Preserves sticky sat_flag[0] so any fixed-point wrap/saturation remains latched until host inspects it.
__kernel void adex_zero_spike_count( __global uint* spike_count )
{
    if ( get_global_id( 0 ) == 0U )
    {
        spike_count[0] = 0U;
    }
}

// Kernel 1 (gws=N1_padded, lws=64): advance AdEx state by dt=0.5 ms, consume and zero synaptic accumulators,
// and append spiking neuron indices to spike_list[0..spike_count[0]-1].
__kernel void adex_tier1_step(
    __global float* v_arr,
    __global float* w_arr,
    __global float* i_exc_arr,
    __global float* i_inh_arr,
    __global const float* i_ext_arr,
    __global adex_acc_t* i_exc_q,
    __global adex_acc_t* i_inh_q,
    __global const float* da_delta_buf,
    __global uint* spike_list,
    __global uint* spike_count,
    __global uint* sat_flag,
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

    const float i_exc = ( i_exc_arr[idx] * ADEX_DECAY_EXC ) + ( (float)q_exc * ADEX_INV_Q_SCALE );
    const float i_inh = ( i_inh_arr[idx] * ADEX_DECAY_INH ) + ( (float)q_inh * ADEX_INV_Q_SCALE );

    const float da_raw = da_delta_buf[0];
    const float da_clamped = isfinite( da_raw ) ? clamp( da_raw, -1.0f, 1.0f ) : 0.0f;
    const float i_total = i_ext_arr[idx] + ( da_clamped * ADEX_DA_GAIN_PA ) + i_exc - i_inh;

    float v = v_arr[idx];
    float w = w_arr[idx];

    const float exp_arg = clamp( ( v - ADEX_VT_MV ) * ADEX_INV_DELTA_T, ADEX_EXP_LO, ADEX_EXP_HI );
    const float i_exp = ADEX_GL * ADEX_DELTA_T_MV * exp( exp_arg );
    const float dv = ( ( -ADEX_GL * ( v - ADEX_EL_MV ) ) + i_exp - w + i_total ) * ADEX_INV_CM;
    const float dw = ( ( ADEX_A_NS * ( v - ADEX_EL_MV ) ) - w ) * ADEX_INV_TAU_W;

    v = v + ( ADEX_DT_MS * dv );
    w = w + ( ADEX_DT_MS * dw );

    if ( !isfinite( v ) || !isfinite( w ) )
    {
        atomic_or( &sat_flag[0], 2U );
        v = ADEX_EL_MV;
        w = 0.0f;
    }

    if ( v >= ADEX_V_PEAK_MV )
    {
        v = ADEX_V_RESET_MV;
        w = w + ADEX_B_PA;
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

    v_arr[idx] = v;
    w_arr[idx] = w;
    i_exc_arr[idx] = i_exc;
    i_inh_arr[idx] = i_inh;
}

// Kernel 2 (gws = scatter_wgs * 64, lws = 64): event-driven sparse CSR scatter over spike_list[0..n_spikes-1].
// Grid-stride loop over active spikes allows a static global_work_size inside cl_khr_command_buffer 0.9.0.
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
