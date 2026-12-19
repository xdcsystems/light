// SPDX-License-Identifier: MIT
// kernels/biocore_step.cl -- Mali-G610 OpenCL 3.0 BioCore compute kernels (PR-3A.2).
// Deterministic float2 Double-Double Hines CN-SG, 2^-44 quantized conservative molar ion pools,
// zero-atomic tile-transposed CSR gather + DA-STDP, and cl_khr_subgroups spike packing.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

#include "dd_math.clh"

#define BIOCORE_WARP_SHIFT 4u
#define BIOCORE_WARP_MASK 15u
#define BIOCORE_MAX_COMPS_PER_NEURON 8u
#define BIOCORE_ION_COUNT 4u
#define BIOCORE_ION_NA 0u
#define BIOCORE_ION_K 1u
#define BIOCORE_ION_CA 2u
#define BIOCORE_ION_CL 3u
#define BIOCORE_RING_WORDS_PER_SLOT 6u
#define BIOCORE_MAX_NEURONS_POOL 384u
#define BIOCORE_RING_TILES_PER_SLOT 24u
// Mirrors biocore::kSynapseDelaySpreadTicks: synapse delays are min_axonal_delay_ticks + (s % 4).
#define BIOCORE_SYN_DELAY_SPREAD_TICKS 3u

// Hodgkin-Huxley & cable constants (exact parity with externals/biocore/src/hines_cn_sg.cpp).
#define HH_G_NA_MAX 120.0f
#define HH_G_K_MAX 36.0f
#define HH_G_LEAK 0.3f
#define HH_G_CA_LOW 0.05f
#define HH_E_NA_MV 50.0f
#define HH_E_K_MV (-77.0f)
#define HH_E_LEAK_MV (-54.387f)
#define HH_E_CA_MV 120.0f

// Homeostatic ion pool & STDP constants (exact parity with cpu_neon_fp64_backend.cpp).
#define BIO_SPIKE_THRESHOLD_MV 0.0f
#define BIO_FARADAY_SCALE 1.0e-7f
#define BIO_NAK_PUMP_RATE_PER_MS 2.0e-3f
#define BIO_NA_PER_PUMP_CYCLE 3.0f
#define BIO_K_PER_PUMP_CYCLE 2.0f
#define BIO_K_BUFFER_RATE_PER_MS 2.0e-3f
#define BIO_CA_EXTRUSION_RATE_PER_MS 5.0e-3f
#define BIO_CL_RESTORE_RATE_PER_MS 2.0e-3f
#define BIO_SG_PASSIVE_NA_PERM 1.0e-7f
#define BIO_THERMAL_VOLTAGE_MV 26.7f
#define BIO_MIN_POOL_KEEP_FACTOR 0.999999f

#define BIO_STDP_DECAY_PRE 0.995f
#define BIO_STDP_DECAY_POST 0.995f
#define BIO_ELIGIBILITY_DECAY 0.999f
#define BIO_FIRING_RATE_DECAY 0.9995f
#define BIO_STDP_LTP_GAIN 0.004f
#define BIO_STDP_LTD_GAIN 0.002f
#define BIO_WEIGHT_MIN 0.01f
#define BIO_WEIGHT_MAX 4.0f
#define BIO_DA_STDP_LEARN_RATE 0.02f

// Exact IEEE-754 float2 DD splits of FP64 kRestIntraMol = {0.15, 1.40, 0.001, 0.10} (recon err <= 4.44e-16).
__constant float2 BIO_REST_INTRA_DD[BIOCORE_ION_COUNT] = {
    (float2)(0x1.333334p-3f, -0x1.99999ap-28f),   // Na+: 0.15
    (float2)(0x1.666666p+0f,  0x1.99999ap-26f),   // K+:  1.40
    (float2)(0x1.0624dep-10f, -0x1.a1cac0p-35f),  // Ca2+: 0.001
    (float2)(0x1.99999ap-4f, -0x1.99999ap-30f)    // Cl-: 0.10
};

static inline uint aosoa16_offset(const uint neuron_idx, const uint comp_local_idx, const uint comps_per_neuron) {
    const uint tile = neuron_idx >> BIOCORE_WARP_SHIFT;
    const uint lane = neuron_idx & BIOCORE_WARP_MASK;
    const uint tile_stride = comps_per_neuron << BIOCORE_WARP_SHIFT;
    return (tile * tile_stride) + (comp_local_idx << BIOCORE_WARP_SHIFT) + lane;
}

static inline uint aosoa16_ion_offset(const uint comp_slot, const uint ion_idx, const uint c_padded) {
    return (ion_idx * c_padded) + comp_slot;
}

static inline int is_bit_set_u64(__global const ulong* words, const uint idx) {
    return (int)((words[idx >> 6u] >> (idx & 63u)) & 1UL);
}

// The delay ring is BIOCORE_RING_TILES_PER_SLOT 16-bit tiles per slot (one per tick work-group); on the little-endian
// host the same bytes are BIOCORE_RING_WORDS_PER_SLOT ulongs with bit (n & 63) of word (n >> 6) = neuron n.
static inline int read_delay_ring_bit(__global const ushort* d_ring, const uint slot, const uint neuron_idx) {
    const uint tile = (uint)d_ring[(slot * BIOCORE_RING_TILES_PER_SLOT) + (neuron_idx >> 4u)];
    return (int)((tile >> (neuron_idx & 15u)) & 1u);
}

static inline dd_t dd_from_float2(const float2 v) {
    return (dd_t){ v.x, v.y };
}

static inline float2 dd_to_float2(const dd_t v) {
    return (float2)(v.hi, v.lo);
}

static inline dd_t dd_from_f32(const float x) {
    return (dd_t){ x, 0.0f };
}

// Evaluates B(r) = r / (exp(r) - 1) reusing a precomputed er = exp(r); avoids expm1() on Valhall.
static inline float bernoulli_from_exp_f32(const float r, const float er) {
    if (fabs(r) < 5.0e-2f) {
        const float r2 = r * r;
        return 1.0f - (0.5f * r) + (r2 * ((1.0f / 12.0f) - (r2 * (1.0f / 720.0f))));
    }
    return r / (er - 1.0f);
}

static inline float rush_larsen_f32(const float gate, const float alpha, const float beta, const float dt_ms) {
    const float a = fmax(alpha, 0.0f);
    const float b = fmax(beta, 0.0f);
    const float rate = a + b;
    if (rate <= 1.0e-15f || dt_ms <= 0.0f) {
        return clamp(gate, 0.0f, 1.0f);
    }
    const float g_inf = a / rate;
    const float decay = exp(-(dt_ms * rate));
    // Integrates from the clamped gate, like the CPU reference (rush_larsen_step): identical for in-range gates.
    const float next = g_inf + ((clamp(gate, 0.0f, 1.0f) - g_inf) * decay);
    return clamp(next, 0.0f, 1.0f);
}

static inline float sg_flux_f32(const float v_dimless,
                                const float c_intra,
                                const float c_extra,
                                const float permeability) {
    // One expm1: B(-x) = B(x) + x, evaluated only for x = |v| >= 0 (never B(x) + x for x < 0, where B(x) ~ -x and the
    // sum cancels catastrophically).
    if (!isfinite(v_dimless)) {
        return 0.0f;
    }
    const float ax = fabs(v_dimless);
    const float b_hi = (ax > 80.0f) ? 0.0f : bernoulli_from_exp_f32(ax, exp(ax));
    const float b_lo = b_hi + ax;
    const int non_neg = (v_dimless >= 0.0f);
    const float b_pos = non_neg ? b_hi : b_lo;
    const float b_neg = non_neg ? b_lo : b_hi;
    return permeability * ((c_extra * b_pos) - (c_intra * b_neg));
}

static inline int dd_finite(const dd_t v) {
    return isfinite(v.hi) && isfinite(v.lo);
}

// Sign predicate on the full double-double value (ordered comparisons only, so a NaN word is never "negative").
static inline int dd_negative(const dd_t v) {
    return (v.hi < 0.0f) || ((v.hi == 0.0f) && (v.lo < 0.0f));
}

// Conservative intra <-> extra molar transfer in float2 Double-Double.
// Quantizes transfers onto the exact 2^-44 power-of-two grid (2+ guard bits inside dd_t's 48-bit significand
// for all pools < kIonMaxPoolMol = 4.0) so asymmetric pool magnitudes cannot accumulate rounding drift.
static inline void apply_conservative_ion_flux_dd(dd_t* intra, dd_t* extra, const float delta_intra_mol,
                                                  const int ion_finite) {
    // Mirrors the FP64 reference, which freezes the transfer of a non-finite or negative pool (an invariant fault).
    // ion_finite is computed once per ion in the window prologue (dd_finite on both pools and hi < 1e30f): conservative
    // transfers with finite delta_intra_mol stay bounded below 2e30f and cannot produce Inf/NaN inside the window.
    if (!ion_finite || !isfinite(delta_intra_mol) || !(intra->hi > 0.0f) || !(extra->hi > 0.0f)) {
        return;
    }
    const float max_out = -(intra->hi * BIO_MIN_POOL_KEEP_FACTOR);
    const float max_in = extra->hi * BIO_MIN_POOL_KEEP_FACTOR;
    const float clamped = clamp(delta_intra_mol, max_out, max_in);
    const float applied = (fabs(clamped) < 0x1.0p-20f)
        ? (trunc(clamped * 0x1.0p+44f) * 0x1.0p-44f)
        : clamped;
    *intra = dd_add_f(*intra, applied);
    *extra = dd_sub_f(*extra, applied);
}

// One compartment's DD ion pools as named scalars (no indexed private arrays, so nothing can spill to private memory).
// Every flux below reads and writes only its own ion pair; the single cross-ion read (Na+ load -> pump cycles -> K+)
// keeps the serial order of the CPU reference, so the update is bitwise identical to the former array form.
typedef struct {
    dd_t na_in;
    dd_t k_in;
    dd_t ca_in;
    dd_t cl_in;
    dd_t na_ex;
    dd_t k_ex;
    dd_t ca_ex;
    dd_t cl_ex;
} ion_pools_dd_t;

static inline ion_pools_dd_t load_ion_pools(uint li, uint comps, __local const float2* l_ion_in,
                                            __local const float2* l_ion_ex) {
    ion_pools_dd_t p;
    p.na_in = dd_from_float2(l_ion_in[(BIOCORE_ION_NA * comps) + li]);
    p.k_in = dd_from_float2(l_ion_in[(BIOCORE_ION_K * comps) + li]);
    p.ca_in = dd_from_float2(l_ion_in[(BIOCORE_ION_CA * comps) + li]);
    p.cl_in = dd_from_float2(l_ion_in[(BIOCORE_ION_CL * comps) + li]);
    p.na_ex = dd_from_float2(l_ion_ex[(BIOCORE_ION_NA * comps) + li]);
    p.k_ex = dd_from_float2(l_ion_ex[(BIOCORE_ION_K * comps) + li]);
    p.ca_ex = dd_from_float2(l_ion_ex[(BIOCORE_ION_CA * comps) + li]);
    p.cl_ex = dd_from_float2(l_ion_ex[(BIOCORE_ION_CL * comps) + li]);
    return p;
}

static inline void store_ion_pools(const ion_pools_dd_t* p, uint li, uint comps, __local float2* l_ion_in,
                                   __local float2* l_ion_ex) {
    l_ion_in[(BIOCORE_ION_NA * comps) + li] = dd_to_float2(p->na_in);
    l_ion_in[(BIOCORE_ION_K * comps) + li] = dd_to_float2(p->k_in);
    l_ion_in[(BIOCORE_ION_CA * comps) + li] = dd_to_float2(p->ca_in);
    l_ion_in[(BIOCORE_ION_CL * comps) + li] = dd_to_float2(p->cl_in);
    l_ion_ex[(BIOCORE_ION_NA * comps) + li] = dd_to_float2(p->na_ex);
    l_ion_ex[(BIOCORE_ION_K * comps) + li] = dd_to_float2(p->k_ex);
    l_ion_ex[(BIOCORE_ION_CA * comps) + li] = dd_to_float2(p->ca_ex);
    l_ion_ex[(BIOCORE_ION_CL * comps) + li] = dd_to_float2(p->cl_ex);
}

static inline void apply_homeostatic_pumps_dd(ion_pools_dd_t* p, const float v_mv, const float dt_ms,
                                              const uint ion_finite_mask) {
    const int na_ok = (int)((ion_finite_mask >> BIOCORE_ION_NA) & 1u);
    const int k_ok = (int)((ion_finite_mask >> BIOCORE_ION_K) & 1u);
    const int ca_ok = (int)((ion_finite_mask >> BIOCORE_ION_CA) & 1u);
    const int cl_ok = (int)((ion_finite_mask >> BIOCORE_ION_CL) & 1u);
    const float v_dimless = v_mv * (1.0f / BIO_THERMAL_VOLTAGE_MV);
    const float na_leak = sg_flux_f32(v_dimless, p->na_in.hi, p->na_ex.hi, BIO_SG_PASSIVE_NA_PERM);
    apply_conservative_ion_flux_dd(&p->na_in, &p->na_ex, dt_ms * na_leak, na_ok);

    // Full DD deviation from exact FP64 resting pools avoids FP32 +/-0.5 ULP dead-zone stall.
    const dd_t rest_na = dd_from_float2(BIO_REST_INTRA_DD[BIOCORE_ION_NA]);
    const dd_t rest_k = dd_from_float2(BIO_REST_INTRA_DD[BIOCORE_ION_K]);
    const dd_t rest_ca = dd_from_float2(BIO_REST_INTRA_DD[BIOCORE_ION_CA]);
    const dd_t rest_cl = dd_from_float2(BIO_REST_INTRA_DD[BIOCORE_ION_CL]);

    const float na_load = fmax(dd_sub(p->na_in, rest_na).hi, 0.0f);
    const float pump_cycles = dt_ms * (BIO_NAK_PUMP_RATE_PER_MS / BIO_NA_PER_PUMP_CYCLE) * na_load;
    const float k_buffer = dt_ms * BIO_K_BUFFER_RATE_PER_MS * dd_sub(rest_k, p->k_in).hi;
    const float ca_restore = dt_ms * BIO_CA_EXTRUSION_RATE_PER_MS * dd_sub(rest_ca, p->ca_in).hi;
    const float cl_restore = dt_ms * BIO_CL_RESTORE_RATE_PER_MS * dd_sub(rest_cl, p->cl_in).hi;

    apply_conservative_ion_flux_dd(&p->na_in, &p->na_ex, -(BIO_NA_PER_PUMP_CYCLE * pump_cycles), na_ok);
    apply_conservative_ion_flux_dd(&p->k_in, &p->k_ex, (BIO_K_PER_PUMP_CYCLE * pump_cycles) + k_buffer, k_ok);
    apply_conservative_ion_flux_dd(&p->ca_in, &p->ca_ex, ca_restore, ca_ok);
    apply_conservative_ion_flux_dd(&p->cl_in, &p->cl_ex, cl_restore, cl_ok);
}

// Kernel 1: Fused multi-tick neuron step: zero-atomic post-synaptic CSR gather + DD Hines CN-SG + subgroup spike
// packing, looping over tick_count ticks inside one launch (tick_count <= min axonal delay is enforced by the host,
// so every delay-ring slot read inside the window was written before the launch).
// Work-group = 16 neurons x comps_per_neuron lanes (local = (16, cpn, 1)); global = (ceil(active_neurons / 16) * 16,
// cpn). The host verifies with clGetKernelSubGroupInfo that this local size gives cpn subgroups of 16, and the kernel
// re-checks it (fail closed). Lane l of neuron nl (lid = l * 16 + nl) owns compartment lc = l and the synapse slots
// syn_tile_ptr[wg] + lid + k * cpn * 16 (tile-transposed AoSoA-16 CSR: the incoming synapses of the tile's 16 neurons in
// ascending canonical order, interleaved so that a subgroup reads 16 consecutive slots; padding slots are inactive).
// pre_trace / e_ij are touched only by their owner, both in the gather and in the LTP pass. Gates and the external
// current stay in lane-0 registers and the DD ion pools in __local for the window. Each work-group emits one 16-bit
// delay-ring tile per tick.
// The Hines matrix of a neuron is constant over the window except for the soma diagonal (0.5 g_tot of the HH channels),
// so its elimination factors and inverse pivots are computed once in the window prologue; each tick then does one
// forward sweep on the right-hand side, one dd_div at the soma and multiply-only back-substitution.
// Buffer contracts:
//   - syn_tile_ptr: num_wg + 1 slot offsets (multiples of 16 * cpn); every per-synapse array holds syn_slots entries
//   - l_dyn: (4 + 2 * BIOCORE_ION_COUNT) * 16 * cpn float2 + 16 * cpn * cpn float of dynamic __local memory
//   - d_ring: delay_ring_depth * BIOCORE_RING_TILES_PER_SLOT ushorts (= delay_ring_depth * BIOCORE_RING_WORDS_PER_SLOT
//     little-endian ulongs on the host)
//   - readback: BIOCORE_RB_SPK_OFF + max_ticks * BIOCORE_RING_TILES_PER_SLOT uints, fully rewritten by every launch:
//       [BIOCORE_RB_NAN_OFF + wg]                 window NaN / fault flag of work-group wg (1 also on invalid params)
//       [BIOCORE_RB_ION_OFF + (wg * 4 + ion) * 2] as_uint(hi), as_uint(lo) of the work-group's DD ion total
//                                                 sum(intra + extra) over every compartment of neurons < active_neurons
//       [BIOCORE_RB_SPK_OFF + tick * 24 + wg]     spike count of tile wg at tick
//     Entries of tiles num_wg..23 are zeroed by work-group 0.
//   - max_delay_ticks: largest synapse delay; the ring must hold max_delay_ticks + tick_count slots (no WAR), and
//     tick_count <= min delay (= max_delay_ticks - spread) so no spike is delivered inside its own window
#define BIOCORE_TICK_NEURONS 16u
#define BIOCORE_TICK_COMPS 128u
#define BIOCORE_RB_NAN_OFF 0u
#define BIOCORE_RB_ION_OFF 24u
// Invariant telemetry (PR-VERIFY-1 + PR-HORIZON-1, mirrors biocore/bio_invariant_telemetry.hpp): per-tile flags,
// max |V_m|, fault_count, max |dV/dt|, min_ion_conc, first_fault_comp (6 x 24 words) plus weight word 360.
#define BIOCORE_RB_INV_OFF 216u
#define BIOCORE_RB_WEIGHT_INV_OFF 360u
#define BIOCORE_RB_SPK_OFF 364u
#define BIOCORE_VM_ABS_MAX_MV 250.0f
#define BIOCORE_DV_DT_MAX_MV_PER_MS 1000.0f
#define BIOCORE_MIN_POSITIVE_ION_MOL 1.0e-5f
#define BIOCORE_MIN_ION_SENTINEL 0x7F7FFFFFu
#define BIOCORE_NO_FAULT_COMP 0xFFFFFFFFu
#define BIOCORE_INV_ION_NEG_NA 1u
#define BIOCORE_INV_GATE_RANGE 16u
#define BIOCORE_INV_VM_BOUND 64u
#define BIOCORE_INV_NON_FINITE 128u
#define BIOCORE_INV_DV_DT_STIFF 256u
#define BIOCORE_INV_ION_MIN_FLOOR 512u
#define BIOCORE_INV_WEIGHT_BOUND 1024u
#define BIOCORE_INV_BIT_COUNT 11u
#define BIOCORE_MAX_SUB_GROUPS 8u
#define BIOCORE_FLAG_OK 1u
#define BIOCORE_FLAG_SPIKE 2u

static inline uint scratch_index(uint lc, uint nl) {
    return (lc * BIOCORE_TICK_NEURONS) + nl;
}

// l_isyn holds cpn x cpn x 16 floats: partial current of lane `lane` for compartment lc of tile neuron nl.
static inline uint isyn_index(uint lane, uint lc, uint nl, uint comps_per_neuron) {
    return (((lane * comps_per_neuron) + lc) * BIOCORE_TICK_NEURONS) + nl;
}

// Phase A: lane-strided gather over the tile-transposed AoSoA-16 synapse slots. Work-item lid = lane * 16 + nl owns
// slots tile_begin + lid + k * cpn * 16 (the k-th, (k + cpn)-th, ... incoming synapses of neuron nl with k % cpn = lane),
// so a sub-group step reads 16 consecutive slots. Accumulates the lane's partial current per compartment into l_isyn.
static inline void gather_lane_synapses(uint n, uint nl, uint lane, uint lid, uint comps_per_neuron,
                                 uint active_neurons, uint syn_slots, uint tile_begin, uint tile_end, uint cursor,
                                 uint ring_mask, uint da_stdp_gate, float n_post_trace, __global const ulong* syn_active,
                                 __global const ushort* syn_pre_neuron, __global const ushort* syn_post_comp,
                                 __global const ushort* syn_delay_ticks, __global const uchar* syn_type,
                                 __global const float* w_curr, __global float* pre_trace, __global float* e_ij,
                                 __global const ushort* d_ring, __local float* l_isyn) {
    for (uint lc = 0u; lc < comps_per_neuron; ++lc) {
        l_isyn[isyn_index(lane, lc, nl, comps_per_neuron)] = 0.0f;
    }
    const uint step = comps_per_neuron * BIOCORE_TICK_NEURONS;
    const uint base_comp = n * comps_per_neuron;
    for (uint s = tile_begin + lid; s < tile_end; s += step) {
        if (s >= syn_slots || !is_bit_set_u64(syn_active, s)) {
            continue;
        }
        float pt = pre_trace[s] * BIO_STDP_DECAY_PRE;
        float elig = e_ij[s] * BIO_ELIGIBILITY_DECAY;
        const uint pre_n = (uint)syn_pre_neuron[s];
        const uint read_slot = (cursor - (uint)syn_delay_ticks[s]) & ring_mask;
        if (pre_n < active_neurons && read_delay_ring_bit(d_ring, read_slot, pre_n)) {
            const float sign = (syn_type[s] == (uchar)0u) ? 1.0f : -1.0f;
            const uint pc = (uint)syn_post_comp[s];
            if (pc >= base_comp && pc < (base_comp + comps_per_neuron)) {
                l_isyn[isyn_index(lane, pc - base_comp, nl, comps_per_neuron)] += sign * w_curr[s] * 6.0f;
            }
            pt += 1.0f;
            if (da_stdp_gate != 0u) {
                elig -= BIO_STDP_LTD_GAIN * n_post_trace;
            }
        }
        pre_trace[s] = pt;
        e_ij[s] = elig;
    }
}

// Phase C (soma lane): HH Rush-Larsen gates, total conductance and drive, 4 conservative DD ion fluxes.
// Gates live in lane-0 registers and ion pools in __local for the whole window (loaded/written back once).
static inline void soma_hh_and_ions(uint li, uint comps, float v_old, float dt_ms, uint ion_finite_mask, float* gate_m,
                             float* gate_h, float* gate_n, __local float2* l_ion_in, __local float2* l_ion_ex,
                             float* g_tot_out, float* i_gates_out) {
    const float v_clamped = clamp(v_old, -150.0f, 150.0f);
    // Algebraic factorization of the 6 HH rates from 3 native SFU exp() + 2 sqrt() (eliminates 2 expm1 + 2 exp).
    const float r10 = -(v_clamped + 40.0f) * 0.1f;
    const float e10 = exp(r10);
    const float v65 = -(v_clamped + 65.0f);
    const float e18 = exp(v65 / 18.0f);
    const float e20 = exp(v65 * 0.05f);
    const float alpha_m = bernoulli_from_exp_f32(r10, e10);
    const float beta_m = 4.0f * e18;
    const float alpha_h = 0.07f * e20;
    const float beta_h = 1.0f / fma(e10, 1.648721271f, 1.0f);
    const float alpha_n = 0.1f * bernoulli_from_exp_f32(-(v_clamped + 55.0f) * 0.1f, e10 * 0.223130160f);
    const float beta_n = 0.125f * sqrt(sqrt(e20));

    const float gm = rush_larsen_f32(*gate_m, alpha_m, beta_m, dt_ms);
    const float gh = rush_larsen_f32(*gate_h, alpha_h, beta_h, dt_ms);
    const float gn = rush_larsen_f32(*gate_n, alpha_n, beta_n, dt_ms);
    *gate_m = gm;
    *gate_h = gh;
    *gate_n = gn;

    const float m3 = gm * gm * gm;
    const float n2 = gn * gn;
    const float g_na = HH_G_NA_MAX * m3 * gh;
    const float g_k = HH_G_K_MAX * (n2 * n2);
    const float g_ca = HH_G_CA_LOW * m3;
    *g_tot_out = g_na + g_k + g_ca + HH_G_LEAK;
    *i_gates_out = (g_na * HH_E_NA_MV) + (g_k * HH_E_K_MV) + (g_ca * HH_E_CA_MV) + (HH_G_LEAK * HH_E_LEAK_MV);

    const float scale = -(dt_ms * BIO_FARADAY_SCALE);
    ion_pools_dd_t p = load_ion_pools(li, comps, l_ion_in, l_ion_ex);
    apply_conservative_ion_flux_dd(&p.na_in, &p.na_ex, scale * (g_na * (v_clamped - HH_E_NA_MV)),
                                   (int)((ion_finite_mask >> BIOCORE_ION_NA) & 1u));
    apply_conservative_ion_flux_dd(&p.k_in, &p.k_ex, scale * (g_k * (v_clamped - HH_E_K_MV)),
                                   (int)((ion_finite_mask >> BIOCORE_ION_K) & 1u));
    apply_conservative_ion_flux_dd(&p.ca_in, &p.ca_ex, 0.5f * scale * (g_ca * (v_clamped - HH_E_CA_MV)),
                                   (int)((ion_finite_mask >> BIOCORE_ION_CA) & 1u));
    apply_conservative_ion_flux_dd(&p.cl_in, &p.cl_ex, -scale * (HH_G_LEAK * (v_clamped - HH_E_LEAK_MV)),
                                   (int)((ion_finite_mask >> BIOCORE_ION_CL) & 1u));
    apply_homeostatic_pumps_dd(&p, v_old, dt_ms, ion_finite_mask);
    store_ion_pools(&p, li, comps, l_ion_in, l_ion_ex);
}

// Phase C (dendrite lanes): passive leak Cl flux + homeostatic pumps on the compartment's DD ion pools.
static inline void dendrite_ions(uint li, uint comps, float v_old, float dt_ms, uint ion_finite_mask,
                          __local float2* l_ion_in, __local float2* l_ion_ex) {
    const float scale = -(dt_ms * BIO_FARADAY_SCALE);
    ion_pools_dd_t p = load_ion_pools(li, comps, l_ion_in, l_ion_ex);
    apply_conservative_ion_flux_dd(&p.cl_in, &p.cl_ex, -scale * HH_G_LEAK * (v_old - HH_E_LEAK_MV),
                                   (int)((ion_finite_mask >> BIOCORE_ION_CL) & 1u));
    apply_homeostatic_pumps_dd(&p, v_old, dt_ms, ion_finite_mask);
    store_ion_pools(&p, li, comps, l_ion_in, l_ion_ex);
}

// Window prologue (comp lanes): constant axial part of compartment lc's diagonal (half_ga of its own parent edge, then
// of each child edge in ascending child index, the serial order of the CPU reference) added to *diag.
static inline void add_axial_diag(uint lc, uint nl, uint comps_per_neuron, __local const char* l_parent,
                                  __local const float* l_half_ga, dd_t* diag) {
    if ((int)l_parent[scratch_index(lc, nl)] >= 0) {
        *diag = dd_add(*diag, dd_from_f32(l_half_ga[scratch_index(lc, nl)]));
    }
    for (uint c = lc + 1u; c < comps_per_neuron; ++c) {
        if ((int)l_parent[scratch_index(c, nl)] == (int)lc) {
            *diag = dd_add(*diag, dd_from_f32(l_half_ga[scratch_index(c, nl)]));
        }
    }
}

// Phase C (comp lanes): axial Crank-Nicolson flows of compartment lc added to *rhs, in the same edge order as
// add_axial_diag so every DD accumulation matches the serial assembly.
static inline void add_axial_rhs(uint lc, uint nl, uint comps_per_neuron, dd_t v_self, __local const char* l_parent,
                                 __local const float* l_half_ga, __local const float2* l_v, dd_t* rhs) {
    const int p_idx = (int)l_parent[scratch_index(lc, nl)];
    if (p_idx >= 0) {
        const dd_t half_ga = dd_from_f32(l_half_ga[scratch_index(lc, nl)]);
        *rhs = dd_add(*rhs, dd_mul(half_ga, dd_sub(dd_from_float2(l_v[scratch_index((uint)p_idx, nl)]), v_self)));
    }
    for (uint c = lc + 1u; c < comps_per_neuron; ++c) {
        if ((int)l_parent[scratch_index(c, nl)] != (int)lc) {
            continue;
        }
        const dd_t half_ga = dd_from_f32(l_half_ga[scratch_index(c, nl)]);
        *rhs = dd_sub(*rhs, dd_mul(half_ga, dd_sub(v_self, dd_from_float2(l_v[scratch_index(c, nl)]))));
    }
}

// A usable Hines pivot: both double-double words finite, non-zero head, and a finite right-hand side.
static inline int dd_pivot_ok(const float2 d, const float2 rhs) {
    return isfinite(d.x) && isfinite(d.y) && (d.x != 0.0f) && isfinite(rhs.x) && isfinite(rhs.y);
}

static inline uint ion_invariant_bits(const float2 x, const uint ion) {
    const dd_t v = dd_from_float2(x);
    const int finite = dd_finite(v);
    const int neg = finite && dd_negative(v);
    const int low = finite && !neg &&
                    ((v.hi < BIOCORE_MIN_POSITIVE_ION_MOL) ||
                     ((v.hi == BIOCORE_MIN_POSITIVE_ION_MOL) && (v.lo < 0.0f)));
    return (finite ? 0u : BIOCORE_INV_NON_FINITE) | (neg ? (BIOCORE_INV_ION_NEG_NA << ion) : 0u) |
           (low ? BIOCORE_INV_ION_MIN_FLOOR : 0u);
}

static inline uint ion_min_conc_bits(const float2 x) {
    const dd_t v = dd_from_float2(x);
    if (!dd_finite(v)) {
        return BIOCORE_MIN_ION_SENTINEL;
    }
    return (dd_negative(v) || (v.hi <= 0.0f)) ? 0u : as_uint(v.hi);
}

static inline uint vm_invariant_bits(const dd_t v) {
    const int finite = dd_finite(v);
    const float a = fabs(v.hi);
    const int same_sign = ((v.hi > 0.0f) && (v.lo > 0.0f)) || ((v.hi < 0.0f) && (v.lo < 0.0f));
    const int over = (a > BIOCORE_VM_ABS_MAX_MV) || ((a == BIOCORE_VM_ABS_MAX_MV) && same_sign);
    return (finite ? 0u : BIOCORE_INV_NON_FINITE) | ((finite && over) ? BIOCORE_INV_VM_BOUND : 0u);
}

static inline uint gate_invariant_bits(const float g) {
    const int finite = isfinite(g);
    return (finite ? 0u : BIOCORE_INV_NON_FINITE) | ((finite && ((g < 0.0f) || (g > 1.0f))) ? BIOCORE_INV_GATE_RANGE : 0u);
}

// Window prologue (lane 0): Hines elimination of the constant part of one neuron's tree. On entry l_diag holds the
// constant diagonals; for every compartment c > 0 (parents precede children, so d'[c] is final when c is reached) it
// stores inv_d[c] = 1 / d'[c] and factor[c] = upper[c] / d'[c] (upper = -half_ga; 0 for a root) and folds
// factor[c] * upper[c] into the parent's diagonal. Returns the eliminated soma diagonal d'[0] (without the per-tick
// 0.5 g_tot) through *soma_diag; returns 0 when a pivot or a factor is unusable.
static inline int hines_prefactor_local(uint nl, uint comps_per_neuron, __local const char* l_parent,
                                        __local const float* l_half_ga, __local float2* l_diag,
                                        __local float2* l_inv_d, __local float2* l_factor, dd_t* soma_diag) {
    int ok = 1;
    for (uint rev = comps_per_neuron; rev > 1u; --rev) {
        const uint lc = rev - 1u;
        const uint li = scratch_index(lc, nl);
        const float2 d_lc = l_diag[li];
        ok = (ok != 0) && dd_pivot_ok(d_lc, (float2)(0.0f, 0.0f));
        const dd_t inv_d = dd_div(dd_from_f32(1.0f), dd_from_float2(d_lc));
        const int p_idx = (int)l_parent[li];
        const dd_t half_ga = dd_from_f32(l_half_ga[li]);
        const dd_t upper = (p_idx >= 0) ? (dd_t){ -half_ga.hi, -half_ga.lo } : dd_from_f32(0.0f);
        const dd_t factor = dd_mul(upper, inv_d);
        ok = (ok != 0) && dd_finite(inv_d) && dd_finite(factor);
        l_inv_d[li] = dd_to_float2(inv_d);
        l_factor[li] = dd_to_float2(factor);
        if (p_idx >= 0) {
            const uint pi = scratch_index((uint)p_idx, nl);
            l_diag[pi] = dd_to_float2(dd_sub(dd_from_float2(l_diag[pi]), dd_mul(factor, upper)));
        }
    }
    *soma_diag = dd_from_float2(l_diag[scratch_index(0u, nl)]);
    return ok;
}

// Phase D (lane 0): prefactored Hines solve of one neuron's tree. l_rhs (assembled in phase C) is consumed by the
// forward sweep; the soma pivot d'[0] + 0.5 g_tot is the only division. Back-substitution overwrites l_rhs in place
// (a private array spilled to the stack); l_v receives the new voltages only when the prefactor and the soma pivot are
// usable and every new voltage is finite, so on failure (return 0) l_v still holds the previous voltages (l_rhs is
// rebuilt in phase C of the next tick).
static inline int hines_solve_prefactored(uint nl, uint comps_per_neuron, int prefactor_ok, dd_t soma_diag,
                                          float soma_half_g, __local const char* l_parent,
                                          __local const float* l_half_ga, __local const float2* l_inv_d,
                                          __local const float2* l_factor, __local float2* l_v,
                                          __local float2* l_rhs) {
    if (prefactor_ok == 0) {
        return 0;
    }
    for (uint rev = comps_per_neuron; rev > 1u; --rev) {
        const uint lc = rev - 1u;
        const uint li = scratch_index(lc, nl);
        const int p_idx = (int)l_parent[li];
        if (p_idx < 0) {
            continue;
        }
        const uint pi = scratch_index((uint)p_idx, nl);
        const dd_t f_rhs = dd_mul(dd_from_float2(l_factor[li]), dd_from_float2(l_rhs[li]));
        l_rhs[pi] = dd_to_float2(dd_sub(dd_from_float2(l_rhs[pi]), f_rhs));
    }
    const dd_t d0 = dd_add(soma_diag, dd_from_f32(soma_half_g));
    const float2 r0 = l_rhs[scratch_index(0u, nl)];
    if (!dd_pivot_ok(dd_to_float2(d0), r0)) {
        return 0;
    }
    const dd_t v0 = dd_div(dd_from_float2(r0), d0);
    if (!dd_finite(v0)) {
        return 0;
    }
    l_rhs[scratch_index(0u, nl)] = dd_to_float2(v0);
    for (uint lc = 1u; lc < comps_per_neuron; ++lc) {
        const uint li = scratch_index(lc, nl);
        const int p_idx = (int)l_parent[li];
        const dd_t r = dd_from_float2(l_rhs[li]);
        const dd_t half_ga = dd_from_f32(l_half_ga[li]);
        const dd_t upper = (dd_t){ -half_ga.hi, -half_ga.lo };
        // The parent precedes the child (the prologue keeps only p_idx < lc), so its new voltage is already in l_rhs[].
        const uint pv = (p_idx >= 0) ? (uint)p_idx : 0u;
        const dd_t num = (p_idx >= 0) ? dd_sub(r, dd_mul(upper, dd_from_float2(l_rhs[scratch_index(pv, nl)]))) : r;
        const dd_t v = dd_mul(num, dd_from_float2(l_inv_d[li]));
        if (!dd_finite(v)) {
            return 0;
        }
        l_rhs[li] = dd_to_float2(v);
    }
    for (uint lc = 0u; lc < comps_per_neuron; ++lc) {
        l_v[scratch_index(lc, nl)] = l_rhs[scratch_index(lc, nl)];
    }
    return 1;
}

// Thread 0 of each work-group: OR the subgroup spike masks of one tick into its 16-bit delay-ring tile and spike count.
// Work-group 0 also clears the tiles num_wg..23 of the slot and of the tick (exact CPU parity when active_neurons < 384).
static inline void emit_ring_tile(uint wg_id, uint num_wg, uint num_sg, uint write_slot, uint tick,
                                  __local const uint* l_mask, __global ushort* d_ring, __global uint* readback) {
    uint mask = 0u;
    for (uint i = 0u; i < min(num_sg, BIOCORE_MAX_SUB_GROUPS); ++i) {
        mask |= l_mask[i];
    }
    const uint ring_base = write_slot * BIOCORE_RING_TILES_PER_SLOT;
    const uint spk_base = BIOCORE_RB_SPK_OFF + (tick * BIOCORE_RING_TILES_PER_SLOT);
    d_ring[ring_base + wg_id] = (ushort)(mask & 0xFFFFu);
    readback[spk_base + wg_id] = (uint)popcount(mask & 0xFFFFu);
    for (uint w = (wg_id == 0u) ? num_wg : BIOCORE_RING_TILES_PER_SLOT; w < BIOCORE_RING_TILES_PER_SLOT; ++w) {
        d_ring[ring_base + w] = (ushort)0u;
        readback[spk_base + w] = 0u;
    }
}

__kernel void biocore_tick_neuron(
    const uint active_neurons,
    const uint comps_per_neuron,
    const uint syn_slots,
    const uint c_padded,
    const uint delay_ring_depth,
    const uint base_cursor,
    const uint tick_count,
    const uint max_ticks,
    const float dt_ms,
    const uint da_stdp_gate,
    __global const ulong* active_mask,
    __global const ulong* syn_active,
    __global const uint* syn_tile_ptr,
    __global const ushort* syn_pre_neuron,
    __global const ushort* syn_post_comp,
    __global const ushort* syn_delay_ticks,
    __global const uchar* syn_type,
    __global const float* w_curr,
    __global float* pre_trace,
    __global float* e_ij,
    __global const int* parent_local,
    __global const float* cm,
    __global const float* g_axial,
    __global float2* v_m,
    __global float* gate_m,
    __global float* gate_h,
    __global float* gate_n,
    __global float2* ion_intra,
    __global float2* ion_extra,
    __global const float2* neuron_ext_current,
    __global float* neuron_prev_v,
    __global float* post_trace,
    __global float* firing_rate_ema,
    __global ushort* d_ring,
    __global uint* readback,
    const uint max_delay_ticks,
    __local float2* l_dyn
) {
    const uint nl = (uint)get_local_id(0);
    const uint lane = (uint)get_local_id(1);
    const uint wg_id = (uint)get_group_id(0);
    const uint num_wg = (uint)get_num_groups(0);
    const uint n = (wg_id * BIOCORE_TICK_NEURONS) + nl;
    const uint lid = (lane * BIOCORE_TICK_NEURONS) + nl;
    const uint sg_id = get_sub_group_id();
    const uint num_sg = get_num_sub_groups();

    // l_dyn (host-sized, (4 + 2 * ion_count) * comps float2 + cpn * comps float, comps = 16 * cpn): DD voltages, rhs,
    // Hines inverse diagonals and factors, the window's DD ion pools (index ion * comps + li; reused for the ion
    // totals in the epilogue), then the per-lane partial synaptic currents.
    const uint comps = BIOCORE_TICK_NEURONS * comps_per_neuron;
    __local float2* l_v = l_dyn;
    __local float2* l_rhs = l_dyn + comps;
    __local float2* l_inv_d = l_dyn + (2u * comps);
    __local float2* l_factor = l_dyn + (3u * comps);
    __local float2* l_ion_in = l_dyn + (4u * comps);
    __local float2* l_ion_ex = l_dyn + ((4u + BIOCORE_ION_COUNT) * comps);
    __local float* l_isyn = (__local float*)(l_dyn + ((4u + (2u * BIOCORE_ION_COUNT)) * comps));
    __local float l_half_ga[BIOCORE_TICK_COMPS];
    __local char l_parent[BIOCORE_TICK_COMPS];
    __local float l_post[BIOCORE_TICK_NEURONS];
    __local uint l_flags[BIOCORE_TICK_NEURONS];
    __local uint l_mask[BIOCORE_MAX_SUB_GROUPS];
    __local uint l_sg_nan[BIOCORE_MAX_SUB_GROUPS];

    const int ring_pow2 = (delay_ring_depth > 0u) && ((delay_ring_depth & (delay_ring_depth - 1u)) == 0u);
    const int params_valid = (active_neurons > 0u) && (active_neurons <= BIOCORE_MAX_NEURONS_POOL) &&
                             (comps_per_neuron > 0u) && (comps_per_neuron <= BIOCORE_MAX_COMPS_PER_NEURON) &&
                             (get_local_size(0) == BIOCORE_TICK_NEURONS) && (get_local_size(1) == comps_per_neuron) &&
                             (get_local_size(2) == 1u) && (get_max_sub_group_size() == BIOCORE_TICK_NEURONS) &&
                             (num_sg == comps_per_neuron) && ring_pow2 &&
                             // active_neurons/comps_per_neuron are bounded above, so this product cannot wrap.
                             (c_padded >= (((active_neurons + 15u) & ~15u) * comps_per_neuron)) &&
                             (tick_count > 0u) && (tick_count <= max_ticks) &&
                             // Exactly one work-group per 16-neuron tile: syn_tile_ptr holds num_wg + 1 entries.
                             (num_wg <= BIOCORE_RING_TILES_PER_SLOT) &&
                             (num_wg == ((active_neurons + 15u) / BIOCORE_TICK_NEURONS)) &&
                             isfinite(dt_ms) && (dt_ms > 0.0f) && (max_delay_ticks > 0u) &&
                             // Subtraction guards (each operand checked first) instead of sums that could wrap.
                             (delay_ring_depth >= tick_count) && (delay_ring_depth - tick_count >= max_delay_ticks) &&
                             (max_delay_ticks >= BIOCORE_SYN_DELAY_SPREAD_TICKS) &&
                             (max_delay_ticks - BIOCORE_SYN_DELAY_SPREAD_TICKS >= tick_count);
    // Tile bounds are read only once the geometry is valid (wg_id + 1 <= num_wg). They are uniform per work-group, so a
    // fail-closed exit stays uniform; a malformed CSR (begin > end or end > syn_slots) is rejected, never clamped.
    const uint tile_begin = params_valid ? syn_tile_ptr[wg_id] : 0u;
    const uint tile_end = params_valid ? syn_tile_ptr[wg_id + 1u] : 0u;
    const int tiles_valid = (tile_begin <= tile_end) && (tile_end <= syn_slots);
    if (!params_valid || !tiles_valid) {
        // Uniform across the work-group: no barrier is skipped by a subset of work-items.
        if (lid == 0u && wg_id < BIOCORE_RING_TILES_PER_SLOT) {
            readback[BIOCORE_RB_NAN_OFF + wg_id] = 1u;
            readback[BIOCORE_RB_INV_OFF + wg_id] = BIOCORE_INV_NON_FINITE;
            readback[BIOCORE_RB_INV_OFF + BIOCORE_RING_TILES_PER_SLOT + wg_id] = 0u;
            readback[BIOCORE_RB_INV_OFF + (2u * BIOCORE_RING_TILES_PER_SLOT) + wg_id] = 0u;
            readback[BIOCORE_RB_INV_OFF + (3u * BIOCORE_RING_TILES_PER_SLOT) + wg_id] = 0u;
            readback[BIOCORE_RB_INV_OFF + (4u * BIOCORE_RING_TILES_PER_SLOT) + wg_id] = BIOCORE_MIN_ION_SENTINEL;
            readback[BIOCORE_RB_INV_OFF + (5u * BIOCORE_RING_TILES_PER_SLOT) + wg_id] = BIOCORE_NO_FAULT_COMP;
            if (wg_id == 0u) {
                readback[BIOCORE_RB_WEIGHT_INV_OFF] = 0u;
            }
        }
        return;
    }

    const uint ring_mask = delay_ring_depth - 1u;
    const int in_range = (n < active_neurons);
    const int active = in_range && is_bit_set_u64(active_mask, n);
    const uint slot = aosoa16_offset(n, lane, comps_per_neuron);
    const uint li = scratch_index(lane, nl);

    // DD ion pools of every in-range compartment (active or not: all of them enter the ion totals) stay in __local.
    uint ion_finite_mask = 0u;
    for (uint ion = 0u; ion < BIOCORE_ION_COUNT; ++ion) {
        const uint io = aosoa16_ion_offset(slot, ion, c_padded);
        const float2 in_v = in_range ? ion_intra[io] : (float2)(0.0f, 0.0f);
        const float2 ex_v = in_range ? ion_extra[io] : (float2)(0.0f, 0.0f);
        l_ion_in[(ion * comps) + li] = in_v;
        l_ion_ex[(ion * comps) + li] = ex_v;
        const dd_t in_dd = dd_from_float2(in_v);
        const dd_t ex_dd = dd_from_float2(ex_v);
        if (dd_finite(in_dd) && dd_finite(ex_dd) && (in_dd.hi < 1.0e30f) && (ex_dd.hi < 1.0e30f)) {
            ion_finite_mask |= (1u << ion);
        }
    }

    // Window prologue: tree topology, axial conductances and voltages move into local memory once per window.
    dd_t c_over_dt = dd_from_f32(0.0f);
    l_parent[li] = (char)-1;
    l_half_ga[li] = 0.0f;
    // In-range masked-off neurons keep their stored voltage (read-only, scanned for invariants, never written back).
    l_v[li] = in_range ? v_m[slot] : (float2)(0.0f, 0.0f);
    if (active) {
        const int p_idx = parent_local[slot];
        l_parent[li] = (p_idx >= 0 && (uint)p_idx < lane) ? (char)p_idx : (char)-1;
        l_half_ga[li] = 0.5f * g_axial[slot];
        c_over_dt = dd_mul_f(dd_div(dd_from_f32(1.0f), dd_from_f32(dt_ms)), cm[slot]);
    }
    float prev_v = 0.0f;
    float fr_ema = 0.0f;
    float soma_half_g = 0.0f;
    float gm = 0.0f;
    float gh = 0.0f;
    float gn = 0.0f;
    dd_t ext_dd = dd_from_f32(0.0f);
    if (lane == 0u) {
        l_post[nl] = 0.0f;
        l_flags[nl] = 0u;
    }
    if (lane == 0u && in_range) {
        gm = gate_m[n];
        gh = gate_h[n];
        gn = gate_n[n];
    }
    if (lane == 0u && active) {
        l_post[nl] = post_trace[n];
        prev_v = neuron_prev_v[n];
        fr_ema = firing_rate_ema[n];
        ext_dd = dd_from_float2(neuron_ext_current[n]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Invariant window, bits OR-ed per compartment: the soma's HH gates on entry (rush_larsen_f32 clamps every later
    // value to [0, 1]), V_m of each active neuron after every tick (phase E) and both ion pools once, in the epilogue.
    // inv_max_bits is the running max of finite |V_m.hi| as raw bits: non-negative finite floats order like their
    // uint patterns, so no fmax / FMAXNM is involved.
    uint inv_max_bits = 0u;
    uint inv_max_dv_bits = 0u;
    uint inv_bits = (in_range && lane == 0u) ? (gate_invariant_bits(gm) | gate_invariant_bits(gh) | gate_invariant_bits(gn))
                                             : 0u;
    if (in_range && !active) {
        const dd_t v_ro = dd_from_float2(l_v[li]);
        inv_bits |= vm_invariant_bits(v_ro);
        inv_max_bits = dd_finite(v_ro) ? as_uint(fabs(v_ro.hi)) : 0u;
    }

    // Constant diagonal: c / dt (+ 0.5 g_leak on dendrites; the soma's 0.5 g_tot is added per tick) + axial edges.
    // l_rhs holds it until the per-tick assembly; the first write of phase C comes after the tick-0 phase-A barrier.
    dd_t diag_const = (lane == 0u) ? c_over_dt : dd_add(c_over_dt, dd_from_f32(0.5f * HH_G_LEAK));
    add_axial_diag(lane, nl, comps_per_neuron, l_parent, l_half_ga, &diag_const);
    l_rhs[li] = active ? dd_to_float2(diag_const) : (float2)(0.0f, 0.0f);
    barrier(CLK_LOCAL_MEM_FENCE);

    // Lane 0 eliminates its neuron's constant tree once; l_inv_d / l_factor / soma_diag are read only by this thread.
    dd_t soma_diag = dd_from_f32(0.0f);
    int prefactor_ok = 0;
    if (lane == 0u && active) {
        prefactor_ok = hines_prefactor_local(nl, comps_per_neuron, l_parent, l_half_ga, l_rhs, l_inv_d, l_factor,
                                             &soma_diag);
    }

    for (uint tick = 0u; tick < tick_count; ++tick) {
        const uint cursor = (base_cursor + tick) & ring_mask;

        // A. Lane-strided gather + pre-trace decay + anti-causal LTD.
        if (active) {
            gather_lane_synapses(n, nl, lane, lid, comps_per_neuron, active_neurons, syn_slots, tile_begin, tile_end,
                                 cursor, ring_mask, da_stdp_gate, l_post[nl], syn_active, syn_pre_neuron,
                                 syn_post_comp, syn_delay_ticks, syn_type, w_curr, pre_trace, e_ij, d_ring, l_isyn);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Deferred emit of the previous tick: l_mask was written before this barrier and is rewritten only in this
        // tick's phase E, after the C / D barriers thread 0 must reach first. The gather never reads a slot written in
        // this window (every delay >= tick_count), so emitting one tick late cannot change what phase A saw.
        if (lid == 0u && tick > 0u) {
            emit_ring_tile(wg_id, num_wg, num_sg, (cursor - 1u) & ring_mask, tick - 1u, l_mask, d_ring, readback);
        }

        // B + C. Fixed-order lane reduction (deterministic), HH / passive drive, DD ion pools, Crank-Nicolson rhs.
        if (active) {
            // The per-lane synaptic reduction stays fp32 (a DD reduction cost ~20 us p50 and did not change parity); the
            // soma drive then combines the DD retina/external current with i_syn and the HH gate currents in DD.
            float i_syn = 0.0f;
            for (uint l = 0u; l < comps_per_neuron; ++l) {
                i_syn += l_isyn[isyn_index(l, lane, nl, comps_per_neuron)];
            }
            const dd_t v_old = dd_from_float2(l_v[li]);
            float g_tot = HH_G_LEAK;
            dd_t i_drive = dd_from_f32((HH_G_LEAK * HH_E_LEAK_MV) + i_syn);
            if (lane == 0u) {
                float i_gates = 0.0f;
                soma_hh_and_ions(li, comps, v_old.hi, dt_ms, ion_finite_mask, &gm, &gh, &gn, l_ion_in, l_ion_ex, &g_tot,
                                 &i_gates);
                i_drive = dd_add(dd_from_f32(i_gates), dd_add(ext_dd, dd_from_f32(i_syn)));
                soma_half_g = 0.5f * g_tot;
            } else {
                dendrite_ions(li, comps, v_old.hi, dt_ms, ion_finite_mask, l_ion_in, l_ion_ex);
            }
            const dd_t half_g = dd_from_f32(0.5f * g_tot);
            dd_t rhs = dd_add(dd_mul(dd_sub(c_over_dt, half_g), v_old), i_drive);
            add_axial_rhs(lane, nl, comps_per_neuron, v_old, l_parent, l_half_ga, l_v, &rhs);
            l_rhs[li] = dd_to_float2(rhs);
        }
        // Snapshot v_old.hi after Phase B+C so it is not live across soma_hh_and_ions (peak VGPRs).
        const float v_old_hi = active ? l_v[li].x : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        // D. Lane 0: Hines solve, spike detection, post-trace and firing-rate EMA (state kept on chip).
        if (lane == 0u && active) {
            const int ok = hines_solve_prefactored(nl, comps_per_neuron, prefactor_ok, soma_diag, soma_half_g,
                                                   l_parent, l_half_ga, l_inv_d, l_factor, l_v, l_rhs);
            uint spk = 0u;
            if (ok != 0) {
                const float v_soma = l_v[scratch_index(0u, nl)].x;
                spk = (prev_v < BIO_SPIKE_THRESHOLD_MV && v_soma >= BIO_SPIKE_THRESHOLD_MV) ? 1u : 0u;
                l_post[nl] = (l_post[nl] * BIO_STDP_DECAY_POST) + ((spk != 0u) ? 1.0f : 0.0f);
                fr_ema *= BIO_FIRING_RATE_DECAY;
                fr_ema = (spk != 0u) ? fmin(fr_ema + 0.01f, 1.0f) : fr_ema;
                prev_v = v_soma;
            }
            l_flags[nl] = ((ok != 0) ? BIOCORE_FLAG_OK : 0u) | ((spk != 0u) ? BIOCORE_FLAG_SPIKE : 0u);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // E. NaN check, causal LTP on the lane's synapses, subgroup spike packing (emitted after the next barrier).
        const uint flags = active ? l_flags[nl] : 0u;
        if (active && (flags & BIOCORE_FLAG_OK) != 0u) {
            const dd_t v_new = dd_from_float2(l_v[li]);
            inv_bits |= vm_invariant_bits(v_new);
            const uint abs_bits = as_uint(fabs(v_new.hi));
            inv_max_bits = (dd_finite(v_new) && (abs_bits > inv_max_bits)) ? abs_bits : inv_max_bits;
            const float abs_dv = fabs(v_new.hi - v_old_hi);
            const int dv_ok = dd_finite(v_new) && isfinite(v_old_hi) && isfinite(abs_dv);
            inv_bits |= dv_ok ? 0u : BIOCORE_INV_NON_FINITE;
            const uint dv_bits = as_uint(abs_dv);
            inv_max_dv_bits = (dv_ok && (dv_bits > inv_max_dv_bits)) ? dv_bits : inv_max_dv_bits;
        }
        inv_bits |= (lane == 0u && active && (flags & BIOCORE_FLAG_OK) == 0u) ? BIOCORE_INV_NON_FINITE : 0u;
        // l_v was last written in phase D (before the barrier above); this work-item owns its ion pools and gates.
        const int spiked = (lane == 0u) && ((flags & BIOCORE_FLAG_SPIKE) != 0u);
        if (da_stdp_gate != 0u && (flags & BIOCORE_FLAG_SPIKE) != 0u) {
            for (uint s = tile_begin + lid; s < tile_end; s += comps) {
                if (is_bit_set_u64(syn_active, s)) {
                    e_ij[s] += BIO_STDP_LTP_GAIN * pre_trace[s];
                }
            }
        }
        // Only lane 0 contributes, so the OR of the subgroup sums is the tile mask whatever the subgroup mapping.
        const uint sg_mask = sub_group_reduce_add(spiked ? (1u << nl) : 0u);
        if (get_sub_group_local_id() == 0u && sg_id < BIOCORE_MAX_SUB_GROUPS) {
            l_mask[sg_id] = sg_mask;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0u) {
        const uint last = tick_count - 1u;
        emit_ring_tile(wg_id, num_wg, num_sg, (base_cursor + last) & ring_mask, last, l_mask, d_ring, readback);
    }

    // Window epilogue: per-neuron state leaves local / private memory once; ion invariants scan every in-range neuron.
    const float max_dvdt = as_float(inv_max_dv_bits) / dt_ms;
    const uint inv_max_dvdt_bits = isfinite(max_dvdt) ? as_uint(max_dvdt) : 0u;
    if (active) {
        inv_bits |= isfinite(max_dvdt) ? ((max_dvdt > BIOCORE_DV_DT_MAX_MV_PER_MS) ? BIOCORE_INV_DV_DT_STIFF : 0u)
                                       : BIOCORE_INV_NON_FINITE;
    }
    uint inv_min_ion_bits = BIOCORE_MIN_ION_SENTINEL;
    if (in_range) {
        if (active) {
            v_m[slot] = l_v[li];
        }
        for (uint ion = 0u; ion < BIOCORE_ION_COUNT; ++ion) {
            const float2 in_v = l_ion_in[(ion * comps) + li];
            const float2 ex_v = l_ion_ex[(ion * comps) + li];
            if (active) {
                const uint io = aosoa16_ion_offset(slot, ion, c_padded);
                ion_intra[io] = in_v;
                ion_extra[io] = ex_v;
            }
            inv_bits |= ion_invariant_bits(in_v, ion) | ion_invariant_bits(ex_v, ion);
            inv_min_ion_bits = min(inv_min_ion_bits, ion_min_conc_bits(in_v));
            inv_min_ion_bits = min(inv_min_ion_bits, ion_min_conc_bits(ex_v));
        }
    }
    if (lane == 0u && active) {
        gate_m[n] = gm;
        gate_h[n] = gh;
        gate_n[n] = gn;
        post_trace[n] = l_post[nl];
        firing_rate_ema[n] = fr_ema;
        neuron_prev_v[n] = prev_v;
    }

    // F. Window NaN flag and invariant bits (OR over every tick and work-item; one sub_group_any per bit keeps to core
    // cl_khr_subgroups) and the work-group's DD ion totals (fixed-order tree over the work-items' own compartments,
    // which only they wrote in this window), zero global atomics.
    uint sg_bits = 0u;
    uint sg_cnt = 0u;
    uint sg_first_fault = BIOCORE_NO_FAULT_COMP;
    if (sub_group_any(inv_bits != 0u)) {
        for (uint b = 0u; b < BIOCORE_INV_BIT_COUNT; ++b) {
            sg_bits |= sub_group_any((inv_bits & (1u << b)) != 0u) ? (1u << b) : 0u;
        }
        sg_cnt = sub_group_reduce_add((inv_bits != 0u) ? 1u : 0u);
        const uint comp_id = (n * comps_per_neuron) + lane;
        const uint local_first_fault = (in_range && (inv_bits != 0u)) ? comp_id : BIOCORE_NO_FAULT_COMP;
        sg_first_fault = sub_group_reduce_min(local_first_fault);
    }
    if (get_sub_group_local_id() == 0u && sg_id < BIOCORE_MAX_SUB_GROUPS) {
        l_sg_nan[sg_id] = ((sg_bits & BIOCORE_INV_NON_FINITE) != 0u) ? 1u : 0u;
    }
    // Each work-item overwrites only its own l_ion_in entries (zero for n >= active_neurons since the prologue), so
    // no barrier is needed before the write; the tree over the next power of two treats indices >= comps as zero.
    for (uint ion = 0u; ion < BIOCORE_ION_COUNT; ++ion) {
        const uint io = (ion * comps) + li;
        l_ion_in[io] = dd_to_float2(dd_add(dd_from_float2(l_ion_in[io]), dd_from_float2(l_ion_ex[io])));
    }
    // Invariant partials per subgroup reuse l_rhs, l_inv_d, and l_factor: none is read after the tick loop.
    const uint sg_max = sub_group_reduce_max(inv_max_bits);
    const uint sg_max_dvdt = sub_group_reduce_max(inv_max_dvdt_bits);
    const uint sg_min_ion = sub_group_reduce_min(inv_min_ion_bits);
    if (get_sub_group_local_id() == 0u && sg_id < BIOCORE_MAX_SUB_GROUPS) {
        l_rhs[sg_id] = (float2)(as_float(sg_bits), as_float(sg_max));
        l_inv_d[sg_id] = (float2)(as_float(sg_cnt), as_float(sg_max_dvdt));
        l_factor[sg_id] = (float2)(as_float(sg_min_ion), as_float(sg_first_fault));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = BIOCORE_TICK_COMPS / 2u; stride > 0u; stride >>= 1u) {
        if (lid < stride && (lid + stride) < comps) {
            for (uint ion = 0u; ion < BIOCORE_ION_COUNT; ++ion) {
                const uint e = (ion * comps) + lid;
                l_ion_in[e] = dd_to_float2(dd_add(dd_from_float2(l_ion_in[e]), dd_from_float2(l_ion_in[e + stride])));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        uint wg_nan = 0u;
        uint wg_bits = 0u;
        uint wg_max = 0u;
        uint wg_cnt = 0u;
        uint wg_max_dvdt = 0u;
        uint wg_min_ion = BIOCORE_MIN_ION_SENTINEL;
        uint wg_first_fault = BIOCORE_NO_FAULT_COMP;
        for (uint i = 0u; i < min(num_sg, BIOCORE_MAX_SUB_GROUPS); ++i) {
            wg_nan |= l_sg_nan[i];
            wg_bits |= as_uint(l_rhs[i].x);
            wg_max = max(wg_max, as_uint(l_rhs[i].y));
            wg_cnt += as_uint(l_inv_d[i].x);
            wg_max_dvdt = max(wg_max_dvdt, as_uint(l_inv_d[i].y));
            wg_min_ion = min(wg_min_ion, as_uint(l_factor[i].x));
            wg_first_fault = min(wg_first_fault, as_uint(l_factor[i].y));
        }
        readback[BIOCORE_RB_NAN_OFF + wg_id] = wg_nan;
        for (uint ion = 0u; ion < BIOCORE_ION_COUNT; ++ion) {
            const float2 total = l_ion_in[ion * comps];
            const uint off = BIOCORE_RB_ION_OFF + (((wg_id * BIOCORE_ION_COUNT) + ion) * 2u);
            readback[off] = as_uint(total.x);
            readback[off + 1u] = as_uint(total.y);
        }
        readback[BIOCORE_RB_INV_OFF + wg_id] = wg_bits;
        readback[BIOCORE_RB_INV_OFF + BIOCORE_RING_TILES_PER_SLOT + wg_id] = wg_max;
        readback[BIOCORE_RB_INV_OFF + (2u * BIOCORE_RING_TILES_PER_SLOT) + wg_id] = wg_cnt;
        readback[BIOCORE_RB_INV_OFF + (3u * BIOCORE_RING_TILES_PER_SLOT) + wg_id] = wg_max_dvdt;
        readback[BIOCORE_RB_INV_OFF + (4u * BIOCORE_RING_TILES_PER_SLOT) + wg_id] = wg_min_ion;
        readback[BIOCORE_RB_INV_OFF + (5u * BIOCORE_RING_TILES_PER_SLOT) + wg_id] = wg_first_fault;
        if (wg_id == 0u) {
            readback[BIOCORE_RB_WEIGHT_INV_OFF] = 0u;
        }
        for (uint w = (wg_id == 0u) ? num_wg : BIOCORE_RING_TILES_PER_SLOT; w < BIOCORE_RING_TILES_PER_SLOT; ++w) {
            readback[BIOCORE_RB_NAN_OFF + w] = 0u;
            readback[BIOCORE_RB_INV_OFF + w] = 0u;
            readback[BIOCORE_RB_INV_OFF + BIOCORE_RING_TILES_PER_SLOT + w] = 0u;
            readback[BIOCORE_RB_INV_OFF + (2u * BIOCORE_RING_TILES_PER_SLOT) + w] = 0u;
            readback[BIOCORE_RB_INV_OFF + (3u * BIOCORE_RING_TILES_PER_SLOT) + w] = 0u;
            readback[BIOCORE_RB_INV_OFF + (4u * BIOCORE_RING_TILES_PER_SLOT) + w] = BIOCORE_MIN_ION_SENTINEL;
            readback[BIOCORE_RB_INV_OFF + (5u * BIOCORE_RING_TILES_PER_SLOT) + w] = BIOCORE_NO_FAULT_COMP;
            for (uint k = 0u; k < BIOCORE_ION_COUNT * 2u; ++k) {
                readback[BIOCORE_RB_ION_OFF + (w * BIOCORE_ION_COUNT * 2u) + k] = 0u;
            }
        }
    }
}

// Kernel 2: Slow DA-STDP weight update (exact parity with CpuNeonFp64Backend::apply_da_stdp_pass).
// Returns immediately on QuietWatch (da_stdp_gate == 0) or non-finite da_delta without touching w_curr or w_late.
__kernel void biocore_slow_stdp(
    const uint active_synapses,
    const float da_delta,
    const uint da_stdp_gate,
    __global const ulong* syn_active,
    __global const uchar* syn_type,
    __global const float* e_ij,
    __global float* w_curr,
    __global float* w_late,
    __global uint* readback
) {
    const uint s = (uint)get_global_id(0);
    if (da_stdp_gate == 0u || !isfinite(da_delta) || s >= active_synapses || !is_bit_set_u64(syn_active, s)) {
        return;
    }
    uint w_flags = 0u;
    float w = w_curr[s];
    const float wl_in = w_late[s];
    if (!isfinite(w)) {
        w_flags |= BIOCORE_INV_NON_FINITE;
        w = BIO_WEIGHT_MIN;
    }
    if (isfinite(w) && (fabs(w) > BIO_WEIGHT_MAX)) {
        w_flags |= BIOCORE_INV_WEIGHT_BOUND;
    }
    if (!isfinite(wl_in)) {
        w_flags |= BIOCORE_INV_NON_FINITE;
    }
    if (isfinite(wl_in) && (fabs(wl_in) > BIO_WEIGHT_MAX)) {
        w_flags |= BIOCORE_INV_WEIGHT_BOUND;
    }
    const float elig = e_ij[s];
    if (isfinite(elig)) {
        const float eff_da = (syn_type[s] == (uchar)1u) ? -da_delta : da_delta;
        const float next = w + (BIO_DA_STDP_LEARN_RATE * eff_da * elig);
        w = isfinite(next) ? clamp(next, BIO_WEIGHT_MIN, BIO_WEIGHT_MAX) : clamp(w, BIO_WEIGHT_MIN, BIO_WEIGHT_MAX);
    } else {
        w = clamp(w, BIO_WEIGHT_MIN, BIO_WEIGHT_MAX);
    }
    const float wl_out = (0.999f * wl_in) + (0.001f * w);
    if (!isfinite(wl_out)) {
        w_flags |= BIOCORE_INV_NON_FINITE;
    }
    if (isfinite(wl_out) && (fabs(wl_out) > BIO_WEIGHT_MAX)) {
        w_flags |= BIOCORE_INV_WEIGHT_BOUND;
    }
    w_curr[s] = w;
    w_late[s] = wl_out;
    if (w_flags != 0u) {
        atomic_or(&readback[BIOCORE_RB_WEIGHT_INV_OFF], w_flags);
    }
}

// Kernel 3: Stage 2 retina Y8 injection (exact parity with biocore::compute_retina_currents, retina_y8.hpp).
// Neuron n samples the 4x4 patch centred in cell (n % 16, n / 16) of the borrowed zero-copy Y8 dma-buf; the uint32
// patch sum (<= 4080) times gain (2^-10) is formed in DD (exact) and DD-ADDED to the sensory current already uploaded
// into ext_current as a float2 hi/lo pair, matching the CPU backend's double add. Touches no ion pool.
__kernel void biocore_retina_y8_inject(
    __global const uchar* restrict y8,
    const uint stride_bytes,
    const uint cell_w,
    const uint cell_h,
    const uint off_x,
    const uint off_y,
    const uint active_neurons,
    const float gain_na,
    __global float2* restrict ext_current)
{
    const uint n = (uint)get_global_id(0);
    if (n >= active_neurons) {
        return;
    }
    const uint x0 = ((n % 16u) * cell_w) + off_x;
    const uint y0 = ((n / 16u) * cell_h) + off_y;
    uint sum = 0u;
    for (uint j = 0u; j < 4u; ++j) {
        const size_t row = ((size_t)(y0 + j) * (size_t)stride_bytes) + (size_t)x0;
        for (uint i = 0u; i < 4u; ++i) {
            sum += (uint)y8[row + i];
        }
    }
    const dd_t retina_na = dd_mul_f(dd_from_f32((float)sum), gain_na);
    ext_current[n] = dd_to_float2(dd_add(dd_from_float2(ext_current[n]), retina_na));
}
