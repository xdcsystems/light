// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/basal_ganglia.hpp
// Basal-ganglia cognitive action-selection primitives (D1 Go / D2 NoGo / GPi disinhibition / STN-GPe brake),
// Striatal Beat Frequency (SBF) zero-cerebellum timing, 5-channel BgCognitiveArbiter pipeline, and 64N logical
// intent-readout adapter (+0.75 KiB hot on Col 14 VLPFC_E) over the 48N BG slice [208, 256). Deterministic FP64,
// noexcept, fail-closed, zero error-path mutation; ties broken by lowest-channel-index first.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "biocore/aosoa16_layout.hpp"
#include "biocore/flavour.hpp"
#include "core/bg_action_directive.hpp"
#include "core/status.hpp"

namespace biocore
{
    inline namespace BIOCORE_FLAVOUR_NS
    {
        // The 48N BG slice lives at [kBgBaseNeuron, kBgBaseNeuron + 48). Pick 208 so [208, 256) occupies the top
        // of the 256N production connectome and stays disjoint from the neurogenesis pool [256, 384): neurogenesis
        // extends the connectome without ever touching BG indices.
        inline constexpr uint16_t kBgBaseNeuron = 208u;
        inline constexpr uint16_t kBgSliceSize = 48u;
        inline constexpr uint16_t kBgChannelCount = 5u;
        // Cognitive / gating slice [kBgMotorSliceBegin, kBgMotorSliceEnd) = [208, 256): every synapse whose pre
        // neuron or post compartment lies in it carries FLAG_STRUCTURAL_LOCK (syn_structural_lock bit) in
        // CpuNeonFp64Backend, so sleep pruning can never remove the BG circuit.
        inline constexpr uint16_t kBgMotorSliceBegin = kBgBaseNeuron;
        inline constexpr uint16_t kBgMotorSliceEnd = kBgBaseNeuron + kBgSliceSize;
        inline constexpr std::size_t kBgStnGpeSlots = 8u;
        // stn_gpe[] layout: [0, kBgChannelCount) per-channel GPe activity, then global STN drive, then mean Go.
        inline constexpr std::size_t kBgStnGlobalSlot = kBgChannelCount;
        inline constexpr std::size_t kBgMeanGoSlot = kBgChannelCount + 1u;
        inline constexpr double kBgRpeLearnRate = 0.1;
        inline constexpr double kBgStnGain = 0.5;

        // Named 5 cognitive BG channels (PR-W7-04a, zero-cerebellum / zero-motor architecture):
        //   0: PBWM working-memory gate (DLPFC_W)
        //   1: Attention focus shift (PAR_ATT)
        //   2: Speech initiation / suppression (VLPFC_E)
        //   3: Task switching with hyperdirect STN brake (ACC_CON)
        //   4: PACE intrinsic curiosity without dopamine hijacking (FPC_MET)
        inline constexpr std::size_t kBgChPbwmWm = 0u;
        inline constexpr std::size_t kBgChAttentionShift = 1u;
        inline constexpr std::size_t kBgChSpeechGate = 2u;
        inline constexpr std::size_t kBgChTaskSwitch = 3u;
        inline constexpr std::size_t kBgChPaceCuriosity = 4u;

        // Striatal Beat Frequency (SBF) timing constants (zero-cerebellum interval timing).
        inline constexpr std::size_t kSbfOscillatorCount = 8u;
        inline constexpr double kSbfMinTargetMs = 10.0;
        inline constexpr double kSbfMaxTargetMs = 10000.0;
        inline constexpr double kSbfMaxStepDtMs = 1000.0;
        inline constexpr double kSbfDefaultCoincidenceThreshold = 0.85;

        // 64N logical intent-readout adapter pool on Col 14 (VLPFC_E): 64 * 12 B = 768 B (+0.75 KiB hot).
        inline constexpr uint32_t kIntentReadoutNodes = 64u;
        inline constexpr std::size_t kIntentReadoutHotBytes = 768u;
        inline constexpr std::size_t kIntentReadoutT0SliceLen = 4u;

        static_assert( kBgBaseNeuron + kBgSliceSize <= kMinProductionConnectomeNeurons,
                       "BG 48N slice must lie strictly inside the 256N production connectome" );
        static_assert( kBgStnGpeSlots >= kBgChannelCount + 2u,
                       "stn_gpe[] must hold per-channel GPe slots plus global STN and mean Go slots" );

        struct BgState
        {
            double rpe { 0.0 };
            std::array<double, kBgChannelCount> go {};
            std::array<double, kBgChannelCount> no_go {};
            // gpi[i]: GPi disinhibition signal for channel i. Positive = disinhibited (thalamus free to fire).
            // apply_stn_gpe_conflict_brake() zeroes all gpi[] when >= 2 channels conflict: no channel is
            // disinhibited -> select_action() must return kQuietWatch.
            std::array<double, kBgChannelCount> gpi {};
            std::array<double, kBgStnGpeSlots> stn_gpe {};
            double theta_go { 0.55 };
            double conflict_threshold { 0.80 };
        };

        static_assert( sizeof( BgState ) == 208u, "BgState ABI must remain 208 bytes for .bion v15 serialization" );
        static_assert( sizeof( BgState ) == ( 3u + ( 3u * kBgChannelCount ) + kBgStnGpeSlots ) * sizeof( double ),
                       "BgState must contain zero implicit padding bytes" );
        static_assert( std::is_trivially_copyable_v<BgState>, "BgState must remain trivially copyable" );

        enum class BgPbwmGateMode : uint8_t
        {
            kMaintain = 0u,
            kUpdate = 1u,
            kClear = 2u,
        };

        struct SbfTimingState
        {
            std::array<double, kSbfOscillatorCount> phase {};
            std::array<double, kSbfOscillatorCount> target_phase {};
            double elapsed_ms { 0.0 };
            double target_ms { 0.0 };
            double coincidence { 0.0 };
            double coincidence_threshold { kSbfDefaultCoincidenceThreshold };
            bool armed { false };
            bool interval_ready { false };
        };

        struct BgArbiterConfig
        {
            double acc_stn_brake_threshold { 0.70 };
            double pace_rpe_cap { 0.25 };
            double pace_max_elig_when_other_active { 0.20 };
            double pace_gpi_boost_gain { 0.10 };
            double pbwm_clear_nogo_threshold { 0.65 };
        };

        struct BgArbiterInput
        {
            std::array<double, kBgChannelCount> eligibility {};
            double rpe { 0.0 };
            double acc_conflict { 0.0 };
            double pace_curiosity_drive { 0.0 };
            double dt_ms { 0.5 };
            bool speech_inhibit { false };
            bool task_switch_requested { false };
        };

        struct BgArbiterStepResult
        {
            core::BgActionDirective directive { core::BgActionDirective::kQuietWatch };
            BgPbwmGateMode pbwm_mode { BgPbwmGateMode::kMaintain };
            bool stn_brake_fired { false };
            bool acc_conflict_brake_fired { false };
            bool pace_isolated { false };
            // True iff !stn_brake_fired, go[kBgChSpeechGate] > theta_go, and gpi[kBgChSpeechGate] > 0.0.
            bool speech_disinhibited { false };
            double sbf_coincidence { 0.0 };
            double sbf_elapsed_ms { 0.0 };
            bool sbf_interval_ready { false };
        };

        // Per-channel BG Ch 0..4 starvation telemetry (kept strictly outside 208 B BgState ABI).
        struct BgStarvationTelemetry
        {
            std::array<uint32_t, kBgChannelCount> starvation_ticks {};
            std::array<uint32_t, kBgChannelCount> max_starvation_ticks {};
        };

        static_assert( std::is_trivially_copyable_v<BgStarvationTelemetry>,
                       "BgStarvationTelemetry must remain trivially copyable" );

        // Exact 768 B (+0.75 KiB) hot state for the 64N logical intent-readout adapter on Col 14 (VLPFC_E).
        struct IntentReadoutHotState
        {
            std::array<float, kIntentReadoutNodes> activity {};
            std::array<float, kIntentReadoutNodes> trace {};
            std::array<uint16_t, kIntentReadoutNodes> intent_class {};
            std::array<uint16_t, kIntentReadoutNodes> flags {};
        };

        static_assert( sizeof( IntentReadoutHotState ) == kIntentReadoutHotBytes,
                       "IntentReadoutHotState must be exactly 768 bytes (+0.75 KiB) for Col 14 VLPFC_E hot budget" );
        static_assert( std::is_trivially_copyable_v<IntentReadoutHotState>,
                       "IntentReadoutHotState must remain trivially copyable" );

        struct IntentReadoutOutput
        {
            uint16_t top_node { 0u };
            uint16_t top_intent_class { 0u };
            float confidence { 0.0f };
            bool speech_ready { false };
        };

        // Clamp-sanitize RPE = received - expected. NaN or +-inf becomes 0.0; otherwise clamped to [-1, 1].
        double compute_rpe( double expected, double received ) noexcept;

        // One global BG update with a sanitized RPE (compute_rpe() rules): st.rpe = rpe; D1 Go potentiates and D2
        // NoGo depresses on +RPE (go[i] += lr*rpe, no_go[i] -= lr*rpe, both clamped to [0, 1]); stn_gpe[i] = no_go[i]
        // (GPe), stn_gpe[kBgStnGlobalSlot] = kBgStnGain * mean(no_go) (hyperdirect STN), stn_gpe[kBgMeanGoSlot] =
        // mean(go); gpi[i] = go[i] - stn_gpe[i] - stn_gpe[kBgStnGlobalSlot] (> 0 = disinhibited). Non-finite go /
        // no_go entries are reset to 0 first. Deterministic, noexcept.
        void bg_update( BgState& st, double rpe ) noexcept;

        // Three-factor per-channel BG credit assignment: scales the D1/D2 update by each channel's clamped
        // eligibility[i] in [0, 1], eliminating cross-channel lock-in. Recomputes stn_gpe[] (including the global
        // hyperdirect STN drive) and gpi[] on every valid call (superseding any prior conflict brake). Fail-closed
        // with zero state mutation when rpe is non-finite, any eligibility[i] is non-finite or < 0.0, or any
        // st.go[i] / st.no_go[i] is non-finite.
        void bg_update_eligible( BgState& st,
                                 const std::array<double, kBgChannelCount>& eligibility,
                                 double rpe ) noexcept;

        // Convenience one-hot per-channel BG credit assignment for a single selected channel in [0, kBgChannelCount).
        // Fail-closed with zero state mutation when channel >= kBgChannelCount or any bg_update_eligible()
        // precondition fails.
        void bg_update_channel( BgState& st, std::size_t channel, double rpe ) noexcept;

        // Scans ALL channels and returns the one with the highest go[] among the eligible ones (go[i] finite and >
        // theta_go, gpi[i] finite and > 0); ties keep the lowest index. Returns kQuietWatch when no channel is
        // eligible, or when theta_go or rpe is non-finite (non-finite control input). Does not mutate st.
        core::BgActionDirective select_action( const BgState& st ) noexcept;

        // Count of go[] entries > conflict_threshold: if >= 2, zero every gpi[] slot to suppress disinhibition
        // (hyperdirect STN-GPe brake). Deterministic ordering, noexcept, in-place on st. After this call,
        // select_action() will return kQuietWatch because all gpi[] are 0.
        // NaN conflict_threshold is treated as a fail-safe: brake fires immediately (all gpi[] zeroed).
        void apply_stn_gpe_conflict_brake( BgState& st ) noexcept;

        // Sets the bits of syn_structural_lock that cover the core BG circuit synapses (D1/D2/GPi/STN/GPe
        // pathways). bg_synapse_indices is a caller-owned array of synapse indices in [0, 256*64); n <= 16384.
        // Out-of-range indices are skipped silently (defense-in-depth against caller error).
        void mark_structural_lock( std::array<uint64_t, 256>& syn_structural_lock,
                                   const uint16_t* bg_synapse_indices,
                                   std::size_t n ) noexcept;

        // Resets Striatal Beat Frequency timing state to unarmed idle.
        void sbf_reset( SbfTimingState& sbf ) noexcept;

        // Arms SBF oscillator bank for a target interval in [kSbfMinTargetMs, kSbfMaxTargetMs].
        // Fail-closed with zero mutation on invalid target_ms or coincidence_threshold.
        Status sbf_arm( SbfTimingState& sbf,
                        double target_ms,
                        double coincidence_threshold = kSbfDefaultCoincidenceThreshold ) noexcept;

        // Advances SBF oscillators by dt_ms in (0, kSbfMaxStepDtMs] and updates coincidence / interval_ready.
        // Fail-closed with zero mutation on invalid dt_ms or corrupted non-finite phase state.
        Status sbf_step( SbfTimingState& sbf, double dt_ms ) noexcept;

        // Executes the canonical 5-stage BG cognitive arbiter step in strict order:
        //   1) bg_update_eligible (with PACE Ch 4 dopamine-hijack isolation)
        //   2) brake (STN: multi-channel conflict + ACC_CON hyperdirect conflict brake)
        //   3) BgCognitiveArbiter (PBWM mode, speech inhibit, bounded non-DA PACE exploratory boost)
        //   4) select_action
        //   5) SBF (Striatal Beat Frequency interval timing)
        // Fail-closed with zero mutation to st, sbf, or out on any invalid/non-finite input or state.
        Status bg_cognitive_arbiter_step( const BgArbiterConfig& cfg,
                                          const BgArbiterInput& in,
                                          BgState& st,
                                          SbfTimingState& sbf,
                                          BgArbiterStepResult& out,
                                          BgStarvationTelemetry* out_starvation = nullptr ) noexcept;

        // Resets per-channel BG starvation telemetry counters to zero.
        void bg_starvation_telemetry_reset( BgStarvationTelemetry& telemetry ) noexcept;

        // Updates per-channel BG Ch 0..4 starvation counters from a completed arbiter step result:
        // the serviced winning channel resets starvation_ticks[i] to 0 (preserving max_starvation_ticks[i]);
        // all unserviced channels increment with uint32_t saturation and update max_starvation_ticks[i].
        void bg_starvation_telemetry_update( const BgArbiterStepResult& result,
                                             BgStarvationTelemetry& telemetry ) noexcept;

        // Resets 64N logical intent-readout hot state to zero with default identity intent_class[i] = i.
        void intent_readout_reset( IntentReadoutHotState& state ) noexcept;

        // Updates the 64N logical intent-readout pool on Col 14 (VLPFC_E) from VLPFC_E column spikes and
        // Tier 0 [200, 204) slice activity, gated by BG Ch 2 speech disinhibition and STN brake.
        // Fail-closed with zero mutation to state or out on invalid parameters or non-finite inputs.
        Status intent_readout_step( IntentReadoutHotState& state,
                                    const uint32_t* vlpfc_spikes,
                                    std::size_t vlpfc_spike_count,
                                    uint32_t vlpfc_neurons,
                                    const std::array<float, kIntentReadoutT0SliceLen>& t0_vlpfc_slice_activity,
                                    bool bg_speech_disinhibited,
                                    bool stn_brake_fired,
                                    float decay,
                                    IntentReadoutOutput& out ) noexcept;
    }  // namespace BIOCORE_FLAVOUR_NS

    // ODR marker in outer namespace: mangling is BIOCORE_FLAVOUR_NS-independent, so double-link fails at link time.
    void basal_ganglia_one_flavour_per_binary() noexcept;
}  // namespace biocore
