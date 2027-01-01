// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/sts_atl_vlpfc_wire.hpp
// Opt-in cross-modal semantic wire: STS_BIND (Col 4) -> ATL_SEM (Col 6) -> Col 14 VLPFC_E intent readout.
//   STS_BIND  score = drive_v + drive_a + alpha * drive_v * drive_a, inside the binding window [-40, +80] ms;
//   ATL_SEM   score = gain * (number of coincident STS_BIND spikes) over a fixed sparse SplitMix64 projection;
//   VLPFC_E   the ATL_SEM spikes, projected one to one, drive the existing intent_readout_step().
// In both areas the threshold is applied BEFORE the k-WTA: m < k neurons over theta give exactly m spikes, and noise
// below theta gives none. Ties go to the lower neuron index.
// Nothing in the engine or the runtime creates a wire: an unused one costs 0 bytes. A StsAtlVlpfcWire holds no heap
// until init(); init() allocates once, step() never does. Every refusal leaves the state and the output as they were.
// The axonal delays of the routes below belong to the cortex delay rings; step() is one macro-step without them.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "biocore/area_registry.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/ec_split_and_frozen_gate.hpp"
#include "biocore/flavour.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace biocore
{
inline namespace BIOCORE_FLAVOUR_NS
{
    // Profile A1 sizes and the 2% k-WTA of both areas (Unified Architecture v3.0 s2.2, s2.5).
    inline constexpr uint32_t kStsFullNeurons = 18432u;
    inline constexpr uint32_t kStsDefaultKwta = 368u;
    inline constexpr uint32_t kAtlFullNeurons = 20480u;
    inline constexpr uint32_t kAtlDefaultKwta = 410u;
    inline constexpr uint32_t kVlpfcFullNeurons = 16384u;
    inline constexpr uint32_t kVlpfcReadoutNodes = 64u;
    static_assert( kVlpfcReadoutNodes == kIntentReadoutNodes, "one readout node per IntentReadoutHotState slot" );

    // Spike thresholds (v3.0 s2.5) and the lowest values a configuration may use.
    inline constexpr float kDefaultThetaSts = 24.0f;
    inline constexpr float kMinThetaSts = 20.0f;
    inline constexpr float kDefaultThetaAtl = 25.0f;
    inline constexpr float kMinThetaAtl = 23.0f;
    inline constexpr float kDefaultBilinearAlpha = 0.02f;

    // Binding window on dt_av = t_audio - t_vision, and the dendritic trace.
    inline constexpr float kTbwAudioLeadsMaxMs = 40.0f;
    inline constexpr float kTbwVisionLeadsMaxMs = 80.0f;
    inline constexpr float kDendriticTraceTauMs = 40.0f;
    inline constexpr float kTraceDecayCutoffTaus = 80.0f;  // dt >= 80 tau: the decay is exactly 0, not a denormal.
    inline constexpr float kDefaultReadoutDecay = 0.8f;

    // STS_BIND -> ATL_SEM projection. The RAM budget allows at most 12 targets per STS_BIND neuron, so 368 spikes give an
    // ATL_SEM neuron 0.22 inputs on average and unit weights could never reach theta_atl. With a gain of theta_atl / 2
    // two coincident inputs fire it and one does not: by the Poisson estimate 2.01% of ATL_SEM then is over theta.
    inline constexpr uint32_t kStsAtlDefaultFanout = 12u;
    inline constexpr float kStsAtlDefaultGain = 12.5f;
    inline constexpr uint64_t kStsAtlDefaultSeed = 0x5354535F41544C36uLL;

    // RAM of the STS_BIND traces and the projection tables (0.56 MiB of fixed overhead in v3.0 s2.1).
    inline constexpr uint64_t kStsBindMaxLutTraceBytes = 587202uLL;
    inline constexpr uint64_t kVlpfcMaxHotBytes = 635187uLL;  // Col 14, SDR2 (tests/test_bg_arbiter_stn_sbf.cpp).

    enum class BindingGateMode : uint8_t
    {
        kConjunctiveAv = 0u,     // Both modalities in every spiking neuron, inside the binding window.
        kCrossRouteRecall = 1u,  // A frame with one modality alone may also fire, at the same threshold.
    };

    struct StsAtlVlpfcConfig
    {
        uint32_t sts_neurons = kStsFullNeurons;  // (0, 18432], a multiple of 16.
        uint32_t atl_neurons = kAtlFullNeurons;  // (0, 20480], a multiple of 16.
        uint32_t sts_kwta = kStsDefaultKwta;
        uint32_t atl_kwta = kAtlDefaultKwta;
        float theta_sts = kDefaultThetaSts;
        float theta_atl = kDefaultThetaAtl;
        float bilinear_alpha = kDefaultBilinearAlpha;
        float tbw_audio_leads_ms = kTbwAudioLeadsMaxMs;
        float tbw_vision_leads_ms = kTbwVisionLeadsMaxMs;
        float trace_tau_ms = kDendriticTraceTauMs;
        float readout_decay = kDefaultReadoutDecay;
        BindingGateMode binding_mode = BindingGateMode::kConjunctiveAv;
        uint32_t sts_atl_fanout = kStsAtlDefaultFanout;  // Distinct ATL_SEM targets of one STS_BIND neuron.
        float sts_atl_gain = kStsAtlDefaultGain;         // ATL_SEM score of one STS_BIND spike.
        uint64_t projection_seed = kStsAtlDefaultSeed;
    };

    struct StsAtlVlpfcMemoryBytes
    {
        uint64_t sts_trace_bytes = 0uLL;
        uint64_t sts_lut_bytes = 0uLL;  // Both projection tables.
        uint64_t scratch_bytes = 0uLL;  // Working buffers of step() and the active lists.
    };

    // Columns of the W_hot report, in this order: V1_RET (the largest), STS_BIND, ATL_SEM, VLPFC_E.
    inline constexpr std::array<CorticalAreaId, 4> kStsAtlVlpfcHotColumns = {
        CorticalAreaId::V1Ret,
        CorticalAreaId::StsBind,
        CorticalAreaId::AtlSem,
        CorticalAreaId::VlpfcE,
    };

    struct StsAtlVlpfcBudgetReport
    {
        StsAtlVlpfcMemoryBytes memory{};
        std::array<uint64_t, kStsAtlVlpfcHotColumns.size()> col_hot_sdr1_bytes{};
        std::array<uint64_t, kStsAtlVlpfcHotColumns.size()> col_hot_sdr2_bytes{};
        uint64_t sts_col_with_trace_sdr2_bytes = 0uLL;  // Col 4 together with its dendritic traces.
    };

    // One class of routes of the wire, with the delay range of v3.0 s2.3 (dt = 0.5 ms).
    struct StsAtlVlpfcRouteClass
    {
        CorticalAreaId src_area = CorticalAreaId::V1Ret;
        CorticalAreaId dst_area = CorticalAreaId::V1Ret;
        uint8_t min_delay_ticks = 0u;
        uint8_t max_delay_ticks = 0u;
        EcRouteDirection direction = EcRouteDirection::Feedforward;
        EcRouteTractClass tract = EcRouteTractClass::Standard;
    };

    inline constexpr std::array<StsAtlVlpfcRouteClass, 6> kStsAtlVlpfcRouteClasses = { {
        { CorticalAreaId::V2It, CorticalAreaId::StsBind, 4u, 7u, EcRouteDirection::Feedforward,
          EcRouteTractClass::Standard },
        { CorticalAreaId::A1Aud, CorticalAreaId::StsBind, 4u, 7u, EcRouteDirection::Feedforward,
          EcRouteTractClass::Standard },
        { CorticalAreaId::StsBind, CorticalAreaId::AtlSem, 3u, 6u, EcRouteDirection::Lateral,
          EcRouteTractClass::RichClub },
        { CorticalAreaId::AtlSem, CorticalAreaId::StsBind, 3u, 6u, EcRouteDirection::Lateral,
          EcRouteTractClass::RichClub },
        { CorticalAreaId::AtlSem, CorticalAreaId::VlpfcE, 4u, 7u, EcRouteDirection::Feedforward,
          EcRouteTractClass::RichClub },
        { CorticalAreaId::AtlSem, CorticalAreaId::EcMem, 8u, 15u, EcRouteDirection::Feedforward,
          EcRouteTractClass::Hippocampal },
    } };

    // EcRouteFields names only the target column, so a route also keeps its source area; ec_stream is kNone except
    // for a route into EC_MEM.
    struct StsAtlVlpfcRoute
    {
        CorticalAreaId src_area = CorticalAreaId::V1Ret;
        EcStreamKind ec_stream = EcStreamKind::kNone;
        EcRouteFields fields{};
    };
    using StsAtlVlpfcRoutes = std::array<StsAtlVlpfcRoute, kStsAtlVlpfcRouteClasses.size()>;

    struct StsAtlVlpfcStepInput
    {
        const float* drive_v = nullptr;  // V2_IT current of every STS_BIND neuron, finite and >= 0.
        const float* drive_a = nullptr;  // A1_AUD current of every STS_BIND neuron, finite and >= 0.
        size_t drive_count = 0u;         // Must equal sts_neurons.
        double t_vision_ms = 0.0;        // CLOCK_MONOTONIC of the two inputs, finite and >= 0.
        double t_audio_ms = 0.0;
        float dt_step_ms = 0.0f;       // Time since the previous step: only the trace decay uses it.
        bool binding_allowed = false;  // BioRuntimeStage::crossmodal_binding_allowed(): false after a saccade.
        std::array<float, kIntentReadoutT0SliceLen> t0_vlpfc_slice_activity{};
        bool bg_speech_disinhibited = false;  // BG Ch 2 (kBgChSpeechGate), read only.
        bool stn_brake_fired = false;
    };

    struct StsAtlVlpfcStepOutput
    {
        uint32_t sts_active = 0u;
        uint32_t atl_active = 0u;
        bool tbw_in_window = false;
        bool binding_suppressed = false;  // binding_allowed was false.
        IntentReadoutOutput readout{};
    };

    // Score of one neuron in the k-WTA.
    struct ScoredNeuron
    {
        float score = 0.0f;
        uint32_t idx = 0u;
    };

    // What one step hands over to the next.
    struct StsAtlVlpfcState
    {
        std::vector<float> sts_trace;
        std::vector<uint32_t> sts_active;  // Spiking neurons of the last step, ascending.
        std::vector<uint32_t> atl_active;
        IntentReadoutHotState vlpfc_readout{};
    };

    // Read-only after init().
    struct StsAtlVlpfcLut
    {
        std::vector<uint16_t> sts_to_atl;    // sts_neurons rows of sts_atl_fanout distinct ATL_SEM neurons.
        std::vector<uint16_t> atl_to_vlpfc;  // One VLPFC_E neuron per ATL_SEM neuron.
    };

    // Working buffers of step(): their content means nothing between two steps.
    struct StsAtlVlpfcScratch
    {
        std::vector<float> next_trace;
        std::vector<ScoredNeuron> candidates;
        std::vector<uint16_t> atl_hits;
        std::vector<uint32_t> next_sts_active;
        std::vector<uint32_t> next_atl_active;
        std::vector<uint32_t> vlpfc_spikes;
    };

    Status validate_sts_atl_vlpfc_config( const StsAtlVlpfcConfig& cfg ) noexcept;

    // Bytes the wire allocates for a valid cfg (uint64_t sums: at most 18432 * 20480 table entries, no overflow).
    StsAtlVlpfcMemoryBytes sts_atl_vlpfc_memory_bytes( const StsAtlVlpfcConfig& cfg ) noexcept;

    // Traces + tables <= 587,202 B, and W_hot <= 768 KiB for the four Profile A1 columns with one and two SDR banks
    // (Col 14 <= 635,187 B). out is written on success only.
    Status verify_sts_atl_vlpfc_budgets( const StsAtlVlpfcConfig& cfg, StsAtlVlpfcBudgetReport& out ) noexcept;

    // drive_v + drive_a + alpha * drive_v * drive_a, each operation rounded on its own (no fused multiply-add).
    float sts_conjunctive_score( float drive_v, float drive_a, float bilinear_alpha ) noexcept;

    // exp(-dt / tau), and exactly 0 from dt = 80 tau on. Returns 0 on an invalid argument.
    float sts_trace_decay( float dt_step_ms, float trace_tau_ms ) noexcept;

    // True when dt_av = t_audio - t_vision lies in [-tbw_audio_leads_ms, +tbw_vision_leads_ms].
    bool sts_tbw_in_window( const StsAtlVlpfcConfig& cfg, double t_vision_ms, double t_audio_ms ) noexcept;

    // One template route per class, with the middle delay of its range: active, neither learnable nor plasticity-gated.
    // The caller sets local_post and src_module for every edge. weight_q (Q8.7 pA) must be > 0.
    Status make_sts_atl_vlpfc_canonical_routes( int16_t weight_q, StsAtlVlpfcRoutes& out ) noexcept;

    // Every route: a known area pair, the delay range, direction and tract of its class, active, excitatory, a target
    // inside the Profile A1 column, a lossless pack_ec_route64(), and ATL_SEM -> EC_MEM on the LEC "what" stream only.
    Status verify_sts_atl_vlpfc_routes( const StsAtlVlpfcRoute* routes, size_t count ) noexcept;

    class StsAtlVlpfcWire : private NonMovable<StsAtlVlpfcWire>
    {
    public:
        // Checks cfg and its budget, builds the tables and allocates every buffer. On an error a wire that was
        // already initialized stays as it was.
        Status init( const StsAtlVlpfcConfig& cfg ) noexcept;

        // Clears the traces, the active lists and the readout; the tables stay.
        void reset() noexcept;

        // One macro-step. A closed gate (binding_allowed == false, or outside the binding window) lets the traces and the
        // readout decay and gives no spike. On an error neither the state nor out changes.
        Status step( const StsAtlVlpfcStepInput& in, StsAtlVlpfcStepOutput& out ) noexcept;

        bool is_initialized() const noexcept { return initialized_; }
        const StsAtlVlpfcConfig& config() const noexcept { return cfg_; }
        const StsAtlVlpfcState& state() const noexcept { return state_; }
        const StsAtlVlpfcLut& lut() const noexcept { return lut_; }

        // Bytes really held by the buffers; all 0 before init().
        StsAtlVlpfcMemoryBytes allocated_bytes() const noexcept;

    private:
        Status integrate_sts( const StsAtlVlpfcStepInput& in, bool gate_open ) noexcept;
        void project_sts_to_atl() noexcept;
        void project_atl_to_vlpfc() noexcept;

        bool initialized_ = false;
        StsAtlVlpfcConfig cfg_{};
        StsAtlVlpfcState state_{};
        StsAtlVlpfcLut lut_{};
        StsAtlVlpfcScratch scratch_{};
    };
}  // namespace BIOCORE_FLAVOUR_NS

    // ODR marker in the outer namespace: its mangling does not depend on the flavour, so a double link fails.
    void sts_atl_vlpfc_wire_one_flavour_per_binary() noexcept;
}  // namespace biocore
