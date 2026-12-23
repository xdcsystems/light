// SPDX-License-Identifier: MIT
// include/audio/ec_index_calib_sprt.hpp
// PR-W4-08 (PR-EC-INDEX-CALIB-SPRT): Entorhinal Cortex (EC) learnable sparse out-list index
// (10x300 modules, F=100, <= 2.29 MiB), Wald SPRT intent readout (alpha=1%, beta=2%,
// Risk #19 ASN/p95 fail-closed gate, clarify-only fallback), and event-driven intent->recall.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "app/memory_index_bridge.hpp"
#include "audio/voice_sdr_zipformer.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace light_ai::audio
{

constexpr uint32_t kEcNumGroups = 10u;
constexpr uint32_t kEcModulesPerGroup = 300u;
constexpr uint32_t kEcSMax = kEcNumGroups * kEcModulesPerGroup;  // 3,000 modules
constexpr uint32_t kEcFanout = 100u;                             // F = 100 out-list edges / module
constexpr std::size_t kEcEntryBytes = 8u;
constexpr std::size_t kEcInterfaceBytes =
    static_cast<std::size_t>( kEcSMax ) * static_cast<std::size_t>( kEcFanout ) * kEcEntryBytes;  // 2,400,000 B = 2.2888 MiB
constexpr std::size_t kEcInterfaceBudgetBytes = 2401239u;  // 2.29 MiB hard ceiling
constexpr std::size_t kEcBenchBudgetBytes = 16u * 1024u * 1024u;  // 16 MiB stand budget

static_assert( kEcInterfaceBytes == 2400000u, "EC interface must be 3000 x 100 x 8 B = 2,400,000 B" );
static_assert( kEcInterfaceBytes <= kEcInterfaceBudgetBytes, "EC interface exceeds 2.29 MiB budget" );

constexpr uint32_t kEcMaxIntents = 16u;
constexpr uint32_t kEcMinRecordsPerIntent = 50u;
constexpr uint32_t kEcProtocolDays = 7u;
constexpr uint32_t kEcCvFolds = 5u;
constexpr double kEcMinCvAccuracy = 0.85;
constexpr double kEcMaxInt8ParityDropPp = 2.0;
constexpr double kEcMaxGini = 0.25;
constexpr uint16_t kEcUnusedBit = 0xFFFFu;
constexpr uint8_t kEcFlagActive = 0x01u;
constexpr uint8_t kEcFlagLearnable = 0x02u;

// Wald SPRT analytical constants for alpha = 0.01, beta = 0.02 (Master Plan v1.5, Risk #19).
constexpr double kSprtAlpha = 0.01;
constexpr double kSprtBeta = 0.02;
constexpr double kSprtLnA = 4.584967478670572;          // ln((1 - beta) / alpha) = ln(98) ~ 4.5850
constexpr double kSprtLnB = -3.901972669574645;         // ln(beta / (1 - alpha)) = ln(2/99) ~ -3.9020
constexpr double kSprtExpectedSnH1 = 4.415228675705668; // (1 - beta)*lnA + beta*lnB ~ 4.4152
constexpr uint32_t kSprtWindowMs = 10u;
constexpr uint32_t kSprtZipformerChunkMs = 160u;        // Zipformer streaming chunk cadence
constexpr uint32_t kSprtP50FastMaxWindows = 15u;        // 150 ms
constexpr uint32_t kSprtP95MaxWindows = 30u;            // 300 ms fail-closed gate
constexpr uint32_t kSprtZipformerP95MaxWindows = 2u;    // 320 ms (2 x 160 ms Zipformer chunks)
constexpr double kBiocoreRequiredDtMs = 0.5;
constexpr double kBiocoreDtToleranceMs = 1e-9;

enum class SprtCadenceMode : uint8_t
{
    CorticalSdr10Ms = 0u,
    ZipformerChunk160Ms = 1u
};
constexpr double kSprtMinMuP50Fast = 0.294348578380378; // 4.415229 / 15 >= 0.2943 / window
constexpr double kSprtMinMuP50Max = 0.147174289190189;  // 4.415229 / 30 >= 0.1472 / window
constexpr uint32_t kSprtMinNegWindows = 10000u;
constexpr double kSprtClarifyMinMargin = 0.15;          // Matches biocore::kSleepMinReadoutMargin
constexpr double kSprtClarifyMinProb = 0.50;

struct alignas( 8 ) EcOutEntry
{
    uint16_t src_bit = kEcUnusedBit;
    uint16_t intent_id = 0u;
    int16_t weight_q11 = 0;
    int8_t weight_i8 = 0;
    uint8_t flags = 0u;
};

static_assert( sizeof( EcOutEntry ) == kEcEntryBytes, "EcOutEntry must be exactly 8 bytes" );

struct EcIndexConfig
{
    uint32_t num_intents = 8u;
    uint32_t s_max = kEcSMax;
    uint32_t fanout = kEcFanout;
    uint32_t min_records_per_intent = kEcMinRecordsPerIntent;
    double max_gini = kEcMaxGini;
    bool use_learnable_out_lists = true;
};

struct EcCalibMetrics
{
    double c_rc = 0.0;
    double c_hbp = 0.0;
    double gini_overall = 0.0;
    std::array<double, kEcNumGroups> gini_per_group {};
    std::size_t interface_bytes = 0u;
    bool budget_ok = false;
};

struct WilsonCi
{
    double rate = 0.0;
    double lower = 0.0;
    double upper = 0.0;
};

struct CvParityReport
{
    double fp32_acc = 0.0;
    WilsonCi fp32_ci {};
    double int8_acc = 0.0;
    WilsonCi int8_ci {};
    double parity_drop_pp = 0.0;
    bool cv_pass = false;
    bool parity_pass = false;
};

enum class SprtDecision : uint8_t
{
    Undecided = 0u,
    AcceptH1Recall = 1u,
    RejectH0 = 2u,
    FallbackClarifyOnly = 3u
};

struct SprtConfig
{
    double alpha = kSprtAlpha;
    double beta = kSprtBeta;
    double ln_a = kSprtLnA;
    double ln_b = kSprtLnB;
    uint32_t window_ms = kSprtWindowMs;
    uint32_t max_windows_p95 = kSprtP95MaxWindows;
    double clarify_min_margin = kSprtClarifyMinMargin;
    double clarify_min_prob = kSprtClarifyMinProb;
};

struct SprtState
{
    double llr_sum = 0.0;
    uint32_t windows = 0u;
    double mu_per_window = 0.0;
    SprtDecision decision = SprtDecision::Undecided;
    bool trigger_recall = false;
    bool clarify_only = false;
};

struct IntentRecallResult
{
    bool recalled = false;
    bool clarify_required = false;
    app::MemoryBridgeEntry entry {};
};

struct RivalryReport
{
    uint32_t total_trials = 0u;
    uint32_t ambig_clarify_count = 0u;
    uint32_t ambig_blind_recalls = 0u;
    uint32_t double_triggers = 0u;
    uint32_t clean_wins = 0u;
    bool pass = false;
};

struct SprtEvalReport
{
    double mean_mu_per_win = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    uint32_t pos_trials = 0u;
    uint32_t pos_accepted = 0u;
    uint32_t neg_windows_tested = 0u;
    uint32_t false_alarms = 0u;
    WilsonCi fa_ci {};
    uint32_t clarify_fallbacks = 0u;
    bool pass = false;
};

struct ThreeTurnDialogueReport
{
    uint32_t episodes_tested = 0u;
    uint32_t turn1_stored = 0u;
    uint32_t turn2_false_alarms = 0u;
    uint32_t turn3_recalls_ok = 0u;
    double turn3_p95_ms = 0.0;
    bool pass = false;
};

class EcIndexTable : private NonCopyable<EcIndexTable>
{
public:
    Status configure( const EcIndexConfig& cfg ) noexcept;
    Status train_out_lists( const SdrCode* sdrs, const uint32_t* labels, std::size_t count,
                            uint64_t seed ) noexcept;
    void quantize_int8() noexcept;

    Status score_intents( const SdrCode& sdr, bool use_int8,
                          std::array<float, kEcMaxIntents>& out_scores ) const noexcept;
    Status predict_intent( const SdrCode& sdr, bool use_int8, uint32_t& out_intent, float& out_margin,
                           uint32_t& out_module_id ) noexcept;
    Status measure_metrics( const SdrCode* queries, const uint32_t* labels, std::size_t count,
                            bool use_int8, EcCalibMetrics& out ) noexcept;

    void reset_hit_counters() noexcept;
    std::size_t interface_bytes() const noexcept;
    bool configured() const noexcept;
    bool trained() const noexcept;
    const EcIndexConfig& config() const noexcept;

private:
    void populate_module_learnable( uint32_t mod_id, uint32_t intent_id,
                                    const std::array<float, kSdrDim>& diff_weights,
                                    uint64_t seed ) noexcept;
    void populate_module_random( uint32_t mod_id, uint32_t intent_id, uint64_t seed ) noexcept;
    float score_single_module( uint32_t mod_id, const SdrCode& sdr, bool use_int8 ) const noexcept;
    uint32_t select_stratum_module( uint32_t intent_id, const SdrCode& sdr, bool use_int8 ) const noexcept;

    EcIndexConfig cfg_ {};
    bool configured_ = false;
    bool trained_ = false;
    std::vector<EcOutEntry> entries_;
    std::array<uint16_t, kEcSMax> module_intent_ {};
    std::array<uint32_t, kEcSMax> module_hits_ {};
    std::array<float, kEcMaxIntents> intent_int8_scales_ {};
};

class WaldSprtReadout
{
public:
    Status configure( const SprtConfig& cfg ) noexcept;
    void reset() noexcept;
    Status step_window( double delta_llr, double top1_prob, double margin,
                        SprtDecision& out_decision ) noexcept;

    SprtState state() const noexcept;
    const SprtConfig& config() const noexcept;
    bool configured() const noexcept;

private:
    SprtConfig cfg_ {};
    SprtState state_ {};
    bool configured_ = false;
};

SdrCode synthesize_intent_sdr( uint32_t intent_id, uint32_t num_intents, uint32_t day,
                               double dropout_rate, uint64_t& rng ) noexcept;

uint32_t sprt_cadence_window_ms( SprtCadenceMode mode ) noexcept;
Status configure_sprt_cadence( SprtCadenceMode mode, SprtConfig& out_cfg ) noexcept;
Status validate_biocore_dt_ms_strict( double dt_ms ) noexcept;

double compute_gini_coefficient( const uint32_t* counts, std::size_t n ) noexcept;
WilsonCi compute_wilson_95_ci( uint32_t successes, uint32_t trials ) noexcept;

Status trigger_intent_recall( const WaldSprtReadout& sprt, uint64_t tier0_key, uint8_t expected_modality,
                              const app::MemoryIndexBridge& bridge, IntentRecallResult& out ) noexcept;

Status run_5fold_stratified_cv( const SdrCode* sdrs, const uint32_t* labels, std::size_t count,
                                uint32_t num_intents, bool use_learnable, uint64_t seed,
                                CvParityReport& out ) noexcept;

Status evaluate_sprt_asn_and_fa( const EcIndexTable& index, const SprtConfig& cfg, uint32_t pos_trials,
                                 uint32_t neg_windows, double noise_sigma, uint64_t seed,
                                 SprtEvalReport& out ) noexcept;

Status evaluate_rivalry( const EcIndexTable& index, const SprtConfig& cfg, uint32_t trials_per_alpha,
                         uint64_t seed, RivalryReport& out ) noexcept;

Status run_three_turn_recall_dialogue( const EcIndexTable& index, app::MemoryIndexBridge& bridge,
                                       const SprtConfig& sprt_cfg, uint32_t num_episodes, uint64_t seed,
                                       ThreeTurnDialogueReport& out ) noexcept;

}  // namespace light_ai::audio
