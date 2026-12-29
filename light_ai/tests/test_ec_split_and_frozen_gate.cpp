// SPDX-License-Identifier: MIT
// tests/test_ec_split_and_frozen_gate.cpp
// Unit tests for Col 8 EC_MEM split-stream check and Frozen-Core Feedback Gate.

#include <array>
#include <cstdint>
#include <limits>

#include "biocore/ec_split_and_frozen_gate.hpp"
#include "check.hpp"
#include "suites.hpp"

namespace
{
    using biocore::CorticalAreaId;
    using biocore::EcRouteEdge;
    using biocore::EcSplitStreamReport;
    using biocore::EcStreamKind;
    using biocore::FeedbackSourceKind;
    using biocore::FrozenCoreFeedbackGateInput;

    void check_ec_split_stream_canonical_and_determinism( TestRun& t )
    {
        const auto routes = biocore::make_profile_a1_ec_split_routes();
        EcSplitStreamReport r1 {};
        EcSplitStreamReport r2 {};
        CHECK( t, biocore::verify_ec_mem_split_stream( routes.data(), routes.size(), r1 ).ok() );
        CHECK( t, biocore::verify_ec_mem_split_stream( routes.data(), routes.size(), r2 ).ok() );
        CHECK( t, r1.profile_a1_ok );
        CHECK( t, r1.passed );
        CHECK_EQ( t, r1.lec_what_edges, 2u );
        CHECK_EQ( t, r1.mec_where_edges, 1u );
        CHECK_EQ( t, r1.leakage_edges, 0u );
        CHECK_EQ( t, r1.invalid_edges, 0u );
        // Bit-exact deterministic replay.
        CHECK_EQ( t, r1.lec_what_edges, r2.lec_what_edges );
        CHECK_EQ( t, r1.mec_where_edges, r2.mec_where_edges );
        CHECK_EQ( t, r1.leakage_edges, r2.leakage_edges );
        CHECK_EQ( t, r1.invalid_edges, r2.invalid_edges );
    }

    void check_ec_split_stream_fail_closed_leakage_and_invalid( TestRun& t )
    {
        // Null/empty must fail closed without mutating out_report.
        EcSplitStreamReport untouched {};
        untouched.lec_what_edges = 99u;
        CHECK_EQ( t, biocore::verify_ec_mem_split_stream( nullptr, 0u, untouched ).code(), Errc::Invalid );
        CHECK_EQ( t, untouched.lec_what_edges, 99u );

        // Cross-stream leakage: V2_IT routed into MEC ("where") must fail closed.
        auto leak_what_to_where = biocore::make_profile_a1_ec_split_routes();
        leak_what_to_where[0].target_stream = EcStreamKind::kMecWhere;
        EcSplitStreamReport rep_leak1 {};
        CHECK_EQ(
            t,
            biocore::verify_ec_mem_split_stream( leak_what_to_where.data(), leak_what_to_where.size(), rep_leak1 ).code(),
            Errc::Invalid );
        CHECK( t, !rep_leak1.passed );
        CHECK_EQ( t, rep_leak1.leakage_edges, 1u );

        // Cross-stream leakage: PAR_ATT routed into LEC ("what") must fail closed.
        auto leak_where_to_what = biocore::make_profile_a1_ec_split_routes();
        leak_where_to_what[2].target_stream = EcStreamKind::kLecWhat;
        EcSplitStreamReport rep_leak2 {};
        CHECK_EQ(
            t,
            biocore::verify_ec_mem_split_stream( leak_where_to_what.data(), leak_where_to_what.size(), rep_leak2 ).code(),
            Errc::Invalid );
        CHECK( t, !rep_leak2.passed );
        CHECK_EQ( t, rep_leak2.leakage_edges, 1u );

        // Unauthorized source area (V1_RET -> EC_MEM) must be caught as leakage.
        const std::array<EcRouteEdge, 4u> extra_unauth = {
            EcRouteEdge { CorticalAreaId::V2It, CorticalAreaId::EcMem, EcStreamKind::kLecWhat, 1.0f },
            EcRouteEdge { CorticalAreaId::AtlSem, CorticalAreaId::EcMem, EcStreamKind::kLecWhat, 1.0f },
            EcRouteEdge { CorticalAreaId::ParAtt, CorticalAreaId::EcMem, EcStreamKind::kMecWhere, 1.0f },
            EcRouteEdge { CorticalAreaId::V1Ret, CorticalAreaId::EcMem, EcStreamKind::kLecWhat, 0.5f },
        };
        EcSplitStreamReport rep_unauth {};
        CHECK_EQ( t, biocore::verify_ec_mem_split_stream( extra_unauth.data(), extra_unauth.size(), rep_unauth ).code(), Errc::Invalid );
        CHECK_EQ( t, rep_unauth.leakage_edges, 1u );

        // NaN / Inf / non-positive weight must fail closed.
        auto bad_nan = biocore::make_profile_a1_ec_split_routes();
        bad_nan[1].weight = std::numeric_limits<float>::quiet_NaN();
        EcSplitStreamReport rep_nan {};
        CHECK_EQ( t, biocore::verify_ec_mem_split_stream( bad_nan.data(), bad_nan.size(), rep_nan ).code(), Errc::Invalid );
        CHECK_EQ( t, rep_nan.invalid_edges, 1u );

        auto bad_inf = biocore::make_profile_a1_ec_split_routes();
        bad_inf[2].weight = std::numeric_limits<float>::infinity();
        EcSplitStreamReport rep_inf {};
        CHECK_EQ( t, biocore::verify_ec_mem_split_stream( bad_inf.data(), bad_inf.size(), rep_inf ).code(), Errc::Invalid );
        CHECK_EQ( t, rep_inf.invalid_edges, 1u );

        // Missing MEC stream must fail closed.
        const std::array<EcRouteEdge, 2u> lec_only = {
            EcRouteEdge { CorticalAreaId::V2It, CorticalAreaId::EcMem, EcStreamKind::kLecWhat, 1.0f },
            EcRouteEdge { CorticalAreaId::AtlSem, CorticalAreaId::EcMem, EcStreamKind::kLecWhat, 1.0f },
        };
        EcSplitStreamReport rep_missing {};
        CHECK_EQ( t, biocore::verify_ec_mem_split_stream( lec_only.data(), lec_only.size(), rep_missing ).code(), Errc::Invalid );
        CHECK_EQ( t, rep_missing.mec_where_edges, 0u );
        CHECK( t, !rep_missing.passed );
    }

    void check_frozen_core_feedback_gate_contracts( TestRun& t )
    {
        // Feedback disabled: no-op pass regardless of da_stdp_gate.
        FrozenCoreFeedbackGateInput disabled {};
        disabled.feedback_enabled = false;
        disabled.da_stdp_gate = 1u;
        CHECK( t, biocore::check_frozen_core_feedback_gate( disabled ).ok() );

        // Feedback enabled with unknown source: fail closed.
        FrozenCoreFeedbackGateInput unknown_src {};
        unknown_src.feedback_enabled = true;
        unknown_src.source = FeedbackSourceKind::kNone;
        unknown_src.da_stdp_gate = 0u;
        CHECK_EQ( t, biocore::check_frozen_core_feedback_gate( unknown_src ).code(), Errc::Invalid );

        // Wave 8 FastPredictorFeedback with frozen core locked: da_stdp_gate == 0 passes, == 1 fails closed.
        FrozenCoreFeedbackGateInput w8_locked_ok {};
        w8_locked_ok.feedback_enabled = true;
        w8_locked_ok.source = FeedbackSourceKind::kFastPredictorWave8;
        w8_locked_ok.frozen_core_unlocked = false;
        w8_locked_ok.da_stdp_gate = 0u;
        CHECK( t, biocore::check_frozen_core_feedback_gate( w8_locked_ok ).ok() );

        FrozenCoreFeedbackGateInput w8_locked_bad = w8_locked_ok;
        w8_locked_bad.da_stdp_gate = 1u;
        CHECK_EQ( t, biocore::check_frozen_core_feedback_gate( w8_locked_bad ).code(), Errc::Invalid );

        // Self-speech babble P2 with frozen core locked: da_stdp_gate == 1 fails closed.
        FrozenCoreFeedbackGateInput babble_bad {};
        babble_bad.feedback_enabled = true;
        babble_bad.source = FeedbackSourceKind::kSelfSpeechBabbleP2;
        babble_bad.frozen_core_unlocked = false;
        babble_bad.da_stdp_gate = 1u;
        CHECK_EQ( t, biocore::check_frozen_core_feedback_gate( babble_bad ).code(), Errc::Invalid );

        // Unlocked frozen core allows da_stdp_gate == 1.
        FrozenCoreFeedbackGateInput unlocked_ok = w8_locked_bad;
        unlocked_ok.frozen_core_unlocked = true;
        CHECK( t, biocore::check_frozen_core_feedback_gate( unlocked_ok ).ok() );

        // Enforce helper clamps da_stdp_gate to 0 while locked and preserves it when disabled or unlocked.
        CHECK_EQ( t, biocore::enforce_frozen_core_da_stdp_gate( true, false, 1u ), 0u );
        CHECK_EQ( t, biocore::enforce_frozen_core_da_stdp_gate( false, false, 1u ), 1u );
        CHECK_EQ( t, biocore::enforce_frozen_core_da_stdp_gate( true, true, 1u ), 1u );
    }
}  // namespace

void test_ec_split_and_frozen_gate( TestRun& t )
{
    check_ec_split_stream_canonical_and_determinism( t );
    check_ec_split_stream_fail_closed_leakage_and_invalid( t );
    check_frozen_core_feedback_gate_contracts( t );
}
