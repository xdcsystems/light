// light_ai_tests_tsan: the 15 threaded suites only (sibling unthreaded suites are linked in
// but not run here), built with -fsanitize=thread (tests/CMakeLists.txt). A data race makes
// TSan exit non-zero. Arguments (a suite filter, --repeat N): tests/suite_runner.hpp,
// e.g. light_ai_tests_tsan --repeat 200.

#include <iostream>

#include "check.hpp"
#include "suite_runner.hpp"
#include "suites.hpp"

// NOLINTNEXTLINE(misc-const-correctness): the standard fixes the type of main's argv as char**
int main( int argc, char** argv )
{
    const Suite suites[] = {
        { "source_threads", &test_source_threads },
        { "source_prober_threads", &test_source_prober_threads },
        { "preview_ring_threads", &test_preview_ring_threads },
        { "packet_queue_threads", &test_packet_queue_threads },
        { "session_gate_threads", &test_session_gate_threads },
        { "pi_mutex", &test_pi_mutex },
        { "async_log_sink_threads", &test_async_log_sink_threads },
        { "infer_slot_threads", &test_infer_slot_threads },
        { "stream_output_threads", &test_stream_output_threads },
        { "tcp_pull_threads", &test_tcp_pull_threads },
        { "rtsp_jitter_threads", &test_rtsp_jitter_threads },
        { "ipc_mpmc_tsan", &test_ipc_mpmc_tsan },
        { "bio_engine_threads", &test_bio_engine_threads },
        { "audio_ring_threads", &test_audio_ring_threads },
        { "voice_sink_vocos_aec", &test_voice_sink_vocos_aec },
        { "companion_s2s_threads", &test_companion_s2s_threads },
        { "vision_latent_sdr_threads", &test_vision_latent_sdr_threads },
        { "vocos_contract", &test_vocos_contract },
        { "voice_backup_worker", &test_voice_backup_worker },
        { "bio_runtime_stage", &test_bio_runtime_stage },
        { "bion_checkpoint_worker", &test_bion_checkpoint_worker },
        { "voice_scenarios_probe", &test_voice_scenarios_probe },
        { "fast_predictor_w8_01", &test_fast_predictor_w8_01 },
        { "ewc_sleep_guard", &test_ewc_sleep_guard },
        { "schema_consolidation_gate", &test_schema_consolidation_gate },
        { "sts_atl_vlpfc_wire", &test_sts_atl_vlpfc_wire },
        { "bio_freeze_guards", &test_bio_freeze_guards },
    };
    return run_suites( "light_ai_tests_tsan", suites, argc, argv, std::cout, std::cerr );
}
