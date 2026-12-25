// SPDX-License-Identifier: MIT
// src/audio/vocos_rknn_backend.cpp
// RKNN NPU CORE_2 backend for Vocos FP16 synthesis (zero post-init heap allocs, trap #329 serialized).

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>

#include "audio/vocos_rknn_backend.hpp"
#include "core/log.hpp"

namespace light_ai::audio
{

namespace
{

Status vocos_frame_synth_trampoline( void* const ctx,
                                     const uint16_t* const mel_100_fp16,
                                     const float gain_scale,
                                     uint16_t* const out_mag_513_fp16,
                                     uint16_t* const out_phase_513_fp16 ) noexcept
{
    auto* const self = static_cast<VocosRknnBackend*>( ctx );
    if ( self == nullptr )
        return make_status( Errc::Invalid, "VocosRknnBackend context is null" );
    return self->synth_frame( mel_100_fp16, gain_scale, out_mag_513_fp16, out_phase_513_fp16 );
}

Status vocos_window_synth_trampoline( void* const ctx,
                                      const uint16_t* const mel_frames_fp16,
                                      const std::size_t frame_count,
                                      const float gain_scale,
                                      uint16_t* const out_mag_fp16,
                                      const std::size_t out_mag_elems,
                                      uint16_t* const out_phase_fp16,
                                      const std::size_t out_phase_elems ) noexcept
{
    auto* const self = static_cast<VocosRknnBackend*>( ctx );
    if ( self == nullptr )
        return make_status( Errc::Invalid, "VocosRknnBackend context is null" );
    return self->synth_window(
        mel_frames_fp16, frame_count, gain_scale, out_mag_fp16, out_mag_elems, out_phase_fp16, out_phase_elems );
}

Status validate_engine_vocos_contract( const RknnEngine& eng, VocosIoContract& out_contract ) noexcept
{
    const auto& out_attrs = eng.output_attrs();
    if ( out_attrs.empty() || out_attrs.size() > 2u )
        return make_status( Errc::Invalid, "Vocos RKNN model must expose 1 or 2 outputs" );

    const rknn_tensor::TensorAttrDesc in_desc = rknn_tensor::to_attr_desc( eng.input_attr() );
    std::array<rknn_tensor::TensorAttrDesc, 2u> out_descs {};
    for ( std::size_t i = 0u; i < out_attrs.size(); ++i )
        out_descs[i] = rknn_tensor::to_attr_desc( out_attrs[i] );
    return validate_vocos_io_contract( in_desc, out_descs.data(), out_attrs.size(), out_contract );
}

Status run_vocos_engine_locked( RknnEngine& eng, const Log& log ) noexcept
{
    const Status bind_st = eng.bind_input_slot( 0 );
    if ( !bind_st.ok() )
        return bind_st;
    eng.sync_input_to_device( 0 );
    try
    {
        return eng.run();
    }
    catch ( const std::exception& e )
    {
        log.error() << "VocosRknnBackend::run threw: " << e.what() << '\n';
        return make_status( Errc::Failed, "Vocos RKNN inference threw exception" );
    }
}

}  // namespace

Status vocos_serialized_load_cb( const void* const raw_ctx ) noexcept
{
    const auto* const call = static_cast<const VocosRknnLoadCall*>( raw_ctx );
    if ( call == nullptr || call->backend == nullptr || call->model_path == nullptr || call->npu == nullptr )
        return make_status( Errc::Invalid, "VocosRknnLoadCall is null" );
    return call->backend->load_locked( call->model_path, *call->npu, call->require_dma32 );
}

Status vocos_serialized_unload_cb( const void* const raw_ctx ) noexcept
{
    const auto* const call = static_cast<const VocosRknnUnloadCall*>( raw_ctx );
    if ( call == nullptr || call->backend == nullptr )
        return make_status( Errc::Invalid, "VocosRknnUnloadCall is null" );
    call->backend->unload_locked();
    return {};
}

Status vocos_serialized_run_cb( const void* const raw_ctx ) noexcept
{
    const auto* const call = static_cast<const VocosRknnSynthCall*>( raw_ctx );
    if ( call == nullptr || call->backend == nullptr )
        return make_status( Errc::Invalid, "VocosRknnSynthCall is null" );
    return call->backend->synth_frame_locked(
        call->mel_100_fp16, call->gain_scale, call->out_mag_513_fp16, call->out_phase_513_fp16 );
}

Status vocos_serialized_run_window_cb( const void* const raw_ctx ) noexcept
{
    const auto* const call = static_cast<const VocosRknnWindowSynthCall*>( raw_ctx );
    if ( call == nullptr || call->backend == nullptr )
        return make_status( Errc::Invalid, "VocosRknnWindowSynthCall is null" );
    return call->backend->synth_window_locked( call->mel_frames_fp16, call->frame_count, call->gain_scale,
                                               call->out_mag_fp16, call->out_mag_elems, call->out_phase_fp16,
                                               call->out_phase_elems );
}

Status VocosRknnBackend::load( const std::string_view model_path,
                               VoiceNpuStage& npu,
                               const bool require_dma32 ) noexcept
{
    if ( model_path.empty() )
        return make_status( Errc::Invalid, "Vocos RKNN model path is empty" );
    unload();
    std::string path_str;
    try
    {
        path_str.assign( model_path );
    }
    catch ( const std::exception& e )
    {
        log_.error() << "VocosRknnBackend::load failed: " << e.what() << '\n';
        return make_status( Errc::Failed, "Vocos RKNN model path copy failed" );
    }
    VocosRknnLoadCall call {};
    call.backend = this;
    call.model_path = path_str.c_str();
    call.npu = &npu;
    call.require_dma32 = require_dma32;
    return npu.run_serialized_core2( &vocos_serialized_load_cb, &call );
}

Status VocosRknnBackend::load_locked( const char* const model_path,
                                      VoiceNpuStage& npu,
                                      const bool require_dma32 ) noexcept
{
    try
    {
        engine_.emplace( model_path, log_ );
        const Status mask_st = engine_->set_core_mask( rknn_tensor::kCoreMask2 );
        if ( !mask_st.ok() )
        {
            unload_locked();
            return mask_st;
        }
        const Status io_st = engine_->setup_io( true, 1, InputLayout::GenericTensor, require_dma32 );
        if ( !io_st.ok() )
        {
            unload_locked();
            return io_st;
        }
        VocosIoContract next_contract {};
        const Status c_st = validate_engine_vocos_contract( *engine_, next_contract );
        if ( !c_st.ok() )
        {
            unload_locked();
            return c_st;
        }
        contract_ = next_contract;
        npu_ = &npu;
        return {};
    }
    catch ( const std::exception& e )
    {
        log_.error() << "VocosRknnBackend::load failed: " << e.what() << '\n';
        unload_locked();
        return make_status( Errc::Failed, "Vocos RKNN model load failed" );
    }
}

void VocosRknnBackend::unload() noexcept
{
    if ( engine_.has_value() && npu_ != nullptr )
    {
        VocosRknnUnloadCall call {};
        call.backend = this;
        const Status st = npu_->run_serialized_core2( &vocos_serialized_unload_cb, &call );
        if ( st.ok() )
            return;
    }
    unload_locked();
}

void VocosRknnBackend::unload_locked() noexcept
{
    engine_.reset();
    contract_ = VocosIoContract {};
    npu_ = nullptr;
}

Status VocosRknnBackend::synth_frame( const uint16_t* const mel_100_fp16,
                                      const float gain_scale,
                                      uint16_t* const out_mag_513_fp16,
                                      uint16_t* const out_phase_513_fp16 ) noexcept
{
    if ( !loaded() )
        return make_status( Errc::Absent, "VocosRknnBackend not loaded" );
    if ( mel_100_fp16 == nullptr || out_mag_513_fp16 == nullptr || out_phase_513_fp16 == nullptr )
        return make_status( Errc::Invalid, "Vocos synth buffer pointer is null" );
    if ( !std::isfinite( gain_scale ) || gain_scale < 0.0f )
        return make_status( Errc::Invalid, "Vocos gain_scale must be finite and non-negative" );
    VocosRknnSynthCall call {};
    call.backend = this;
    call.mel_100_fp16 = mel_100_fp16;
    call.gain_scale = gain_scale;
    call.out_mag_513_fp16 = out_mag_513_fp16;
    call.out_phase_513_fp16 = out_phase_513_fp16;
    return npu_->run_serialized_core2( &vocos_serialized_run_cb, &call );
}

Status VocosRknnBackend::synth_window( const uint16_t* const mel_frames_fp16,
                                       const std::size_t frame_count,
                                       const float gain_scale,
                                       uint16_t* const out_mag_fp16,
                                       const std::size_t out_mag_elems,
                                       uint16_t* const out_phase_fp16,
                                       const std::size_t out_phase_elems ) noexcept
{
    if ( !loaded() )
        return make_status( Errc::Absent, "VocosRknnBackend not loaded" );
    if ( mel_frames_fp16 == nullptr || out_mag_fp16 == nullptr || out_phase_fp16 == nullptr )
        return make_status( Errc::Invalid, "Vocos window synth buffer pointer is null" );
    if ( !std::isfinite( gain_scale ) || gain_scale < 0.0f )
        return make_status( Errc::Invalid, "Vocos gain_scale must be finite and non-negative" );
    VocosRknnWindowSynthCall call {};
    call.backend = this;
    call.mel_frames_fp16 = mel_frames_fp16;
    call.frame_count = frame_count;
    call.gain_scale = gain_scale;
    call.out_mag_fp16 = out_mag_fp16;
    call.out_mag_elems = out_mag_elems;
    call.out_phase_fp16 = out_phase_fp16;
    call.out_phase_elems = out_phase_elems;
    return npu_->run_serialized_core2( &vocos_serialized_run_window_cb, &call );
}

Status VocosRknnBackend::synth_frame_locked( const uint16_t* const mel_100_fp16,
                                             const float gain_scale,
                                             uint16_t* const out_mag_513_fp16,
                                             uint16_t* const out_phase_513_fp16 ) noexcept
{
    if ( !loaded() )
        return make_status( Errc::Absent, "VocosRknnBackend not loaded" );
    if ( contract_.mode != VocosModelMode::SingleFrame )
        return make_status( Errc::Unsupported, "Vocos context-window model requires synth_window" );
    RknnEngine& eng = *engine_;
    const TensorRef in_tensor = eng.input_tensor( 0 );
    if ( in_tensor.data == nullptr || in_tensor.size < contract_.expected_in_bytes )
        return make_status( Errc::Invalid, "Vocos input DMA buffer invalid" );

    const Status pack_st = pack_vocos_mel_frame(
        contract_, mel_100_fp16, static_cast<uint8_t*>( in_tensor.data ), in_tensor.size );
    if ( !pack_st.ok() )
        return pack_st;
    const Status run_st = run_vocos_engine_locked( eng, log_ );
    if ( !run_st.ok() )
        return run_st;

    const Status s0_st = eng.sync_output( 0u );
    if ( !s0_st.ok() )
        return s0_st;
    const auto& out_attrs = eng.output_attrs();
    const auto* const out0_ptr = static_cast<const uint8_t*>( static_cast<const void*>( eng.output_data( 0u ) ) );
    if ( out0_ptr == nullptr || out_attrs.empty() )
        return make_status( Errc::Failed, "Vocos output 0 missing" );
    const auto out0_bytes = static_cast<std::size_t>( out_attrs[0].size );

    const uint8_t* out1_ptr = nullptr;
    std::size_t out1_bytes = 0u;
    if ( contract_.out_layout == VocosOutputLayout::SplitTwoTensors )
    {
        if ( out_attrs.size() < 2u )
            return make_status( Errc::Failed, "Vocos output 1 attr missing" );
        const Status s1_st = eng.sync_output( 1u );
        if ( !s1_st.ok() )
            return s1_st;
        out1_ptr = static_cast<const uint8_t*>( static_cast<const void*>( eng.output_data( 1u ) ) );
        out1_bytes = static_cast<std::size_t>( out_attrs[1].size );
    }
    return unpack_vocos_mag_phase(
        contract_, gain_scale, out0_ptr, out0_bytes, out1_ptr, out1_bytes, out_mag_513_fp16, out_phase_513_fp16 );
}

Status VocosRknnBackend::synth_window_locked( const uint16_t* const mel_frames_fp16,
                                              const std::size_t frame_count,
                                              const float gain_scale,
                                              uint16_t* const out_mag_fp16,
                                              const std::size_t out_mag_elems,
                                              uint16_t* const out_phase_fp16,
                                              const std::size_t out_phase_elems ) noexcept
{
    if ( !loaded() )
        return make_status( Errc::Absent, "VocosRknnBackend not loaded" );
    if ( contract_.mode != VocosModelMode::ContextWindow )
        return make_status( Errc::Unsupported, "Vocos single-frame model requires synth_frame" );
    RknnEngine& eng = *engine_;
    const TensorRef in_tensor = eng.input_tensor( 0 );
    if ( in_tensor.data == nullptr || in_tensor.size < contract_.expected_in_bytes )
        return make_status( Errc::Invalid, "Vocos input DMA buffer invalid" );

    const Status pack_st = pack_vocos_mel_window(
        contract_, mel_frames_fp16, frame_count, static_cast<uint8_t*>( in_tensor.data ), in_tensor.size );
    if ( !pack_st.ok() )
        return pack_st;
    const Status run_st = run_vocos_engine_locked( eng, log_ );
    if ( !run_st.ok() )
        return run_st;

    const Status s0_st = eng.sync_output( 0u );
    if ( !s0_st.ok() )
        return s0_st;
    const auto& out_attrs = eng.output_attrs();
    const auto* const out0_ptr = static_cast<const uint8_t*>( static_cast<const void*>( eng.output_data( 0u ) ) );
    if ( out0_ptr == nullptr || out_attrs.empty() )
        return make_status( Errc::Failed, "Vocos output 0 missing" );
    const auto out0_bytes = static_cast<std::size_t>( out_attrs[0].size );
    return unpack_vocos_mag_phase_window(
        contract_, gain_scale, out0_ptr, out0_bytes, out_mag_fp16, out_mag_elems, out_phase_fp16, out_phase_elems );
}

VocosFrameSynthFn VocosRknnBackend::synth_fn() const noexcept
{
    return &vocos_frame_synth_trampoline;
}

VocosWindowSynthFn VocosRknnBackend::window_synth_fn() const noexcept
{
    return &vocos_window_synth_trampoline;
}

}  // namespace light_ai::audio
