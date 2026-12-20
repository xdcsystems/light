// SPDX-License-Identifier: MIT
// src/audio/voice_rknn_backend.cpp
// RKNN NPU CORE_2 backend implementation for VoiceNpuStage.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>

#include "audio/voice_rknn_backend.hpp"
#include "core/log.hpp"

namespace light_ai::audio
{

namespace
{

bool slot_index( VoiceModelSlot slot, std::size_t& out_idx ) noexcept
{
    const auto idx = static_cast<std::size_t>( slot );
    if ( idx >= kVoiceModelSlotCount )
        return false;
    out_idx = idx;
    return true;
}

Status rknn_load_cb( void* ctx, VoiceModelSlot slot, const char* path,
                     unsigned core_mask, int input_slots, bool require_dma32 ) noexcept
{
    auto* const self = static_cast<VoiceRknnBackend*>( ctx );
    if ( self == nullptr )
        return make_status( Errc::Invalid, "VoiceRknnBackend context is null" );
    return self->load_slot( slot, path, core_mask, input_slots, require_dma32 );
}

void rknn_unload_cb( void* ctx, VoiceModelSlot slot ) noexcept
{
    auto* const self = static_cast<VoiceRknnBackend*>( ctx );
    if ( self != nullptr )
        self->unload_slot( slot );
}

Status rknn_infer_cb( void* ctx, VoiceModelSlot slot, int in_slot,
                      const void* in_data, std::size_t in_bytes,
                      void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept
{
    auto* const self = static_cast<VoiceRknnBackend*>( ctx );
    if ( self == nullptr )
        return make_status( Errc::Invalid, "VoiceRknnBackend context is null" );
    return self->infer_slot( slot, in_slot, in_data, in_bytes, out_data, out_cap, out_bytes );
}

}  // namespace

VoiceNpuOps VoiceRknnBackend::make_ops() noexcept
{
    VoiceNpuOps ops {};
    ops.ctx = this;
    ops.load = &rknn_load_cb;
    ops.unload = &rknn_unload_cb;
    ops.infer = &rknn_infer_cb;
    return ops;
}

void VoiceRknnBackend::unload_all() noexcept
{
    unload_slot( VoiceModelSlot::Tts );
    unload_slot( VoiceModelSlot::Asr );
    unload_slot( VoiceModelSlot::Kws );
}

Status VoiceRknnBackend::load_slot( VoiceModelSlot slot, const char* path, unsigned core_mask,
                                    int input_slots, bool require_dma32 ) noexcept
{
    std::size_t idx = 0;
    if ( !slot_index( slot, idx ) )
        return make_status( Errc::Invalid, "invalid VoiceModelSlot" );
    if ( path == nullptr || path[0] == '\0' )
        return make_status( Errc::Invalid, "voice model path is empty" );
    if ( core_mask != kVoiceNpuCoreMask )
        return make_status( Errc::Invalid, "VoiceRknnBackend strictly requires RKNN_NPU_CORE_2" );
    if ( input_slots < kVoiceMinInputSlots || input_slots > kVoiceMaxInputSlots )
        return make_status( Errc::Invalid, "VoiceRknnBackend input_slots out of [1, 2]" );

    try
    {
        slots_[idx].reset();
        slot_input_slots_[idx] = 0;
        slots_[idx].emplace( path, log_ );
        const Status mask_st = slots_[idx]->set_core_mask( kVoiceNpuCoreMask );
        if ( !mask_st.ok() )
        {
            slots_[idx].reset();
            return mask_st;
        }
        const Status io_st = slots_[idx]->setup_io( true, input_slots, InputLayout::GenericTensor, require_dma32 );
        if ( !io_st.ok() )
        {
            slots_[idx].reset();
            return io_st;
        }
        slot_input_slots_[idx] = input_slots;
        return {};
    }
    catch ( const std::exception& e )
    {
        slots_[idx].reset();
        log_.error() << "voice_rknn: load_slot failed: " << e.what() << '\n';
        return make_status( Errc::Failed, "RknnEngine initialization failed for voice model" );
    }
}

void VoiceRknnBackend::unload_slot( VoiceModelSlot slot ) noexcept
{
    std::size_t idx = 0;
    if ( slot_index( slot, idx ) )
    {
        slots_[idx].reset();
        slot_input_slots_[idx] = 0;
    }
}

Status VoiceRknnBackend::infer_slot( VoiceModelSlot slot, int in_slot,
                                     const void* in_data, std::size_t in_bytes,
                                     void* out_data, std::size_t out_cap, std::size_t& out_bytes ) noexcept
{
    std::size_t idx = 0;
    if ( !slot_index( slot, idx ) || !slots_[idx].has_value() )
        return make_status( Errc::Invalid, "voice model slot is not loaded" );
    if ( in_slot < 0 || in_slot >= slot_input_slots_[idx] )
        return make_status( Errc::Invalid, "voice in_slot out of configured range" );
    if ( in_data == nullptr || in_bytes == 0u || out_data == nullptr || out_cap == 0u )
        return make_status( Errc::Invalid, "voice infer requires non-null buffers" );

    RknnEngine& eng = *slots_[idx];
    const TensorRef in_tensor = eng.input_tensor( in_slot );
    if ( in_tensor.data == nullptr || in_bytes > in_tensor.size )
        return make_status( Errc::Invalid, "voice input exceeds GenericTensor capacity" );

    std::memcpy( in_tensor.data, in_data, in_bytes );
    if ( in_bytes < in_tensor.size )
        std::memset( static_cast<uint8_t*>( in_tensor.data ) + in_bytes, 0, in_tensor.size - in_bytes );

    const Status bind_st = eng.bind_input_slot( in_slot );
    if ( !bind_st.ok() )
        return bind_st;
    eng.sync_input_to_device( in_slot );

    try
    {
        const Status run_st = eng.run();
        if ( !run_st.ok() )
            return run_st;
    }
    catch ( const std::exception& e )
    {
        log_.error() << "voice_rknn: infer run threw: " << e.what() << '\n';
        return make_status( Errc::Failed, "RknnEngine::run threw exception" );
    }

    const Status sync_st = eng.sync_output( 0u );
    if ( !sync_st.ok() )
        return sync_st;
    const int8_t* const raw_out = eng.output_data( 0u );
    const auto& out_attrs = eng.output_attrs();
    if ( raw_out == nullptr || out_attrs.empty() )
        return make_status( Errc::Failed, "voice model returned empty output tensor" );

    const auto need_bytes = static_cast<std::size_t>( out_attrs[0].size );
    if ( need_bytes > out_cap )
        return make_status( Errc::NoMemory, "voice output buffer smaller than tensor size" );
    std::memcpy( out_data, raw_out, need_bytes );
    out_bytes = need_bytes;
    return {};
}

}  // namespace light_ai::audio
