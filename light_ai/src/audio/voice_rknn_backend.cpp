// SPDX-License-Identifier: MIT
// src/audio/voice_rknn_backend.cpp
// RKNN NPU CORE_2 backend implementation for VoiceNpuStage.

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

bool slot_index( const VoiceModelSlot slot, std::size_t& out_idx ) noexcept
{
    const auto idx = static_cast<std::size_t>( slot );
    if ( idx >= kVoiceModelSlotCount )
        return false;
    out_idx = idx;
    return true;
}

Status validate_slot_io( const VoiceModelSlot slot,
                         const RknnEngine& eng,
                         VoiceSlotIoMeta& out_meta ) noexcept
{
    const auto& out_attrs = eng.output_attrs();
    if ( out_attrs.empty() )
        return make_status( Errc::Invalid, "voice model exposes zero output tensors" );
    if ( slot == VoiceModelSlot::Kws && out_attrs.size() != 1u )
        return make_status( Errc::Invalid, "KWS model must expose exactly one output tensor" );

    const rknn_tensor::TensorAttrDesc in_desc = rknn_tensor::to_attr_desc( eng.input_attr() );
    const rknn_tensor::TensorAttrDesc out_desc = rknn_tensor::to_attr_desc( out_attrs[0] );

    const Status batch_st = rknn_tensor::validate_batch_one( in_desc );
    if ( !batch_st.ok() )
        return batch_st;
    rknn_tensor::TensorBytePlan in_plan {};
    const Status in_st = rknn_tensor::validate_generic_input( in_desc, in_plan );
    if ( !in_st.ok() )
        return in_st;

    uint32_t out_elems = 0u;
    const Status out_elems_st = rknn_tensor::compute_tensor_elems( out_desc, out_elems );
    if ( !out_elems_st.ok() )
        return out_elems_st;
    const uint32_t out_elem_bytes = rknn_tensor::elem_bytes_for( out_desc.type );
    if ( out_elem_bytes == 0u )
        return make_status( Errc::Unsupported, "voice output tensor dtype is unsupported" );

    out_meta.in_desc = in_desc;
    out_meta.in_plan = in_plan;
    out_meta.out_desc = out_desc;
    out_meta.expected_out_bytes = static_cast<std::size_t>( out_elems ) * static_cast<std::size_t>( out_elem_bytes );
    out_meta.valid = true;
    return {};
}

Status rknn_load_cb( void* const ctx, const VoiceModelSlot slot, const char* const path,
                     const unsigned core_mask, const int input_slots, const bool require_dma32 ) noexcept
{
    auto* const self = static_cast<VoiceRknnBackend*>( ctx );
    if ( self == nullptr )
        return make_status( Errc::Invalid, "VoiceRknnBackend context is null" );
    return self->load_slot( slot, path, core_mask, input_slots, require_dma32 );
}

void rknn_unload_cb( void* const ctx, const VoiceModelSlot slot ) noexcept
{
    auto* const self = static_cast<VoiceRknnBackend*>( ctx );
    if ( self != nullptr )
        self->unload_slot( slot );
}

Status rknn_infer_cb( void* const ctx, const VoiceModelSlot slot, const int in_slot,
                      const void* const in_data, const std::size_t in_bytes,
                      void* const out_data, const std::size_t out_cap, std::size_t& out_bytes ) noexcept
{
    auto* const self = static_cast<VoiceRknnBackend*>( ctx );
    if ( self == nullptr )
        return make_status( Errc::Invalid, "VoiceRknnBackend context is null" );
    return self->infer_slot( slot, in_slot, in_data, in_bytes, out_data, out_cap, out_bytes );
}

Status rknn_query_slot_io_cb( const void* const ctx, const VoiceModelSlot slot,
                              rknn_tensor::TensorAttrDesc& out_in,
                              rknn_tensor::TensorAttrDesc& out_out ) noexcept
{
    const auto* const self = static_cast<const VoiceRknnBackend*>( ctx );
    if ( self == nullptr )
        return make_status( Errc::Invalid, "VoiceRknnBackend context is null" );
    return self->query_slot_io( slot, out_in, out_out );
}

}  // namespace

VoiceNpuOps VoiceRknnBackend::make_ops() noexcept
{
    VoiceNpuOps ops {};
    ops.ctx = this;
    ops.load = &rknn_load_cb;
    ops.unload = &rknn_unload_cb;
    ops.infer = &rknn_infer_cb;
    ops.query_slot_io = &rknn_query_slot_io_cb;
    return ops;
}

void VoiceRknnBackend::unload_all() noexcept
{
    unload_slot( VoiceModelSlot::Predictor );
    unload_slot( VoiceModelSlot::Tts );
    unload_slot( VoiceModelSlot::Asr );
    unload_slot( VoiceModelSlot::Kws );
}

Status VoiceRknnBackend::load_slot( const VoiceModelSlot slot, const char* const path, const unsigned core_mask,
                                    const int input_slots, const bool require_dma32 ) noexcept
{
    std::size_t idx = 0u;
    if ( !slot_index( slot, idx ) )
        return make_status( Errc::Invalid, "invalid VoiceModelSlot" );
    if ( path == nullptr || path[0] == '\0' )
        return make_status( Errc::Invalid, "voice model path is empty" );
    if ( core_mask != kVoiceNpuCoreMask )
        return make_status( Errc::Invalid, "VoiceRknnBackend strictly requires RKNN_NPU_CORE_2" );
    const int slot_cap = voice_slot_input_cap( slot );
    if ( input_slots < kVoiceMinInputSlots || input_slots > slot_cap )
        return make_status( Errc::Invalid, "VoiceRknnBackend input_slots exceeds per-slot DMA32 cap" );
    int other_slots = 0;
    for ( std::size_t i = 0u; i < kVoiceModelSlotCount; ++i )
    {
        if ( i != idx )
            other_slots += slot_input_slots_[i];
    }
    if ( other_slots + input_slots > kVoiceMaxTotalDma32Slots )
        return make_status( Errc::NoMemory, "VoiceRknnBackend total DMA32 input slots exceed 6" );

    try
    {
        slots_[idx].reset();
        slot_input_slots_[idx] = 0;
        slot_io_[idx] = VoiceSlotIoMeta {};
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
        VoiceSlotIoMeta meta {};
        const Status meta_st = validate_slot_io( slot, *slots_[idx], meta );
        if ( !meta_st.ok() )
        {
            slots_[idx].reset();
            return meta_st;
        }
        slot_input_slots_[idx] = input_slots;
        slot_io_[idx] = meta;
        return {};
    }
    catch ( const std::exception& e )
    {
        slots_[idx].reset();
        slot_input_slots_[idx] = 0;
        slot_io_[idx] = VoiceSlotIoMeta {};
        log_.error() << "voice_rknn: load_slot failed: " << e.what() << '\n';
        return make_status( Errc::Failed, "RknnEngine initialization failed for voice model" );
    }
}

void VoiceRknnBackend::unload_slot( const VoiceModelSlot slot ) noexcept
{
    std::size_t idx = 0u;
    if ( slot_index( slot, idx ) )
    {
        slots_[idx].reset();
        slot_input_slots_[idx] = 0;
        slot_io_[idx] = VoiceSlotIoMeta {};
    }
}

Status VoiceRknnBackend::query_slot_io( const VoiceModelSlot slot,
                                        rknn_tensor::TensorAttrDesc& out_in,
                                        rknn_tensor::TensorAttrDesc& out_out ) const noexcept
{
    std::size_t idx = 0u;
    if ( !slot_index( slot, idx ) || !slots_[idx].has_value() || !slot_io_[idx].valid )
        return make_status( Errc::Absent, "voice model slot I/O metadata is not loaded" );
    out_in = slot_io_[idx].in_desc;
    out_out = slot_io_[idx].out_desc;
    return {};
}

Status VoiceRknnBackend::infer_slot( const VoiceModelSlot slot, const int in_slot,
                                     const void* const in_data, const std::size_t in_bytes,
                                     void* const out_data, const std::size_t out_cap, std::size_t& out_bytes ) noexcept
{
    std::size_t idx = 0u;
    if ( !slot_index( slot, idx ) || !slots_[idx].has_value() || !slot_io_[idx].valid )
        return make_status( Errc::Invalid, "voice model slot is not loaded" );
    if ( in_slot < 0 || in_slot >= slot_input_slots_[idx] )
        return make_status( Errc::Invalid, "voice in_slot out of configured range" );
    if ( in_data == nullptr || in_bytes == 0u || out_data == nullptr || out_cap == 0u )
        return make_status( Errc::Invalid, "voice infer requires non-null buffers" );

    RknnEngine& eng = *slots_[idx];
    const TensorRef in_tensor = eng.input_tensor( in_slot );
    if ( in_tensor.data == nullptr )
        return make_status( Errc::Invalid, "voice GenericTensor input buffer is null" );

    const Status size_st = validate_exact_input_bytes( in_bytes, slot_io_[idx].in_plan.packed_bytes, in_tensor.size );
    if ( !size_st.ok() )
        return size_st;
    if ( slot_io_[idx].expected_out_bytes > out_cap )
        return make_status( Errc::NoMemory, "voice output buffer smaller than expected tensor size" );

    std::memcpy( in_tensor.data, in_data, in_bytes );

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
    if ( slot_io_[idx].expected_out_bytes > 0u && need_bytes < slot_io_[idx].expected_out_bytes )
        return make_status( Errc::Failed, "voice output tensor smaller than expected contract" );
    const std::size_t copy_bytes =
        ( slot_io_[idx].expected_out_bytes > 0u ) ? slot_io_[idx].expected_out_bytes : need_bytes;
    if ( copy_bytes > out_cap )
        return make_status( Errc::NoMemory, "voice output buffer smaller than tensor size" );
    std::memcpy( out_data, raw_out, copy_bytes );
    out_bytes = copy_bytes;
    return {};
}

}  // namespace light_ai::audio
