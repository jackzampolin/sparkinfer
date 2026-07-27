"""Planned split execution for dynamic LoRA over Trellis experts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import prod

import torch

from ..._lib.scratch import ScratchBufferSpec, scratch_buffer_spec, scratch_tensor
from .._shared.kernels.w4a16.host import (
    max_packed_route_slots,
    plan_w4a16_buffers,
)
from .._shared.kernels.w4a16.kernel import (
    W4A16GemmCompileResult,
    W4A16TopKSumCompileResult,
    compile_w4a16_gemm,
    compile_w4a16_topk_sum,
    launch_w4a16_gemm,
    launch_w4a16_topk_sum,
    pack_topk_routes_by_expert,
)
from ._impl import (
    TrellisMoECaps,
    TrellisMoEWeights,
    _align_up,
    _dtype_nbytes,
    _resolve_cuda_device,
)
from ._lora_kernels import (
    TrellisLoRAStageCompileResult,
    compile_trellis_lora_stage,
    launch_trellis_lora_stage,
)


@dataclass(frozen=True)
class _LoRAArenaViewSpec:
    name: str
    offset_bytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return int(prod(self.shape)) * _dtype_nbytes(self.dtype)


@dataclass(frozen=True)
class _LoRAArenaLayout:
    nbytes: int
    views: tuple[_LoRAArenaViewSpec, ...]

    def materialize(self, scratch: torch.Tensor) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for spec in self.views:
            raw = scratch.narrow(0, spec.offset_bytes, spec.nbytes)
            result[spec.name] = raw.view(spec.dtype).view(spec.shape)
        return result


def _make_lora_arena_layout(
    caps: TrellisMoECaps,
    *,
    route_slots: int,
    route_blocks: int,
    sms: int,
) -> _LoRAArenaLayout:
    routes = caps.max_tokens * caps.num_topk
    buffers = plan_w4a16_buffers(
        caps,
        m=caps.max_tokens,
        topk=caps.num_topk,
        route_num_experts=caps.route_num_experts,
        sms=sms,
        full_rotation=True,
        block_size_m=caps.block_size_m,
    )
    specs = (
        ("fc1_raw", (routes, 2 * caps.intermediate_size), torch.float16),
        ("fc1_model", (routes, 2 * caps.intermediate_size), caps.input_dtype),
        ("activation_model", (routes, caps.intermediate_size), caps.input_dtype),
        ("activation_rotated", (routes, caps.intermediate_size), torch.float16),
        ("fc2_raw", (routes, caps.hidden_size), torch.float16),
        ("route_output", (routes, caps.hidden_size), caps.input_dtype),
        ("output", (caps.max_tokens, caps.hidden_size), caps.input_dtype),
        ("rotation_a_gate", (routes, caps.hidden_size), torch.float16),
        ("rotation_a_up", (routes, caps.hidden_size), torch.float16),
        ("fc1_c_tmp", (buffers.fc1_c_tmp_elements,), torch.float32),
        ("fc2_c_tmp", (buffers.fc2_c_tmp_elements,), torch.float32),
        ("packed_route_indices", (route_slots,), torch.int32),
        ("block_expert_ids", (route_blocks,), torch.int32),
        ("packed_route_count", (1,), torch.int32),
        ("expert_offsets", (int(caps.route_num_experts) + 1,), torch.int32),
        ("expert_counts", (int(caps.route_num_experts),), torch.int32),
        ("fc1_workspace", (sms * 4 + 2,), torch.int32),
        ("fc2_workspace", (sms * 4 + 2,), torch.int32),
    )
    cursor = 0
    views: list[_LoRAArenaViewSpec] = []
    for name, shape, dtype in specs:
        cursor = _align_up(cursor, max(256, _dtype_nbytes(dtype)))
        spec = _LoRAArenaViewSpec(
            name=name,
            offset_bytes=cursor,
            shape=tuple(int(dim) for dim in shape),
            dtype=dtype,
        )
        views.append(spec)
        cursor += spec.nbytes
    return _LoRAArenaLayout(nbytes=max(_align_up(cursor), 1), views=tuple(views))


@dataclass(frozen=True)
class TrellisLoRAPlan:
    """Precompiled split launches and fixed-capacity caller scratch."""

    caps: TrellisMoECaps
    fc1_launch: W4A16GemmCompileResult = field(repr=False)
    fc2_launch: W4A16GemmCompileResult = field(repr=False)
    input_rotation: TrellisLoRAStageCompileResult = field(repr=False)
    fc1_unrotate: TrellisLoRAStageCompileResult = field(repr=False)
    activation_rotation: TrellisLoRAStageCompileResult = field(repr=False)
    fc2_unrotate_weight: TrellisLoRAStageCompileResult = field(repr=False)
    sum_launch: W4A16TopKSumCompileResult = field(repr=False)
    route_slots: int
    route_blocks: int
    _arena_layout: _LoRAArenaLayout = field(repr=False)
    _scratch_specs: tuple[ScratchBufferSpec, ...] = field(repr=False)

    @property
    def scratch_nbytes(self) -> int:
        return self._arena_layout.nbytes

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def bind(self, **kwargs) -> "TrellisLoRABinding":
        return bind_trellis_lora(self, **kwargs)


@dataclass(frozen=True, kw_only=True)
class TrellisLoRABinding:
    """Stable buffers for one logical-route split pipeline."""

    plan: TrellisLoRAPlan
    weights: TrellisMoEWeights
    a: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    output: torch.Tensor
    route_expert_map: torch.Tensor | None
    fc1_model: torch.Tensor
    activation_model: torch.Tensor
    route_output: torch.Tensor
    fc1_raw: torch.Tensor = field(repr=False)
    activation_rotated: torch.Tensor = field(repr=False)
    fc2_raw: torch.Tensor = field(repr=False)
    rotation_a_gate: torch.Tensor = field(repr=False)
    rotation_a_up: torch.Tensor = field(repr=False)
    fc1_c_tmp: torch.Tensor = field(repr=False)
    fc2_c_tmp: torch.Tensor = field(repr=False)
    packed_route_indices: torch.Tensor = field(repr=False)
    block_expert_ids: torch.Tensor = field(repr=False)
    packed_route_count: torch.Tensor = field(repr=False)
    expert_offsets: torch.Tensor = field(repr=False)
    expert_counts: torch.Tensor = field(repr=False)
    fc1_workspace: torch.Tensor = field(repr=False)
    fc2_workspace: torch.Tensor = field(repr=False)

    def run_fc1_base(self) -> torch.Tensor:
        """Route, rotate, run FC1, and expose gate/up in model coordinates."""
        return run_trellis_lora_fc1(binding=self)

    def run_activation(self) -> torch.Tensor:
        """Activate the caller-updated FC1 values and prepare FC2 base input."""
        return run_trellis_lora_activation(binding=self)

    def run_fc2_base(self) -> torch.Tensor:
        """Run FC2 and expose router-weighted rows in model coordinates."""
        return run_trellis_lora_fc2(binding=self)

    def run_reduce(self) -> torch.Tensor:
        """Sum caller-updated logical route rows into token output."""
        return run_trellis_lora_reduce(binding=self)


def plan_trellis_lora(caps: TrellisMoECaps) -> TrellisLoRAPlan:
    """Compile the graph-stable split path for one serving capacity."""
    if not isinstance(caps, TrellisMoECaps):
        raise TypeError("caps must be a Trellis MoE Caps object")
    device = _resolve_cuda_device(caps.device)
    if device.index is None:
        raise RuntimeError("CUDA must be available before planning Trellis LoRA")
    route_slots = max_packed_route_slots(
        caps.max_tokens * caps.num_topk,
        caps.block_size_m,
        int(caps.route_num_experts),
    )
    route_blocks = (route_slots + caps.block_size_m - 1) // caps.block_size_m
    fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = caps.tile_config
    element_dtype = "bf16" if caps.input_dtype == torch.bfloat16 else "fp16"

    with torch.cuda.device(device):
        props = torch.cuda.get_device_properties(device)
        sms = int(props.multi_processor_count)
        fc1_launch = compile_w4a16_gemm(
            size_m=caps.max_tokens,
            size_n=2 * caps.intermediate_size,
            size_k=caps.hidden_size,
            num_experts=caps.num_experts,
            top_k=caps.num_topk,
            mul_topk_weights=False,
            tile_n=fc1_tile_n,
            tile_k=fc1_tile_k,
            moe_block_size=caps.block_size_m,
            max_m_blocks=route_blocks,
            element_dtype="fp16",
            weight_layout="trellis3_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis3_t256_proj",
            trellis_bits=caps.trellis_bits,
            dual_a=True,
            route_major_a=True,
        )
        fc2_launch = compile_w4a16_gemm(
            size_m=caps.max_tokens * caps.num_topk,
            size_n=caps.hidden_size,
            size_k=caps.intermediate_size,
            num_experts=caps.num_experts,
            top_k=1,
            mul_topk_weights=False,
            tile_n=fc2_tile_n,
            tile_k=fc2_tile_k,
            moe_block_size=caps.block_size_m,
            max_m_blocks=route_blocks,
            element_dtype="fp16",
            weight_layout="trellis3_t256",
            scale_format="e4m3_k32",
            w13_layout="packed",
            trellis_bits=caps.trellis_bits,
        )
        stage_args = {
            "max_tokens": caps.max_tokens,
            "topk": caps.num_topk,
            "num_experts": caps.num_experts,
            "hidden_size": caps.hidden_size,
            "intermediate_size": caps.intermediate_size,
            "block_size_m": caps.block_size_m,
            "route_slots": route_slots,
            "model_dtype": caps.input_dtype,
            "fast_math": caps.fast_math,
        }
        input_rotation = compile_trellis_lora_stage(
            stage="input_rotation", **stage_args
        )
        fc1_unrotate = compile_trellis_lora_stage(stage="fc1_unrotate", **stage_args)
        activation_rotation = compile_trellis_lora_stage(
            stage="activation_rotation", **stage_args
        )
        fc2_unrotate_weight = compile_trellis_lora_stage(
            stage="fc2_unrotate_weight", **stage_args
        )
        sum_launch = compile_w4a16_topk_sum(
            m=caps.max_tokens,
            topk=caps.num_topk,
            hidden_size=caps.hidden_size,
            element_dtype=element_dtype,
        )
    arena_layout = _make_lora_arena_layout(
        caps,
        route_slots=route_slots,
        route_blocks=route_blocks,
        sms=sms,
    )
    scratch_specs = (
        scratch_buffer_spec(
            "trellis_lora",
            nbytes=arena_layout.nbytes,
            device=device,
        ),
    )
    return TrellisLoRAPlan(
        caps=caps,
        fc1_launch=fc1_launch,
        fc2_launch=fc2_launch,
        input_rotation=input_rotation,
        fc1_unrotate=fc1_unrotate,
        activation_rotation=activation_rotation,
        fc2_unrotate_weight=fc2_unrotate_weight,
        sum_launch=sum_launch,
        route_slots=route_slots,
        route_blocks=route_blocks,
        _arena_layout=arena_layout,
        _scratch_specs=scratch_specs,
    )


def _validate_runtime_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tuple(tensor.shape) != shape or not tensor.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous with shape {shape}, got {tuple(tensor.shape)}"
        )


def bind_trellis_lora(
    plan: TrellisLoRAPlan,
    *,
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    a: torch.Tensor,
    weights: TrellisMoEWeights,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    route_expert_map: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> TrellisLoRABinding:
    """Bind a split pipeline without allocating forward-path tensors."""
    if not isinstance(plan, TrellisLoRAPlan):
        raise TypeError("plan must come from trellis_moe.plan_lora")
    if not isinstance(weights, TrellisMoEWeights):
        raise TypeError("weights must come from trellis_moe.prepare_weights")
    caps = plan.caps
    if (
        weights.hidden_size != caps.hidden_size
        or weights.intermediate_size != caps.intermediate_size
        or weights.num_experts != caps.num_experts
        or weights.trellis_bits != caps.trellis_bits
        or weights.tile_config != caps.tile_config
        or weights.device != caps.device
    ):
        raise ValueError("weights do not match the Trellis LoRA plan")
    if a.ndim != 2:
        raise ValueError(f"a must be rank 2, got shape {tuple(a.shape)}")
    tokens = int(a.shape[0])
    if tokens < 1 or tokens > caps.max_tokens:
        raise ValueError(f"input tokens exceed the planned capacity {caps.max_tokens}")
    _validate_runtime_tensor(
        "a",
        a,
        shape=(tokens, caps.hidden_size),
        dtype=caps.input_dtype,
        device=caps.device,
    )
    _validate_runtime_tensor(
        "topk_weights",
        topk_weights,
        shape=(tokens, caps.num_topk),
        dtype=torch.float32,
        device=caps.device,
    )
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must be int32 or int64")
    _validate_runtime_tensor(
        "topk_ids",
        topk_ids,
        shape=(tokens, caps.num_topk),
        dtype=topk_ids.dtype,
        device=caps.device,
    )
    if route_expert_map is not None:
        _validate_runtime_tensor(
            "route_expert_map",
            route_expert_map,
            shape=(int(caps.route_num_experts),),
            dtype=torch.int32,
            device=caps.device,
        )

    storage = scratch_tensor(scratch, plan._scratch_specs, owner="Trellis LoRA")
    if int(storage.data_ptr()) % 256:
        raise ValueError("Trellis LoRA scratch must be 256-byte aligned")
    views = plan._arena_layout.materialize(storage)
    views["fc1_workspace"].zero_()
    views["fc2_workspace"].zero_()
    if output is None:
        output_view = views["output"][:tokens]
    else:
        _validate_runtime_tensor(
            "output",
            output,
            shape=(tokens, caps.hidden_size),
            dtype=caps.input_dtype,
            device=caps.device,
        )
        output_view = output
    routes = tokens * caps.num_topk
    return TrellisLoRABinding(
        plan=plan,
        weights=weights,
        a=a,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output_view,
        route_expert_map=route_expert_map,
        fc1_model=views["fc1_model"][:routes].view(
            tokens, caps.num_topk, 2 * caps.intermediate_size
        ),
        activation_model=views["activation_model"][:routes],
        route_output=views["route_output"][:routes].view(
            tokens, caps.num_topk, caps.hidden_size
        ),
        fc1_raw=views["fc1_raw"],
        activation_rotated=views["activation_rotated"],
        fc2_raw=views["fc2_raw"],
        rotation_a_gate=views["rotation_a_gate"],
        rotation_a_up=views["rotation_a_up"],
        fc1_c_tmp=views["fc1_c_tmp"],
        fc2_c_tmp=views["fc2_c_tmp"],
        packed_route_indices=views["packed_route_indices"],
        block_expert_ids=views["block_expert_ids"],
        packed_route_count=views["packed_route_count"],
        expert_offsets=views["expert_offsets"],
        expert_counts=views["expert_counts"],
        fc1_workspace=views["fc1_workspace"],
        fc2_workspace=views["fc2_workspace"],
    )


def _stage_common(binding: TrellisLoRABinding) -> dict[str, object]:
    return {
        "topk_weights": binding.topk_weights.view(-1),
        "packed_route_indices": binding.packed_route_indices,
        "block_expert_ids": binding.block_expert_ids,
        "packed_route_count": binding.packed_route_count,
        "active_m": int(binding.a.shape[0]),
    }


def run_trellis_lora_fc1(*, binding: TrellisLoRABinding) -> torch.Tensor:
    """Run route packing and the base FC1 stages."""
    caps = binding.plan.caps
    pack_topk_routes_by_expert(
        binding.topk_ids,
        caps.block_size_m,
        int(caps.route_num_experts),
        expert_map=binding.route_expert_map,
        packed_route_indices=binding.packed_route_indices,
        block_expert_ids=binding.block_expert_ids,
        packed_route_count=binding.packed_route_count,
        expert_offsets=binding.expert_offsets,
        expert_counts=binding.expert_counts,
    )
    common = _stage_common(binding)
    launch_trellis_lora_stage(
        binding.plan.input_rotation,
        source=binding.a,
        output=binding.rotation_a_gate,
        auxiliary=binding.rotation_a_up,
        scale0=binding.weights.gate_suh,
        scale1=binding.weights.up_suh,
        **common,
    )
    prepared = binding.weights._prepared
    launch_w4a16_gemm(
        binding.plan.fc1_launch,
        a=binding.rotation_a_gate,
        a_alt=binding.rotation_a_up,
        weight=prepared.w13.view(torch.int32).view(-1),
        output=binding.fc1_raw,
        scale=prepared.w13_scale.view(torch.uint8).view(torch.int32).view(-1),
        global_scale=prepared.w13_global_scale,
        packed_route_indices=binding.packed_route_indices,
        block_expert_ids=binding.block_expert_ids,
        packed_route_count=binding.packed_route_count,
        topk_weights=binding.topk_weights.view(-1),
        c_tmp=binding.fc1_c_tmp,
        workspace=binding.fc1_workspace,
        active_m=int(binding.a.shape[0]),
    )
    launch_trellis_lora_stage(
        binding.plan.fc1_unrotate,
        source=binding.fc1_raw,
        output=binding.fc1_model.view(-1),
        auxiliary=binding.activation_rotated,
        scale0=binding.weights.intermediate_rotations,
        scale1=binding.weights.intermediate_rotations,
        **common,
    )
    return binding.fc1_model


def run_trellis_lora_activation(*, binding: TrellisLoRABinding) -> torch.Tensor:
    """Activate caller-updated FC1 values and rotate the FC2 base operand."""
    common = _stage_common(binding)
    launch_trellis_lora_stage(
        binding.plan.activation_rotation,
        source=binding.fc1_model.view(-1),
        output=binding.activation_model,
        auxiliary=binding.activation_rotated,
        scale0=binding.weights.intermediate_rotations,
        scale1=binding.weights.intermediate_rotations,
        **common,
    )
    return binding.activation_model


def run_trellis_lora_fc2(*, binding: TrellisLoRABinding) -> torch.Tensor:
    """Run base FC2 and return router-weighted model-coordinate route rows."""
    prepared = binding.weights._prepared
    routes = int(binding.a.shape[0]) * binding.plan.caps.num_topk
    launch_w4a16_gemm(
        binding.plan.fc2_launch,
        a=binding.activation_rotated,
        a_alt=binding.activation_rotated,
        weight=prepared.w2.view(torch.int32).view(-1),
        output=binding.fc2_raw,
        scale=prepared.w2_scale.view(torch.uint8).view(torch.int32).view(-1),
        global_scale=prepared.w2_global_scale,
        packed_route_indices=binding.packed_route_indices,
        block_expert_ids=binding.block_expert_ids,
        packed_route_count=binding.packed_route_count,
        topk_weights=binding.topk_weights.view(-1),
        c_tmp=binding.fc2_c_tmp,
        workspace=binding.fc2_workspace,
        active_m=routes,
    )
    common = _stage_common(binding)
    launch_trellis_lora_stage(
        binding.plan.fc2_unrotate_weight,
        source=binding.fc2_raw,
        output=binding.route_output.view(-1),
        auxiliary=binding.activation_rotated,
        scale0=binding.weights.down_svh,
        scale1=binding.weights.down_svh,
        **common,
    )
    return binding.route_output


def run_trellis_lora_reduce(*, binding: TrellisLoRABinding) -> torch.Tensor:
    """Reduce weighted route rows after the caller adds FC2 LoRA."""
    launch_w4a16_topk_sum(
        binding.plan.sum_launch,
        route_output=binding.route_output,
        output=binding.output,
        active_m=int(binding.a.shape[0]),
    )
    return binding.output


__all__ = [
    "TrellisLoRABinding",
    "TrellisLoRAPlan",
    "bind_trellis_lora",
    "plan_trellis_lora",
    "run_trellis_lora_activation",
    "run_trellis_lora_fc1",
    "run_trellis_lora_fc2",
    "run_trellis_lora_reduce",
]
