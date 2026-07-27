"""Graph-stable coordinate transforms for split Trellis LoRA execution."""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Int32

from sparkinfer._lib.compiler import KernelCompileSpec, compile as sparkinfer_compile
from sparkinfer._lib.runtime_control import raise_if_kernel_resolution_frozen
from sparkinfer._lib.utils import current_cuda_stream, make_ptr


_STAGES = (
    "input_rotation",
    "fc1_unrotate",
    "activation_rotation",
    "fc2_unrotate_weight",
)
_CACHE: dict[tuple[object, ...], "TrellisLoRAStageCompileResult"] = {}


def _cutlass_dtype(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    raise TypeError(f"Trellis LoRA model dtype must be bf16 or fp16, got {dtype}")


class _TrellisLoRAStageKernel:
    """One warp-per-H128 transform over expert-packed logical route rows."""

    def __init__(
        self,
        *,
        stage: str,
        max_tokens: int,
        topk: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        block_size_m: int,
        route_slots: int,
        model_dtype: torch.dtype,
        fast_math: bool,
        sms: int,
    ) -> None:
        if stage not in _STAGES:
            raise ValueError(f"unknown Trellis LoRA stage {stage!r}")
        if hidden_size % 128 or intermediate_size % 128:
            raise ValueError("Trellis LoRA stage dimensions must be divisible by 128")
        self.stage = stage
        self.max_tokens = int(max_tokens)
        self.topk = int(topk)
        self.max_routes = self.max_tokens * self.topk
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.block_size_m = int(block_size_m)
        self.route_slots = int(route_slots)
        self.model_dtype = model_dtype
        self.model_is_fp16 = model_dtype == torch.float16
        self.fast_math = bool(fast_math)
        self.sms = int(sms)
        self.cta_threads = 256

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            self.stage,
            self.max_tokens,
            self.topk,
            self.num_experts,
            self.hidden_size,
            self.intermediate_size,
            self.block_size_m,
            self.route_slots,
            str(self.model_dtype),
            self.fast_math,
            self.sms,
        )

    @cute.jit
    def _cast_model(self, value: cutlass.Float32):
        if cutlass.const_expr(self.model_is_fp16):
            return cutlass.Float16(value)
        return cutlass.BFloat16(value)

    @cute.jit
    def _had128_quad(
        self,
        v0: cutlass.Float32,
        v1: cutlass.Float32,
        v2: cutlass.Float32,
        v3: cutlass.Float32,
        lane: Int32,
    ):
        s0 = v0 + v1
        d0 = v0 - v1
        s1 = v2 + v3
        d1 = v2 - v3
        h0 = s0 + s1
        h1 = d0 + d1
        h2 = s0 - s1
        h3 = d0 - d1
        for i in cutlass.range_constexpr(5):
            stride = 1 << i
            p0 = cute.arch.shuffle_sync_bfly(h0, offset=stride)
            p1 = cute.arch.shuffle_sync_bfly(h1, offset=stride)
            p2 = cute.arch.shuffle_sync_bfly(h2, offset=stride)
            p3 = cute.arch.shuffle_sync_bfly(h3, offset=stride)
            if (lane & Int32(stride)) != Int32(0):
                h0 = p0 - h0
                h1 = p1 - h1
                h2 = p2 - h2
                h3 = p3 - h3
            else:
                h0 = p0 + h0
                h1 = p1 + h1
                h2 = p2 + h2
                h3 = p3 + h3
        scale = cutlass.Float32(0.088388347648)
        return h0 * scale, h1 * scale, h2 * scale, h3 * scale

    @cute.jit
    def _silu(self, value: cutlass.Float32) -> cutlass.Float32:
        exponent = cute.math.exp(-value, fastmath=self.fast_math)
        return value / (cutlass.Float32(1.0) + exponent)

    @cute.jit
    def __call__(
        self,
        source_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        auxiliary_ptr: cute.Pointer,
        scale0_ptr: cute.Pointer,
        scale1_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        packed_route_indices_ptr: cute.Pointer,
        block_expert_ids_ptr: cute.Pointer,
        packed_route_count_ptr: cute.Pointer,
        active_m: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        source_elements = self.max_routes * 2 * self.intermediate_size
        output_elements = source_elements
        auxiliary_elements = self.max_routes * self.hidden_size
        scale_elements = self.num_experts * 3 * self.intermediate_size
        if cutlass.const_expr(self.stage == "input_rotation"):
            source_elements = self.max_tokens * self.hidden_size
            output_elements = self.max_routes * self.hidden_size
            auxiliary_elements = output_elements
            scale_elements = self.num_experts * self.hidden_size
        elif cutlass.const_expr(self.stage == "fc1_unrotate"):
            auxiliary_elements = output_elements
        elif cutlass.const_expr(self.stage == "activation_rotation"):
            output_elements = self.max_routes * self.intermediate_size
            auxiliary_elements = output_elements
        else:
            output_elements = self.max_routes * self.hidden_size
            auxiliary_elements = output_elements
            scale_elements = self.num_experts * self.hidden_size

        source = cute.make_tensor(
            source_ptr,
            layout=cute.make_layout((source_elements,), stride=(1,)),
        )
        output = cute.make_tensor(
            output_ptr,
            layout=cute.make_layout((output_elements,), stride=(1,)),
        )
        auxiliary = cute.make_tensor(
            auxiliary_ptr,
            layout=cute.make_layout((auxiliary_elements,), stride=(1,)),
        )
        scale0 = cute.make_tensor(
            scale0_ptr,
            layout=cute.make_layout((scale_elements,), stride=(1,)),
        )
        scale1 = cute.make_tensor(
            scale1_ptr,
            layout=cute.make_layout((scale_elements,), stride=(1,)),
        )
        topk_weights = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout((self.max_routes,), stride=(1,)),
        )
        packed_route_indices = cute.make_tensor(
            packed_route_indices_ptr,
            layout=cute.make_layout((self.route_slots,), stride=(1,)),
        )
        block_expert_ids = cute.make_tensor(
            block_expert_ids_ptr,
            layout=cute.make_layout(
                ((self.route_slots + self.block_size_m - 1) // self.block_size_m,),
                stride=(1,),
            ),
        )
        packed_route_count = cute.make_tensor(
            packed_route_count_ptr,
            layout=cute.make_layout((1,), stride=(1,)),
        )
        blocks = self.hidden_size // 128
        if cutlass.const_expr(self.stage in ("fc1_unrotate", "activation_rotation")):
            blocks = self.intermediate_size // 128
        warps_per_cta = self.cta_threads // 32
        covering_grid = (self.route_slots * blocks + warps_per_cta - 1) // warps_per_cta
        grid = (min(covering_grid, self.sms * 4), 1, 1)
        self.kernel(
            source,
            output,
            auxiliary,
            scale0,
            scale1,
            topk_weights,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            active_m,
        ).launch(
            grid=grid,
            block=[self.cta_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        output: cute.Tensor,
        auxiliary: cute.Tensor,
        scale0: cute.Tensor,
        scale1: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        active_m: cutlass.Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        grid_blocks, _, _ = cute.arch.grid_dim()
        lane = Int32(thread) & Int32(31)
        warp = Int32(thread) >> Int32(5)
        warps_per_cta = Int32(self.cta_threads // 32)
        unit = Int32(block) * warps_per_cta + warp
        unit_stride = Int32(grid_blocks) * warps_per_cta
        live_routes = active_m * Int32(self.topk)
        route_count = packed_route_count[Int32(0)].to(Int32)
        dimension = Int32(self.hidden_size)
        if cutlass.const_expr(self.stage in ("fc1_unrotate", "activation_rotation")):
            dimension = Int32(self.intermediate_size)
        blocks_per_row = dimension // Int32(128)
        total_units = route_count * blocks_per_row
        while unit < total_units:
            route_position = unit // blocks_per_row
            dimension_block = unit - route_position * blocks_per_row
            route = packed_route_indices[route_position].to(Int32)
            expert = block_expert_ids[route_position // Int32(self.block_size_m)].to(
                Int32
            )
            if (
                route >= Int32(0)
                and route < live_routes
                and expert >= Int32(0)
                and expert < Int32(self.num_experts)
            ):
                col0 = dimension_block * Int32(128) + lane * Int32(4)
                if cutlass.const_expr(self.stage == "input_rotation"):
                    token = route // Int32(self.topk)
                    source_base = token * Int32(self.hidden_size) + col0
                    scale_base = expert * Int32(self.hidden_size) + col0
                    output_base = route * Int32(self.hidden_size) + col0
                    x0 = cutlass.Float16(
                        source[source_base + Int32(0)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    x1 = cutlass.Float16(
                        source[source_base + Int32(1)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    x2 = cutlass.Float16(
                        source[source_base + Int32(2)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    x3 = cutlass.Float16(
                        source[source_base + Int32(3)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    g0 = cutlass.Float16(
                        x0 * scale0[scale_base + Int32(0)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    g1 = cutlass.Float16(
                        x1 * scale0[scale_base + Int32(1)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    g2 = cutlass.Float16(
                        x2 * scale0[scale_base + Int32(2)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    g3 = cutlass.Float16(
                        x3 * scale0[scale_base + Int32(3)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    u0 = cutlass.Float16(
                        x0 * scale1[scale_base + Int32(0)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    u1 = cutlass.Float16(
                        x1 * scale1[scale_base + Int32(1)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    u2 = cutlass.Float16(
                        x2 * scale1[scale_base + Int32(2)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    u3 = cutlass.Float16(
                        x3 * scale1[scale_base + Int32(3)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    gh0, gh1, gh2, gh3 = self._had128_quad(g0, g1, g2, g3, lane)
                    uh0, uh1, uh2, uh3 = self._had128_quad(u0, u1, u2, u3, lane)
                    output[output_base + Int32(0)] = cutlass.Float16(gh0)
                    output[output_base + Int32(1)] = cutlass.Float16(gh1)
                    output[output_base + Int32(2)] = cutlass.Float16(gh2)
                    output[output_base + Int32(3)] = cutlass.Float16(gh3)
                    auxiliary[output_base + Int32(0)] = cutlass.Float16(uh0)
                    auxiliary[output_base + Int32(1)] = cutlass.Float16(uh1)
                    auxiliary[output_base + Int32(2)] = cutlass.Float16(uh2)
                    auxiliary[output_base + Int32(3)] = cutlass.Float16(uh3)

                elif cutlass.const_expr(self.stage == "fc1_unrotate"):
                    source_base = route * Int32(2 * self.intermediate_size) + col0
                    up_base = source_base + Int32(self.intermediate_size)
                    scale_base = expert * Int32(3 * self.intermediate_size) + col0
                    gh0, gh1, gh2, gh3 = self._had128_quad(
                        source[source_base + Int32(0)].to(cutlass.Float32),
                        source[source_base + Int32(1)].to(cutlass.Float32),
                        source[source_base + Int32(2)].to(cutlass.Float32),
                        source[source_base + Int32(3)].to(cutlass.Float32),
                        lane,
                    )
                    uh0, uh1, uh2, uh3 = self._had128_quad(
                        source[up_base + Int32(0)].to(cutlass.Float32),
                        source[up_base + Int32(1)].to(cutlass.Float32),
                        source[up_base + Int32(2)].to(cutlass.Float32),
                        source[up_base + Int32(3)].to(cutlass.Float32),
                        lane,
                    )
                    output_base = source_base
                    output_up_base = up_base
                    intermediate = Int32(self.intermediate_size)
                    output[output_base + Int32(0)] = self._cast_model(
                        gh0 * scale0[scale_base + Int32(0)].to(cutlass.Float32)
                    )
                    output[output_base + Int32(1)] = self._cast_model(
                        gh1 * scale0[scale_base + Int32(1)].to(cutlass.Float32)
                    )
                    output[output_base + Int32(2)] = self._cast_model(
                        gh2 * scale0[scale_base + Int32(2)].to(cutlass.Float32)
                    )
                    output[output_base + Int32(3)] = self._cast_model(
                        gh3 * scale0[scale_base + Int32(3)].to(cutlass.Float32)
                    )
                    output[output_up_base + Int32(0)] = self._cast_model(
                        uh0
                        * scale0[scale_base + intermediate + Int32(0)].to(
                            cutlass.Float32
                        )
                    )
                    output[output_up_base + Int32(1)] = self._cast_model(
                        uh1
                        * scale0[scale_base + intermediate + Int32(1)].to(
                            cutlass.Float32
                        )
                    )
                    output[output_up_base + Int32(2)] = self._cast_model(
                        uh2
                        * scale0[scale_base + intermediate + Int32(2)].to(
                            cutlass.Float32
                        )
                    )
                    output[output_up_base + Int32(3)] = self._cast_model(
                        uh3
                        * scale0[scale_base + intermediate + Int32(3)].to(
                            cutlass.Float32
                        )
                    )

                elif cutlass.const_expr(self.stage == "activation_rotation"):
                    source_base = route * Int32(2 * self.intermediate_size) + col0
                    up_base = source_base + Int32(self.intermediate_size)
                    output_base = route * Int32(self.intermediate_size) + col0
                    scale_base = (
                        expert * Int32(3 * self.intermediate_size)
                        + Int32(2 * self.intermediate_size)
                        + col0
                    )
                    # Match the ordinary gated activation contract: SiLU is rounded
                    # to model dtype before the model-dtype multiply, then the result
                    # is rounded again. This is the component oracle that the generic
                    # vLLM MoE LoRA path uses.
                    sg0 = self._cast_model(
                        self._silu(source[source_base + Int32(0)].to(cutlass.Float32))
                    )
                    sg1 = self._cast_model(
                        self._silu(source[source_base + Int32(1)].to(cutlass.Float32))
                    )
                    sg2 = self._cast_model(
                        self._silu(source[source_base + Int32(2)].to(cutlass.Float32))
                    )
                    sg3 = self._cast_model(
                        self._silu(source[source_base + Int32(3)].to(cutlass.Float32))
                    )
                    a0 = self._cast_model(
                        sg0.to(cutlass.Float32)
                        * source[up_base + Int32(0)].to(cutlass.Float32)
                    )
                    a1 = self._cast_model(
                        sg1.to(cutlass.Float32)
                        * source[up_base + Int32(1)].to(cutlass.Float32)
                    )
                    a2 = self._cast_model(
                        sg2.to(cutlass.Float32)
                        * source[up_base + Int32(2)].to(cutlass.Float32)
                    )
                    a3 = self._cast_model(
                        sg3.to(cutlass.Float32)
                        * source[up_base + Int32(3)].to(cutlass.Float32)
                    )
                    r0 = cutlass.Float16(a0).to(cutlass.Float32) * scale0[
                        scale_base + Int32(0)
                    ].to(cutlass.Float32)
                    r1 = cutlass.Float16(a1).to(cutlass.Float32) * scale0[
                        scale_base + Int32(1)
                    ].to(cutlass.Float32)
                    r2 = cutlass.Float16(a2).to(cutlass.Float32) * scale0[
                        scale_base + Int32(2)
                    ].to(cutlass.Float32)
                    r3 = cutlass.Float16(a3).to(cutlass.Float32) * scale0[
                        scale_base + Int32(3)
                    ].to(cutlass.Float32)
                    rh0, rh1, rh2, rh3 = self._had128_quad(r0, r1, r2, r3, lane)
                    output[output_base + Int32(0)] = a0
                    output[output_base + Int32(1)] = a1
                    output[output_base + Int32(2)] = a2
                    output[output_base + Int32(3)] = a3
                    auxiliary[output_base + Int32(0)] = cutlass.Float16(rh0)
                    auxiliary[output_base + Int32(1)] = cutlass.Float16(rh1)
                    auxiliary[output_base + Int32(2)] = cutlass.Float16(rh2)
                    auxiliary[output_base + Int32(3)] = cutlass.Float16(rh3)

                else:
                    source_base = route * Int32(self.hidden_size) + col0
                    scale_base = expert * Int32(self.hidden_size) + col0
                    h0, h1, h2, h3 = self._had128_quad(
                        source[source_base + Int32(0)].to(cutlass.Float32),
                        source[source_base + Int32(1)].to(cutlass.Float32),
                        source[source_base + Int32(2)].to(cutlass.Float32),
                        source[source_base + Int32(3)].to(cutlass.Float32),
                        lane,
                    )
                    route_weight = topk_weights[route].to(cutlass.Float32)
                    output[source_base + Int32(0)] = self._cast_model(
                        h0
                        * scale0[scale_base + Int32(0)].to(cutlass.Float32)
                        * route_weight
                    )
                    output[source_base + Int32(1)] = self._cast_model(
                        h1
                        * scale0[scale_base + Int32(1)].to(cutlass.Float32)
                        * route_weight
                    )
                    output[source_base + Int32(2)] = self._cast_model(
                        h2
                        * scale0[scale_base + Int32(2)].to(cutlass.Float32)
                        * route_weight
                    )
                    output[source_base + Int32(3)] = self._cast_model(
                        h3
                        * scale0[scale_base + Int32(3)].to(cutlass.Float32)
                        * route_weight
                    )
            unit += unit_stride


@dataclass(frozen=True)
class TrellisLoRAStageCompileResult:
    """One precompiled split-stage launch."""

    compiled: object
    stage: str
    max_tokens: int
    topk: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    block_size_m: int
    route_slots: int
    model_dtype: torch.dtype
    fast_math: bool


def compile_trellis_lora_stage(
    *,
    stage: str,
    max_tokens: int,
    topk: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    block_size_m: int,
    route_slots: int,
    model_dtype: torch.dtype,
    fast_math: bool,
) -> TrellisLoRAStageCompileResult:
    """Compile one fixed-capacity coordinate-transform stage."""
    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    if device is None:
        raise RuntimeError("CUDA must be available before compiling Trellis LoRA")
    sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    kernel = _TrellisLoRAStageKernel(
        stage=stage,
        max_tokens=max_tokens,
        topk=topk,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        block_size_m=block_size_m,
        route_slots=route_slots,
        model_dtype=model_dtype,
        fast_math=fast_math,
        sms=sms,
    )
    cache_key = ("trellis_lora_stage", device, kernel.__cache_key__)
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached

    model_type = _cutlass_dtype(model_dtype)
    fp16_ptr = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16)
    model_ptr = make_ptr(model_type, 16, cute.AddressSpace.gmem, assumed_align=16)
    source_ptr = model_ptr
    output_ptr = model_ptr
    if stage == "input_rotation":
        output_ptr = fp16_ptr
    elif stage in ("fc1_unrotate", "fc2_unrotate_weight"):
        source_ptr = fp16_ptr
    auxiliary_ptr = fp16_ptr
    scale_ptr = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16)
    topk_weights_ptr = make_ptr(
        cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    route_ptr = make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = sparkinfer_compile(
        kernel,
        source_ptr,
        output_ptr,
        auxiliary_ptr,
        scale_ptr,
        scale_ptr,
        topk_weights_ptr,
        route_ptr,
        route_ptr,
        route_ptr,
        Int32(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            f"moe.trellis_lora.{stage}",
            1,
            cache_key,
        ),
    )
    result = TrellisLoRAStageCompileResult(
        compiled=compiled,
        stage=stage,
        max_tokens=int(max_tokens),
        topk=int(topk),
        num_experts=int(num_experts),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        block_size_m=int(block_size_m),
        route_slots=int(route_slots),
        model_dtype=model_dtype,
        fast_math=bool(fast_math),
    )
    _CACHE[cache_key] = result
    return result


def launch_trellis_lora_stage(
    launch: TrellisLoRAStageCompileResult,
    *,
    source: torch.Tensor,
    output: torch.Tensor,
    auxiliary: torch.Tensor,
    scale0: torch.Tensor,
    scale1: torch.Tensor,
    topk_weights: torch.Tensor,
    packed_route_indices: torch.Tensor,
    block_expert_ids: torch.Tensor,
    packed_route_count: torch.Tensor,
    active_m: int,
    stream: cuda.CUstream | None = None,
) -> None:
    """Launch one split stage with fixed caller-owned buffers."""
    if int(active_m) < 1 or int(active_m) > int(launch.max_tokens):
        raise ValueError(
            f"active_m must be in [1, {launch.max_tokens}], got {active_m}"
        )
    tensors = (
        source,
        output,
        auxiliary,
        scale0,
        scale1,
        topk_weights,
        packed_route_indices,
        block_expert_ids,
        packed_route_count,
    )
    if any(not tensor.is_cuda or not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("Trellis LoRA stage tensors must be contiguous CUDA tensors")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("Trellis LoRA stage tensors must share one CUDA device")
    if scale0.dtype != torch.float16 or scale1.dtype != torch.float16:
        raise TypeError("Trellis LoRA rotation scales must be fp16")
    if topk_weights.dtype != torch.float32:
        raise TypeError("Trellis LoRA top-k weights must be fp32")
    for name, tensor in (
        ("packed_route_indices", packed_route_indices),
        ("block_expert_ids", block_expert_ids),
        ("packed_route_count", packed_route_count),
    ):
        if tensor.dtype != torch.int32:
            raise TypeError(f"{name} must be int32")

    model_type = _cutlass_dtype(launch.model_dtype)
    source_type = model_type
    output_type = model_type
    if launch.stage == "input_rotation":
        output_type = cutlass.Float16
    elif launch.stage in ("fc1_unrotate", "fc2_unrotate_weight"):
        source_type = cutlass.Float16
    expected_source_dtype = (
        torch.float16 if source_type == cutlass.Float16 else torch.bfloat16
    )
    expected_output_dtype = (
        torch.float16 if output_type == cutlass.Float16 else torch.bfloat16
    )
    if source.dtype != expected_source_dtype:
        raise TypeError(
            f"{launch.stage} source must be {expected_source_dtype}, got {source.dtype}"
        )
    if output.dtype != expected_output_dtype or auxiliary.dtype != torch.float16:
        raise TypeError(
            f"{launch.stage} output/auxiliary dtypes must be "
            f"{expected_output_dtype}/torch.float16"
        )

    stream = current_cuda_stream() if stream is None else stream
    launch.compiled(
        make_ptr(
            source_type,
            source.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            output_type,
            output.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float16,
            auxiliary.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float16,
            scale0.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float16,
            scale1.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32,
            topk_weights.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Int32,
            packed_route_indices.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Int32,
            block_expert_ids.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Int32,
            packed_route_count.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        Int32(active_m),
        stream,
    )


def clear_trellis_lora_stage_cache() -> None:
    """Drop compiled split-stage launch handles."""
    _CACHE.clear()


__all__ = [
    "TrellisLoRAStageCompileResult",
    "clear_trellis_lora_stage_cache",
    "compile_trellis_lora_stage",
    "launch_trellis_lora_stage",
]
