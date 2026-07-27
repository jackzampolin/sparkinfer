from __future__ import annotations

import pytest
import torch

from sparkinfer.moe import trellis_moe


def _problem():
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16
    bits = 3
    num_experts = 2
    hidden_size = 256
    intermediate_size = 256
    topk = 2
    max_tokens = 2
    generator = torch.Generator(device=device)
    generator.manual_seed(20260727)

    w13 = torch.randint(
        -(1 << 15),
        1 << 15,
        (
            2,
            num_experts,
            hidden_size // 16,
            intermediate_size // 16,
            16 * bits,
        ),
        dtype=torch.int16,
        device=device,
        generator=generator,
    )
    w2 = torch.randint(
        -(1 << 15),
        1 << 15,
        (
            num_experts,
            intermediate_size // 16,
            hidden_size // 16,
            16 * bits,
        ),
        dtype=torch.int16,
        device=device,
        generator=generator,
    )
    gate_suh = torch.ones(
        (num_experts, hidden_size), dtype=torch.float16, device=device
    )
    up_suh = torch.ones_like(gate_suh)
    intermediate_rotations = torch.ones(
        (num_experts, 3 * intermediate_size),
        dtype=torch.float16,
        device=device,
    )
    down_svh = torch.ones_like(gate_suh)
    weights = trellis_moe.prepare_weights(
        w13,
        w2,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        codebook="mcg",
        tile_config=(64, 128, 64, 128),
    )
    caps = trellis_moe.Caps(
        max_tokens=max_tokens,
        num_topk=topk,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        route_num_experts=num_experts,
        block_size_m=8,
        trellis_bits=bits,
        tile_config=(64, 128, 64, 128),
        input_dtype=dtype,
        device=device,
    )
    hidden_states = (
        torch.randn(
            (max_tokens, hidden_size),
            dtype=dtype,
            device=device,
            generator=generator,
        )
        * 0.01
    ).contiguous()
    topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64, device=device)
    topk_weights = torch.tensor(
        [[0.7, 0.3], [0.4, 0.6]], dtype=torch.float32, device=device
    )
    return caps, weights, hidden_states, topk_weights, topk_ids


def _scratch(plan):
    spec = plan.scratch_specs()[0]
    return torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_lora_split_zero_delta_matches_fused_base() -> None:
    caps, weights, hidden_states, topk_weights, topk_ids = _problem()
    base_plan = trellis_moe.plan(caps)
    lora_plan = trellis_moe.plan_lora(caps)
    base_binding = trellis_moe.bind(
        base_plan,
        scratch=_scratch(base_plan),
        a=hidden_states,
        weights=weights,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )
    lora_scratch = _scratch(lora_plan)
    lora_binding = trellis_moe.bind_lora(
        lora_plan,
        scratch=lora_scratch,
        a=hidden_states,
        weights=weights,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )

    expected = trellis_moe.run(binding=base_binding).clone()
    lora_binding.run_fc1_base()
    lora_binding.run_activation()
    lora_binding.run_fc2_base()
    actual = lora_binding.run_reduce()
    torch.cuda.synchronize()

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.to(torch.float32),
        expected.to(torch.float32),
        rtol=0.04,
        atol=0.02,
    )

    rebound = trellis_moe.bind_lora(
        lora_plan,
        scratch=lora_scratch,
        a=hidden_states,
        weights=weights,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )
    assert rebound.fc1_model.data_ptr() == lora_binding.fc1_model.data_ptr()
    assert (
        rebound.activation_model.data_ptr() == lora_binding.activation_model.data_ptr()
    )
    assert rebound.route_output.data_ptr() == lora_binding.route_output.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_lora_split_replays_with_stable_graph_pointers() -> None:
    caps, weights, hidden_states, topk_weights, topk_ids = _problem()
    plan = trellis_moe.plan_lora(caps)
    binding = trellis_moe.bind_lora(
        plan,
        scratch=_scratch(plan),
        a=hidden_states,
        weights=weights,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )

    def run() -> None:
        binding.run_fc1_base()
        binding.run_activation()
        binding.run_fc2_base()
        binding.run_reduce()

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    hidden_states.add_(0.001)
    graph.replay()
    captured = binding.output.clone()
    run()
    torch.cuda.synchronize()
    eager = binding.output.clone()

    torch.testing.assert_close(
        captured.to(torch.float32),
        eager.to(torch.float32),
        rtol=0.001,
        atol=0.001,
    )
