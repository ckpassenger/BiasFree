#!/usr/bin/env python3
"""Unit, causality, and regression-fixture tests for all boundary calibration modules."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "04_qwen4_35b_sparse_moe"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "05_adaptation_and_pretraining"))

from biasfree import (
    AnchorLockedEntrance,
    CenteredPassagePooler,
    CrossLayerDraftAligner,
    FunctionPreservingRouterReparam,
    RunningCenterRMSNorm,
    SinkAndDualBankEqualizer,
    StackedCSA4to1ZeroTrainQSAIndexer,
    StreamingZeroTrainQSAIndexer,
    SubspaceRouterProjector,
    TruncationGatedMoERouter,
    UnbundledOverlapSparseIndexer,
    ZeroTrainRotaryKeyProjector,
    quant_fp4_ue8m0,
    quant_int2_ue8m0,
    score_space_trend_projection,
    stable_rotary_frequency_mask,
)
from run_from_scratch_norm_5way import UnifiedNormStudyLM
from train_ultracompact_geometric_qsa import ControlCompactOfficialQSA, UltraCompactGeometricQSA
from biasfree.quantization import hadamard_transform


def test_passage_pooler_removes_cone_collapse() -> None:
    torch.manual_seed(0)
    d = 128
    mu = torch.randn(d) * 2.5
    docs = [mu.unsqueeze(0) + torch.randn(48, d) * 0.4 for _ in range(32)]

    raw_vecs = F.normalize(torch.stack([h[1:].mean(0) for h in docs]), dim=-1)
    raw_cos = float((raw_vecs @ raw_vecs.T - torch.eye(32)).sum() / (32 * 31))
    assert raw_cos > 0.85, f"Expected raw cone collapse, got {raw_cos}"

    pooler = CenteredPassagePooler(d)
    pooler.fit_unlabeled(docs[:16])
    cal_vecs = torch.stack([pooler(h) for h in docs[16:]])
    cal_cos = float((cal_vecs @ cal_vecs.T - torch.eye(16)).sum() / (16 * 15))
    assert abs(cal_cos) < 0.08, f"Expected near-zero centered cosine, got {cal_cos}"


def test_router_reparam_exact_step0_equivalence() -> None:
    torch.manual_seed(1)
    e_cnt, d = 64, 128
    wr = torch.randn(e_cnt, d) * 0.1 + torch.randn(1, d) * 0.4
    mu = torch.randn(d)
    x = mu.unsqueeze(0) + torch.randn(20, d) * 0.5

    p_orig = F.softmax(x @ wr.T, dim=-1)
    reparam = FunctionPreservingRouterReparam(wr, mu)
    p_new = F.softmax(reparam(x), dim=-1)
    max_diff = float((p_orig - p_new).detach().abs().max().item())
    assert max_diff < 1e-6, f"Step-0 router probabilities differed by {max_diff}"


def test_truncation_gated_router_short_context_identity() -> None:
    torch.manual_seed(2)
    cal = TruncationGatedMoERouter([3, 19], num_attn_heads=8, num_experts=32)
    cal.delta_router_bias["19"].data.normal_(0, 0.5)
    logits = torch.randn(4, 32)
    g_short = cal.compute_gate(19, torch.tensor([0.8, 0.5, 0.0, 0.9]), torch.tensor([0.0, 0.0, 0.95, 0.0]))
    out = cal.adjust_router_logits(19, logits, g_short)
    assert float((out - logits).detach().abs().max().item()) == 0.0


def test_unbundled_sparse_indexer_seed7_regression_and_parity() -> None:
    fix_path = REPO_ROOT / "tests" / "fixtures" / "indexer_seed7_regression.pt"
    assert fix_path.exists(), f"Missing regression fixture: {fix_path}"
    fix = torch.load(fix_path, map_location="cpu", weights_only=False)

    m_lib = UnbundledOverlapSparseIndexer(
        fix["iqk_w"], fix["iq_n"], fix["ik_n"], fix["inv_freq"], clean_rms=fix["clean_rms"]
    )
    m_exp = UltraCompactGeometricQSA(
        {"iqk_proj": fix["iqk_w"], "iq_norm": fix["iq_n"], "ik_norm": fix["ik_n"]},
        fix["inv_freq"],
        clean_rms=fix["clean_rms"],
    )
    with torch.no_grad():
        for k, v in fix["state_deltas"].items():
            getattr(m_lib, k).copy_(v)
            getattr(m_exp, k).copy_(v)

    for qm in ("bf16", "fp4", "int2"):
        c_lib = m_lib.encode_prefix_keys(fix["x_pref"], quant_mode=qm)
        c_exp = m_exp.encode_prefix_keys(fix["x_pref"], quant_mode=qm)
        s_lib = m_lib.score_queries(fix["x_q"], fix["q_pos"], c_lib, quant_mode=qm)
        s_exp = m_exp.score_queries(fix["x_q"], fix["q_pos"], c_exp, quant_mode=qm)

        # 1. Bit-for-bit parity between library class and experiment class
        assert float((s_lib - s_exp).abs().max().item()) == 0.0, f"Mismatch on {qm}"
        assert int((s_lib.argmax(-1) != s_exp.argmax(-1)).sum().item()) == 0, f"Top-1 mismatch on {qm}"

        # 2. Exact match against saved seed-7 golden fixture (1e-5 handles multithreaded ARM/x86 FP32 reduction order)
        exp_sc = fix["expected"][qm]["scores"]
        exp_tk = fix["expected"][qm]["topk8"]
        assert float((s_lib - exp_sc).abs().max().item()) < 1e-5, f"Fixture score drift on {qm}"
        assert torch.equal(s_lib.topk(8, dim=-1).indices, exp_tk), f"Fixture Top-8 drift on {qm}"

    # Verify frozen corpus buffer restoration if saved in fixture
    if "cal_buffers" in fix:
        with torch.no_grad():
            for bk, bv in fix["cal_buffers"].items():
                getattr(m_lib, bk).copy_(bv)
                getattr(m_exp, bk).copy_(bv)
        for qm in ("bf16", "fp4", "int2"):
            cache = m_lib.encode_prefix_keys(fix["x_pref"], quant_mode=qm)
            s_lib = m_lib.score_queries(fix["x_q"], fix["q_pos"], cache, quant_mode=qm)
            exp_cache = m_exp.encode_prefix_keys(fix["x_pref"], quant_mode=qm)
            s_exp = m_exp.score_queries(fix["x_q"], fix["q_pos"], exp_cache, quant_mode=qm)
            expected = fix["expected_fitted"][qm]
            assert torch.equal(s_lib, s_exp)
            assert torch.equal(s_lib.topk(8, dim=-1).indices, expected["topk8"])
            scores_for_golden = s_lib
            if qm == "fp4":
                # One coefficient in this fixture lies at the E2M1 midpoint 0.75.
                # FP32 kernels can land on either side. The saved scores used 0.5.
                keys, static, query_mean = cache
                raw_keys, _, _ = m_lib.encode_prefix_keys(fix["x_pref"], quant_mode="bf16")
                block = hadamard_transform(raw_keys)[1, 32:64]
                _, scale = quant_fp4_ue8m0(block)
                scale = scale.item()
                assert abs(block[55 - 32].item() / scale - 0.75) < 1e-6
                assert keys[1, 55].item() / scale in (0.5, 1.0)
                golden_keys = keys.clone()
                golden_keys[1, 55] = 0.5 * scale
                scores_for_golden = m_lib.score_queries(
                    fix["x_q"], fix["q_pos"], (golden_keys, static, query_mean), quant_mode=qm
                )
            torch.testing.assert_close(scores_for_golden, expected["scores"], rtol=0, atol=1e-5)

    q4, _ = quant_fp4_ue8m0(torch.randn(8, 128))
    q2, _ = quant_int2_ue8m0(torch.randn(8, 128))
    assert q4.shape == (8, 128) and q2.shape == (8, 128)


def test_unbundled_sparse_indexer_strict_prefix_causality_seed7() -> None:
    """Altering future positions > 128 (`2 - x`) must produce ZERO change on pos=128 scoring blocks 1..27."""
    fix_path = REPO_ROOT / "tests" / "fixtures" / "indexer_seed7_regression.pt"
    fix = torch.load(fix_path, map_location="cpu", weights_only=False)

    torch.manual_seed(7)
    x_long = torch.randn(256, fix["x_pref"].shape[-1])
    x_cf = x_long.clone()
    x_cf[129:] = 2.0 - x_cf[129:]

    for use_fitted in (False, True):
        mod = UnbundledOverlapSparseIndexer(
            fix["iqk_w"], fix["iq_n"], fix["ik_n"], fix["inv_freq"], clean_rms=fix["clean_rms"]
        )
        with torch.no_grad():
            for k, v in fix["state_deltas"].items():
                getattr(mod, k).copy_(v)
        if use_fitted:
            mod.fit_corpus_stats([fix["x_pref"]])

        q_pos = torch.tensor([128], dtype=torch.long)
        x_q = x_long[128:129]
        for qm in ("bf16", "fp4", "int2"):
            c_a = mod.encode_prefix_keys(x_long, quant_mode=qm)
            c_b = mod.encode_prefix_keys(x_cf, quant_mode=qm)
            s_a = mod.score_queries(x_q, q_pos, c_a, quant_mode=qm)[:, 1:28]
            s_b = mod.score_queries(x_q, q_pos, c_b, quant_mode=qm)[:, 1:28]
            assert float((s_a - s_b).abs().max().item()) == 0.0, f"Future leak in indexer (fitted={use_fitted}, qm={qm})"
            assert torch.equal(s_a.topk(4, dim=-1).indices, s_b.topk(4, dim=-1).indices)


def test_running_center_norm_strict_prefix_causality() -> None:
    """Changing future tokens [L/2..L) in `.train()` mode must have 0.0 effect on past outputs [0..L/2)."""
    torch.manual_seed(4)
    rc_a = RunningCenterRMSNorm(64, momentum=0.9)
    rc_a.train()
    # Warm up across two batches so running_mean is non-zero and active
    _ = rc_a(torch.randn(4, 32, 64) + 2.5)
    _ = rc_a(torch.randn(4, 32, 64) + 2.5)

    rc_b = copy.deepcopy(rc_a)
    rc_a.train()
    rc_b.train()

    x1 = torch.randn(4, 32, 64) + 2.5
    x2 = x1.clone()
    x2[:, 16:, :] = torch.randn(4, 16, 64) * 10.0 - 7.0  # drastically alter future tokens

    out1 = rc_a(x1)
    out2 = rc_b(x2)
    max_prefix_diff = float((out1[:, :16, :] - out2[:, :16, :]).abs().max().item())
    assert max_prefix_diff == 0.0, f"Causal leakage detected in RunningCenterRMSNorm: {max_prefix_diff}"

    # Verify post-update running_mean keeps output centered on subsequent batch
    out_next = rc_a(torch.randn(4, 32, 64) + 2.5)
    assert float(out_next.detach().mean().abs()) < 0.08


def test_draft_aligner() -> None:
    torch.manual_seed(5)
    aligner = CrossLayerDraftAligner(64)
    h_mid = torch.randn(100, 64) + 2.0
    h_fin = torch.randn(100, 64) - 1.5
    aligner.fit_unlabeled(h_mid, h_fin)
    aligned = aligner(h_mid)
    assert float((aligned.mean(0) - h_fin.mean(0)).abs().max()) < 1e-5


def test_same_checkpoint_eval_override_zero_future_leak_and_param_counts() -> None:
    """Changing eval indices [40..48) must produce 0.0 change on [0..40) across all same-checkpoint controls."""
    torch.manual_seed(6)
    m = UnifiedNormStudyLM(vocab_size=128, norm_kind="RMSNorm", explicit_bias=False, center_block_pre_rms=False, d=192, n_layers=2)
    m.eval()
    tr_batch = torch.randint(0, 128, (8, 64))
    with torch.no_grad():
        _ = m(tr_batch, diag=False, eval_override_mode="record_train_stats")
        x1 = torch.randint(0, 128, (4, 64))
        x2 = x1.clone()
        x2[:, 40:48] = (x2[:, 40:48] + 19) % 128
        for mode in (None, "post_rope_sub_const", "pre_rms_sub_mu"):
            lg1, _ = m(x1, diag=True, eval_override_mode=mode)
            lg2, _ = m(x2, diag=True, eval_override_mode=mode)
            diff = float((lg1[:, :40, :] - lg2[:, :40, :]).abs().max().item())
            assert diff == 0.0, f"Eval future leak in mode={mode}: {diff}"

    # Verify exact trainable parameter counts reported in paper (577, 695, 273)
    fix = torch.load(REPO_ROOT / "tests" / "fixtures" / "indexer_seed7_regression.pt", map_location="cpu", weights_only=False)
    at = {"iqk_proj": fix["iqk_w"], "iq_norm": fix["iq_n"], "ik_norm": fix["ik_n"]}
    c_mod = ControlCompactOfficialQSA(at, fix["inv_freq"])
    o_mod = UltraCompactGeometricQSA(at, fix["inv_freq"], clean_rms=fix["clean_rms"])
    r_mod = TruncationGatedMoERouter([19], num_attn_heads=16, num_experts=256)
    assert sum(p.numel() for p in c_mod.parameters() if p.requires_grad) == 577
    assert sum(p.numel() for p in o_mod.parameters() if p.requires_grad) == 695
    assert sum(p.numel() for p in r_mod.parameters() if p.requires_grad) == 273


def test_zerotrain_rotary_key_projector_and_entrance_operators() -> None:
    """Verify ZeroTrain parameter-free rotary-key projection (Eq. 7), causality, and subspace projections."""
    torch.manual_seed(11)
    inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    proj = ZeroTrainRotaryKeyProjector(inv_freq, reference_half_span=2048.0, sink_blocks=1)
    assert sum(p.numel() for p in proj.parameters()) == 0

    # Sub-cycle plane preserves recency (w -> 0); highest-frequency multi-cycle plane attenuates carrier (w -> 1)
    w_cont = stable_rotary_frequency_mask(inv_freq, half_span=2048.0)
    w_disc = stable_rotary_frequency_mask(inv_freq, num_blocks=1024, block_stride=4.0, discrete_dirichlet=True)
    assert float(w_cont[0].item()) > 0.999 and float(w_cont[31].item()) < 1e-4
    assert float((w_cont - w_disc).abs().max().item()) < 5e-3

    # Strict prefix causality & unrotated NoPE preservation on [64 blocks, 128 dims]
    k_pre = torch.randn(64, 128) + 1.5
    k_cf = k_pre.clone()
    k_cf[33:] = -3.0 * k_cf[33:] + 4.0
    pos_g = torch.arange(0, 64 * 4, 4, dtype=torch.float32)

    k_proj_a = proj.project_pre_rope_keys(k_pre)
    k_proj_b = proj.project_pre_rope_keys(k_cf)
    # Unrotated slice [64:] is strictly bit-identical to stock k_pre[:, 64:]
    assert float((k_proj_a[:, 64:] - k_pre[:, 64:]).abs().max().item()) < 1e-6
    # Blocks 0..32 depend zero on future blocks >= 33
    assert float((k_proj_a[:33] - k_proj_b[:33]).abs().max().item()) == 0.0

    k_rot = proj.encode_rotated_keys(k_pre, pos_g)
    q_pre = torch.randn(2, 4, 128)
    scores = proj.score(q_pre, torch.tensor([128.0, 240.0]), k_rot)
    assert scores.shape == (2, 64)

    # Score-space trend projection preserves constant + linear trends identically
    g_lin = torch.linspace(-1.0, 1.0, 64)
    pure_trend = 2.5 + 1.3 * g_lin
    assert float((score_space_trend_projection(pure_trend, pure_trend) - pure_trend).abs().max().item()) < 1e-5

    # Router nullspace projection cancels centered logit drift A * Delta_mu while preserving nullspace
    w_r = torch.randn(16, 64)
    sub_proj = SubspaceRouterProjector(w_r, center_experts=True)
    x_anc = torch.randn(32, 64) + 0.5
    mu_anc = x_anc.mean(0)
    drift = torch.randn(64) * 3.0
    x_drifted = x_anc + drift
    x_fixed = sub_proj(x_drifted, mu_anc)
    pw = w_r - w_r.mean(0, keepdim=True)
    assert float(((x_fixed.mean(0) - mu_anc) @ pw.T).abs().max().item()) < 5e-5

    # Anchor mean & variance lock + virtual-sink readout restoration
    lock = AnchorLockedEntrance(64)
    lock.lock_anchor(x_anc)
    x_locked = lock(x_drifted * 2.5)
    assert float((x_locked.mean(0) - mu_anc).abs().max().item()) < 1e-5

    real_logits = torch.randn(32) - 3.0
    dc = SinkAndDualBankEqualizer.virtual_sink_logit_shift(real_logits, sink_logit=1.0, target_mass=0.66)
    probs_real = torch.exp(real_logits + dc).sum() / (torch.exp(real_logits + dc).sum() + torch.exp(torch.tensor(1.0)))
    assert abs(float(probs_real.item()) - 0.66) < 1e-4


def test_streaming_full_stream_qsa_official_selection_alignment() -> None:
    """Verify full-stream QSA indexer matches official HF `select_compression_indices` & zero-hyperparam Dirichlet Eq. (6–7)."""
    torch.manual_seed(17)
    inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    stream_idx = StreamingZeroTrainQSAIndexer(inv_freq, group_size=4, sink_blocks=1)
    assert sum(p.numel() for p in stream_idx.parameters()) == 0

    n_toks = 120
    ik_seq = torch.randn(n_toks, 128) + 1.25
    q_seq = torch.randn(n_toks, 4, 128)

    for t_pos in range(n_toks):
        t_cur = t_pos + 1
        # Official HF rule: own_group = t_pos // 4 is scored BEFORE any newly completed own_group enters prior candidates!
        sel_raw = stream_idx.select_tokens(q_seq[t_pos], cur_pos=t_pos, budget=64, mode="raw")
        sel_zt = stream_idx.select_tokens(q_seq[t_pos], cur_pos=t_pos, budget=64, mode="zerotrain_key_only")

        if t_cur <= 64:
            expected_dense = torch.arange(t_cur, dtype=torch.long)
            assert torch.equal(sel_raw, expected_dense)
            assert torch.equal(sel_zt, expected_dense)
        else:
            own_group = (t_cur - 1) // 4
            own_len = t_cur - own_group * 4
            assert 1 <= own_len <= 4
            assert sel_zt.numel() == 15 * 4 + own_len
            assert torch.equal(sel_zt[-own_len:], torch.arange(own_group * 4, t_cur, dtype=torch.long))
            assert int(sel_zt[:-own_len].max().item()) < own_group * 4

            # Exact algebraic equivalence against full pre-RoPE uniform key centering + discrete Dirichlet mask!
            sc_stream = stream_idx.score_prior_groups(q_seq[t_pos], cur_pos=t_pos, mode="zerotrain_key_only")
            ik_grp_cur = ik_seq[: own_group * 4].view(own_group, 4, 128).mean(dim=1)
            mu_k_cur = ik_grp_cur[1:].mean(dim=0)
            w_dir = stable_rotary_frequency_mask(inv_freq, num_blocks=own_group - 1, block_stride=4.0, discrete_dirichlet=True)
            ik_mod = ik_grp_cur.clone()
            ik_mod[1:, :64] = ik_grp_cur[1:, :64] - w_dir.unsqueeze(0) * mu_k_cur[:64].unsqueeze(0)
            pos_g = torch.arange(0, own_group * 4, 4, dtype=torch.float32)
            proj_tmp = ZeroTrainRotaryKeyProjector(inv_freq)
            from biasfree import apply_rope_pos_tensor
            k_ref = apply_rope_pos_tensor(ik_mod, pos_g, inv_freq)
            sc_ref = proj_tmp.score(q_seq[t_pos].unsqueeze(0), torch.tensor([float(t_pos)]), k_ref)[0]
            assert float((sc_stream - sc_ref).abs().max().item()) < 1e-5

        completed = stream_idx.push_token_key(ik_seq[t_pos])
        assert completed == ((t_pos % 4) == 3)

    # Also verify StackedCSA4to1ZeroTrainQSAIndexer (0 learned params, strict prefix causality, filler damping)
    csa_idx = StackedCSA4to1ZeroTrainQSAIndexer(
        inv_freq, ik_norm_weight=torch.zeros(128), group_size=4, dense_budget_tokens=32, sink_blocks=1
    )
    assert sum(p.numel() for p in csa_idx.parameters()) == 0
    ik_cf = ik_seq.clone()
    ik_cf[80:] = -4.0 * ik_cf[80:] + 3.0
    k_rot_a, k_pre_a = csa_idx.encode_stream_groups(ik_seq)
    k_rot_b, k_pre_b = csa_idx.encode_stream_groups(ik_cf)
    # Groups 0..19 (tokens 0..79) must depend ZERO on future tokens >= 80!
    assert float((k_rot_a[:20] - k_rot_b[:20]).abs().max().item()) == 0.0
    sc_a = csa_idx.score_at_position(q_seq[79], cur_pos=79, k_stage1_rot=k_rot_a, k_stage1_pre_rot_slice=k_pre_a)
    sc_b = csa_idx.score_at_position(q_seq[79], cur_pos=79, k_stage1_rot=k_rot_b, k_stage1_pre_rot_slice=k_pre_b)
    assert float((sc_a - sc_b).abs().max().item()) == 0.0


if __name__ == "__main__":
    test_passage_pooler_removes_cone_collapse()
    test_router_reparam_exact_step0_equivalence()
    test_truncation_gated_router_short_context_identity()
    test_unbundled_sparse_indexer_seed7_regression_and_parity()
    test_unbundled_sparse_indexer_strict_prefix_causality_seed7()
    test_running_center_norm_strict_prefix_causality()
    test_draft_aligner()
    test_same_checkpoint_eval_override_zero_future_leak_and_param_counts()
    test_zerotrain_rotary_key_projector_and_entrance_operators()
    test_streaming_full_stream_qsa_official_selection_alignment()
    print("[PASS] All 10 ZeroTrain & boundary calibration, full-stream QSA, causality, and regression tests succeeded.")
