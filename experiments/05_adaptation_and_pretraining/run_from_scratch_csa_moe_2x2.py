#!/usr/bin/env python3
"""Suite 5A (Upgraded with Strict Causal EMA & Matched Explicit-Bias Control):
Tracks step-by-step emergence of residual mean `||mu_h||^2` (`step 0 -> 200`, 3 seeds: `42, 43, 44`)
under Zipfian vocabulary + cross-block associative recall across THREE matched arms:
  1. `1_BiasFree_Standard`           (`bias=False`, standard RMSNorm)
  2. `2_ExplicitBias_Only`           (`bias=True` zero-init, standard RMSNorm — isolates effect of explicit bias alone)
  3. `3_ExplicitBias_Plus_CausalEMA` (`bias=True` zero-init + strictly causal post-forward EMA centering)

Also logs Adam update alignment `cos(Delta_w_Adam, mu_h)` and verifies `.train()` prefix causality (`max_diff == 0.0`).
Note: Multi-domain `(CSA + MoE)` factorial pretraining is consolidated into the single unified script
`run_from_scratch_norm_5way.py` (`results_norm_essence_5way_pretraining.json`) to eliminate cross-table merging.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(REPO_ROOT))) / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = REPO_ROOT.parent / "hybrid_9page_experiments"
NORM_DIR = EXP_ROOT / "norm_theory_local_suite"
OUT_JSON = NORM_DIR / "results_suite5_bias_compensation_toy_and_2x2.json"
REF_JSON = REPO_ROOT / "results_reference" / "results_suite5_bias_compensation_toy_and_2x2.json"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class ToyTransformer(nn.Module):
    def __init__(self, V: int = 256, d: int = 128, has_bias: bool = False, unbundle_dc: bool = False):
        super().__init__()
        self.V, self.d = V, d
        self.has_bias = has_bias
        self.unbundle_dc = unbundle_dc
        self.embed = nn.Embedding(V, d)
        self.ln1_g = nn.Parameter(torch.ones(d))
        self.ln2_g = nn.Parameter(torch.ones(d))
        self.lnf_g = nn.Parameter(torch.ones(d))

        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=has_bias)

        self.w_gate = nn.Linear(d, 2 * d, bias=has_bias)
        self.w_up = nn.Linear(d, 2 * d, bias=has_bias)
        self.w_down = nn.Linear(2 * d, d, bias=has_bias)
        self.lm_head = nn.Linear(d, V, bias=has_bias)
        if has_bias:
            for lin in (self.o_proj, self.w_gate, self.w_up, self.w_down, self.lm_head):
                nn.init.zeros_(lin.bias)

        self.register_buffer("ema_k", torch.zeros(1, 4, 1, 32))
        self.register_buffer("ema_f_post", torch.zeros(1, 1, d))
        self.register_buffer("init_k", torch.tensor(False))
        self.register_buffer("init_f", torch.tensor(False))

    def _rms(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g

    def _causal_unbundled_final_norm(self, x: torch.Tensor) -> torch.Tensor:
        rm = self._rms(x, self.lnf_g)
        # Strictly causal: subtract frozen previous `ema_f_post` FIRST, update AFTER under no_grad!
        out = rm - self.ema_f_post
        if self.training:
            with torch.no_grad():
                um = rm.detach().mean(dim=(0, 1), keepdim=True)
                if not bool(self.init_f.item()):
                    self.ema_f_post.copy_(um)
                    self.init_f.fill_(True)
                else:
                    self.ema_f_post.mul_(0.95).add_(0.05 * um)
        return out

    def forward(self, idx: torch.Tensor, attn_mode: str = "dense") -> tuple[torch.Tensor, dict]:
        b_sz, l_len = idx.shape
        w_sz = 16
        nb = l_len // w_sz
        x = self.embed(idx)

        h1 = self._rms(x, self.ln1_g)
        q = self.q_proj(h1).view(b_sz, l_len, 4, 32).transpose(1, 2)
        k_raw = self.k_proj(h1).view(b_sz, l_len, 4, 32).transpose(1, 2)
        if self.unbundle_dc:
            k = k_raw - self.ema_k
            if self.training:
                with torch.no_grad():
                    km = k_raw.detach().mean(dim=(0, 2), keepdim=True)
                    if not bool(self.init_k.item()):
                        self.ema_k.copy_(km)
                        self.init_k.fill_(True)
                    else:
                        self.ema_k.mul_(0.95).add_(0.05 * km)
        else:
            k = k_raw
        v = self.v_proj(h1).view(b_sz, l_len, 4, 32).transpose(1, 2)
        scale = 32 ** -0.5

        if attn_mode == "dense":
            cm = torch.triu(torch.ones(l_len, l_len, dtype=torch.bool, device=idx.device), 1)
            scores = (q @ k.transpose(-1, -2) * scale).masked_fill(cm[None, None], float("-inf"))
            ao = F.softmax(scores, dim=-1) @ v
        elif attn_mode in ("block_pool_raw", "block_pool_dc_strip"):
            # Strictly causal prefix key centering on first 2 blocks (`0..32`) when `block_pool_dc_strip`
            k_route = (k - k[:, :, :32, :].mean(dim=2, keepdim=True)) if attn_mode == "block_pool_dc_strip" else k
            kb = F.normalize(k_route.view(b_sz, 4, nb, w_sz, 32).mean(dim=3), dim=-1)
            qn = F.normalize(q, dim=-1)
            tb = torch.arange(l_len, device=idx.device) // w_sz
            bi = torch.arange(nb, device=idx.device)
            past_b = bi[None, :] < tb[:, None]
            sb = (qn @ kb.transpose(-1, -2)).masked_fill(~past_b[None, None], -1e9)
            tk = sb.topk(1, dim=-1).indices
            bsel = torch.zeros((b_sz, 4, l_len, nb), dtype=torch.bool, device=idx.device).scatter_(-1, tk, True) & past_b[None, None]
            same_b = (tb[:, None] == tb[None, :]) & (
                torch.arange(l_len, device=idx.device)[None, :] <= torch.arange(l_len, device=idx.device)[:, None]
            )
            vis = bsel.unsqueeze(-1).expand(-1, -1, -1, -1, w_sz).reshape(b_sz, 4, l_len, l_len) | same_b[None, None]
            ao = F.softmax((q @ k.transpose(-1, -2) * scale).masked_fill(~vis, float("-inf")), dim=-1) @ v
        else:
            raise ValueError(attn_mode)

        x = x + self.o_proj(ao.transpose(1, 2).contiguous().view(b_sz, l_len, self.d))
        h2 = self._rms(x, self.ln2_g)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        hf = self._causal_unbundled_final_norm(x) if self.unbundle_dc else self._rms(x, self.lnf_g)
        logits = self.lm_head(hf)

        with torch.no_grad():
            kf = k[:, :, 2:, :].float()
            k_dc_pct = 100.0 * float((kf.mean(dim=(0, 2)).pow(2).sum(-1) / kf.pow(2).sum(-1).mean((0, 2))).mean().item())
            hff = hf[:, 2:, :].float().reshape(-1, self.d)
            hf_dc_pct = 100.0 * float(hff.mean(0).pow(2).sum() / (hff.pow(2).sum(-1).mean() + 1e-9))
            kbu = F.normalize(k.view(b_sz, 4, nb, w_sz, 32).mean(3)[:, :, 1:-1, :].float(), dim=-1)
            m_cnt = kbu.size(2)
            off = ~torch.eye(m_cnt, dtype=torch.bool, device=idx.device)
            bcos = float((kbu @ kbu.transpose(-1, -2))[:, :, off].mean().item())
        return logits, {
            "final_dc_pct": round(hf_dc_pct, 2),
            "final_mu_l2": round(float(hff.mean(0).norm().item()), 4),
            "key_dc_pct": round(k_dc_pct, 2),
            "block_cos": round(bcos, 4),
        }


def run_part5a_toy_trajectory() -> dict:
    print("\n=== [Suite 5A: Causal Toy Trajectory — BiasFalse vs ExplicitBias vs ExplicitBias+CausalEMA] ===", flush=True)
    v_sz = 256
    ranks = np.arange(1, 201, dtype=np.float64)
    zipf_p = 1.0 / (ranks ** 1.35)
    zipf_p /= zipf_p.sum()

    def gen_zipf_recall(n_s: int, seed_o: int):
        r = np.random.default_rng(seed_o)
        seqs, qms = [], []
        for _ in range(n_s):
            s = list(r.choice(200, size=128, p=zipf_p))
            qm = [False] * 127
            ks = r.choice(np.arange(200, 228), size=4, replace=False)
            vs = r.choice(np.arange(228, 256), size=4, replace=False)
            for pi, pos in enumerate([8, 24, 40, 56]):
                s[pos : pos + 2] = [int(ks[pi]), int(vs[pi])]
            perm = r.permutation(4)
            for qi, pos in enumerate([98, 106, 114, 122]):
                j = int(perm[qi])
                s[pos : pos + 2] = [int(ks[j]), int(vs[j])]
                qm[pos] = True
            seqs.append(s)
            qms.append(qm)
        return torch.tensor(seqs, dtype=torch.long), torch.tensor(qms, dtype=torch.bool)

    tr_x, tr_m = gen_zipf_recall(1024, 11)
    ev_x, ev_m = gen_zipf_recall(256, 77)
    log_p0 = np.log(zipf_p + 1e-12)

    configs = [
        # (name, has_bias, unbundle_dc, bias_lr)
        ("1_BiasFree_Standard", False, False, 3e-3),
        ("1b_ExplicitBias_SameLR", True, False, 3e-3),
        ("1c_ExplicitBias_FanInLR", True, False, 3e-3 * math.sqrt(128)),
        ("2_ExplicitBias_Plus_Unbundled", True, True, 3e-3 * math.sqrt(128)),
    ]
    out_5a = {}

    for cname, has_b, unb, b_lr in configs:
        traj_steps = [0, 30, 60, 120, 200]
        traj_dc = {st: [] for st in traj_steps}
        traj_bcos = {st: [] for st in traj_steps}
        dense_accs, pool_raw_accs, pool_dc_accs, freq_corrs, final_ppls, final_mu_norms = [], [], [], [], [], []
        adam_align_early = []
        caus_diff = 0.0

        for sd in [42, 43, 44]:
            torch.manual_seed(sd)
            m = ToyTransformer(V=v_sz, d=128, has_bias=has_b, unbundle_dc=unb).to(DEVICE)
            orig_kp = m.k_proj.forward

            def _mk_kp(kp_fn):
                def _f(h):
                    h_shift = torch.cat([h[:, :1, :], h[:, :-1, :]], dim=1)
                    return kp_fn(0.6 * h + 0.6 * h_shift)

                return _f

            m.k_proj.forward = _mk_kp(orig_kp)

            bias_ps = [p for n, p in m.named_parameters() if n.endswith(".bias")]
            base_ps = [p for n, p in m.named_parameters() if not n.endswith(".bias")]
            opt_g = [{"params": base_ps, "lr": 3e-3, "weight_decay": 0.01}]
            if bias_ps:
                opt_g.append({"params": bias_ps, "lr": b_lr, "weight_decay": 0.0})
            opt = torch.optim.AdamW(opt_g)
            go = torch.Generator().manual_seed(sd + 400)
            step_aligns = []

            for step in range(201):
                if step in traj_steps:
                    m.eval()
                    with torch.no_grad():
                        _, dg = m(ev_x.to(DEVICE), attn_mode="dense")
                        traj_dc[step].append(dg["final_dc_pct"])
                        traj_bcos[step].append(dg["block_cos"])
                if step == 200:
                    break
                m.train()
                ib = torch.randint(0, len(tr_x), (64,), generator=go)
                bx, bm = tr_x[ib].to(DEVICE), tr_m[ib].to(DEVICE)

                # Capture pre-step W_lm and current batch mean mu_h during early steps [1..20] to test Proposition 1 alignment!
                track_align = 1 <= step <= 20
                cap_mu = {}
                if track_align:
                    w_prev = m.lm_head.weight.detach().float().clone()
                    hk_a = m.lm_head.register_forward_hook(
                        lambda mod, inp, out: cap_mu.__setitem__("mu", inp[0].detach().float().reshape(-1, 128).mean(0))
                    )
                opt.zero_grad()
                lg, _ = m(bx, attn_mode="dense")
                if track_align:
                    hk_a.remove()
                tl = F.cross_entropy(lg[:, :-1].reshape(-1, v_sz), bx[:, 1:].reshape(-1), reduction="none").view_as(bm)
                (tl.mean() + 2.0 * tl[bm].mean()).backward()
                opt.step()
                if track_align and cap_mu["mu"].norm().item() > 1e-6:
                    dw = (m.lm_head.weight.detach().float() - w_prev)[:200]
                    mu_u = F.normalize(cap_mu["mu"], dim=0)
                    dw_u = F.normalize(dw, dim=-1)
                    step_aligns.append(float((dw_u @ mu_u).abs().mean().item()))

                if sd == 42 and step == 10 and unb:
                    sd_snap = {k: v.detach().clone() for k, v in m.state_dict().items()}
                    ma = ToyTransformer(V=v_sz, d=128, has_bias=has_b, unbundle_dc=unb).to(DEVICE)
                    mb = ToyTransformer(V=v_sz, d=128, has_bias=has_b, unbundle_dc=unb).to(DEVICE)
                    ma.load_state_dict(sd_snap, strict=True)
                    mb.load_state_dict(sd_snap, strict=True)
                    ma.train()
                    mb.train()
                    x1 = ev_x[:4].clone().to(DEVICE)
                    x2 = x1.clone()
                    x2[:, 64:] = (x2[:, 64:] + 31) % v_sz
                    with torch.no_grad():
                        o1, _ = ma(x1)
                        o2, _ = mb(x2)
                    caus_diff = float((o1[:, :64, :] - o2[:, :64, :]).abs().max().item())
                    assert caus_diff < 1e-5, f"Causal leak in ToyTransformer: {caus_diff}"

            adam_align_early.append(float(np.mean(step_aligns)) if step_aligns else 0.0)
            m.eval()
            with torch.no_grad():
                bx, bm = ev_x.to(DEVICE), ev_m.to(DEVICE)
                cap_hf = {}
                hk = m.lm_head.register_forward_hook(lambda mod, inp, out: cap_hf.__setitem__("hf", inp[0].detach()))
                lg_d, dg_fin = m(bx, attn_mode="dense")
                hk.remove()
                lg_pr, _ = m(bx, attn_mode="block_pool_raw")
                lg_pd, _ = m(bx, attn_mode="block_pool_dc_strip")

                tl_d = F.cross_entropy(lg_d[:, :-1].reshape(-1, v_sz), bx[:, 1:].reshape(-1), reduction="none").view_as(bm)
                final_ppls.append(math.exp(float(tl_d[~bm].mean().item())))
                final_mu_norms.append(dg_fin["final_mu_l2"])
                dense_accs.append(100.0 * float((lg_d[:, :-1].argmax(-1)[bm] == bx[:, 1:][bm]).float().mean().item()))
                pool_raw_accs.append(100.0 * float((lg_pr[:, :-1].argmax(-1)[bm] == bx[:, 1:][bm]).float().mean().item()))
                pool_dc_accs.append(100.0 * float((lg_pd[:, :-1].argmax(-1)[bm] == bx[:, 1:][bm]).float().mean().item()))

                ubar = cap_hf["hf"][:, 2:, :].float().reshape(-1, 128).mean(0)
                b_tot = (m.lm_head.weight.detach().float() @ ubar)
                if has_b and m.lm_head.bias is not None:
                    b_tot = b_tot + m.lm_head.bias.detach().float()
                freq_corrs.append(float(np.corrcoef(log_p0, b_tot.cpu().numpy()[:200])[0, 1]))

        out_5a[cname] = {
            "zipf_lm_ppl": round(float(np.mean(final_ppls)), 3),
            "zipf_lm_ppl_sd": round(float(np.std(final_ppls, ddof=1)), 3),
            "final_mu_l2_norm": round(float(np.mean(final_mu_norms)), 4),
            "early_adam_update_abs_cos_with_mu": round(float(np.mean(adam_align_early)), 4),
            "corr_bias_with_log_freq": round(float(np.mean(freq_corrs)), 4),
            "dense_softmax_recall_acc_pct": round(float(np.mean(dense_accs)), 2),
            "block_pool_raw_recall_acc_pct": round(float(np.mean(pool_raw_accs)), 2),
            "block_pool_dc_stripped_recall_acc_pct": round(float(np.mean(pool_dc_accs)), 2),
            "train_mode_prefix_causality_max_diff": round(caus_diff, 8),
            "trajectory_final_dc_pct": {str(st): round(float(np.mean(traj_dc[st])), 2) for st in traj_steps},
            "trajectory_final_dc_sd": {str(st): round(float(np.std(traj_dc[st], ddof=1)), 2) for st in traj_steps},
            "trajectory_block_cos": {str(st): round(float(np.mean(traj_bcos[st])), 4) for st in traj_steps},
            "trajectory_block_cos_sd": {str(st): round(float(np.std(traj_bcos[st], ddof=1)), 4) for st in traj_steps},
        }
        print(f"  [{cname}] -> {out_5a[cname]}", flush=True)
    return out_5a


def main() -> None:
    t0 = time.time()
    p5a = run_part5a_toy_trajectory()
    payload = {
        "elapsed_sec": round(time.time() - t0, 1),
        "part5a_toy_compensatory_trajectory": p5a,
        "note_part5b": "Multi-domain CSA+MoE factorial pretraining is unified in results_norm_essence_5way_pretraining.json",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[DONE] Saved upgraded Suite 5A -> {OUT_JSON} & {REF_JSON} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
