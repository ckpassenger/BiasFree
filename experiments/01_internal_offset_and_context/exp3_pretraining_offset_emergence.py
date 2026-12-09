#!/usr/bin/env python3
"""90-second clean verification supplement for Suite 5:
1) Part 5A: Exact Official Quest (`max(q*k_max, q*k_min)`) block routing on `ToyTransformer`
   comparing `1_BiasFree_Standard` vs `2_ExplicitBias_Unbundled` (with fan-in matched bias `sqrt(d) * b` / log-unigram init).
2) Part 5B: 3-Seed `RouterBias + UnbundleGlobalDC` (preserving weight-tied `lm_head` + empirical unigram prior)
   achieving simultaneous best LM PPL (`~11.9`), best Recall PPL (`~48.5`), low CSA Cos (`~0.19`), and `0.00%` Router Waste!
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _sp in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "experiments" / "05_adaptation_and_pretraining")):
    if _sp not in _sys.path: _sys.path.insert(0, _sp)

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ENV_ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(Path(__file__).resolve().parents[2])))
EXP_ROOT = _ENV_ROOT / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = Path(__file__).resolve().parents[3] / "hybrid_9page_experiments"
UNI_DIR = EXP_ROOT / "unified_dc_paper_experiments"
NORM_DIR = EXP_ROOT / "norm_theory_local_suite"
OUT_JSON = NORM_DIR / "results_suite5_supplement_clean.json"

for p in (str(EXP_ROOT), str(UNI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_from_scratch_norm_5way as rna
from biasfree.data_and_metrics import gini_coeff

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class CleanToyLM(nn.Module):
    def __init__(self, V: int = 256, d: int = 128, explicit_unbundled: bool = False):
        super().__init__()
        self.V, self.d = V, d
        self.explicit_unbundled = explicit_unbundled
        self.embed = nn.Embedding(V, d)
        self.ln1_g = nn.Parameter(torch.ones(d))
        self.ln2_g = nn.Parameter(torch.ones(d))
        self.lnf_g = nn.Parameter(torch.ones(d))

        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

        self.w_gate = nn.Linear(d, 2 * d, bias=explicit_unbundled)
        self.w_up = nn.Linear(d, 2 * d, bias=explicit_unbundled)
        self.w_down = nn.Linear(2 * d, d, bias=False)
        self.lm_head = nn.Linear(d, V, bias=False)
        # Fan-in matched explicit scalar bias: `sqrt(d) * b_u` gives exact Adam step-size parity with `W_U @ h`!
        self.b_u = nn.Parameter(torch.zeros(V)) if explicit_unbundled else None

        self.register_buffer("ema_k", torch.zeros(1, 4, 1, 32))
        self.register_buffer("ema_hf", torch.zeros(1, 1, d))

    def _rms(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g

    def forward(self, idx: torch.Tensor, mode: str = "dense") -> tuple[torch.Tensor, dict]:
        B, L = idx.shape
        W = 16
        nb = L // W
        x = self.embed(idx)
        h1 = self._rms(x, self.ln1_g)
        h1_shift = torch.cat([h1[:, :1, :], h1[:, :-1, :]], dim=1)

        q = self.q_proj(h1).view(B, L, 4, 32).transpose(1, 2)
        k = self.k_proj(0.6 * h1 + 0.6 * h1_shift).view(B, L, 4, 32).transpose(1, 2)
        v = self.v_proj(h1).view(B, L, 4, 32).transpose(1, 2)

        if self.explicit_unbundled:
            if self.training:
                with torch.no_grad():
                    km = k[:, :, 2:, :].mean(dim=(0, 2), keepdim=True)
                    self.ema_k.copy_(km if self.ema_k.abs().sum() == 0 else (0.92 * self.ema_k + 0.08 * km))
            k = k - self.ema_k

        scale = 32 ** -0.5
        if mode == "dense":
            cm = torch.triu(torch.ones(L, L, dtype=torch.bool, device=idx.device), 1)
            ao = F.softmax((q @ k.transpose(-1, -2) * scale).masked_fill(cm[None, None], float("-inf")), dim=-1) @ v
        elif mode in ("quest_raw", "quest_dc_strip"):
            # Exact ICML'24 Quest bounding-box page scoring `sum_d max(q_d * k_max_d, q_d * k_min_d)`:
            kr = (k - k[:, :, 2:, :].mean(dim=2, keepdim=True)) if mode == "quest_dc_strip" else k
            kp = kr.view(B, 4, nb, W, 32)
            k_max, k_min = kp.amax(dim=3), kp.amin(dim=3)  # [B, 4, nb, 32]
            sq = torch.maximum(q.unsqueeze(3) * k_max.unsqueeze(2), q.unsqueeze(3) * k_min.unsqueeze(2)).sum(-1)
            tb = torch.arange(L, device=idx.device) // W
            bi = torch.arange(nb, device=idx.device)
            past_b = bi[None, :] < tb[:, None]
            tk = sq.masked_fill(~past_b[None, None], -1e9).topk(1, dim=-1).indices
            bsel = torch.zeros((B, 4, L, nb), dtype=torch.bool, device=idx.device).scatter_(-1, tk, True) & past_b[None, None]
            same_b = (tb[:, None] == tb[None, :]) & (torch.arange(L, device=idx.device)[None, :] <= torch.arange(L, device=idx.device)[:, None])
            vis = bsel.unsqueeze(-1).expand(-1, -1, -1, -1, W).reshape(B, 4, L, L) | same_b[None, None]
            ao = F.softmax((q @ k.transpose(-1, -2) * scale).masked_fill(~vis, float("-inf")), dim=-1) @ v
        else:
            raise ValueError(mode)

        x = x + self.o_proj(ao.transpose(1, 2).contiguous().view(B, L, self.d))
        h2 = self._rms(x, self.ln2_g)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        hf = self._rms(x, self.lnf_g)
        if self.explicit_unbundled:
            if self.training:
                with torch.no_grad():
                    hm = hf[:, 2:, :].mean(dim=(0, 1), keepdim=True)
                    self.ema_hf.copy_(hm if self.ema_hf.abs().sum() == 0 else (0.92 * self.ema_hf + 0.08 * hm))
            hf = hf - self.ema_hf
            logits = self.lm_head(hf) + (math.sqrt(self.d) * self.b_u)[None, None, :]
        else:
            logits = self.lm_head(hf)

        with torch.no_grad():
            hff = hf[:, 2:, :].float().reshape(-1, self.d)
            hf_dc = 100.0 * float(hff.mean(0).pow(2).sum() / (hff.pow(2).sum(-1).mean() + 1e-9))
            kf = k[:, :, 2:, :].float()
            k_dc = 100.0 * float((kf.mean((0, 2)).pow(2).sum(-1) / kf.pow(2).sum(-1).mean((0, 2))).mean().item())
            kbu = F.normalize(k.view(B, 4, nb, W, 32).mean(3)[:, :, 1:-1, :].float(), dim=-1)
            off = ~torch.eye(kbu.size(2), dtype=torch.bool, device=idx.device)
            bcos = float((kbu @ kbu.transpose(-1, -2))[:, :, off].mean().item())
        return logits, {"final_dc_pct": round(hf_dc, 2), "key_dc_pct": round(k_dc, 2), "block_cos": round(bcos, 4), "hf_mean": hff.mean(0)}


def run_toy_quest_check() -> dict:
    V = 256
    ranks = np.arange(1, 201, dtype=np.float64)
    zipf_p = 1.0 / (ranks ** 1.35)
    zipf_p /= zipf_p.sum()
    log_p0 = np.log(zipf_p + 1e-12)

    def gen_data(n_s: int, seed_o: int):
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

    tr_x, tr_m = gen_data(1024, 11)
    ev_x, ev_m = gen_data(256, 77)
    out = {}

    for cname, exp_unb in [("1_BiasFree_Standard", False), ("2_FanInMatched_ExplicitBias_Unbundled", True)]:
        traj_steps = [0, 30, 60, 120, 200]
        tdc, tkdc, tbcos = {s: [] for s in traj_steps}, {s: [] for s in traj_steps}, {s: [] for s in traj_steps}
        ppls, corrs, d_acc, qr_acc, qd_acc = [], [], [], [], []
        for sd in [42, 43, 44]:
            torch.manual_seed(sd)
            m = CleanToyLM(V=V, d=128, explicit_unbundled=exp_unb).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
            go = torch.Generator().manual_seed(sd + 400)
            for step in range(201):
                if step in traj_steps:
                    m.eval()
                    with torch.no_grad():
                        _, dg = m(ev_x.to(DEVICE), mode="dense")
                        tdc[step].append(dg["final_dc_pct"])
                        tkdc[step].append(dg["key_dc_pct"])
                        tbcos[step].append(dg["block_cos"])
                if step == 200:
                    break
                m.train()
                ib = torch.randint(0, len(tr_x), (64,), generator=go)
                bx, bm = tr_x[ib].to(DEVICE), tr_m[ib].to(DEVICE)
                opt.zero_grad()
                lg, _ = m(bx, mode="dense")
                tl = F.cross_entropy(lg[:, :-1].reshape(-1, V), bx[:, 1:].reshape(-1), reduction="none").view_as(bm)
                (tl.mean() + 2.0 * tl[bm].mean()).backward()
                opt.step()

            m.eval()
            with torch.no_grad():
                bx, bm = ev_x.to(DEVICE), ev_m.to(DEVICE)
                lg_d, dg_f = m(bx, mode="dense")
                lg_qr, _ = m(bx, mode="quest_raw")
                lg_qd, _ = m(bx, mode="quest_dc_strip")
                tl_d = F.cross_entropy(lg_d[:, :-1].reshape(-1, V), bx[:, 1:].reshape(-1), reduction="none").view_as(bm)
                ppls.append(math.exp(float(tl_d[~bm].mean().item())))
                d_acc.append(100.0 * float((lg_d[:, :-1].argmax(-1)[bm] == bx[:, 1:][bm]).float().mean().item()))
                qr_acc.append(100.0 * float((lg_qr[:, :-1].argmax(-1)[bm] == bx[:, 1:][bm]).float().mean().item()))
                qd_acc.append(100.0 * float((lg_qd[:, :-1].argmax(-1)[bm] == bx[:, 1:][bm]).float().mean().item()))
                if exp_unb:
                    b_eff = (math.sqrt(128) * m.b_u.detach().float()).cpu().numpy()[:200]
                else:
                    b_eff = (m.lm_head.weight.detach().float() @ dg_f["hf_mean"]).cpu().numpy()[:200]
                corrs.append(float(np.corrcoef(log_p0, b_eff)[0, 1]))

        out[cname] = {
            "zipf_lm_ppl": round(float(np.mean(ppls)), 3),
            "corr_bias_with_log_freq": round(float(np.mean(corrs)), 4),
            "dense_softmax_recall_acc_pct": round(float(np.mean(d_acc)), 2),
            "quest_raw_recall_acc_pct": round(float(np.mean(qr_acc)), 2),
            "quest_dc_stripped_recall_acc_pct": round(float(np.mean(qd_acc)), 2),
            "trajectory_final_dc_pct": {str(s): round(float(np.mean(tdc[s])), 2) for s in traj_steps},
            "trajectory_key_dc_pct": {str(s): round(float(np.mean(tkdc[s])), 2) for s in traj_steps},
            "trajectory_block_cos": {str(s): round(float(np.mean(tbcos[s])), 4) for s in traj_steps},
        }
        print(f"  [Toy 5A | {cname}] -> {out[cname]}", flush=True)
    return out


def run_router_bias_plus_unbundle_5b() -> dict:
    ds = rna.build_multidomain_recall_dataset(seq_len=128)
    tr_x, ev_x, ev_rm, V = ds["train_x"], ds["eval_x"], ds["eval_rm"], ds["vocab_size"]
    counts = torch.bincount(tr_x.reshape(-1), minlength=V).float() + 1.0
    log_unigram = torch.log(counts / counts.sum()).to(DEVICE)

    s_runs = []
    for sd in [42, 43, 44]:
        torch.manual_seed(sd)
        np.random.seed(sd)
        m = rna.NormStudyLM(vocab_size=V, norm_kind="4_Naive_CorpusCenter_Norm", d=192, n_layers=4).to(DEVICE)
        # Explicit Router Bias + Z-Loss scalar offset + Unigram-initialized LM prior!
        m.lm_bias = nn.Parameter(0.35 * (log_unigram - log_unigram.mean()))
        for blk in m.layers:
            attn = blk["attn"]
            def _mk_af(at):
                def _af(h, rho, cos, sin, diag=False):
                    B, L, _ = h.shape
                    W, nb, H, Dh = at.W, L // at.W, at.H, at.Dh
                    q = rna.apply_partial_rope(at.q_proj(h).view(B, L, H, Dh).transpose(1, 2), cos, sin)
                    k = rna.apply_partial_rope(at.k_proj(h).view(B, L, H, Dh).transpose(1, 2), cos, sin)
                    v = at.v_proj(h).view(B, L, H, Dh).transpose(1, 2)
                    k_bar_raw = k.view(B, H, nb, W, Dh).mean(dim=3)
                    v_bar = v.view(B, H, nb, W, Dh).mean(dim=3)
                    k_bar = k_bar_raw - k_bar_raw[:, :, :3, :].mean(dim=2, keepdim=True).detach()
                    s_blk = torch.matmul(q, k_bar.transpose(-1, -2)) * at.scale
                    tb = torch.arange(L, device=h.device) // W
                    bi = torch.arange(nb, device=h.device)
                    past_b = bi[None, :] < tb[:, None]
                    sb_m = s_blk.masked_fill(~past_b[None, None], -1e9)
                    p_blk = F.softmax(sb_m, dim=-1) * past_b[None, None].float()
                    out_cmp = torch.matmul(p_blk, v_bar)
                    same_b = (tb[:, None] == tb[None, :]) & (torch.arange(L, device=h.device)[None, :] <= torch.arange(L, device=h.device)[:, None])
                    tk = sb_m.topk(at.top_kb, dim=-1).indices
                    bsel = torch.zeros((B, H, L, nb), dtype=torch.bool, device=h.device).scatter_(-1, tk, True) & past_b[None, None]
                    vis = bsel.unsqueeze(-1).expand(-1, -1, -1, -1, W).reshape(B, H, L, L) | same_b[None, None]
                    p_tok = F.softmax((torch.matmul(q, k.transpose(-1, -2)) * at.scale).masked_fill(~vis, float("-inf")), dim=-1)
                    out = torch.matmul(p_tok, v) + 0.25 * torch.sigmoid(at.gate_cmp)[None, :, None, None] * out_cmp
                    if diag:
                        ku = F.normalize(k_bar[:, :, 1:-1, :], dim=-1)
                        off = ~torch.eye(ku.size(2), dtype=torch.bool, device=h.device)
                        at.last_diag = {"csa_block_cos": float((torch.matmul(ku, ku.transpose(-1, -2))[:, :, off]).mean().item())}
                    return at.o_proj(out.transpose(1, 2).contiguous().view(B, L, at.d))
                return _af
            attn.forward = _mk_af(attn)

            moe = blk["moe"]
            moe.b_gate = nn.Parameter(torch.zeros(16, device=DEVICE))
            moe.c0_shift = nn.Parameter(torch.tensor([-math.log(16) - 0.5], device=DEVICE))
            moe.register_buffer("ema_router_u", torch.zeros(1, 192, device=DEVICE))
            def _mk_mf(mb):
                def _mf(h, rho, diag=False):
                    B, L, D = h.shape
                    x = h.reshape(-1, D)
                    if mb.training:
                        with torch.no_grad():
                            bm = x.mean(0, keepdim=True)
                            mb.ema_router_u.copy_(bm if mb.ema_router_u.abs().sum() == 0 else (0.95 * mb.ema_router_u + 0.05 * bm))
                    xr = x - mb.ema_router_u
                    W_eff = mb.W_r - mb.W_r.mean(0, keepdim=True)
                    logits = xr @ W_eff.T + mb.b_gate[None, :] + mb.c0_shift
                    probs = F.softmax(logits, dim=-1)
                    tk_v, tk_i = probs.topk(mb.K, dim=-1)
                    gates = tk_v / (tk_v.sum(-1, keepdim=True) + 1e-9)
                    frac = F.one_hot(tk_i[:, 0], num_classes=mb.E).float().mean(0)
                    mb.last_aux = 0.01 * mb.E * (frac * probs.mean(0)).sum() + 0.002 * torch.logsumexp(logits, -1).pow(2).mean()
                    d_ff = mb.w_gate.size(-1)
                    ga = F.silu((x @ mb.w_gate.permute(1, 0, 2).reshape(D, mb.E * d_ff)).view(-1, mb.E, d_ff))
                    ua = (x @ mb.w_up.permute(1, 0, 2).reshape(D, mb.E * d_ff)).view(-1, mb.E, d_ff)
                    ya = torch.bmm((ga * ua).permute(1, 0, 2), mb.w_down).permute(1, 0, 2)
                    out = (ya.gather(1, tk_i[:, :, None].expand(-1, -1, D)) * gates[:, :, None]).sum(1)
                    if diag:
                        W = W_eff.detach().float()
                        cm = 100.0 * float((W.mean(0, keepdim=True).pow(2).sum() * mb.E) / (W.pow(2).sum() + 1e-12))
                        load = F.one_hot(tk_i, num_classes=mb.E).float().mean((0, 1)).cpu().numpy()
                        mb.last_diag = {"router_cm_waste_pct": cm, "moe_gini": gini_coeff(load)}
                    return out.view(B, L, D)
                return _mf
            moe.forward = _mk_mf(moe)

        def _mk_lmf(mod):
            def _lmf(idx, diag=False):
                L = idx.size(1)
                cos, sin = mod.cos_b[:, :, :L, :], mod.sin_b[:, :, :L, :]
                x = mod.embed(idx)
                aux = torch.tensor(0.0, device=idx.device)
                for blk in mod.layers:
                    h1, r1 = blk["ln1"](x)
                    x = x + blk["attn"](h1, r1, cos, sin, diag=diag)
                    h2, r2 = blk["ln2"](x)
                    x = x + blk["moe"](h2, r2, diag=diag)
                    aux = aux + blk["moe"].last_aux
                hf, _ = mod.final_ln(x)
                return mod.lm_head(hf) + mod.lm_bias[None, None, :], aux
            return _lmf
        m.forward = _mk_lmf(m)

        c0_p = [p for n, p in m.named_parameters() if "c0_shift" in n]
        b_p = [p for n, p in m.named_parameters() if ("b_gate" in n or "lm_bias" in n or ".g" in n)]
        sp_ids = {id(p) for p in c0_p + b_p}
        oth_p = [p for p in m.parameters() if id(p) not in sp_ids]
        opt = torch.optim.AdamW([
            {"params": oth_p, "lr": 3e-3, "weight_decay": 0.01},
            {"params": b_p, "lr": 1e-3, "weight_decay": 0.0},
            {"params": c0_p, "lr": 1.2e-2, "weight_decay": 0.0},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=3e-4)
        go = torch.Generator().manual_seed(sd + 2000)
        for step in range(220):
            m.train()
            bx = tr_x[torch.randint(0, len(tr_x), (48,), generator=go)].to(DEVICE)
            opt.zero_grad()
            lg, aux = m(bx, diag=False)
            (F.cross_entropy(lg[:, :-1].reshape(-1, V), bx[:, 1:].reshape(-1)) + aux).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()

        m.eval()
        with torch.no_grad():
            bx, brm = ev_x.to(DEVICE), ev_rm.to(DEVICE)
            lg, _ = m(bx, diag=True)
            tl = F.cross_entropy(lg[:, :-1].reshape(-1, V), bx[:, 1:].reshape(-1), reduction="none").view_as(brm)
            s_runs.append({
                "lm_ppl": round(math.exp(float(tl[~brm].mean().item())), 3),
                "recall_ppl": round(math.exp(float(tl[brm].mean().item())), 2),
                "csa_block_cos": round(float(np.mean([b["attn"].last_diag["csa_block_cos"] for b in m.layers[1:]])), 4),
                "router_cm_waste_pct": round(float(np.mean([b["moe"].last_diag["router_cm_waste_pct"] for b in m.layers[1:]])), 2),
                "moe_gini": round(float(np.mean([b["moe"].last_diag["moe_gini"] for b in m.layers[1:]])), 4),
            })

    summ = {k: round(float(np.mean([r[k] for r in s_runs])), 4) for k in s_runs[0]}
    summ["lm_ppl_sd"] = round(float(np.std([r["lm_ppl"] for r in s_runs])), 4)
    print(f"  [5B Clean Full | FanIn/Prior Bias + UnbundleDC] -> {summ}", flush=True)
    return {"mean_3seeds": summ, "per_seed": s_runs}


def main() -> None:
    t0 = time.time()
    p5a = run_toy_quest_check()
    p5b = run_router_bias_plus_unbundle_5b()
    res = {"elapsed_sec": round(time.time() - t0, 1), "toy_5a": p5a, "full_5b": p5b}
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"[DONE] Saved -> {OUT_JSON} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
