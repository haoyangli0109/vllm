import torch
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import MBS_ROW, mbs_quantize, mbs_quant_ref, mbs_dequant
from vllm.model_executor.layers.quantization.utils.mxfp4_ams import mbs_qdq_err_row, ams_select_row_factors, ams_candidate_losses
torch.manual_seed(0)
for N, K in [(37, 640), (300, 2560), (512, 6144)]:
    w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
    w[::5] *= 7.0
    # 1) error kernel vs reference quantizer + dequant, random per-row factors
    m = torch.randint(0, 256, (N,), dtype=torch.uint8, device="cuda")
    f = 1.0 + m.float() / 256.0
    err = mbs_qdq_err_row(w, f)
    q, s, mm = mbs_quant_ref(w, mb=MBS_ROW, factors=m)
    ref = mbs_dequant(q, s, mm, mb=MBS_ROW) - w.float()
    assert torch.equal(err, ref), (N, K, (err - ref).abs().max())
    # 2) H = None: the linear-grid squared-error search of the per-row quantizer
    m_sse = ams_select_row_factors(w, None)
    _, _, m_q = mbs_quantize(w, mb=MBS_ROW, ncand=16, grid="linear")
    diff = (m_sse != m_q.view(-1)).sum().item()
    # 3) dense H: against a float64 torch evaluation of every candidate
    X = torch.randn(4 * K, K, device="cuda") * torch.rand(K, device="cuda") ** 3 * 10
    H = X.T @ X
    m_ams = ams_select_row_factors(w, H)
    L64 = []
    for j in range(16):
        qq, ss, mmj = mbs_quant_ref(w, mb=MBS_ROW, factors=torch.full((N,), 16 * j, dtype=torch.uint8, device="cuda"))
        dw = (mbs_dequant(qq, ss, mmj, mb=MBS_ROW) - w.float()).double()
        L64.append(((dw @ H.double()) * dw).sum(-1))
    L64 = torch.stack(L64)
    j64 = L64.argmin(0)
    mism = (m_ams.long() != 16 * j64).nonzero().view(-1)
    # a mismatch must be a near-tie in float64
    gap = (L64[m_ams[mism].long() // 16, mism] / L64[j64[mism], mism] - 1).abs().max().item() if mism.numel() else 0.0
    print(f"N={N} K={K}: err exact; MBS-objective factors differ on {diff}/{N} rows; "
          f"AMS vs float64 argmin differ on {mism.numel()}/{N} rows (max relative loss gap {gap:.1e}); "
          f"AMS != MBS on {(m_ams != m_sse).sum().item()}/{N} rows")
