import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64,  "BLOCK_K": 128, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 256, "BLOCK_K": 128, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _int4_gemm_kernel(
    X_ptr, W_ptr, Scales_ptr, Zeros_ptr, Y_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    stride_xm, stride_xk,
    stride_wk, stride_wn,
    stride_sk, stride_sn,
    stride_zk, stride_zn,
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """
    W4A16 GEMM: Y[M,N] = X[M,K] @ dequantize(W[K,N]).
    For M > 1.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rn_packed = (pid_n * BLOCK_N) // 8 + tl.arange(0, BLOCK_N // 8)

    rm_mask = rm < M
    rn_mask = rn < N
    rn_packed_mask = rn_packed < (N // 8)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    shifts = tl.arange(0, 8) * 4

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        k_mask = rk < K

        # Load X [BLOCK_M, BLOCK_K]
        x_ptrs = X_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk
        x_mask = rm_mask[:, None] & k_mask[None, :]
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Load Weights [BLOCK_K // 8, BLOCK_N]
        rk_packed = (k_start // 8) + tl.arange(0, BLOCK_K // 8)
        k_packed_mask = rk_packed < (K // 8)
        
        w_ptrs = W_ptr + rk_packed[:, None] * stride_wk + rn[None, :] * stride_wn
        w_mask = k_packed_mask[:, None] & rn_mask[None, :]
        w_packed = tl.load(w_ptrs, mask=w_mask, other=0)

        # Unpack weights
        w_expanded = (w_packed[:, None, :] >> shifts[None, :, None]) & 0xF
        w_unpacked = tl.view(w_expanded, (BLOCK_K, BLOCK_N)) # shape: [BLOCK_K, BLOCK_N]

        # Load Scales and Zeros
        k_group = k_start // GROUP_SIZE
        
        s_ptrs = Scales_ptr + k_group * stride_sk + rn * stride_sn
        scales = tl.load(s_ptrs, mask=rn_mask, other=0.0)

        z_ptrs = Zeros_ptr + k_group * stride_zk + rn_packed * stride_zn
        z_packed = tl.load(z_ptrs, mask=rn_packed_mask, other=0)

        # Unpack Zeros
        z_expanded = (z_packed[:, None] >> shifts[None, :]) & 0xF
        z_unpacked = tl.view(z_expanded, (BLOCK_N,))

        # Dequantize: (W - Z) * S
        w_deq = (w_unpacked - z_unpacked[None, :]) * scales[None, :]
        
        # Multiply and accumulate
        acc += tl.dot(x.to(tl.bfloat16), w_deq.to(tl.bfloat16))

    y_ptrs = Y_ptr + rm[:, None] * stride_ym + rn[None, :] * stride_yn
    y_mask = rm_mask[:, None] & rn_mask[None, :]
    tl.store(y_ptrs, acc.to(tl.bfloat16), mask=y_mask)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64,  "BLOCK_K": 128}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_N": 256, "BLOCK_K": 128}, num_warps=4, num_stages=3),
    ],
    key=["N", "K"],
)
@triton.jit
def _int4_gemv_kernel(
    X_ptr, W_ptr, Scales_ptr, Zeros_ptr, Y_ptr,
    N: tl.constexpr, K: tl.constexpr,
    stride_wk, stride_wn,
    stride_sk, stride_sn,
    stride_zk, stride_zn,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """
    W4A16 GEMV: y[N] = x[K] @ dequantize(W[K,N])
    Optimized for M=1 decode phase. Contains vector-matrix accumulation.
    """
    pid_n = tl.program_id(0)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rn_packed = (pid_n * BLOCK_N) // 8 + tl.arange(0, BLOCK_N // 8)
    
    n_mask = rn < N
    n_packed_mask = rn_packed < (N // 8)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    shifts = tl.arange(0, 8) * 4

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        k_mask = rk < K

        # Load X
        x = tl.load(X_ptr + rk, mask=k_mask, other=0.0)

        # Load Weights [BLOCK_K // 8, BLOCK_N]
        rk_packed = (k_start // 8) + tl.arange(0, BLOCK_K // 8)
        k_packed_mask = rk_packed < (K // 8)
        
        w_ptrs = W_ptr + rk_packed[:, None] * stride_wk + rn[None, :] * stride_wn
        w_mask = k_packed_mask[:, None] & n_mask[None, :]
        w_packed = tl.load(w_ptrs, mask=w_mask, other=0)

        # Unpack weights
        w_expanded = (w_packed[:, None, :] >> shifts[None, :, None]) & 0xF
        w_unpacked = tl.view(w_expanded, (BLOCK_K, BLOCK_N))

        # Load Scales and Zeros
        k_group = k_start // GROUP_SIZE
        
        s_ptrs = Scales_ptr + k_group * stride_sk + rn * stride_sn
        scales = tl.load(s_ptrs, mask=n_mask, other=0.0)

        z_ptrs = Zeros_ptr + k_group * stride_zk + rn_packed * stride_zn
        z_packed = tl.load(z_ptrs, mask=n_packed_mask, other=0)

        z_expanded = (z_packed[:, None] >> shifts[None, :]) & 0xF
        z_unpacked = tl.view(z_expanded, (BLOCK_N,))

        # Dequantize: (W - Z) * S
        w_deq = (w_unpacked - z_unpacked[None, :]) * scales[None, :]
        
        # Accumulate
        acc += tl.sum(x[:, None] * w_deq, axis=0)

    tl.store(Y_ptr + rn, acc.to(tl.bfloat16), mask=n_mask)


def int4_linear_forward(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    bias: torch.Tensor = None,
    group_size: int = 128,
) -> torch.Tensor:
    """
    Triton-accelerated W4A16 Linear layer.
    
    Args:
        x: Input tensor [..., K] (BF16)
        qweight: Packed INT4 weights [K // 8, N] (INT32)
        scales: Group scales [K // group_size, N] (BF16)
        qzeros: Packed INT4 zeros [K // group_size, N // 8] (INT32)
        bias: Optional bias [N] (BF16)
    """
    assert x.dtype == torch.bfloat16, "Input must be bfloat16"
    assert qweight.dtype == torch.int32, "qweight must be int32"
    
    original_shape = x.shape
    K = x.shape[-1]
    x_2d = x.view(-1, K)
    M = x_2d.shape[0]
    N = qweight.shape[1]
    
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)

    # For safety with shapes/strides (GPTQ formats often load as contiguous N-major)
    if not qweight.is_contiguous():
        qweight = qweight.contiguous()
    if not scales.is_contiguous():
        scales = scales.contiguous()
    if not qzeros.is_contiguous():
        qzeros = qzeros.contiguous()

    if M == 1:
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
        _int4_gemv_kernel[grid](
            x_2d.squeeze(0), qweight, scales, qzeros, y.squeeze(0),
            N, K,
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            qzeros.stride(0), qzeros.stride(1),
            GROUP_SIZE=group_size,
        )
    else:
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
        _int4_gemm_kernel[grid](
            x_2d, qweight, scales, qzeros, y,
            M, N, K,
            x_2d.stride(0), x_2d.stride(1),
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            qzeros.stride(0), qzeros.stride(1),
            y.stride(0), y.stride(1),
            GROUP_SIZE=group_size,
        )

    if bias is not None:
        y += bias.unsqueeze(0)

    return y.view(*original_shape[:-1], N)

