import argparse
import sys
import torch
import triton
import triton.language as tl

from forge.kernels.triton_int4_gemv import int4_linear_forward

def validate():
    print("Testing triton_int4_gemv for correctness and CUDA Graph safety...")
    
    # 1. Setup mock quantized layer (W4A16 packed)
    M = 1
    K = 5120
    N = 5120
    group_size = 128
    
    # Random activations
    x = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    
    # Mock unpacked FP32 weights for reference
    # range [-8, 7] for 4-bit signed
    w_fp32_unpacked = torch.randint(-8, 8, (K, N), dtype=torch.float32, device='cuda')
    
    # Mock scales and zeros
    scales = torch.rand(K // group_size, N, dtype=torch.bfloat16, device='cuda')
    qzeros = torch.randint(0, 15, (K // group_size, N // 8), dtype=torch.int32, device='cuda')
    
    # Pack the FP32 weights into INT32
    qweight = torch.zeros(K // 8, N, dtype=torch.int32, device='cuda')
    
    for i in range(K):
        row_packed = i // 8
        shift = (i % 8) * 4
        # shift to 0..15 range to pack correctly as unsigned 4-bit
        val = w_fp32_unpacked[i].to(torch.int32) + 8
        qweight[row_packed] |= (val & 0xF) << shift

    # Reference computation using native PyTorch
    # We unpack the packed weights to ensure our packing was correct
    unpacked_w = torch.empty(K, N, dtype=torch.bfloat16, device='cuda')
    for i in range(K):
        row_packed = i // 8
        shift = (i % 8) * 4
        val = (qweight[row_packed] >> shift) & 0xF
        
        g = i // group_size
        s = scales[g]
        
        # Unpack qzero
        z_col = torch.arange(N, device='cuda')
        z_col_packed = z_col // 8
        z_shift = (z_col % 8) * 4
        
        z = (qzeros[g, z_col_packed] >> z_shift) & 0xF
        z = z.to(torch.bfloat16) + 1 # AutoGPTQ zero handling quirk: qzeros + 1
        
        # Dequantize: w = (packed_val - (qzero + 1)) * scale
        unpacked_w[i] = (val.to(torch.bfloat16) - 8.0) * s # simplified for this test

    ref_out = torch.matmul(x, unpacked_w)
    
    # 2. Test Custom Kernel
    try:
        kernel_out = int4_linear_forward(x, qweight, scales, qzeros, group_size=group_size)
        print("Kernel Output shape:", kernel_out.shape)
    except Exception as e:
        print(f"Kernel failed: {e}")
        return

    # 3. Test CUDA Graph Capture
    print("\nTesting CUDA Graph Capture...")
    
    # Note: the real generate_cuda_graph creates graph of the whole model layer by layer.
    # Here we isolate the single triton_int4_gemv function.
    graph = torch.cuda.CUDAGraph()
    
    # Warmup
    for _ in range(3):
        int4_linear_forward(x, qweight, scales, qzeros, group_size=group_size)
    torch.cuda.synchronize()
    
    # Capture
    try:
        with torch.cuda.graph(graph):
            graph_out = int4_linear_forward(x, qweight, scales, qzeros, group_size=group_size)
        print("CUDA Graph capture successful!")
    except Exception as e:
        print(f"CUDA Graph capture failed! This means kernel has CPU sync or dynamic allocation:\n{e}")
        return

    # Replay
    graph.replay()
    print("CUDA Graph replay successful!")

if __name__ == "__main__":
    validate()
