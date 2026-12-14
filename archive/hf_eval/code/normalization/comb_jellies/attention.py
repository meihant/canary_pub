"""Stable SDPA selection for the cluster's PyTorch/cuDNN runtime."""
import torch


def configure_sdpa():
    # cuDNN SDPA failed in mha_graph.execute on long, padded decode batches
    # after capacity backoff. Keep PyTorch's flash/efficient/math dispatch,
    # but exclude cuDNN before any forward (never retry a half-mutated KV).
    torch.backends.cuda.enable_cudnn_sdp(False)
    return {'cudnn': torch.backends.cuda.cudnn_sdp_enabled(),
            'flash': torch.backends.cuda.flash_sdp_enabled(),
            'efficient': torch.backends.cuda.mem_efficient_sdp_enabled(),
            'math': torch.backends.cuda.math_sdp_enabled()}
