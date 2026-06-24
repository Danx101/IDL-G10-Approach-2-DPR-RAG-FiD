# RAG - Retrieval-Augmented Generation for Question Answering
# Based on Lewis et al. (2020) "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"

__version__ = "0.1.0"

import torch


def get_device(device: str = None) -> str:
    """
    Get the best available device.

    Priority: user-specified > MPS (Apple Silicon) > CUDA > CPU
    """
    if device:
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
