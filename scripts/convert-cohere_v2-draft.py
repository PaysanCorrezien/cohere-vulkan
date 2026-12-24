#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf", "numpy", "torch"]
# ///
"""Convert a Cohere v2 CTC draft head (PyTorch checkpoint) to the GGUF that
TRANSCRIBE_COHERE_V2_DRAFT reads. Linear weights are stored as Q8_0.

usage: uv run scripts/convert-cohere_v2-draft.py HEAD.pt OUT.gguf
"""
import sys

import gguf
import numpy as np
import torch

if len(sys.argv) != 3:
    sys.exit(__doc__)
checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
writer = gguf.GGUFWriter(sys.argv[2], "cohere-draft")
for name, tensor in state.items():
    data = tensor.float().numpy()
    if not np.isfinite(data).all():
        sys.exit(f"{name} has non-finite values")
    if data.ndim == 2:
        q8 = gguf.GGMLQuantizationType.Q8_0
        writer.add_tensor(name, gguf.quants.quantize(data, q8), raw_dtype=q8)
    else:
        writer.add_tensor(name, data)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
