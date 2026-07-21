"""One-off: trace Qwen2.5-7B-Instruct in bf16 (fits 32GB) to see if more capacity
lands on 'echo'. Reuses trace_model from trace.py."""
import torch
from trace import trace_model

if __name__ == "__main__":
    trace_model("Qwen/Qwen2.5-7B-Instruct", chat=True, dtype=torch.bfloat16)
