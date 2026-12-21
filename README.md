---
title: LFM2.5 Hermes Coder GGUF
emoji: 💻
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.12"
startup_duration_timeout: 1h
short_description: Chat demo for LFM2.5 Hermes Coder GGUF
---

# LFM2.5 Hermes Agentic Coder (GGUF)

Gradio chat demo for
[mradermacher/LFM2.5-8B-A1B-Hermes-Agentic-Coder-Abliterated-v2-GGUF](https://huggingface.co/mradermacher/LFM2.5-8B-A1B-Hermes-Agentic-Coder-Abliterated-v2-GGUF)
using the recommended `Q4_K_M` GGUF via `llama-cpp-python`.

Source model:
[DuoNeural/LFM2.5-8B-A1B-Hermes-Agentic-Coder-Abliterated-v2](https://huggingface.co/DuoNeural/LFM2.5-8B-A1B-Hermes-Agentic-Coder-Abliterated-v2)

Hybrid SSM + MoE coder (~8.3B total, ~1.5B active) with ChatML / Hermes prompting.

## Deploy to Hugging Face Spaces

```bash
pip install -U huggingface_hub
hf auth login
hf repos create YOUR_HF_USER/lfm25-hermes-coder --type space --space-sdk gradio --flavor zero-a10g --public
hf upload YOUR_HF_USER/lfm25-hermes-coder . --repo-type space --exclude ".git/**" ESP32--EXPERT-AGENT
### `app.py`
```python
import spaces  # Must be imported before any CUDA-touching library.

import os
from threading import Lock

from huggingface_hub import hf_hub_download
import gradio as gr

MODEL_REPO = "mradermacher/LFM2.5-8B-A1B-Hermes-Agentic-Coder-Abliterated-v2-GGUF"
MODEL_FILE = "LFM2.5-8B-A1B-Hermes-Agentic-Coder-Abliterated-v2.Q4_K_M.gguf"
SOURCE_MODEL = "DuoNeural/LFM2.5-8B-A1B-Hermes-Agentic-Coder-Abliterated-v2"

SYSTEM_PROMPT = (
    "You are LFM2.5-8B-A1B Hermes Agentic Coder, a helpful software engineering "
    "assistant. Write correct, well-structured code. Prefer concise explanations "
    "and working examples."
)

EXAMPLES = [
    "Write a Python function that merges two sorted lists in O(n) time.",
    "Explain this code and suggest a faster approach:\n\ndef fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)",
    "Scaffold a FastAPI endpoint that validates a JSON payload with Pydantic.",
]

print(f"Downloading {MODEL_FILE} from {MODEL_REPO}…", flush=True)
MODEL_PATH = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
print(f"GGUF ready at {MODEL_PATH}", flush=True)

_llm = None
_lock = Lock()


def get_llm():
    """Load llama.cpp inside the GPU worker (non-PyTorch CUDA init)."""
    global _llm
    with _lock:
        if _llm is None:
            from llama_cpp import Llama

            _llm = Llama(
                model_path=MODEL_PATH,
                n_ctx=4096,
                n_threads=max(1, os.cpu_count() or 4),
                n_gpu_layers=-1,
                chat_format="chatml",
                verbose=False,
            )
        return _llm


@spaces.GPU(duration=180)
def generate(message: str, history: list, temperature: float = 0.7, max_tokens: int = 1024):
    """Stream a reply from the LFM2.5 Hermes Agentic Coder GGUF."""
    llm = get_llm()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history or []:
        role = turn.get("role") if isinstance(turn, dict) else None
        content = turn.get("content") if isinstance(turn, dict) else None
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": message})

    stream = llm.create_chat_completion(
        messages=messages,
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        stream=True,
    )
    partial = ""
    for chunk in stream:
        delta = chunk["choices"][0].get("delta", {}).get("content") or ""
        if delta:
            partial += delta
            yield partial


CSS = """
#col-container { max-width: 1100px; margin: 0 auto; }
.dark .gradio-container { color: var(--body-text-color); }
"""

with gr.Blocks(theme=gr.themes.Citrus(), css=CSS, title="LFM2.5 Hermes Coder") as demo:
    with gr.Column(elem_id="col-container"):
        gr.Markdown(
            f"""
# LFM2.5 Hermes Agentic Coder
Chat demo of [`{MODEL_REPO}`](https://huggingface.co/{MODEL_REPO}) (`Q4_K_M`).
Source weights: [`{SOURCE_MODEL}`](https://huggingface.co/{SOURCE_MODEL}).
Hybrid SSM + MoE coder (~8.3B total, ~1.5B active) running via llama.cpp.
            """
        )
        gr.ChatInterface(
            fn=generate,
            type="messages",
            examples=EXAMPLES,
            additional_inputs=[
                gr.Slider(0.1, 1.2, value=0.7, step=0.1, label="Temperature"),
                gr.Slider(128, 2048, value=1024, step=64, label="Max tokens"),
            ],
            cache_examples=False,
        )

if __name__ == "__main__":
    demo.launch(mcp_server=True)
