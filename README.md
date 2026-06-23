# glibformer

A deliberately tiny, debugger-friendly Transformer skeleton in plain C using GLib/GObject.

## What it is

This repo implements one forward pass of a **single-head causal self-attention** block:

1. token embeddings + positional embeddings
2. `Q = XWq`, `K = XWk`, `V = XWv`
3. causal attention + softmax
4. context projection `Wo`
5. residual connection
6. logits from the last token state

## What it is not

- no tokenizer
- no batching
- no training/backprop
- no feed-forward network
- no layer norm
- no KV cache
- no quantization
- no multi-head attention

That is intentional: the whole point is to let you step through every multiply and every buffer in a debugger.

## Build

```bash
meson setup build
meson compile -C build
./build/glibformer-demo
```

## Files

- `glibformer.h` — public API
- `glibformer.c` — object + forward pass
- `main.c` — tiny demo with an 8-token toy vocab
- `meson.build` — build file

## Suggested next steps

- split weights into boxed structs or GBytes-backed blobs
- add `GParamSpec` properties for dimensions and seed
- add a tokenizer object
- add multi-head attention
- add a feed-forward block and layer norm
- add GGUF/GGML importers
- add a test suite with deterministic fixtures
```
