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

All model weights are stored as GBytes‑backed GlibformerMatrix boxed types, giving:

serializability

* loadability
* inspectability
* debuggability
* swappability
* testability
* embeddability

The neural network is implemented as a graph of typed, owned, sharable weight objects. This design makes glibformer ideal for stepping through every multiply and buffer in a debugger, while also enabling future expansion into multi‑head attention, feed‑forward layers, layer norm, and GGUF/GGML weight import.

## What it is not

* no tokenizer
* no batching
* no training/backprop
* no feed-forward network
* no layer norm
* no KV cache
* no quantization
* no multi-head attention

These omissions are intentional: the project is designed for clarity, introspection, and experimentation.

## Build

```bash
meson setup build
meson compile -C build
./build/glibformer-demo
```

## Files

* `glibformer.h` — public API + GlibformerMatrix boxed type
* `glibformer.c` — model implementation + forward pass + weight graph
* `main.c` — tiny demo with an 8-token toy vocab
* `meson.build` — build file

## Suggested next steps

* add `GParamSpec` properties for dimensions and seed
* add a tokenizer object
* add multi-head attention
* add a feed-forward block and layer norm
* add GGUF/GGML importers
* add a test suite with deterministic fixtures

```

