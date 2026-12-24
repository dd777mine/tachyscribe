# Map of the tinyasr `en-ru-uk` model (TZF3)

Source: tinyasr `src/{model,file,session,fbank,vad,kernels}.rs` (commit `074a327`, github.com/dkaraush/tinyasr) and the model file itself. Everything below was read from the code and the file, not recalled from knowledge of Zipformer.

## Data path (recorded file, language ru, beam 1)

```
PCM16 16 kHz
 └ Silero VAD v5: window 512 (32 ms) -> p; hysteresis 0.5 / 0.35 -> speech flags per 40 ms frame
 └ slicing (file.rs): a slice runs from the end of the previous one to the end of a phrase; the end-of-utterance (EOU) head on the encoder output decides
 └ compress(): leading silence -> 1 s, pauses > 1.6 s -> 0.8 + 0.8 s, +0.8 s of zeros at the end
 └ fbank 80 (25/10 ms, povey, FFT 512, 20-7600 Hz, no dither, mirrored edges, ln)
 └ input: conv 1->8 (3x3) -> 8->32 (stride 2x2) -> 32->128 (stride 1x2) -> ConvNeXt 7x7 -> Linear 19*128 -> 192 -> BiasNorm, + language vector
 └ 6 Zipformer2 stacks at 50 Hz with internal downsampling 1/2/4/8/4/2
 └ output: stack 5 (channels 0..256) | stack 4 (256..384) | stack 3 (384..512) -> 512, downsampling x2 -> 25 Hz
 └ TDT transducer: greedy, durations 0..4
 └ words, punctuation, capitals (text.rs)
```

## Stacks (15 layers)

| Stack | Channels | Layers | Downsampling | Rate | Heads | FF1 / FF2 / FF3 | Conv kernel | Attention tensors (T for 20 s) |
|---|---|---|---|---|---|---|---|---|
| 0 | 192 | 2 | 1 | 50 Hz | 4 | 384 / 512 / 640 | 31 | 997 |
| 1 | 256 | 2 | 2 | 25 Hz | 4 | 576 / 768 / 960 | 31 | 499 |
| 2 | 384 | 3 | 4 | 12.5 Hz | 4 | 768 / 1024 / 1280 | 15 | 250 |
| 3 | 512 | 3 | 8 | 6.25 Hz | 8 | 1152 / 1536 / 1920 | 15 | 125 |
| 4 | 384 | 3 | 4 | 12.5 Hz | 4 | 768 / 1024 / 1280 | 15 | 250 |
| 5 | 256 | 2 | 2 | 25 Hz | 4 | 576 / 768 / 960 | 31 | 499 |

Common to all: query/key 32, value 12, positional head 4, pos_dim 48. Between stacks of different width channels are cut or zero-padded (no matrix).

## A layer (order of `Layer::forward`)

1. `attn`: attention weights from the layer input: `in_proj d -> H*(32+32+4)`; score = Q*K^T + p_q * P(i-j); softmax. No mask, no division by the square root.
2. `+= ff1` (Linear -> SwooshL -> Linear)
3. `+= nonlin`: `in_proj d -> 3*(3d/4)`; y*tanh(s); multiplied by the weights of **head 0**; then elementwise * z; `out_proj`
4. `+= self_attn1`: V 12*H, the same attention weights, `out_proj`
5. `+= conv1`: `in_proj d -> 2d`, GLU (sigmoid), depthwise = causal (k/2+1) + centred (k) * (1 + edge correction), SwooshR, `out_proj`
6. `+= ff2`
7. `bypass_mid`: x = orig + (x - orig) * s, per channel
8. `+= self_attn2` (same attention weights)
9. `+= conv2`
10. `+= ff3`
11. `BiasNorm` (per-row scale: exp(log_scale) / rms(x - bias)), `bypass` to the layer input

Attention weights are computed **once per layer** and used three times. 17 matrices per layer, 255 in the encoder.

## Decoder / joiner (vocabulary 3104 = 32 shared + 3 languages of 1024; for ru 2080 are allowed, minus pieces with letters of other alphabets)

- Stateless part: 512-wide embedding of the last two tokens, convolution in groups of 4 channels, ReLU.
- Plus an LSTM 512 over the whole history: `y += gate * proj(h)`. An LSTM step happens only for an emitted token.
- Joiner: `tanh(enc_proj(e) + dec_proj(y))` -> 2080 logits + 5 duration logits (0..4 frames of 40 ms).
- Greedy TDT: a blank advances by at least 1; a token by the predicted duration; after 5 zero durations in a row, 1 is forced.
- EOU head: the last 50 encoder frames + decoder state -> P(phrase finished).

## Weight format

63.26 M parameters: 56.39 M int4 + 6.68 M int8 + 0.19 M f32; the file is 38.3 MB.

- **int4**: all layer matrices, f16 scale **per group of 64 along the row (K)**, codes -8..7. Rows are padded to a multiple of 64.
- **int8, one scale per row**: input (convolutions, ConvNeXt, `embed.out`), embedding, LSTM, joiner.
- f32: biases, BiasNorm, bypass.

**What the reference CPU engine computes (x86, regular path), read from `kernels.rs` / `model.rs`:**

| Node | Weights | Activations |
|---|---|---|
| Layer matrices with K a multiple of 64 | int4, scale per group of 64 | **dynamic int8**: scale max/127 per row and group of 64; INT32 within a group, group scale in float |
| Layer matrices with K = 48, 96, 144, 288 | int4 in the file, expanded to f32 | f32 |
| conv 32->128, ConvNeXt pw1/pw2, LSTM, `joiner.*_proj`, durations | int8, scale per row | int8, one scale for the whole row K |
| `embed.out`, `joiner.output_linear` | int8, scale per row | f32 (the authors: quantising activations here would cost accuracy) |
| First two convolutions, depthwise | expanded to f32 | f32 |
| Q*K^T, softmax, P*V, Swoosh, norms, bypass | - | f32 |

`TINYASR_INT8=0` turns on the fully f32 path of the reference: the baseline for GPU FP16.

What this means for Turing tensor cores:
- `mma` exists only as s4 x s4 (`m8n8k32`) or s8 x s8 (`m8n8k16`); there is no mixed s4 x s8.
- W4A8 matches the original arithmetic. Two ways: expand weights to s8 in registers (`m8n8k16`), or split an activation a8 = 16*hi + lo and run two `m8n8k32` (weights stay int4). Both have the same peak as INT8.
- W4A4 has twice the peak but coarser activations than the original: a WER risk.
- A Hadamard rotation of the **weights** breaks the shipped int4 codes: there are no fp16 originals, so a second rounding to int4 is needed. It is lossless only where both sides are activations (attention Q and K).

## Slicing: the main obstacle to batching

The next slice starts where the previous one ended, and the end is decided from the encoder output (EOU at every pause of 0.24 s or longer) or, at the 20 s cut, from decoded words. The chain state is just `(open0, ctx)`.
