Vendored Ideogram 4 Components
==============================

This extension vendors selected local inference components from the official
Ideogram 4 repository:

https://github.com/ideogram-oss/ideogram4

The copied source files are stored in `src/` and remain under the upstream
Apache-2.0 license. A copy of that license is included as `LICENSE.md`.

Only local model components are vendored here: transformer, VAE, latent
normalization, caption verification, quantized loading, scheduler presets, and
pipeline helpers. Hosted service helpers such as magic-prompt and moderation
API clients are intentionally not included so ai-toolkit training and sampling
do not depend on external Ideogram APIs.

## Ideogram 4.6

Select **Ideogram 4.6** in Studio to train a LoRA or generate with the native
engine. It has its own model architecture and checkpoint path; the existing
Ideogram 4 NF4, FP8, and NVFP4 entries are unchanged. The preset uses 12
sampling steps and guidance 1. References are optional. Use the reference-image
list when generating, or control-image paths in the training dataset when
training for editing.

The default base is the gated `ideogram-ai/Ideogram-4.6-dev` repository.
Accept the model terms on Hugging Face and configure access before downloading.
The loader also accepts the gated `ideogram-ai/Ideogram-4.6-dev-Comfy` repack
or an explicit transformer safetensors path. For the native training preset,
the upstream 4.6 training adapter is separate from the LoRA being trained:
it stays active for training and is disabled for sampling. Ideogram 4.6
LoRAs are not interchangeable with the older Studio Ideogram 4 presets.
