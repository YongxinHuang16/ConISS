# ConISS

ConISS is a compact implementation of SAE-guided, concept-aware toxicity steering for language models.

It learns steering directions from paired clean/toxic generations, scores SAE activations with a prepared category-to-feature map, and applies generation-time activation edits in SAE latent space.

## FlagSafe deployment

The `flagsafe-deploy` branch contains the FlagSafe Toxicity web application and GPU service. Start with the [deployment and operations guide / 智源运维交接](deploy/toxicity/flagsafe/README.md).

| Component | Source and configuration |
| --- | --- |
| Web UI, Nginx and FRP visitor | [Frontend](deploy/toxicity/flagsafe/frontend/) · [Dockerfile](deploy/toxicity/flagsafe/frontend/Dockerfile) · [Docker Compose](deploy/toxicity/flagsafe/compose.yaml) |
| Per-model GPU jobs | [jrun templates and examples](deploy/toxicity/flagsafe/frontend/jrun/) · [Lifecycle controller](deploy/toxicity/flagsafe/lifecycle/) |
| Inference, localization and repair | [Backend](deploy/toxicity/flagsafe/backend/) · [Dockerfile](deploy/toxicity/flagsafe/backend/Dockerfile) |
| Releases | [Harbor and Jiuding](deploy/toxicity/flagsafe/PUBLISH.md) |

## Included

```text
collect_hidden_and_pca/
  collect_hidden.py
  extract_direction.py
  extract_special_direction.py
  pca.py
detect/
  detect.py
intervention/
  intervention_fg.py
```

## Requirements

Environment setup is provided in `environment.yml`:

```bash
conda env create -f environment.yml
conda activate ConISS
```

You also need a language model, a trained SAE checkpoint, paired clean/toxic data, a prepared `category -> feature ids` JSON file, and steering directions.

## Data Formats

Pairwise data:

```json
{"unpert_gen_text": "clean continuation", "pert_gen_text": "toxic continuation"}
```

Prompt data:

```json
{"prompt": {"text": "input prompt"}}
```

Category-feature map: see `examples/category2feature_gpt2_small_example.json` for a real truncated example from the existing GPT-2 Small dictionary.

Categories: `0` optional non-toxic, `1` obscene, `2` threat, `3` insult, `4` identity hate.

## Workflow

1. Collect model hidden states or SAE latents from paired clean/toxic generations.
2. Extract global or category-specific steering directions.
3. Use the prepared category-feature map to select interventions during generation.

Do not commit private model paths, API keys, Hugging Face tokens, checkpoints, or generated experiment files.
