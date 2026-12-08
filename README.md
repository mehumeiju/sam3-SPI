# SAM3-SPI

## Project Overview

SAM3-SPI studies semantic and spatial prompts for optic-disc (OD) and optic-cup (OC) segmentation in fundus images. Concept, Simple and Complex prompts use the direct `text_type=2 → adapter1` route with separately trained model weights. The Adapter1 block is in `models/adapter1.py`; the complete segmentation model and native trainer use the pinned public SAM3-I source plus the versioned compatibility layer in `sam3_spi_backend/`.

## Installation

Use Python 3.10. Run the commands from this repository root. Create the environment and backend source directory outside this source tree; set `VENV_ROOT` and `SAM3_SPI_BACKEND_ROOT` to your chosen external locations.

```bash
python3.10 -m venv "$VENV_ROOT"
source "$VENV_ROOT/bin/activate"
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r requirements.txt -c requirements-lock.txt
python -m pip check
python -m sam3_spi_backend.install --destination "$SAM3_SPI_BACKEND_ROOT"
python -m sam3_spi_backend.install --destination "$SAM3_SPI_BACKEND_ROOT" --verify-only
export SAM3_SPI_BACKEND_ROOT
export BPE_PATH="$SAM3_SPI_BACKEND_ROOT/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
python -m unittest discover -s tests -v
```

The installer obtains [public SAM3-I commit 5656d47bef4f48f9b1952b2a30cde9594b3f7d39](https://github.com/debby-0527/SAM3-I/tree/5656d47bef4f48f9b1952b2a30cde9594b3f7d39) anonymously, checks the fixed file hashes, applies compatibility version 1.1.4 to seven expected files, and creates the required import bridges. It includes the public tokenizer vocabulary, with its own hash. A version or patch-anchor mismatch fails explicitly. The launcher verifies the installed source and rejects an already imported different backend. No private branch is required, and no model weights or medical data are downloaded. Do not install the upstream project's package metadata over this environment; the verified source is loaded through the explicit backend root.

`requirements.txt` lists direct dependencies; `requirements-lock.txt` records the tested complete environment versions, including PyTorch 2.9.0+cu128 and torchvision 0.24.0+cu128. These commands require network access for public code and dependency distributions. The CUDA build was validated with Python 3.10.20 and an NVIDIA RTX 3090 with 24 GiB VRAM. Native training requires CUDA, NCCL and bfloat16 AMP; a compatible NVIDIA driver is required. CPU tests can run without model weights, with native protocol checks enabled when the verified backend is selected.

The compatibility code supplies the direct prompt route, per-query BBox preservation, metric aggregation and canonical scalar checkpoint selection. Native vision, geometry, fusion, decoder, mask heads, losses, backward, optimizer and scheduler remain in the fixed public backend. See `THIRD_PARTY_NOTICES.md` and `LICENSE` for component-specific terms.

## Dataset Preparation

Obtain the datasets under their official terms:

- [REFUGE](https://refuge.grand-challenge.org/)
- [RIM-ONE-DL](https://github.com/miag-ull/rim-one-dl)
- [Drishti-GS1](https://cvit.iiit.ac.in/projects/mip/drishti-gs/mip-dataset2/Home.php)

Keep images, annotations and generated outputs outside the source tree. Dataset roots and annotation files are supplied through CLI arguments. Prompt templates are in `prompts/`. The preparation and split-reading helpers accept local files; use the matching train/validation definitions when preparing the annotations.

```bash
python -m datasets.prepare_refuge --help
python -m datasets.convert_rim --help
python -m datasets.convert_gs1 --help
python -m datasets.materialize_folds --help
python -m scripts.check_data --help
```

REFUGE uses 400 training and 400 validation images. The supplied RIM configurations use the fixed 269/68 split and its prescribed exclusion rule. GS1 configurations use five 40/10 folds and the stored expert-consensus threshold of 191. Do not mix folds or annotation versions. Annotations follow the category-specific COCO/query schema accepted by the native loader.

## Prompt Configurations (D0–D5)

| Condition | Semantic prompt | Spatial prompt |
|---|---|---|
| D0 | Concept | NoBBox |
| D1 | Simple | NoBBox |
| D2 | Complex | NoBBox |
| D3 | Concept | BBox |
| D4 | Simple | BBox |
| D5 | Complex | BBox |

Full prompt strings are in the three dataset JSON files in `prompts/`; the text encoder has a 32-token context including special tokens. Boxes are GT-derived oracle spatial prompts rather than automatically detected boxes. Training box jitter and clean validation settings are retained in the configurations.

REFUGE and RIM supply D0–D5 configurations. GS1 supplies D1/D3/D4/D5 for each fold; no GS1 D0/D2 configuration is supplied. Configuration loading can be checked without data or weights:

```bash
python -m scripts.train --config configs/refuge/D3.yaml --check-config
```

## Training

Configurations retain the recorded 50-epoch, batch, loss, optimizer, learning-rate, seed and AMP settings. Supply the dataset files, original initialization and tokenizer vocabulary before executing a run. Configuration and split seeds are distinct. Native checkpoint handling and selection use the per-condition configuration; use the same selected checkpoint for OD and OC.

```bash
python -m scripts.train --help
```

With the verified public backend and user-provided paths, the launch syntax is:

```bash
python -m scripts.train --config configs/rim/D3.yaml \
  --train-json "$TRAIN_JSON" --val-json "$VAL_JSON" \
  --image-root "$IMAGE_ROOT" --init-checkpoint "$INIT_CHECKPOINT" \
  --bpe-path "$BPE_PATH" --output-root "$OUTPUT_ROOT" \
  --backend-root "$SAM3_SPI_BACKEND_ROOT" --num-gpus 1 --execute
```

The local launcher explicitly defaults to one GPU, matching the recorded launch override. `--num-gpus` controls process count; it does not infer available devices. The help/configuration commands are CPU checks. A full 50-epoch reproduction is conditional on the external prerequisites and is not established by the included unit tests.

## Inference

The inference entry retains 1008-pixel preprocessing, normalization mean/std 0.5, score threshold 0.5, top-one prediction and mask threshold 0.5. Masks are returned at original image dimensions. Supply the selected checkpoint and the matching validation annotation file.

```bash
python -m scripts.infer --help
```

```bash
python -m scripts.infer --condition D3 --json-path "$VAL_JSON" \
  --image-root "$IMAGE_ROOT" --checkpoint "$SELECTED_CHECKPOINT" \
  --bpe-path "$BPE_PATH" --output "$PREDICTIONS_JSON" \
  --backend-root "$SAM3_SPI_BACKEND_ROOT" --execute
```

The public compatibility backend completed one real D3 validation-query inference with an existing selected checkpoint. Complete evaluation requires your matching external data and selected weights.

## Evaluation

Dice, IoU, boundary F1 and HD95 are computed separately for OD and OC at original image size. BF1 uses the 4-pixel elliptical tolerance. HD95 uses pooled bidirectional Euclidean surface distances and original pixels; a single empty mask receives the image-diagonal distance and two empty masks receive zero distance. Empty-mask Dice/IoU/BF1 are zero. Online training boundary metrics must not be substituted for this offline BF1.

```bash
python -m evaluation.evaluate --help
python -m evaluation.evaluate --gt-json "$VAL_JSON" \
  --pred-json "$PREDICTIONS_JSON" --output "$METRICS_CSV"
```

The metric formulas have source-equivalence coverage. The evaluation entry also accepts the output of the validated single-query model run; absent targets are reported as `N=0` instead of a non-finite average.

## Main Paper Results

`results/paper/table1.csv`, `table2.csv` and `table3.csv` contain selected source-supported entries displayed in the main paper. Values are the reported percentages or percentage-point differences. The three CSVs contain 96 numeric entries (48, 32 and 16 respectively); they are selected entries rather than complete versions of all three tables. Only the entries included in these files are asserted by this distribution. No image-level records are needed to read these summary tables.

## Reproducibility Notes

```bash
python -m unittest discover -s tests -v
```

A new isolated Python 3.10.20 environment installed genuine public dependency distributions with no private backend or installed-package copying, passed `pip check` and 19 CPU tests, and completed one real D3 forward/loss/backward/AdamW step plus one validation-query inference through the pinned public backend and compatibility layer. All loaded SAM3 modules originated in the verified public installation. The single predicted mask and all four metrics matched the saved reference output exactly; the measured core training loss matched, with the same finite/nonzero gradient pattern. Small BF16 gradient differences were reproduced by replaying backward on the identical forward graph with reset RNG and no parameter changes; bitwise gradient equivalence is not claimed. Existing initialization and selected checkpoint weights were supplied externally; none are distributed here.

The first native warmup step uses LR=0: finite nonzero gradients, finite moments and AdamW state advancement were verified, without changing that schedule. No weight-change claim is made for that step. The bounded one-step validation used an external control harness to avoid executing a complete epoch or saving a new checkpoint; the standard training command above retains the configured 50 epochs. No complete experiment was repeated as part of this compatibility validation. CPU control-flow checks also verified the native initial validation plus epochs 1–49 selection window and strict improvement for ties. RIM selects Cup Dice; REFUGE and GS1 select their canonical weighted mean score.

Tests cover the direct Adapter1 block, configuration mapping, annotation schema and four metrics on synthetic inputs. They do not establish complete end-to-end reproduction of every reported model. Exact dataset splits, initialization and selected model weights remain external prerequisites. The backend code itself is obtainable through the verified public installer. The common initialization is the recorded SAM3-I initialization; substituting an arbitrary official base-model checkpoint is not established as equivalent. Historical source/version and checkpoint-selection provenance remain incomplete for some reported or omitted conditions; no full-paper reproduction claim is made. Validation selected checkpoints; the metrics should not be interpreted as independent-test or training-seed guarantees.

## License / Acknowledgments

The scoped [MIT grant](LICENSE) covers cleared original SAM3-SPI portions. Third-party-derived Adapter1, compatibility model/builder/metric/trainer code, patches and YAML configurations are excluded from that MIT grant and retain applicable SAM terms and the SAM3-I author publication-permission limits. The [SAM License](third_party/SAM_LICENSE) is supplied for SAM-derived components. External dependencies, data, tokenizer assets and weights keep their own terms. See [component notices](THIRD_PARTY_NOTICES.md); publication permission is not asserted as a blanket third-party MIT sublicense.
