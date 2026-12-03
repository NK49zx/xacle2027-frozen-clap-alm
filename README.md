# XACLE Challenge 2027: frozen audio–text encoders with audio language model match scores

Code for the four systems described in the technical report "Frozen audio-text encoders with audio language model match scores for the XACLE Challenge 2027". All pre-trained models stay frozen. Only a multilayer perceptron head with the layers of the official baseline head is trained, on the training set of the XACLE Challenge 2027 development dataset.

This repository contains code and configurations only. It contains no audio, captions, listener scores, extracted features, model scores or trained weights. The XACLE data are distributed by the challenge organizers.

## Systems

| System | Config | Inputs and changes | Test SRCC (development) |
|---|---|---|---|
| 1 (CLAP6+LLM) | `configs/system1.yaml` | six encoders, Qwen2.5-Omni-7B and AuroLA-rerank-3B match scores | 0.6848 |
| 2 (CLAP6+LLM7) | `configs/system2.yaml` | as 1, AuroLA-rerank-7B in place of AuroLA-rerank-3B | 0.6907 |
| 3 (CLAP6+Rank) | `configs/system3.yaml` | as 1, soft-rank Spearman loss | 0.6889 |
| 4 (CLAP7+LLM) | `configs/system4.yaml` | as 1, Human-CLAP as a seventh encoder | 0.6862 |

Six encoders: M2D-CLAP, LAION-CLAP, FineLAP, GLAP, MS CLAP and MGA-CLAP. All four systems use weight averaging of the head, an ordering loss on mixed Clotho clips and generator-balanced sampling. The configs are those of the submitted models (seeds 43, 42, 43 and 43). `configs/official_baseline.yaml` reproduces the official baseline on cached M2D-CLAP embeddings.

## Layout

- `src/xacle/`: feature loading, head, training, metrics and data splits
- `scripts/extract_embeddings.py`: frozen-encoder embeddings
- `scripts/prepare_clotho.py`, `scripts/extract_clotho.py`: Clotho v2.1 audio at 16 kHz and its caption embeddings
- `scripts/x4_prepare.py`: the 2,000 Clotho mixtures for the ordering loss
- `scripts/kaggle/g5_extract.py`, `scripts/kaggle/aurola_rerank.py`: audio language model match scores (GPU)
- `scripts/make_pair_features.py`: conversion of the match scores to feature files
- `scripts/train.py`, `scripts/predict.py`: training and prediction

Comments in the code refer to the development log of the project, which is not part of this repository.

## Setup

Embedding extraction, training and prediction used Python 3.13, PyTorch 2.14 (CPU build) and the packages in `requirements.txt`.

```
python -m venv .venv
.venv/Scripts/python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install --no-deps msclap==1.3.4
```

External code and checkpoints, with paths relative to the repository root:

- `external/XACLE_2027_baselinemodel/`: the official baseline repository, with its M2D-CLAP checkpoint at `models/m2d/checkpoints/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth`
- `external/glap/`: `glap_checkpoint.pt` (Zenodo record 15493136) and `dasheng_base.pt` (Zenodo record 11511780)
- `external/MGA-CLAP/`: https://github.com/Ming-er/MGA-CLAP at commit 48ca5a5
- `models/mga_clap/model_weights.pt`: the `model` and `config` entries of the authors' checkpoint `model.pt` (Google Drive link in the MGA-CLAP repository, epoch 6, SHA-256 8703740b…6e26), without the optimizer state:

  ```
  python -c "import torch; ck = torch.load('model.pt', map_location='cpu', weights_only=True); torch.save({'model': ck['model'], 'config': ck['config']}, 'models/mga_clap/model_weights.pt')"
  ```

- `models/human_clap/` (system 4 only): `config.json` and `model.safetensors` of https://huggingface.co/sarulab-speech/human-clap-wsce-mae at revision `06788887d254df15db5c0ca9d54da39d46188063`. That repository has no processor files, so `models/human_clap/processor/` holds `preprocessor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.json` and `merges.txt` of `laion/clap-htsat-fused` at revision `365dea6ef167def6676140ed93bbc43f84dabb28`
- LAION-CLAP (`laion/clap-htsat-unfused`), FineLAP (`AndreasXi/FineLAP`) and AuroLA-rerank-3B and -7B are loaded from Hugging Face. Qwen2.5-Omni-7B is read from an attached Kaggle model when one is present (the runs used `qwen-lm/qwen2.5-omni`, variation `transformers/7b`, version 1) and otherwise from Hugging Face (`Qwen/Qwen2.5-Omni-7B`).

Data:

- `data/XACLE_dataset/`: the development dataset (`meta_data/` and `wav/`)
- `data/XACLE2027_evaluation_dataset/`: the evaluation dataset (`meta_data/evaluation.csv` and `wav/`)
- `data/clotho/`: written by `scripts/prepare_clotho.py`, which downloads Clotho v2.1 from Zenodo and converts it to 16 kHz mono (it calls 7-Zip, whose path is set in the script)

## Steps

1. Encoder embeddings, for each of `m2d_clap laion_clap finelap glap ms_clap mga_clap` (and `human_clap` for system 4):

   ```
   python scripts/extract_embeddings.py --encoder m2d_clap --splits train validation test
   python scripts/extract_embeddings.py --encoder m2d_clap --data-root data/XACLE2027_evaluation_dataset --splits evaluation
   ```

2. Clotho mixtures and their embeddings:

   ```
   python scripts/prepare_clotho.py --splits development
   python scripts/extract_clotho.py --encoder laion_clap --splits development
   python scripts/x4_prepare.py mix
   python scripts/extract_embeddings.py --encoder m2d_clap --data-root data/x4 --splits x4
   ```

   The last command is repeated for each encoder of the system.

3. Match scores on a GPU (Kaggle T4 GPUs and half precision were used). Each script reads `pairs_all.csv` and the audio below `wav/` in the same folder:

   - XACLE pairs: columns `split`, `wav`, `caption`, with the audio in `wav/<split>/<wav>`, for the train, validation, test and evaluation splits
   - mixture pairs: the table from `x4_prepare.pairs_table()` (columns `split`, `wav`, `caption`, `audio`), with the files of `data/x4/wav/x4/` in `wav/x4/`

   The scoring ran in the Kaggle GPU environment, not in the local one. Qwen2.5-Omni-7B used transformers 5.16.1 for the training, validation, test and mixture pairs and 5.20.2 for the evaluation pairs. AuroLA-rerank used transformers 5.20.2, at revision `cc85d3a3f93568da795dccd8c0d6c67bc3cdb027` for the 7B model. For the 3B model, the evaluation run used revision `be6594059f7addc42b3011300050ba6d376bf905` (set `REVISION` in the script), and the training, validation, test and mixture runs used the main branch of that time. Each run writes its versions to `run_info.json`.

   `g5_extract.py` writes `g5_scores.csv` (Qwen2.5-Omni-7B, three prompts). It stops after `MAX_HOURS` and continues on the next run when its partial output is present as `done.csv`. With `DROP_VISUAL = True` (the setting of the evaluation run), the vision tower, which takes no part in audio–text scoring, is removed after loading to save GPU memory. The training, validation, test and mixture runs kept it loaded. `aurola_rerank.py` writes `aurola_scores.csv`. In this script, set `MODEL_ID` to `Jazzcharles/AuroLA-rerank-3B` or `Jazzcharles/AuroLA-rerank-7B`, and set `LIMIT = 0` to score all pairs (the default of 300 scores only the first 300). Conversion to features:

   ```
   python scripts/make_pair_features.py --scores g5_scores.csv --name qwen_g5
   python scripts/make_pair_features.py --scores aurola_scores.csv --name aurola --column p_yes
   python scripts/x4_prepare.py pairs --scores x4_g5_scores.csv
   python -c "import sys; sys.path[:0] = ['scripts', 'src']; import x4_prepare; x4_prepare.pairs('x4_aurola_scores.csv', name='aurola', column='p_yes')"
   ```

   Here `x4_g5_scores.csv` and `x4_aurola_scores.csv` are the outputs of the runs on the mixture pairs, whose `pairs_all.csv` is written by:

   ```
   python -c "import sys; sys.path[:0] = ['scripts', 'src']; import x4_prepare; x4_prepare.pairs_table().to_csv('pairs_all.csv', index=False)"
   ```

   Use `--name aurola7b` (and `name='aurola7b'`) for the 7B scores. For the evaluation pairs, add `--splits evaluation --data-root data/XACLE2027_evaluation_dataset` to `make_pair_features.py`. The `kaggle-prepare` and `kaggle-launch` actions of `x4_prepare.py` were used to run the scoring on Kaggle and depend on launch scripts that are not part of this repository.

4. Training (the result is written to `outputs/<run_name>/`, with `official.pt` and `metrics.json`):

   ```
   python scripts/train.py --config configs/system1.yaml
   python scripts/train.py --config configs/system1.yaml seed=42 run_name=p47_a2_aur_s42
   python scripts/train.py --config configs/system1.yaml protocol=logo run_name=p47_a2_aur_logo_s43
   ```

   The second command trains another seed. The third runs the leave-one-generator-out check.

5. Prediction for the evaluation set (clipped to 0–10):

   ```
   python scripts/predict.py --run outputs/p47_a2_aur_s43 --split evaluation --data-root data/XACLE2027_evaluation_dataset
   ```

## Exactness

With this code, `scripts/predict.py` reproduced the submitted evaluation predictions exactly from the stored features and trained heads of the four systems. The four heads were trained on CPU with 12 PyTorch threads (the count is stored in `outputs/<run_name>/ckpt/state.pt`). Retraining system 1 with this code and 12 threads (`OMP_NUM_THREADS=12`) on the stored features reproduced its trained head and its validation and test metrics exactly. The exact match was checked with 12 threads only. Embeddings extracted again with this code for the first 20 training pairs matched the stored embeddings of all seven encoders to within 2 × 10⁻⁶. The match scores of step 3 are computed in half precision on GPUs and can vary slightly between runs. On 300 check pairs, two runs of the Qwen2.5-Omni-7B scoring differed by at most 0.0077 in the normalized probability of "yes", while two runs of AuroLA-rerank gave identical scores. Features rebuilt from new scoring runs are therefore not guaranteed to equal the submitted ones.

## License

The official baseline, whose model wrapper is used for M2D-CLAP, is released under the MIT License by the XACLE challenge organizers. Each pre-trained model is subject to its own license.
