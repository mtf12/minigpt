# miniGPT: a bilingual (Arabic + English) GPT built from scratch

**[View the training notebook and saved results](models/data_pipeline.ipynb)**

A small GPT trained from scratch on Arabic and English Wikipedia text. The project covers the whole path:
cleaning the data, balancing the two languages, training a shared BPE tokenizer, building the model, and training it.

The model was trained three times. The final run (35.4M parameters) reached a **validation loss of 3.8123**
after 7 epochs, and a **test loss of 3.8029** (perplexity 44.8) on articles it never saw.

[Evaluation](#final-evaluation-test-split-per-language) · [Architecture](#model) · [Run locally](#how-to-run) · [Tests](#tests)

The [saved notebook](models/data_pipeline.ipynb) contains the historical outputs. You can inspect them on GitHub without training. The repository includes the trained tokenizer. Model weights are separate.

## Results

| | Run 1 | Run 2 | Run 3 (final) |
|---|---|---|---|
| Layers / heads / width | 6 / 6 / 384 | 6 / 8 / 512 | 6 / 8 / 512 |
| Parameters | 23,033,856 | 35,430,400 | 35,430,400 |
| Peak learning rate / warmup | 3e-4 / 100 updates | 6e-4 / 200 updates | 6e-4 / 200 updates |
| Weight decay on biases and LayerNorm | yes | yes | no |
| Best validation loss (epoch 7) | 4.3210 | 3.8174 | **3.8123** |
| Validation perplexity | 75.26 | 45.48 | 45.26 |
| Validation accuracy (next token) | 29.07% | 34.08% | 34.15% |
| Train loss (epoch 7) | 4.4100 | 3.7993 | 3.7915 |

All runs: 7 epochs, 3,829 updates (547 per epoch), 256-token context, dropout 0.1, 32,000-token vocabulary.
Train loss is averaged over the epoch with dropout switched on, so it reads slightly higher than it would in evaluation mode.

Validation loss after each epoch:

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Run 1 | 5.56 | 4.98 | 4.82 | 4.56 | 4.42 | 4.35 | 4.32 |
| Run 2 | 4.92 | 4.26 | 4.06 | 3.95 | 3.88 | 3.84 | 3.82 |
| Run 3 | 4.91 | 4.25 | 4.05 | 3.94 | 3.87 | 3.83 | 3.81 |

Interpreting the curves

- The training and validation curves show no clear divergence over these seven epochs. This observation cannot rule out memorization.
- Validation loss fell from 3.83 to 3.81 in the final epoch of run 3. The effect of training longer was not measured.
- **Random guess is 10.4.** The loss at the first update is about 10.4 (ln 32,000), and it ends at 3.81.

## Final evaluation: test split, per language

The best model (run 3, epoch 7) on the test split, measured on Arabic and English articles separately:

| | Articles | Tokens | Loss | Accuracy | Perplexity | Bits / char |
|---|---:|---:|---:|---:|---:|---:|
| Arabic | 3,074 | 4,125,296 | 4.3084 | 29.08% | 74.32 | 1.676 |
| English | 18,434 | 4,705,072 | 3.3597 | 38.84% | 28.78 | 1.227 |
| Both | 21,508 | 8,830,368 | 3.8029 | 34.28% | 44.83 | 1.430 |

The training loop selected epoch 7 by the lowest validation loss (3.8123). Evaluating validation articles in separate language streams gives 3.8125. Splitting streams changes context boundaries. The held-out test result is 3.8029. Accuracy measures next-token prediction.

The combined loss weights each stream by its prediction targets (8,830,366 in total). Perplexity is the exponential of that loss. The evaluation script writes the breakdown to `evaluation.json`.

- **Arabic is harder than English for this model.** Its loss is 4.31 against 3.36. Perplexities of two languages cannot be compared directly, because an Arabic token covers fewer characters than an English one. Per character the gap is smaller but still there: 1.68 against 1.23 bits, about 37% more for Arabic.
  Likely reasons (not tested): Arabic Wikipedia text is more varied than Simple English Wikipedia, Arabic words carry more inflection, and Arabic has slightly fewer training tokens (47% vs 53%).

## The three runs

**Run 1: baseline (23M parameters).** Width 384, 6 heads, sized for an 8 GB laptop. It proved the data pipeline, the tokenizer and the training loop work end to end.
Result: validation loss 4.3210, perplexity 75.26.

**Run 2: bigger model (35.4M parameters).** Changes: width 384 → 512, heads 6 → 8 (so every head keeps 64 dimensions),
peak learning rate 3e-4 → 6e-4, warmup 100 → 200 updates, minimum learning rate 3e-5 → 6e-5. Layers, context, dropout and vocabulary stayed the same.
Result: validation loss 4.3210 → **3.8174** (−0.50), perplexity 75 → 45, accuracy 29.1% → 34.1%.
Training took about 3 hours on Kaggle (≈ 26 min 50 s per epoch, ≈ 2.95 s per update).
Size and learning rate were changed together, so this run cannot say how much of the gain came from each.

A problem came up when moving to this run: the notebook requests automatic resume, and it tried to load the
old 384-wide checkpoint into the new 512-wide model, which fails with a size mismatch. The old checkpoints were deleted and the model was trained from scratch.

**Run 3: final run.** Same model and data as run 2, with these changes:

- Weight decay is no longer applied to biases and LayerNorm weights (0.12% of the parameters). It stays on matrices and embeddings. This is the usual practice for GPT models.
- Every checkpoint now stores the model's shape (layers, heads, width, context, dropout). A checkpoint is rebuilt from its own shape, and resuming with a different shape stops with a clear message instead of a size mismatch.
- Generation uses a repetition penalty (1.15 over the last 64 tokens), a ban on repeating the same 3 tokens, and top-p 0.9. This changes the generated text only, not the loss.

Result: validation loss 3.8174 → **3.8123**. That difference is very small and each setting was run once, so it should be read as "no worse", not as a proven gain from the weight-decay change.

## Generated text (run 3, best model)

Prompts continued by the best checkpoint (epoch 7, validation loss 3.8123):

- `القاهرة هي` → "القاهرة هي عاصمة جمهورية مصر العربية. ..." then continues with an area and a population (≈ 20 million), but also places Cairo "northwest of Jeddah".
- `تعتبر اللغة العربية` → a fluent paragraph about Arabic as an official and national language.
- `The Nile is` → "The Nile is a 2010 biographical drama movie. It stars ..."
- `In the year 1900,` → grammatical English about a fire in Berlin, with invented details.

The text is fluent and grammatical in both languages and keeps the encyclopedia style, but the facts are unreliable. This is expected at 35M parameters:
the model learned the language and the style, not verified knowledge. In these four samples no repeated-word loops appear (judged by eye, not measured).

## What was built

### Data

Both languages come from [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), dump of November 2023:

| Language | Config | Articles used |
|---|---|---|
| Arabic | `20231101.ar` | The first 35,952 of 1,219,201 articles, in dataset order |
| English | `20231101.simple` (Simple English Wikipedia) | All 241,787 articles |

Only `id`, `title` and `text` are kept. The text is licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and the [GFDL](https://www.gnu.org/licenses/fdl-1.3.html).

| | Arabic | English |
|---|---|---|
| Raw articles | 35,952 | 241,787 |
| After cleaning | 30,733 (85.5%) | 184,332 (76.2%) |
| Estimated tokens after balancing | ~47.0M | ~46.3M |
| Train / val / test | 24,586 / 3,073 / 3,074 | 147,465 / 18,433 / 18,434 |

- **Cleaning** removes wiki markup, citations, reference sections, tables, lists, date lists and empty headings, and drops articles under 150 characters and exact duplicates. Arabic text is kept as it is (tashkeel, `ة` / `ه`, hamza forms); only invisible characters and stretching tatweel are removed.
- **A cleaning bug was found and fixed.** Headings like "أحداث" (Events) were treated as the end of an article, which deleted most of the text in about 18% of Arabic articles (measured on a 20k sample). Only real end sections (references, external links) are cut now, 1,282 Arabic articles were recovered, and regression tests cover it.
- **Balancing is by tokens, not articles.** Arabic articles are ~5x longer than English ones (5,048 vs 1,005 characters on average). An equal number of articles would have made Arabic ~86% of the tokens. Balancing by estimated tokens removes random English articles until both languages are within 2%.
- **The estimate was slightly off.** It assumed 3.3 characters per Arabic token, but the trained tokenizer measures 3.76. On the validation split the real mix is 47.4% Arabic / 52.6% English, not exactly 50 / 50.
- **Splits** are 80 / 10 / 10 per language, made by article, so no article appears in two splits. Arabic and English are mixed in every split.

### Tokenizer

Byte-level BPE with 32,000 tokens, trained on the train split with every article as `title\n\ntext`.
Because text is split into UTF-8 bytes first, no character is ever unknown. New text goes through the same `normalize()` as the training data before it is encoded.

The vocabulary size was chosen by measuring it. Tokens needed for the validation split:

| Vocabulary | 16k | 24k | 32k | 48k |
|---|---|---|---|---|
| Arabic validation tokens | 4,753,922 | 4,441,681 | **4,250,589** | 4,027,431 |
| English validation tokens | 5,142,548 | 4,871,789 | **4,713,475** | 4,523,325 |

From 16k to 32k, Arabic needs 10.6% fewer tokens and English 8.3% fewer. Going to 48k saves only 5.3% and 4.0% more, but makes the embedding layer 50% bigger, so 32k was kept.
Of the 32,000 tokens, 15,867 are Arabic and 15,023 English. An Arabic token covers 3.76 characters on average and an English one 3.98.

### Model

Decoder-only GPT with pre-norm blocks (normalization before attention and before the MLP), causal attention, learned position embeddings and tied input / output token weights.

| Setting | Run 1 | Runs 2 and 3 |
|---|---|---|
| Layers | 6 | 6 |
| Heads | 6 | 8 |
| Width (d_model) | 384 | 512 |
| Context | 256 tokens | 256 tokens |
| Dropout | 0.1 | 0.1 |
| Total parameters | 23,033,856 | 35,430,400 |
| Non-embedding parameters | 10,647,552 | 18,915,328 |
| Embedding parameters | 12,386,304 | 16,515,072 |

The token embedding is shared with the output layer, which saves one 32,000 × width matrix.

### Training

- Every epoch shuffles all 256-token windows of the train split and visits each once. The test split is never read during training.
- One update is 512 windows (~131k tokens), summed from 32 micro-batches of 16. 7 epochs show the model ~500M tokens (~14 per parameter) from a training stream of 71.6M tokens.
- AdamW (β = 0.9 / 0.95), peak learning rate 6e-4, linear warmup over 200 updates, then cosine down to 6e-5. Gradient clipping at 1.0. Float16 mixed precision on CUDA.
- Validation loss, accuracy and perplexity are measured after every epoch, and the best epoch is kept as `best_model.pt`.
- The last checkpoint (weights, optimizer, position inside the epoch) is saved every 15 minutes and after every epoch, through a temporary file so a dropped session never leaves a broken one. The training loop resumes at the next update. A small CPU test checks the resulting weights. GPU RNG state is not saved, so exact GPU replay is not guaranteed.
- `history.json` keeps the loss of every update across sessions. The run's `tokenizer.json` is saved next to the checkpoints, and a checkpoint refuses to be used with any other tokenizer.
- The trained weights are not in this repository: the weights alone are ~142 MB in float32, and every checkpoint is ~425 MB because it also holds the optimizer state. Both are over GitHub's 100 MB file limit. Run the training to reproduce them.

## Limitations

- 35M parameters, a 256-token context and ~72M training tokens per epoch: the model writes fluent text but invents facts.
- The Arabic data is the first rows of the dataset, not a random sample; about 97% of Arabic Wikipedia is unused.
- The two sources differ in style: Simple English Wikipedia uses short, easy sentences, while Arabic Wikipedia is written for a general adult audience.
- Each configuration was trained once, so small differences between runs (like 3.8174 vs 3.8123) are not conclusive.

## How to run

### Quick check on CPU

Run these commands from the repository root with Python 3.11 on macOS or Linux. Tests use small fixtures and the bundled tokenizer. They do not need Git LFS downloads, the notebook, a GPU or a trained checkpoint.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest -q models/*/tests
```

### Reproduce the pipeline in a separate working copy

For a fresh training run, install Git LFS and run `git lfs pull` in the clone. Check that the two Parquet files contain data before preprocessing. Retraining the tokenizer replaces the bundled file. A new training run can replace saved checkpoints. Keep previous runs and their matching tokenizers in a separate directory.

```bash
# data preparation: everything, with the reports
python models/preprocessing/run_preprocessing.py

# train the shared tokenizer and measure it on validation articles
python models/tokenizer/run_tokenizer.py

# GPT model: check a randomly initialized model on validation examples
python models/gpt/run_gpt.py

# training: cache train / validation tokens, then train and save checkpoints
python models/training/run_training.py

# final evaluation of the best model, per language
(cd models/training && python -c "import evaluate_model; evaluate_model.run_evaluation()")
```

Optional flags for separate experiments: `--skip-reports` for preprocessing, `--benchmark` for vocabulary comparisons, and `--epochs 1` for a shorter training run. To continue a compatible run, use `python models/training/run_training.py --resume` with the original schedule and matching tokenizer. Without a last checkpoint this starts a new run.

### Notebook paths

The local setup searches the current directory and its parents for `models/data_pipeline.ipynb`. Start the kernel inside the repository. Paths printed in saved outputs describe the original machines and are retained for the historical record. For Colab, use the commented Drive setup instead of the local setup and adjust the Drive folder. Review paths and checkpoint locations before starting a new experiment.

### What is not in this repository

These generated directories are excluded from Git. Sizes are approximate for the recorded run.

| Folder | Made by | Size here |
|---|---|---|
| `datasets/cleaned/` | cells 2–3 (cleaning), then cell 5 (balancing) | ~170 MB |
| `datasets/splits/` | cell 6 (splitting) | ~185 MB |
| `token_caches/` | cell 11 (training), before the first update | ~160 MB |
| `models/training/artifacts/` | cells 11 and 14: checkpoints, `history.json`, `evaluation.json`, the run's `tokenizer.json` | ~850 MB |

What is in the repository: the code, the notebook with the outputs of the final run, the trained tokenizer
(`models/tokenizer/artifacts/tokenizer.json`, cell 7 rebuilds the same one), and the raw data.
The raw data lives in `datasets/raw/ar.parquet` and `datasets/raw/en.parquet`, is stored with Git LFS (run `git lfs install` before cloning) and is never modified.

For the CLI, `MINIGPT_ARTIFACTS_DIR` defaults to `models/training/artifacts/` and holds the token caches. Checkpoints default to the same location unless `MINIGPT_CHECKPOINTS_DIR` is set separately. The notebook sets both explicitly.

**On Google Colab:** upload the project folder to Google Drive as `My Drive/minigpt` (`datasets/raw/` must be there). Open `models/data_pipeline.ipynb`
with a GPU runtime, configure the Colab setup as described above and use a dedicated experiment directory. Checkpoints and token caches are saved on Drive,
so if the session drops, run the setup cell and the training cell again and training continues from the last checkpoint.

To generate text locally, put `best_model.pt` and its `tokenizer.json` in `models/training/artifacts/` and run cell 13
(`training_report.generate_samples`). It builds the model from the shape stored in the checkpoint and reads the tokenizer saved next to it.

## Stages

| # | Stage | File | What it does |
|---|---|---|---|
| 1 | Exploration | [data_exploration.py](models/preprocessing/data_exploration.py) | Size, lengths, leftover problems, a sample article, token estimate (read only) |
| 2 | Light cleaning | [light_cleaning.py](models/preprocessing/light_cleaning.py) | Normalization (NFC, invisible characters, stretching tatweel) and basic cleaning (wiki markup, citations, reference sections). Never removes whole sections |
| 3 | Heavy cleaning | [heavy_cleaning.py](models/preprocessing/heavy_cleaning.py) | Structural cleaning: tables, lists, date lists (events / births / deaths), empty headings |
| 2–3 | Run the cleaning | [clean_dataset.py](models/preprocessing/clean_dataset.py) | Runs light then heavy cleaning on the whole dataset; drops articles under 150 characters after each step and exact duplicates; writes `datasets/cleaned/` |
| 4 | Quality report | [quality_report.py](models/preprocessing/quality_report.py) | Raw vs. cleaned: what was removed and why, leftover problems, before / after examples |
| 5 | Balancing | [balance_languages.py](models/preprocessing/balance_languages.py) | If one language has more than 2% more tokens, random articles are removed from it |
| 6 | Splitting | [split_data.py](models/preprocessing/split_data.py) | 80 / 10 / 10 per language, Arabic and English mixed in every split, written to `datasets/splits/` |
| 7 | Tokenizer training | [train_tokenizer.py](models/tokenizer/train_tokenizer.py) | Byte-level BPE with 32,000 tokens on the train split. Saves `models/tokenizer/artifacts/tokenizer.json` |
| 8 | Tokenizer evaluation | [evaluate_tokenizer.py](models/tokenizer/evaluate_tokenizer.py) | Tokens per character for each language on the validation split; optional vocabulary-size comparison saved to `artifacts/vocab_benchmark.json` |
| 9 | Encode / decode | [encode_text.py](models/tokenizer/encode_text.py) | Encodes new text after the same `normalize()` as the training data and decodes it back |
| 10 | GPT model | [gpt_model.py](models/gpt/gpt_model.py) | Decoder-only pre-norm GPT with causal attention, tied token embeddings, and generation with temperature, top-k, top-p, repetition penalty and no-repeat 3-grams |
| 11 | GPT training | [train_model.py](models/training/train_model.py) | Caches token ids, visits every train window once per epoch, AdamW with warmup and cosine learning rate (no weight decay on biases / LayerNorm), validation after every epoch, checkpoints and `history.json` |
| 12 | Loss curves | [training_report.py](models/training/training_report.py) | Train loss of every update and validation loss of every epoch, drawn from `history.json` |
| 13 | Samples | [training_report.py](models/training/training_report.py) | Loads the best model (lowest validation loss) and continues Arabic and English prompts |
| 14 | Final evaluation | [evaluate_model.py](models/training/evaluate_model.py) | Loss, accuracy, perplexity and bits per character of the best model on the validation and test splits, for Arabic and English separately; saves `evaluation.json` |

Settings: [config.py](models/preprocessing/config.py) (data), [tokenizer_config.py](models/tokenizer/tokenizer_config.py) (tokenizer),
[gpt_config.py](models/gpt/gpt_config.py) (model and generation), [training_config.py](models/training/training_config.py) (training).
Every encoded article starts with `<|bos|>` and ends with `<|eos|>`; `<|pad|>` is only for batching.

## Tests

[GitHub Actions](.github/workflows/ci.yml) runs the Python tests on CPU. The suite includes a check of target-weighted bilingual metrics in [test_evaluation.py](models/training/tests/test_evaluation.py).

```bash
python models/preprocessing/tests/test_cleaning.py           # 12 cleaning cases (6 Arabic, 6 English), printed before / after
python models/preprocessing/tests/test_balance_and_split.py  # balancing and splitting on small fake data
python models/tokenizer/tests/test_tokenizer.py              # round trip, normalization of new text, special tokens
python models/gpt/tests/test_gpt.py                          # shapes, loss, causality, padding, tying and CPU overfit
python models/training/tests/test_training.py                # token cache, windows, accumulation, weight-decay groups, learning rate, CPU resume, saved model shape, history
```

Use the quick check above to include the combined-metrics regression test.
