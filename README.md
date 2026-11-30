# Team-KLEIT at HASTIKA@ICON-2026

Code and configuration for the shared-task paper
**"Team-KLEIT at HASTIKA@ICON-2026: Class-Weighted MuRIL for Hate Speech and Target Category Classification in Kannada-English Code-Mixed Text"**
(Shanta Kallur, Basavaraj S. Anami, Puneeth Thotad).

The repository compares a class-balanced TF-IDF baseline with MuRIL-Base and MuRIL-Large fine-tuned with a
class-weighted, label-smoothed cross-entropy loss, on both HASTIKA sub-tasks:

- **Task A**: binary classification (*Hate* / *Non-Hate*).
- **Task B**: six-way target category of hate comments (*Gender*, *Political*, *Religion*, *Geo-political*, *Violence*, *Others*).

## Layout

| Notebook | Purpose |
|---|---|
| `notebooks/02_baseline_taskA.ipynb` | TF-IDF (word 1–2-grams + `char_wb`) with LR / linear SVM, Task A |
| `notebooks/03_baseline_taskB.ipynb` | Same baseline, Task B |
| `notebooks/04_transformer_taskA.ipynb` | MuRIL-Base fine-tuning, Task A |
| `notebooks/04_transformer_taskA-large.ipynb` | MuRIL-Large fine-tuning, Task A |
| `notebooks/05_transformer_taskB.ipynb` | MuRIL-Base fine-tuning, Task B |
| `notebooks/05_transformer_taskB-large.ipynb` | MuRIL-Large fine-tuning, Task B |

## Data

The HASTIKA data belongs to the shared-task organizers and is **not** included. Obtain it from the task
organizers (dataset: Kavatagi and Rachh, 2025, cited below) and place the files in `data/`:

```
data/binary_train.csv                 data/multiclass_train.csv
data/hastika_binary_validation.csv    data/hastika_multiclass_validation.csv
data/hastika_binary_test.csv          data/hastika_multiclass_test.csv
```

Notebooks read `../data` and write predictions to `../submissions`, so run them from `notebooks/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd notebooks && jupyter notebook
```

Run the notebooks top to bottom. The model notebooks download `google/muril-base-cased` or
`google/muril-large-cased` from the Hugging Face Hub.

## Configuration of the reported runs

| Setting | Task A | Task B |
|---|---|---|
| Max sequence length | 128 | 128 |
| Batch size | 64 | 64 |
| Learning rate | 2e-5 | 5e-5 |
| Epoch ceiling | 10 | 15 |
| Weight decay / warm-up | 0.01 / 10 % linear | 0.01 / 10 % linear |
| Label smoothing | 0.1 | 0.1 |
| Early stopping | patience 3 on validation macro-F1 | same |
| Seed | 42 | 42 |
| Precision | fp16 when CUDA is available | same |

Class weights are inverse class frequency computed on the training set. The baseline selects the linear SVM
(C = 0.3) for Task A and logistic regression (C = 0.7) for Task B.

Hardware and libraries for the reported runs: one NVIDIA RTX A5500, Python 3.10, PyTorch 2.14.1 (CUDA 13.0),
`transformers` 5.18.0. The scikit-learn version was not recorded.

## Reproducibility notes

- The notebooks call `set_seed(42)` and pass `seed=42` to `TrainingArguments`. They do **not** enable
  deterministic algorithms, and training uses fp16, so repeated runs with the same seed can give different
  scores, especially on Task B (see Appendix B of the paper). Expect run-to-run differences.
- The five-seed repetition reported in the paper changes only the seed value (13, 21, 42, 87, 123); a
  separate script for it is not included in this repository.
- Checkpoints and the original per-epoch logs are not included.

## Citation

If you use the dataset, please cite:

> Kavatagi, S., Rachh, R. HASTIKA: hate speech and target identification in Kannada-English code-mixed text.
> *Language Resources and Evaluation*, 59, 2811–2856 (2025). https://doi.org/10.1007/s10579-025-09836-1

Paper citation details will be added once the proceedings are published.

## License

The code is released under the MIT License (see `LICENSE`). The license does not cover the HASTIKA dataset, which is
not included and remains subject to the organizers' and dataset authors' terms.
