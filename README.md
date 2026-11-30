# HASTIKA @ ICON-2026 — Notebook Project

Hate speech detection (Task A, binary) and target category classification
(Task B, 6 classes) for Kannada-English code-mixed YouTube comments.
Ranking metric: **Macro-F1** (Accuracy reported alongside).

## Structure
```
hastika_notebooks/
├── data/                         real released files (train / validation with gold / test without gold)
├── notebooks/
│   ├── 01_data_exploration.ipynb  class balance, lengths, script mix, leakage check      (CPU)
│   ├── 02_baseline_taskA.ipynb    TF-IDF + SVM/LogReg search -> test submission zip     (CPU)
│   ├── 03_baseline_taskB.ipynb    same, for the 6-class task                            (CPU)
│   ├── 04_transformer_taskA.ipynb MuRIL / IndicBERT / XLM-R fine-tuning                  (GPU)
│   ├── 05_transformer_taskB.ipynb same, for the 6-class task                            (GPU)
│   └── 06_evaluation.ipynb        official-format scorer + leaderboard of all your runs (CPU)
├── submissions/                  outputs (created by the notebooks)
├── FORMAT.md, LICENSE_NOTE.md    official files from the released repo
└── requirements.txt
```
Run notebooks in number order. Each one is self-contained (no imports from
other files), so any single notebook can be uploaded to Colab on its own
along with the data/ folder.

## Setup on Windows (Command Prompt)
```cmd
cd D:\Workspace\hastika_notebooks
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
jupyter notebook
```
Jupyter opens in your browser; go into notebooks/ and open 01 first.
If you only want the CPU notebooks, you can skip the torch/transformers lines
in requirements.txt.

## Results already obtained (validation set, real data)
| Task | Best baseline | Macro-F1 | Accuracy |
|---|---|---|---|
| A | Linear SVM, C=0.3 | 0.796 | 0.797 |
| B | Logistic Regression, C=0.3 | 0.615 | 0.701 |
Majority-class reference: A 0.338, B 0.100 macro-F1.

The weakest class is Violence in Task B (F1 about 0.24); the transformer
notebooks use class-weighted loss to help with this.

## Submitting
Each training notebook writes `submissions/task<A|B>_<model>/` containing
`predictions.csv` and a ready zip with predictions.csv at its root. Upload
the zip to the matching task page on CodaBench. Tasks A and B have separate
leaderboards, so submit each zip to its own task.

## Transformer notebooks (04, 05) on Colab
1. Zip this whole folder, open the notebook in Colab, set Runtime → GPU.
2. Uncomment the install cell and one of the data-location options, then Run all.
