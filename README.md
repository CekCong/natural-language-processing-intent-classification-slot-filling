# Joint Intent Classification and Slot Filling on MASSIVE

**Built with PyTorch**

SC4002 Natural Language Processing group project by **Group 73**. This project trains a joint natural language understanding (NLU) system that, for each English assistant utterance, predicts:

1. one of 60 intent labels; and
2. all exact `[slot type: slot span]` pairs from 55 slot types.

The work compares an independently developed BiLSTM baseline with an AI-assisted system that adds pretrained word vectors, character features, self-attention, constrained CRF decoding, and a four-model ensemble.

## Results

Results use the official MASSIVE 1.0 `en-US` splits. Intent accuracy and exact-span slot micro-F1 are percentages.

| System           | Split      | Parameters | Trainable parameters | Intent accuracy | Slot micro-F1 |
| ---------------- | ---------- | ---------: | -------------------: | --------------: | ------------: |
| Stage 1 BiLSTM   | Validation |    809,867 |              809,867 |           85.34 |         71.93 |
| Stage 1 BiLSTM   | Test       |    809,867 |              809,867 |           84.30 |         69.20 |
| Stage 2 ensemble | Validation | 14,005,836 |           12,414,636 |           88.10 |         83.48 |
| Stage 2 ensemble | Test       | 14,005,836 |           12,414,636 |           87.53 |         81.51 |

Compared with Stage 1, the final system improves test intent accuracy by **3.23 points** and test slot micro-F1 by **12.31 points**.

## Model overview

### Stage 1: baseline

- Whitespace tokenization with BIO slot labels
- 100-dimensional trainable word embeddings
- Single-layer bidirectional LSTM with 128 hidden units per direction
- Linear intent and token-level slot classifiers
- Joint intent cross-entropy and slot cross-entropy loss
- Adam, word dropout, weight decay, gradient clipping, learning-rate scheduling, and early stopping

The selected checkpoint is epoch 31 from a 39-epoch run.

### Stage 2: AI-enhanced system

- Frozen 300-dimensional `glove-wiki-gigaword-300` embeddings
- Character CNNs with kernel sizes 2, 3, and 4
- Two-layer bidirectional LSTM with 192 hidden units per direction
- Four-head self-attention
- Attention and max pooling for intent classification
- Intent-aware slot emissions
- Linear-chain CRF with BIO transition constraints
- AdamW, label smoothing, checkpoint weight averaging, and early stopping
- Ensemble of four models trained with seeds 42-45

The ensemble averages intent probabilities and CRF scores before constrained Viterbi decoding. Its total size remains below the assignment's 20-million-parameter limit.

## Dataset

The project uses the original [MASSIVE 1.0](https://github.com/alexa/massive) English (`en-US`) data without re-splitting, augmentation, or removal of examples.

| Partition | Purpose                                 | Examples |
| --------- | --------------------------------------- | -------: |
| `train`   | Training and vocabulary construction    |   11,514 |
| `dev`     | Validation, tuning, and model selection |    2,033 |
| `test`    | Final evaluation                        |    2,974 |

Download the official archive from:

```text
https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz
```

The archive and extracted dataset are intentionally not committed to this repository.

## Repository contents

| File                                                                     | Description                                                                                                   |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| [`main.ipynb`](main.ipynb)                                               | Complete preprocessing, training, validation, testing, error analysis, and inference workflow for both stages |
| [`requirements.txt`](requirements.txt)                                   | Python packages required to run the notebook                                                                  |
| [`report.pdf`](report.pdf)                                               | Project report, results, error analysis, and model diagrams                                                   |
| [`Group Assignment Instruction.pdf`](<Group Assignment Instruction.pdf>) | Original assignment specification                                                                             |

## Requirements

- Python 3
- PyTorch
- NumPy
- Matplotlib
- Jupyter Notebook or Google Colab
- An internet connection for the first GloVe download
- A CUDA-capable GPU is strongly recommended for the full Stage 2 sweep and ensemble training

## Running the notebook

The notebook is designed primarily for Google Colab.

1. Download `amazon-massive-dataset-1.0.tar.gz` from the official URL above.
2. Upload the archive to `/content/` in Colab.
3. Open [`main.ipynb`](main.ipynb) and select a GPU runtime.
4. Run all cells in order.

The first data cell extracts the archive to `/content/1.0/data/en-US.jsonl`. For a local run, extract the archive and place `en-US.jsonl` at either of these paths relative to the notebook:

```text
1.0/data/en-US.jsonl
en-US.jsonl
```

Install the Python dependencies if they are not already available:

```bash
python -m pip install -r requirements.txt
```

Stage 2 automatically downloads the approximately 380 MB compressed GloVe file as `glove-wiki-gigaword-300.gz` when it is not already present.

## Generated artifacts

Running the notebook creates `reference_runs/`, containing items such as:

- best and weight-averaged checkpoints;
- epoch-level CSV and JSON training histories;
- learning-curve images;
- validation and test metric files;
- validation predictions and error-analysis data; and
- the final Stage 2 ensemble checkpoint.

## Evaluation and reproducibility

- Random seeds are fixed, with seed 42 used for the baseline and seeds 42-45 used for the final ensemble.
- Vocabulary and label mappings are built from the training split only.
- The dataset split counts, record IDs, annotation alignment, and a SHA-256 dataset fingerprint are checked before training.
- Both stages use the same scoring functions.
- Intent accuracy is the percentage of utterances with the correct intent.
- Slot micro-F1 pools true positives, false positives, and false negatives across utterances; a slot is correct only when both its type and exact surface span match.
- Checkpoints are selected using the mean of validation intent accuracy and validation slot micro-F1. Test data is used only after the selected model is frozen.

## Example inference

After the relevant model cells have run, the notebook exposes:

```python
s2_predict_utterance("wake me up at five am this week")
```

It returns a dictionary containing the predicted intent and extracted slot spans:

```python
{
    "intent": "alarm_set",
    "slots": [("time", "five am"), ("date", "this week")],
}
```

The exact output depends on the trained checkpoint.
