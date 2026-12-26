# GPT-2 SMS Spam Classifier

**Rohith Reddy Kankanala** · [@Rohith7075](https://github.com/Rohith7075)

My goal with this project is to explore how a model trained to predict the next word can classify an entire message. The classifier takes an SMS and returns one of two labels, **spam** or **ham** (a legitimate message).

The central experiment is to fine-tune only the last Transformer block, final layer normalization and classification head of GPT-2 Small. The earlier blocks keep their pretrained weights.

## How it works

1. **Prepare the messages.** The data pipeline removes exact duplicates from the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), balances the two classes and creates separate training, validation and test sets.
2. **Encode each SMS.** The GPT-2 tokenizer converts the message into up to 128 tokens. Shorter messages receive padding on the right to match the longest message in each batch.
3. **Classify the message.** A PyTorch implementation of GPT-2 loads [pretrained weights](https://huggingface.co/openai-community/gpt2). A linear layer maps the final real token’s representation to two scores. The higher score determines the label.
4. **Select the best checkpoint.** After each epoch, the training loop evaluates spam F1 on the validation set. It saves the best model and evaluates it on the held-out test set.

### Why use the last real token?

GPT-2 uses causal attention, so each token can see only itself and the tokens before it. The last real token can use the whole message. Selecting it by message length also keeps the prediction independent of how much padding the other messages in the batch require. [The unit tests](test_model.py) check this directly.

## Run the project

### Google Colab

Open [Run.ipynb](Run.ipynb) in [Google Colab](https://colab.research.google.com/), select a GPU runtime if available and run the first cell. Upload `model.py`, `spam.py` and `requirements.txt` together when prompted. Run the remaining cells in order and download the metrics before disconnecting.

### Windows PowerShell

Use Python 3.11 or 3.12. If you already have the project folder, open a terminal there and skip the first two commands.

```powershell
git clone https://github.com/Rohith7075/GPT-2-Spam-Classifier.git
Set-Location GPT-2-Spam-Classifier
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe spam.py smoke
```

The smoke test runs a tiny, randomly initialized model on 24 examples to check the training pipeline. To fine-tune GPT-2 and classify a new message, run the following commands in order.

```powershell
.\.venv\Scripts\python.exe spam.py train
.\.venv\Scripts\python.exe spam.py predict "Are we still meeting at six?"
```

The first training run downloads the pretrained weights. The script uses CUDA when available. If GPU memory runs low, try `train --batch-size 2`.

## Experiment settings

| Setting | Default |
| --- | --- |
| Data split | 898 training, 128 validation, 258 test messages |
| Random seed | 123 |
| Optimizer | AdamW, learning rate 0.00005, weight decay 0.1 |
| Loss | Cross-entropy |
| Training | 5 epochs, batch size 8 |
| Checkpoint | `run/classifier.safetensors` |
| Evaluation report | `run/metrics.json` |

## Evaluation

The unit tests and smoke test passed. Full GPT-2 test scores are pending.

The training report includes accuracy, spam precision, recall, F1 and error counts. I’m especially interested in **false positives** because a spam filter can hide a legitimate message. The test set contains equal numbers of spam and legitimate messages, so precision may differ in an inbox where spam is rare.

## Code and references

- [model.py](model.py) implements the Transformer blocks, pretrained weight loading and classifier.
- [spam.py](spam.py) handles dataset preparation, fine-tuning, evaluation and prediction.
- [test_model.py](test_model.py) checks padding behavior, gradient flow and metric calculations.

This project is an AI-assisted reimplementation based on [Vizuara’s GPT classification tutorial](https://youtu.be/0PpxZ3kNPWo) and Sebastian Raschka’s *Build a Large Language Model (From Scratch)*. It uses a different data split and dynamic padding. [Original lecture notebook](https://drive.google.com/file/d/1oXbv0T9t74pEXejQ3o7w9ZABGLjHmFsu/view)
