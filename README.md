# GPT-2 SMS Spam Classifier

**Rohith Reddy Kankanala** · [@Rohith7075](https://github.com/Rohith7075) · Mathematics and Computing, BITS Pilani, Hyderabad Campus

How much of GPT-2 needs to change to identify spam? This project compares two ways to fine-tune GPT-2 Small on SMS messages. Both use the same pretrained weights, classification head initialization, split, batch order, optimizer and evaluation procedure.

| Method | Trainable layers | Trainable parameters |
| --- | --- | ---: |
| Baseline | Final Transformer block, final layer normalization and classifier | 7,090,946 |
| LoRA | Low-rank attention adapters in all 12 blocks and classifier | 1,992,194 |

**LoRA updates 71.9% fewer parameters** than the baseline. The base weights stay in memory, so this percentage describes the number of trainable parameters only.

## Low-rank adaptation

For each frozen attention projection, the model adds a parallel update `(alpha / rank) × B(A(x))`. Each block gets one adapter for the combined query, key and value projection and another for the output projection. Rank is 36 and alpha is 72. The second matrix starts at zero, so adding the adapters initially preserves the model’s predictions.

The 24 adapters contain 1,990,656 parameters. The two-class head adds 1,538. Run `python spam.py count` to verify the counts without downloading weights.

## How it works

1. **Prepare the messages.** The data pipeline removes exact duplicates from the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), balances the two classes and creates separate training, validation and test sets.
2. **Encode each SMS.** The GPT-2 tokenizer converts the message into up to 128 tokens. Shorter messages receive padding on the right to match the longest message in each batch.
3. **Classify the message.** A PyTorch implementation of GPT-2 loads [pretrained weights](https://huggingface.co/openai-community/gpt2). A linear layer maps the final real token’s representation to two scores. The higher score determines the label.
4. **Select the best checkpoint.** After each epoch, the training loop evaluates spam F1 on the validation set. It saves the best model and evaluates it on the held-out test set.

### Why use the last real token?

GPT-2 uses causal attention, so each token can see only itself and the tokens before it. The last real token can use the whole message. Selecting it by message length also keeps the prediction independent of how much padding the other messages in the batch require. [The unit tests](test_model.py) check this directly.

## Run the project

### Google Colab

Open [Run.ipynb](Run.ipynb) in [Google Colab](https://colab.research.google.com/), select a GPU runtime if available and run the first cell. The notebook includes the Python files and writes them to the Colab runtime. Run the remaining cells in order and download the metrics before disconnecting.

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

The smoke test runs a tiny, randomly initialized model on 24 examples to check the training pipeline. To fine-tune GPT-2 using both methods and classify a new message, run the following commands in order.

```powershell
.\.venv\Scripts\python.exe spam.py compare
.\.venv\Scripts\python.exe spam.py predict --method lora "Are we still meeting at six?"
```

The first training run downloads the pretrained weights. The script uses CUDA when available. If GPU memory runs low, try `compare --batch-size 2`.

## Experiment settings

| Setting | Default |
| --- | --- |
| Data split | 898 training, 128 validation, 258 test messages |
| Random seed | 123 |
| Optimizer | AdamW, learning rate 0.00005, weight decay 0.1 |
| Loss | Cross-entropy |
| Training | 5 epochs, batch size 8 |
| Checkpoint | `run/<method>/classifier.safetensors` |
| Evaluation report | `run/<method>/metrics.json` |

## Evaluation

Run `python spam.py compare` to generate `run/comparison.json` with both evaluation reports and the signed change in accuracy in percentage points. Each method selects its checkpoint independently using validation F1. No full-run test accuracy is claimed here.

To train a single model, run `python spam.py train --method lora` or `python spam.py train --method baseline`. The prediction command accepts the same method names. Repeating a run replaces its checkpoint. The smoke test uses a separate directory and tiny random models.

The training report includes accuracy, spam precision, recall, F1 and error counts. I’m especially interested in **false positives** because a spam filter can hide a legitimate message. The test set contains equal numbers of spam and legitimate messages, so precision may differ in an inbox where spam is rare.

## Code and references

- [model.py](model.py) implements the Transformer blocks, pretrained weight loading and classifier.
- [spam.py](spam.py) handles dataset preparation, fine-tuning, evaluation and prediction.
- [test_model.py](test_model.py) checks padding behavior, gradient flow and metric calculations.

This project is an AI-assisted reimplementation based on [Vizuara’s GPT classification tutorial](https://youtu.be/0PpxZ3kNPWo) and Sebastian Raschka’s *Build a Large Language Model (From Scratch)*. It uses a different data split and dynamic padding. [Original lecture notebook](https://drive.google.com/file/d/1oXbv0T9t74pEXejQ3o7w9ZABGLjHmFsu/view)
