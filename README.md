# GPT-2 SMS Spam Classifier

Classify an SMS as **ham** (legitimate) or **spam**. This is a tutorial-based PyTorch reimplementation of [Vizuara’s classification lesson](https://youtu.be/0PpxZ3kNPWo), which follows Sebastian Raschka’s *Build a Large Language Model (From Scratch)*. [Original lecture notebook](https://drive.google.com/file/d/1oXbv0T9t74pEXejQ3o7w9ZABGLjHmFsu/view). This repository contains a separate implementation with AI-assisted code and documentation.

## Run in Google Colab

Open [Colab](https://colab.research.google.com/), upload **Run.ipynb** and select a GPU runtime if available. The first cell asks you to upload **model.py**, **spam.py** and **requirements.txt** together. Run the cells in order. Download the results before the runtime disconnects.

## Run on Windows

Use Python 3.11 or 3.12. Open PowerShell inside the extracted project folder. The first run requires internet access. Allow several GB for dependencies, GPT-2 weights and a checkpoint.

~~~powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe spam.py smoke
.\.venv\Scripts\python.exe spam.py train
.\.venv\Scripts\python.exe spam.py predict "Are we still meeting at six?"
~~~

On Linux or macOS, use python3 to create the environment and .venv/bin/python for the remaining commands. CUDA is selected automatically when available. CPU training can be slow. Try --batch-size 2 after train if GPU memory is limited.

## What runs

1. **Data.** Download the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Almeida and Hidalgo. Remove exact duplicate texts, undersample the majority class and split each class about 70/10/20 with seed 123. Use the prepare command to check sizes.
2. **Model.** model.py implements embeddings, causal multi-head attention, residual connections and feed-forward layers. Load [GPT-2 small](https://huggingface.co/openai-community/gpt2) from safetensors. Tokenize with tiktoken, truncate to 128 tokens and classify the last non-padding token.
3. **Training.** Update the last Transformer block, final layer normalization and two-class head for five epochs using AdamW and cross-entropy. The earlier blocks stay frozen. The smoke command uses a tiny random model on 24 examples in a separate directory.
4. **Evaluation.** Choose the checkpoint with the best validation spam F1 and evaluate it on the held-out test set. Inspect run/metrics.json for accuracy, precision, recall, F1, error counts and trainable parameters. A balanced test set may differ substantially from a real inbox.

## Following the video

| Video section | Code |
| --- | --- |
| [05:51 – Predicting labels](https://youtu.be/0PpxZ3kNPWo?t=351) | SMSModel.forward and predict branch |
| [09:34 – Accuracy](https://youtu.be/0PpxZ3kNPWo?t=574) | evaluate and metrics |
| [15:23 – Cross-entropy](https://youtu.be/0PpxZ3kNPWo?t=923) | train |
| [24:04 – Fine-tuning](https://youtu.be/0PpxZ3kNPWo?t=1444) | train and optimizer step |
| [33:35 – Results](https://youtu.be/0PpxZ3kNPWo?t=2015) | run/metrics.json |
| [38:36 – New messages](https://youtu.be/0PpxZ3kNPWo?t=2316) | predict command |

The lecture uses fixed padding and a different data split. Its results do not transfer to this implementation. No LoRA experiment or benchmark score is claimed here.

## Repository contents

Commit source files, tests, the notebook and documentation. Keep cache/, run/, smoke-run/ and .venv/ local. To share your results, copy the full training report to results.json alongside the README and record the settings used. Repeated training overwrites the local checkpoint and report.
