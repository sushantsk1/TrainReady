# TrainReady — Beginner's Guide & Helper

Welcome! If you are new to TrainReady, this document explains **what it is**, **why you need it**, and **how to use it** in plain, simple English.

---

## 1. What is TrainReady? (In 30 Seconds)

Before you fine-tune an AI model (like Llama, Mistral, Qwen, or SmolLM) on a custom dataset, you usually spend significant time and GPU computing power. If your dataset has:
- Broken JSON rows or empty responses
- Duplicate conversations
- Evaluation answers accidentally leaked into training data
- Answers getting completely cut off because your sequence length is too short

...your training will fail, produce gibberish, or waste money.

**TrainReady is a dataset preflight tool.** Just like a pilot checks the plane before takeoff, TrainReady inspects your dataset on your local laptop/CPU in seconds to ensure it is healthy, valid, and ready for fine-tuning.

> **Key Rule:** TrainReady **never** trains a model, **never** requires an expensive GPU, and **never** sends your private data to the cloud.

---

## 2. What Does It Actually Do?

TrainReady answers 5 critical questions for you:

1. **Is the data formatted properly?**  
   Checks whether conversations follow standard conversational roles (`system`, `user`, `assistant`), non-empty content, valid JSON, and accepted schemas.
2. **Are there duplicates or data leaks?**  
   Detects exact duplicate rows, repeated questions with conflicting answers, and whether your test/evaluation data accidentally leaked into your training set.
3. **How many tokens will my chosen model produce?**  
   Simulates your model's exact chat template (e.g. `<|im_start|>user...`) so you know the real token counts.
4. **Is the model's answer being cut off?**  
   Under a chosen max length (e.g. `512` vs `2048`), it calculates how many actual assistant answer tokens survive vs. get chopped off.
5. **Can I fix it automatically?**  
   Provides a `clean` command that removes broken rows and duplicates into a brand new file without touching your original file.

---

## 3. Does it have a UI?

**Yes!** While you run it from the terminal (Command Prompt or PowerShell), every audit creates a visual, offline **`report.html`** file. 

You can double-click `report.html` to open it in Chrome, Edge, or Firefox. It gives you a clean visual dashboard with status badges, split statistics, issue summaries, and token retention charts—completely offline with no internet required.

---

## 4. Supported Data Formats

TrainReady accepts local `.jsonl`, `.json` arrays, `.csv`, and `.parquet` files in any of these 3 common formats:

### Format A: Conversational `messages` (Recommended)
```json
{"messages": [{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi there!"}]}
```

### Format B: `instruction` + `output`
```json
{"instruction": "Translate to French", "input": "Good morning", "output": "Bonjour"}
```

### Format C: `prompt` + `completion`
```json
{"prompt": "What is 2 + 2?", "completion": "4"}
```

---

## 5. How to Use It (Step-by-Step)

### Step 0: Activate the Environment (Windows PowerShell)
Open your terminal in the `TrainReady` directory and run:
```powershell
.venv\Scripts\Activate.ps1
```
*(You will see `(trainready)` appear at the start of your terminal line).*

---

### Step 1: Run a Basic Dataset Audit
Inspect your training file (and optional evaluation file) for errors and duplicates:

```powershell
trainready audit train.jsonl --eval eval.jsonl --out-dir reports/my_audit
```
* **View the Visual UI:** Open `reports/my_audit/report.html` in your browser.

---

### Step 2: Test with a Specific Tokenizer & Length
See how many tokens a specific model generates and whether answers get truncated:

```powershell
trainready audit train.jsonl --eval eval.jsonl --model HuggingFaceTB/SmolLM2-135M-Instruct --max-length 512 --max-length 2048 --loss-mode assistant --allow-download --out-dir reports/model_audit
```
* Open `reports/model_audit/report.html` to see the comparison table between length 512 and 2048.

---

### Step 3: Inspect a Specific Conversation Row
Look inside any individual row to see exact token counts and role formatting:

```powershell
trainready inspect train.jsonl --row 1 --model HuggingFaceTB/SmolLM2-135M-Instruct --max-length 512 --loss-mode assistant --show-text
```

---

### Step 4: Safely Clean Your Dataset
If TrainReady found invalid rows or duplicate questions, clean them with one command:

```powershell
trainready clean train.jsonl --eval eval.jsonl --drop-invalid --dedupe-exact --out-dir reports/cleaned_data
```

This creates a new folder `reports/cleaned_data/` containing:
* `cleaned.jsonl` — Your clean dataset, ready for fine-tuning!
* `manifest.json` — A summary of how many rows were kept or dropped.
* `row_map.jsonl` — Exact row-by-row mapping showing which rows were kept or dropped and why.
* `before.json` & `after.html` — Pre- and post-cleaning audit reports showing that the dataset is now `ready`.
* **Note:** Your original `train.jsonl` file is **never modified or overwritten**.

---

## 6. How to Understand the Statuses & Issues

### The 4 Overall Status Badges:
* 🟢 **`ready`**: All checks passed! The dataset is clean and ready for training.
* 🟡 **`review`**: Only minor warnings (e.g. duplicate rows or repeated prompts). Good to review, but not fatal.
* 🔵 **`incomplete`**: Some requested checks could not finish (e.g. a model's chat template was unavailable).
* 🔴 **`not_ready`**: Blocking errors found (e.g. broken JSON, missing answers, or train/eval data leakage). Fix before training!

### Common Issue Codes Explained:
| Code | Severity | What It Means in Plain English |
|---|---|---|
| `INVALID_RECORD` | 🔴 ERROR | A row is missing a required field (like `content` or `assistant`), or has bad formatting. |
| `EXACT_SPLIT_LEAKAGE` | 🔴 ERROR | An exact row in your evaluation/test set is also in your training set. |
| `EXACT_DUPLICATE` | 🟡 WARNING | The exact same conversation appears more than once in training data. |
| `REPEATED_PROMPT` | 🔵 INFO | The user asked the exact same prompt twice, but the assistant gave two different answers. |
| `SEQUENCE_TRUNCATED` | 🟡 WARNING | The conversation is longer than your `--max-length`, so part of it had to be clipped. |
| `TARGET_TRUNCATED` | 🟡 WARNING | Some of the assistant's answer was cut off because of sequence length limits. |
| `ASSISTANT_MASK_UNAVAILABLE` | 🟡 WARNING | The model's chat template doesn't explicitly mark assistant tokens (you can use `--loss-mode all` instead). |

---

## 7. Quick Cheat Sheet

```powershell
# 1. Dataset audit only (fastest, ~3-5 seconds)
trainready audit train.jsonl --eval eval.jsonl --out-dir reports/basic

# 2. Check for near-duplicates using lexical similarity
trainready audit train.jsonl --eval eval.jsonl --near --near-threshold 0.85 --out-dir reports/near

# 3. Model token & truncation comparison
trainready audit train.jsonl --model ./my_tokenizer --max-length 512 --max-length 2048 --out-dir reports/model

# 4. View a single row with decoded text
trainready inspect train.jsonl --row 1 --model ./my_tokenizer --max-length 512 --show-text

# 5. Fix errors and remove duplicates
trainready clean train.jsonl --drop-invalid --dedupe-exact --out-dir reports/cleaned
```
