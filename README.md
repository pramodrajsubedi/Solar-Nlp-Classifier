# Space Science Abstract Classifier

SciBERT fine-tuned to classify arXiv titles and abstracts into four space-science categories: Earth Planetary, Geophysics, Solar Stellar and Space Physics. Published on the Hugging Face Hub with a model card.

**[Model](https://huggingface.co/prsubedi/solar-nlp-classifier)** · **[Notebook](notebooks/solar_nlp.ipynb)**

---

## Results

Evaluated once on a held-out test set of 219 abstracts (stratified split, seed 42). The checkpoint was selected on a separate 88-abstract validation set.

| Metric | Score |
|---|---|
| Accuracy | 0.86 |
| Macro F1 | 0.86 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Earth Planetary | 0.86 | 0.68 | 0.76 | 44 |
| Geophysics | 0.94 | 0.89 | 0.92 | 57 |
| Solar Stellar | 0.88 | 0.88 | 0.88 | 58 |
| Space Physics | 0.79 | 0.95 | 0.86 | 60 |
| Macro average | 0.87 | 0.85 | 0.86 | 219 |

![Confusion matrix](docs/confusion_matrix.png)

**Error analysis.** Earth Planetary is the weakest class: 30 of 44 correct, with 6 predicted as Solar Stellar, 6 as Space Physics and 2 as Geophysics. Space Physics is over-predicted (72 predictions for 60 true examples). Earth Planetary also lost the most records to deduplication (80 of 300, see below), which points to heavy overlap with the categories fetched before it. That link was not tested.

---

## Data

Collected from the arXiv API on 2026-10-02: the 300 most recent papers (newest first) for each category. Text is title + abstract.

| Class | arXiv category | Retrieved | Kept |
|---|---|---|---|
| Space Physics | physics.space-ph | 300 | 300 |
| Solar Stellar | astro-ph.SR | 300 | 286 |
| Earth Planetary | astro-ph.EP | 300 | 220 |
| Geophysics | physics.geo-ph | 300 | 285 |
| **Total** | | **1,200** | **1,091** |

- Labels are the category each paper was retrieved under, not hand annotation.
- Exact-text duplicates were dropped, keeping the first-fetched copy (fetch order: Space Physics, Solar Stellar, Earth Planetary, Geophysics). The cause of the 109 duplicates was not checked; papers cross-listed under several categories are the likely explanation. For such papers the label depends on fetch order, not content.
- Split (seed 42): 784 train / 88 validation / 219 test.
- Re-running the collection returns different papers because the feed moves. The exact training file is `data/solar_events.csv`.

---

## Training

| Setting | Value |
|---|---|
| Base model | allenai/scibert_scivocab_uncased |
| Epochs | 5 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Warmup steps / weight decay | 50 / 0.01 |
| Max sequence length | 512 |
| Precision / hardware | fp16, single T4 GPU (Google Colab) |
| Training time | about 4 minutes |
| Checkpoint selection | lowest validation loss (epoch 5) |

---

## Use the model

```python
from transformers import pipeline

clf = pipeline("text-classification", model="prsubedi/solar-nlp-classifier")
clf("We present a model for predicting CME arrival time from coronagraph data.",
    top_k=None, truncation=True, max_length=512)
```

---

## Repository

```
notebooks/solar_nlp.ipynb    data collection + training (Colab, T4 GPU)
data/solar_events.csv        the 1,091 texts used for training
docs/confusion_matrix.png    test-set confusion matrix
scripts/                     model card and the script that publishes it to the Hugging Face Hub
api/ + Dockerfile            FastAPI + Docker service (render.yaml for Render)
.github/workflows/ci.yml     tests and Docker build on every push
```

The `api/` service is deployed on Render with a `/health` endpoint, and `/classify` returns HTTP 501 pointing to the model page. This repo does not host inference: Hugging Face now requires a paid plan for Gradio and Docker Spaces, so the model is used from the Hub with the snippet above.

---

## Limitations

- Labels come from retrieval category, not annotation. For cross-listed papers the label depends on fetch order, so Space Physics, Solar Stellar and Earth Planetary overlap.
- The data is a snapshot of the most recent papers per category (October 2026) and skews toward current topics.
- Trained on title + abstract text; short event reports or full-text passages are out of distribution.
- 1,091 examples and a single random split, so expect a few points of variance on another split.
- Earth Planetary recall is 0.68.

---

**Pramod Raj Subedi** · [LinkedIn](https://www.linkedin.com/in/pramodrajsubedi/)
