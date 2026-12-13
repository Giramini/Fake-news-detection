# Fake News Detection from Headlines: BiLSTM vs BERT

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.x-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)

Tiếng Việt: [README.vi.md](README.vi.md)

Course project (Natural Language Processing, HCMUS) by team "Truth Seekers". Binary classification of news headlines as real or fake, comparing a BiLSTM, a BiLSTM with attention, and a fine-tuned BERT, and testing each one on a dataset it has never seen. The main goal of the project was to understand how BERT works and how it compares with recurrent models

## Team

Team "Truth Seekers" (HCMUS, NLP course): Quach Vu Luan, Tran Minh Tri, Dinh Vo Cong Danh. The notebook is in `Code/` and the web app is in `Web/fake-news-web/` of this repository. Team members on GitHub:

- Tran Minh Tri: https://github.com/Giramini
- Dinh Vo Cong Danh: https://github.com/AlanTurning2005
- Quach Vu Luan: https://github.com/guowulun

Notebook with these results (Kaggle): https://www.kaggle.com/code/congdanhmaybedepzai/detect-fake-news-by-lstm-bert

## Data

| Source | Use | Size after cleaning |
|---|---|---|
| ISOT Fake News Dataset (`emineyetm/fake-news-detection-datasets`) | Train / validation / test | 44,898 |
| FakeNewsNet: GossipCop and PolitiFact | Train / validation / test | 21,724 (null and duplicate titles removed) |
| RealNews-Pro `combined_fake_news_3.csv` (`yousefzahran1/realnews-pro`) | Cross-domain evaluation only | 17,403 (from 80,771 rows, after cleaning) |

Only the headline is used, not the article body. The first two sources are merged (66,622 headlines) and split 80/10/10 with stratification and `random_state=42`. For the cross-domain set, rows with null titles, titles that appear in the training data, and titles with conflicting labels were removed.

## Method

- Preprocessing for LSTM: lowercase, remove punctuation, remove stop words, lemmatize. For BERT only lowercase and remove special characters; the WordPiece tokenizer handles the rest
- Maximum length 30 tokens (the 99th percentile of headline length is 25 words)
- BiLSTM: vocabulary 29,223, embedding 256, 2 bidirectional layers, hidden size 128, dropout 0.5, Adam with learning rate 1e-4, batch size 64
- BiLSTM + attention: the same network with an additive attention layer and a padding mask
- BERT: `bert-base-uncased` in two phases. Phase 1 trains only the classifier (2 epochs, learning rate 1e-3). Phase 2 unfreezes the last two encoder layers and the pooler (5 epochs, learning rate 2e-5). AdamW, batch size 32, gradient clipping
- Early stopping on validation loss (patience 3, delta 0.001)

## Results

Test set (6,663 headlines, same distribution as training):

| Model | Accuracy | Macro F1 | Train speed (samples/s) | Inference speed (samples/s) |
|---|---|---|---|---|
| BiLSTM | 87.81% | 0.8755 | 7,749 | 26,287 |
| BiLSTM + attention | 88.28% | 0.8790 | 7,766 | 25,674 |
| BERT | 92.17% | 0.9194 | 348 | 445 |

Cross-domain set (17,403 headlines from a different source; 56.1% of them have label 1, so always predicting label 1 would give 56.1% accuracy):

| Model | Accuracy | Macro F1 | Recall on fake news |
|---|---|---|---|
| BiLSTM | 53.26% | 0.4725 | 0.22 |
| BiLSTM + attention | 54.93% | 0.4472 | 0.14 |
| BERT | 53.39% | 0.4902 | 0.27 |

The cross-domain figures come from the notebook outputs. The report gives roughly 0.52 for the cross-domain accuracy, which may come from an earlier run

## Findings and limitations

- BERT is the most accurate in-domain (about 4 points above the BiLSTM), but it is about 60 times slower at inference and 22 times slower to train. BiLSTM with attention gives a small gain over mean pooling at almost the same speed
- The BiLSTM models overfit from epoch 3 to 4, while BERT's validation curves stay close to its training curves
- On the cross-domain set all three models are at or below the majority-class baseline and mostly predict "real". The high in-domain scores therefore do not show that the models detect fake news in general
- Possible explanations, not tested: different topics and writing style between sources, out-of-vocabulary words for the LSTM models, noisy labels in the cross-domain set. The report's description of that dataset says 0 means real, while the notebook treats 1 as real; check this against the dataset page before drawing conclusions
- Headlines only, English only, and no source or metadata features

## Web demo

A Gradio app serves the three trained models (BiLSTM, BiLSTM + attention, BERT)

- Live demo: https://huggingface.co/spaces/Giramini/Fake-news-detector (the Space may go to sleep when idle; open the link and wait for it to restart)
- Code: [`Web/fake-news-web`](Web/fake-news-web) in this repository

To run it locally on Windows (PowerShell), from the app folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open http://localhost:7860. The app expects the trained weights in an `artifacts/` folder next to `app.py` (`vocab.pkl`, `bilstm_best_model.pt`, `bilstm_attention_best_model.pt`, `saved_fake_news_bert/`). They are produced by `export_artifacts.py` at the end of the training notebook, or you can download them from the Space (run in `Web/fake-news-web`):

```powershell
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Giramini/Fake-news-detector', repo_type='space', allow_patterns=['artifacts/*'], local_dir='.')"
```

## How to run the notebook

1. Open the notebook on Kaggle and add the two datasets above as inputs.
2. Turn on internet access (the notebook downloads the FakeNewsNet CSVs and BERT weights) and select a GPU.
3. Run all cells. Model weights are saved to `saved_fake_news_*` folders and are not included here.

Libraries: pandas, NumPy, scikit-learn, PyTorch, Transformers, NLTK, seaborn, matplotlib

## Report

The full report (Vietnamese, 37 pages) covers the BERT architecture in detail: WordPiece tokenization, special tokens, pre-training with masked language modeling and next sentence prediction, self-attention, the classification head, and the AdamW optimizer. It is available on request

## References

Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL-HLT 2019. Full list in the report
