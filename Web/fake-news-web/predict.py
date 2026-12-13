import re
import json
import pickle
import torch
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from transformers import BertTokenizer, BertForSequenceClassification

from models import BiLSTMClassifier, BiLSTMAttentionClassifier

# ─── Tải tài nguyên NLTK một lần ────────────────────────────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)
nltk.download("omw-1.4",   quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

# ─── Hằng số kiến trúc LSTM ──────────────────────────────────────────────────
EMBEDDING_DIM = 256
HIDDEN_DIM    = 128
OUTPUT_DIM    = 1
NUM_LAYERS    = 2
DROPOUT_RATE  = 0.5
MAX_LEN       = 30          # khớp với lúc training

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═════════════════════════════════════════════════════════════════════════════
# TIỀN XỬ LÝ
# ═════════════════════════════════════════════════════════════════════════════

def clean_text_base(text: str) -> str:
    """Làm sạch văn bản cơ bản – dùng chung cho LSTM & BERT."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_for_lstm(text: str) -> list[str]:
    """Làm sạch + lemmatize + loại bỏ stopword cho LSTM."""
    text = clean_text_base(text)
    return [
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words
    ]


def tokens_to_sequence(tokens: list[str], vocab: dict) -> list[int]:
    """Chuyển danh sách token → danh sách index."""
    return [vocab.get(t, vocab["<UNK>"]) for t in tokens]


def pad_sequence(seq: list[int], max_len: int) -> list[int]:
    """Padding / truncating sequence về max_len."""
    if len(seq) < max_len:
        return seq + [0] * (max_len - len(seq))
    return seq[:max_len]


# ═════════════════════════════════════════════════════════════════════════════
# NẠP MÔ HÌNH
# ═════════════════════════════════════════════════════════════════════════════

def load_vocab(vocab_path: str = "artifacts/vocab.pkl") -> dict:
    with open(vocab_path, "rb") as f:
        return pickle.load(f)


def load_lstm_model(checkpoint_path: str, vocab_size: int) -> BiLSTMClassifier:
    model = BiLSTMClassifier(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT_RATE,
    )
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_attention_model(checkpoint_path: str, vocab_size: int) -> BiLSTMAttentionClassifier:
    model = BiLSTMAttentionClassifier(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT_RATE,
    )
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_bert_model(model_dir: str = "artifacts/saved_fake_news_bert"):
    """Nạp BERT từ thư mục đã save_pretrained."""
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    # Đọc MAX_LEN từ custom_config nếu có
    try:
        with open(f"{model_dir}/custom_config.json") as f:
            cfg = json.load(f)
            max_len = cfg.get("MAX_LEN", MAX_LEN)
    except FileNotFoundError:
        max_len = MAX_LEN

    return tokenizer, model, max_len


# ═════════════════════════════════════════════════════════════════════════════
# DỰ ĐOÁN
# ═════════════════════════════════════════════════════════════════════════════

def predict_lstm(text: str, model: BiLSTMClassifier, vocab: dict) -> dict:
    """Dự đoán bằng Bi-LSTM (Mean Pooling)."""
    tokens = preprocess_for_lstm(text)
    seq    = tokens_to_sequence(tokens, vocab)
    seq    = pad_sequence(seq, MAX_LEN)

    tensor = torch.tensor([seq], dtype=torch.long).to(device)

    with torch.no_grad():
        logit = model(tensor)                        # shape: [1]
        prob_real = torch.sigmoid(logit).item()

    prob_fake = 1 - prob_real
    label     = "🟢 REAL" if prob_real >= 0.5 else "🔴 FAKE"
    return {
        "label":     label,
        "prob_real": round(prob_real * 100, 2),
        "prob_fake": round(prob_fake * 100, 2),
    }


def predict_attention(text: str, model: BiLSTMAttentionClassifier, vocab: dict) -> dict:
    """Dự đoán bằng Bi-LSTM + Attention."""
    return predict_lstm(text, model, vocab)   # pipeline giống hệt


def predict_bert(text: str, tokenizer, model, max_len: int = MAX_LEN) -> dict:
    """Dự đoán bằng BERT."""
    cleaned = clean_text_base(text)
    encoding = tokenizer(
        cleaned,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids      = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs   = torch.softmax(outputs.logits, dim=1)[0]  # [p_fake, p_real]

    prob_fake = probs[0].item()
    prob_real = probs[1].item()
    label     = "🟢 REAL" if prob_real >= 0.5 else "🔴 FAKE"
    return {
        "label":     label,
        "prob_real": round(prob_real * 100, 2),
        "prob_fake": round(prob_fake * 100, 2),
    }
