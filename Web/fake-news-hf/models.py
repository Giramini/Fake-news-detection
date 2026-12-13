import torch
import torch.nn as nn


class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.attention_weights = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output, mask=None):
        scores = self.attention_weights(lstm_output)  # [batch, seq_len, 1]
        scores = scores.squeeze(2)                    # [batch, seq_len]

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        weights = torch.softmax(scores, dim=1)        # [batch, seq_len]
        weights = weights.unsqueeze(2)                # [batch, seq_len, 1]

        context_vector = torch.sum(weights * lstm_output, dim=1)
        return context_vector


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim,
                 output_dim, num_layers, dropout):
        super(BiLSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, text):
        embedded = self.embedding(text)
        lstm_out, _ = self.lstm(embedded)
        pooled_out = torch.mean(lstm_out, dim=1)
        logits = self.fc(self.dropout(pooled_out))
        return logits.squeeze(1)


class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim,
                 output_dim, num_layers, dropout):
        super(BiLSTMAttentionClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.attention = AttentionLayer(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, text):
        mask = (text != 0).int()
        embedded = self.embedding(text)
        lstm_out, _ = self.lstm(embedded)
        context_vector = self.attention(lstm_out, mask)
        logits = self.fc(self.dropout(context_vector))
        return logits.squeeze(1)
