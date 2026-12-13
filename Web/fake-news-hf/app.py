import gradio as gr
import spaces
from predict import (
    load_vocab,
    load_lstm_model,
    load_attention_model,
    load_bert_model,
    predict_lstm,
    predict_attention,
    predict_bert,
)


# ZeroGPU yeu cau co it nhat mot ham gan @spaces.GPU.
# Cac mo hinh chay tren CPU nen ham nay khong bao gio xin GPU.
@spaces.GPU
def _gpu_placeholder():
    return None


# ─── NẠP MÔ HÌNH KHI KHỞI ĐỘNG ──────────────────────────────────────────────
print("⏳ Đang nạp vocab...")
vocab = load_vocab("artifacts/vocab.pkl")
vocab_size = len(vocab)

print("⏳ Đang nạp Bi-LSTM...")
lstm_model = load_lstm_model("artifacts/bilstm_best_model.pt", vocab_size)

print("⏳ Đang nạp Bi-LSTM + Attention...")
attention_model = load_attention_model("artifacts/bilstm_attention_best_model.pt", vocab_size)

print("⏳ Đang nạp BERT...")
bert_tokenizer, bert_model, bert_max_len = load_bert_model("artifacts/saved_fake_news_bert")

print("✅ Tất cả mô hình đã sẵn sàng!")


# ─── HÀM CHÍNH ───────────────────────────────────────────────────────────────

def detect_fake_news(headline: str, model_choice: str) -> tuple[str, str]:
    """
    Nhận tiêu đề bài báo và tên mô hình, trả về kết quả dự đoán.
    """
    headline = headline.strip()
    if not headline:
        return "⚠️ Vui lòng nhập tiêu đề bài báo.", ""

    if model_choice == "Bi-LSTM (Mean Pooling)":
        result = predict_lstm(headline, lstm_model, vocab)
    elif model_choice == "Bi-LSTM + Attention":
        result = predict_attention(headline, attention_model, vocab)
    else:  # BERT
        result = predict_bert(headline, bert_tokenizer, bert_model, bert_max_len)

    verdict = result["label"]
    detail  = (
        f"**Xác suất REAL:** {result['prob_real']}%\n\n"
        f"**Xác suất FAKE:** {result['prob_fake']}%"
    )
    return verdict, detail


# ─── GIAO DIỆN GRADIO ────────────────────────────────────────────────────────

EXAMPLES = [
    ["Trump signs executive order banning TikTok from US app stores", "BERT"],
    ["Scientists discover water on Mars in underground lake", "BERT"],
    ["Obama secretly controls the US government from a basement in DC", "Bi-LSTM + Attention"],
    ["NASA confirms aliens have landed in Nevada and signed a peace treaty", "Bi-LSTM (Mean Pooling)"],
    ["Federal Reserve raises interest rates by 0.25 percent amid inflation concerns", "BERT"],
]

with gr.Blocks(
    title="🕵️ Fake News Detector",
    theme=gr.themes.Soft(primary_hue="blue"),
    css="""
        .label-verdict { font-size: 2rem; font-weight: bold; text-align: center; }
        footer { display: none !important; }
    """,
) as demo:

    gr.Markdown(
        """
        # 🕵️ Fake News Detector
        Phát hiện tin tức giả mạo bằng 3 mô hình: **Bi-LSTM**, **Bi-LSTM + Attention**, và **BERT**.

        > **Lưu ý:** Mô hình được huấn luyện trên dữ liệu tiếng Anh (ISOT + GossipCop + PolitiFact).
        """
    )

       # Nút đổi giao diện sáng / tối
    with gr.Row():
        theme_btn = gr.Button("Sáng / Tối", size="sm", variant="secondary", scale=0, min_width=120)
    theme_btn.click(
        fn=None,
        js="() => { document.body.classList.toggle('dark'); }",
    )

    with gr.Row():
        with gr.Column(scale=2):
            headline_input = gr.Textbox(
                label="📰 Tiêu đề bài báo (News Headline)",
                placeholder="Nhập tiêu đề tiếng Anh...",
                lines=3,
            )
            model_choice = gr.Radio(
                choices=["Bi-LSTM (Mean Pooling)", "Bi-LSTM + Attention", "BERT"],
                value="BERT",
                label="🤖 Chọn mô hình",
            )
            submit_btn = gr.Button("🔍 Phân tích", variant="primary")
            clear_btn  = gr.ClearButton(
                components=[headline_input],
                value="🗑️ Xóa",
            )

        with gr.Column(scale=1):
            verdict_output = gr.Markdown(
                label="Kết quả",
                elem_classes=["label-verdict"],
            )
            detail_output = gr.Markdown(label="Chi tiết xác suất")

    gr.Examples(
        examples=EXAMPLES,
        inputs=[headline_input, model_choice],
        label="📋 Ví dụ mẫu",
    )

    gr.Markdown(
        """
        ---
        ### ℹ️ Thông tin mô hình

        | Mô hình | Kiến trúc | Ghi chú |
        |---------|-----------|---------|
        | Bi-LSTM | Bidirectional LSTM + Mean Pooling | Nhanh, nhẹ |
        | Bi-LSTM + Attention | Bi-LSTM + Attention Layer | Cân bằng tốc độ/độ chính xác |
        | BERT | bert-base-uncased + Fine-tune | Chính xác nhất |

        Dữ liệu huấn luyện: **ISOT Fake News Dataset** + **GossipCop** + **PolitiFact**
        """
    )

    # ─── Sự kiện ──────────────────────────────────────────────────────────────
    submit_btn.click(
        fn=detect_fake_news,
        inputs=[headline_input, model_choice],
        outputs=[verdict_output, detail_output],
    )
    headline_input.submit(
        fn=detect_fake_news,
        inputs=[headline_input, model_choice],
        outputs=[verdict_output, detail_output],
    )


if __name__ == "__main__":
    demo.launch()