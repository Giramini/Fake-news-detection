# Phát hiện tin giả từ tiêu đề: BiLSTM so với BERT

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.x-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)

English: [README.md](README.md)

Đồ án cuối kỳ môn Xử lý ngôn ngữ tự nhiên (ĐH Khoa học Tự nhiên, ĐHQG-HCM) của nhóm "Truth Seekers". Bài toán phân loại nhị phân tiêu đề báo là tin thật hoặc tin giả, so sánh BiLSTM, BiLSTM kèm attention và BERT được fine-tune, đồng thời kiểm tra từng mô hình trên một tập dữ liệu chưa từng thấy. Mục tiêu chính của đề tài là hiểu cách BERT hoạt động và so sánh nó với các mô hình hồi quy

## Nhóm

Nhóm "Truth Seekers" (ĐH Khoa học Tự nhiên, môn NLP): Quách Vũ Luân, Trần Minh Trí, Đinh Võ Công Danh. Notebook nằm trong `Code/` và ứng dụng web nằm trong `Web/fake-news-web/` của repo này. GitHub của các thành viên:

- Trần Minh Trí: https://github.com/Giramini
- Đinh Võ Công Danh: https://github.com/AlanTurning2005
- Quách Vũ Luân: https://github.com/guowulun

Notebook cho các kết quả này (Kaggle): https://www.kaggle.com/code/congdanhmaybedepzai/detect-fake-news-by-lstm-bert

## Dữ liệu

| Nguồn | Mục đích | Kích thước sau làm sạch |
|---|---|---|
| ISOT Fake News Dataset (`emineyetm/fake-news-detection-datasets`) | Train / validation / test | 44.898 |
| FakeNewsNet: GossipCop và PolitiFact | Train / validation / test | 21.724 (đã bỏ dòng thiếu và tiêu đề trùng) |
| RealNews-Pro `combined_fake_news_3.csv` (`yousefzahran1/realnews-pro`) | Chỉ dùng đánh giá liên miền | 17.403 (từ 80.771 dòng, sau làm sạch) |

Chỉ dùng tiêu đề, không dùng nội dung bài viết. Hai nguồn đầu được gộp (66.622 tiêu đề) và chia 80/10/10 có phân tầng, `random_state=42`. Với tập liên miền, đã loại các dòng thiếu tiêu đề, tiêu đề trùng với dữ liệu huấn luyện và tiêu đề có nhãn mâu thuẫn.

## Phương pháp

- Tiền xử lý cho LSTM: chuyển chữ thường, bỏ dấu câu, bỏ stop word, lemmatize. Với BERT chỉ chuyển chữ thường và bỏ ký tự đặc biệt, phần còn lại do tokenizer WordPiece xử lý
- Độ dài tối đa 30 token (phân vị thứ 99 của độ dài tiêu đề là 25 từ)
- BiLSTM: từ vựng 29.223, embedding 256, 2 tầng hai chiều, hidden 128, dropout 0.5, Adam với learning rate 1e-4, batch size 64
- BiLSTM + attention: cùng mạng trên, thêm lớp additive attention và padding mask
- BERT: `bert-base-uncased`, huấn luyện 2 giai đoạn. Giai đoạn 1 chỉ huấn luyện lớp phân loại (2 epoch, learning rate 1e-3). Giai đoạn 2 mở băng 2 tầng encoder cuối và pooler (5 epoch, learning rate 2e-5). AdamW, batch size 32, gradient clipping
- Dừng sớm theo validation loss (patience 3, delta 0.001)

## Kết quả

Tập test (6.663 tiêu đề, cùng phân phối với tập huấn luyện):

| Mô hình | Accuracy | Macro F1 | Tốc độ train (mẫu/giây) | Tốc độ suy luận (mẫu/giây) |
|---|---|---|---|---|
| BiLSTM | 87,81% | 0,8755 | 7.749 | 26.287 |
| BiLSTM + attention | 88,28% | 0,8790 | 7.766 | 25.674 |
| BERT | 92,17% | 0,9194 | 348 | 445 |

Tập liên miền (17.403 tiêu đề từ nguồn khác; 56,1% có nhãn 1, nên nếu luôn đoán nhãn 1 thì accuracy là 56,1%):

| Mô hình | Accuracy | Macro F1 | Recall của tin giả |
|---|---|---|---|
| BiLSTM | 53,26% | 0,4725 | 0,22 |
| BiLSTM + attention | 54,93% | 0,4472 | 0,14 |
| BERT | 53,39% | 0,4902 | 0,27 |

Số liệu liên miền lấy từ kết quả trong notebook. Báo cáo ghi accuracy liên miền khoảng 0,52, có thể do một lần chạy trước đó

## Nhận xét và hạn chế

- BERT chính xác nhất trên tập cùng miền (cao hơn BiLSTM khoảng 4 điểm), nhưng suy luận chậm hơn khoảng 60 lần và huấn luyện chậm hơn khoảng 22 lần. BiLSTM kèm attention cải thiện nhẹ so với mean pooling mà tốc độ gần như không đổi
- Các mô hình BiLSTM bị overfitting từ epoch 3 đến 4, còn đường cong validation của BERT bám sát đường cong huấn luyện
- Trên tập liên miền, cả ba mô hình chỉ ngang hoặc thấp hơn mức đoán theo lớp đa số và chủ yếu dự đoán "tin thật". Vì vậy điểm số cao trên tập cùng miền không chứng minh mô hình phát hiện được tin giả nói chung
- Các giải thích có thể có, chưa được kiểm chứng: khác biệt chủ đề và văn phong giữa các nguồn, từ ngoài từ vựng (OOV) với mô hình LSTM, nhãn nhiễu ở tập liên miền. Báo cáo mô tả tập này với nhãn 0 là tin thật, trong khi notebook coi nhãn 1 là tin thật; cần đối chiếu với trang mô tả dataset trước khi kết luận
- Chỉ dùng tiêu đề tiếng Anh, không có thông tin nguồn hay siêu dữ liệu

## Web demo

Ứng dụng Gradio chạy ba mô hình đã huấn luyện (BiLSTM, BiLSTM + attention, BERT)

- Demo trực tuyến: https://huggingface.co/spaces/Giramini/Fake-news-detector (Space có thể tự "ngủ" khi lâu không dùng; mở link và chờ nó khởi động lại)
- Mã nguồn: thư mục [`Web/fake-news-web`](Web/fake-news-web) trong repo này

Để chạy trên máy (Windows, PowerShell), tại thư mục của ứng dụng:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Sau đó mở http://localhost:7860. Ứng dụng cần trọng số đã huấn luyện trong thư mục `artifacts/` cạnh `app.py` (`vocab.pkl`, `bilstm_best_model.pt`, `bilstm_attention_best_model.pt`, `saved_fake_news_bert/`). Các file này được tạo bởi `export_artifacts.py` ở cuối notebook huấn luyện, hoặc bạn có thể tải từ Space (chạy trong thư mục `Web/fake-news-web`):

```powershell
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Giramini/Fake-news-detector', repo_type='space', allow_patterns=['artifacts/*'], local_dir='.')"
```

## Cách chạy notebook

1. Mở notebook trên Kaggle và thêm hai dataset ở trên làm đầu vào
2. Bật Internet (notebook tải CSV của FakeNewsNet và trọng số BERT) và chọn GPU
3. Chạy toàn bộ các ô. Trọng số mô hình được lưu vào các thư mục `saved_fake_news_*` và không có trong repo

Thư viện: pandas, NumPy, scikit-learn, PyTorch, Transformers, NLTK, seaborn, matplotlib

## Báo cáo

Báo cáo đầy đủ (tiếng Việt, 37 trang) trình bày chi tiết kiến trúc BERT: WordPiece, các thẻ đặc biệt, tiền huấn luyện bằng masked language model và next sentence prediction, self-attention, tầng phân loại và bộ tối ưu AdamW. Có thể gửi khi được yêu cầu

## Tài liệu tham khảo

Devlin và cộng sự, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL-HLT 2019. Danh sách đầy đủ có trong báo cáo
