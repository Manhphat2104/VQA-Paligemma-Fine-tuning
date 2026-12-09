# Vietnamese Visual Question Answering with PaliGemma

Dự án fine-tune mô hình `google/paligemma-3b-pt-224` cho bài toán Visual Question Answering (VQA) tiếng Việt bằng LoRA. Repo gồm mã huấn luyện, đánh giá, giao diện Streamlit và LoRA adapter đã fine-tune.

## Cấu trúc

```text
src/
  B2_model.py       Huấn luyện LoRA
  Evalute_B2.py     Đánh giá trên tập test
  app.py            Giao diện Streamlit
  predict_B2.py     Hàm suy luận
B2_finetuned_model/
  adapter_model.safetensors
  adapter_config.json
  processor_config.json
  tokenizer.json
  tokenizer_config.json
output/
  result_B2.png     Ảnh kết quả mẫu
```

`B2_finetuned_model` chứa LoRA adapter và tokenizer/processor, không chứa toàn bộ trọng số base model. Khi chạy, Transformers tải base model PaliGemma từ Hugging Face. Bạn cần đăng nhập Hugging Face và chấp nhận điều khoản truy cập model tại [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224).

## Yêu cầu

- Python và các thư viện PyTorch, Transformers, PEFT, Datasets, BitsAndBytes, Accelerate, Streamlit, Pillow, NLTK, `rouge-score`, `bert-score`, NumPy.
- GPU NVIDIA hỗ trợ CUDA cho cấu hình huấn luyện/đánh giá 4-bit hiện tại.
- Dataset train/validation/test. Dataset không được đính kèm trong repo.

Cài PyTorch phù hợp với CUDA trên máy theo hướng dẫn tại [pytorch.org](https://pytorch.org/get-started/locally/), sau đó cài các thư viện còn lại:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision
pip install transformers peft datasets bitsandbytes accelerate
pip install streamlit pillow nltk rouge_score bert_score numpy
hf auth login
```

## Dữ liệu

Các file JSON được kỳ vọng có dạng:

```json
[
  {
    "image_path": "images/example.jpg",
    "questions": [
      {"question": "Trong ảnh có gì?", "answer": "Một con mèo."}
    ]
  }
]
```

Mỗi script hiện đang dùng các đường dẫn Windows được đặt trực tiếp trong phần cấu hình đầu file. Trước khi chạy trên máy khác, sửa các hằng đường dẫn trong script cho phù hợp với vị trí dataset và model trên máy đó:

- `src/B2_model.py`: `TRAIN_JSON_PATH`, `VAL_JSON_PATH`, `IMAGE_DIR`, `OUTPUT_DIR`.
- `src/Evalute_B2.py`: `LORA_ADAPTER_DIR`, `JSON_TEST_PATH`, `IMAGE_BASE_DIR`.
- `src/app.py` và `src/predict_B2.py`: đường dẫn tới thư mục adapter.

## Chạy

Chạy lệnh từ thư mục gốc của repo:

```powershell
python src/B2_model.py
python src/Evalute_B2.py
```

Để mở giao diện:

```powershell
streamlit run src/app.py
```

Lưu ý: `src/app.py` hiện import `Inference.predict_B2`, trong khi thư mục `Inference` chưa có trong repo này. File `src/predict_B2.py` là helper suy luận đang có; cần cung cấp module `Inference` mà app đang tham chiếu hoặc cập nhật import nếu muốn chạy app độc lập từ bản clone này. Các script cũng cần được cập nhật đường dẫn trước khi chạy ngoài môi trường gốc.
