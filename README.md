# Vietnamese Visual Question Answering

Repo chạy demo Visual Question Answering tiếng Việt với ba lựa chọn: A1 (LSTM), A2 (Transformer) và B2 (PaliGemma LoRA). App cho phép tải ảnh lên, nhập câu hỏi và xem câu trả lời.

## Cấu trúc repo

```text
New folder/
├── src/
│   ├── app.py                 Streamlit app, chọn A1/A2/B2
│   ├── predict_A1_A2.py       Nạp checkpoint và suy luận A1/A2
│   ├── predict_B2.py          Suy luận với PaliGemma LoRA
│   ├── Model/
│   │   ├── A1_model.py        Kiến trúc A1
│   │   └── A2_model.py        Kiến trúc A2
│   ├── B2_model.py            Huấn luyện B2
│   └── Evalute_B2.py          Đánh giá B2
├── checkpoints/               Checkpoint A1/A2 cục bộ, bị Git ignore
├── B2_finetuned_model/        LoRA adapter và tokenizer/processor của B2
├── output/                    Ảnh kết quả mẫu
├── requirements.txt
└── README.md
```

## Cấu trúc mô hình A1 và A2

A1 và A2 dùng chung encoder ảnh, encoder câu hỏi và khối co-attention. Khác biệt chính nằm ở decoder sinh câu trả lời.

### Các khối dùng chung

- **Ảnh đầu vào:** chuyển về RGB, resize thành `224×224`, chuẩn hóa theo ImageNet.
- **Image encoder:** EfficientNet-B3 đóng băng. Feature map 1536 kênh được chiếu bằng convolution `1×1` về 512 chiều rồi làm phẳng thành chuỗi token ảnh.
- **Question encoder:** PhoBERT base đóng băng. Câu hỏi được PyVi tách từ, giới hạn tối đa 64 token; biểu diễn 768 chiều được chiếu tuyến tính về 512 chiều.
- **Co-attention:** tính ngữ cảnh ảnh `v_hat` và ngữ cảnh câu hỏi `q_hat`, mỗi vector 512 chiều.

### A1 — LSTM decoder

```mermaid
flowchart LR
    I[Ảnh 224×224] --> E[EfficientNet-B3 đóng băng]
    E --> EV[Conv 1×1: 1536 → 512<br/>chuỗi token ảnh V]
    Q[Câu hỏi] --> P[PhoBERT đóng băng<br/>tối đa 64 token]
    P --> QV[Linear: 768 → 512<br/>chuỗi token câu hỏi Q]
    EV --> CA[Co-attention hai chiều]
    QV --> CA
    CA --> C[Nối v_hat và q_hat<br/>1024 chiều]
    C --> H[init_h và init_c<br/>1024 → 512]
    H --> L[LSTM decoder<br/>embedding 300, hidden 512]
    L --> O[Linear → answer vocabulary<br/>sinh tối đa 12 token]
```

Hai vector ngữ cảnh được nối thành vector 1024 chiều, rồi tạo trạng thái đầu `hidden` và `cell` cho LSTM. Decoder dự đoán từng token, bắt đầu bằng `<sos>` và dừng ở `<eos>` hoặc sau 12 bước.

### A2 — Transformer decoder

```mermaid
flowchart LR
    I[Ảnh 224×224] --> E[EfficientNet-B3 đóng băng]
    E --> EV[Conv 1×1: 1536 → 512<br/>chuỗi token ảnh V]
    Q[Câu hỏi] --> P[PhoBERT đóng băng<br/>tối đa 64 token]
    P --> QV[Linear: 768 → 512<br/>chuỗi token câu hỏi Q]
    EV --> CA[Co-attention hai chiều]
    QV --> CA
    CA --> C[Nối v_hat và q_hat<br/>1024 chiều]
    C --> F[Fusion linear<br/>1024 → 512]
    F --> M[Nối fused token với V<br/>memory: 50 × 512]
    EV --> M
    M --> T[Transformer decoder<br/>3 layers, 8 heads, d_model 512]
    T --> O[Linear → answer vocabulary<br/>sinh tối đa 12 token]
```

A2 chiếu vector ngữ cảnh 1024 chiều về một fused token 512 chiều, rồi nối token này với chuỗi đặc trưng ảnh làm memory cho Transformer decoder. Decoder dùng positional embedding và causal mask để sinh câu trả lời tự hồi quy.

### B2 — PaliGemma 3B + LoRA

B2 fine-tune `google/paligemma-3b-pt-224` bằng QLoRA 4-bit. Adapter LoRA tác động lên `q_proj` và `v_proj`. Repo có adapter và tokenizer/processor, nhưng không chứa trọng số base model PaliGemma. Cần có quyền truy cập model trên Hugging Face và đăng nhập trước khi chạy.

## Checkpoint A1/A2

Checkpoint đã huấn luyện có kích thước khoảng 605 MB (A1) và 649 MB (A2), vượt giới hạn 100 MB cho từng file khi push GitHub thông thường. Vì vậy các file `.pth` được Git ignore. Đặt chúng cục bộ tại:

```text
checkpoints/better_A1.pth
checkpoints/better_A2.pth
```

Trong workspace ban đầu, các file nằm ở `data/checkpoints/`. Sau khi clone repo, chép hai file đó vào `checkpoints/` để dùng A1/A2 trong app. Muốn lưu checkpoint trên GitHub thì cần thiết lập Git LFS riêng.

## Cài đặt

`requirements.txt` đang ghim PyTorch CUDA 13.2 cho Windows và GPU NVIDIA. Cài trong PowerShell từ thư mục gốc repo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
hf auth login
```

Nếu hệ điều hành hoặc GPU khác, chọn lệnh PyTorch phù hợp tại [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) rồi điều chỉnh hai dòng `torch` và `torchvision` trong `requirements.txt`.

PhoBERT tokenizer/config và trọng số EfficientNet pretrained có thể cần tải ở lần chạy đầu. Đảm bảo máy có Internet và quyền truy cập model PaliGemma trên Hugging Face khi chạy B2.

## Chạy app

Đặt checkpoint A1/A2 như hướng dẫn trên, sau đó chạy:

```powershell
python -m streamlit run src/app.py
```

Trong giao diện, chọn A1, A2 hoặc B2, tải ảnh lên và nhập câu hỏi tiếng Việt.

## Dataset và train/eval

Dataset không được đính kèm. Script train/eval hiện phụ thuộc vào đường dẫn dữ liệu cục bộ trong phần cấu hình của chúng. Trước khi chạy các script này, cập nhật đường dẫn JSON và ảnh cho đúng máy.
