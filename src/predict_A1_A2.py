from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image
from pyvi import ViTokenizer
from torchvision import transforms
from transformers import AutoTokenizer

from Model.A1_model import VQAModel as VQAModelA1
from Model.A2_model import VQAModel_A2

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_ANSWER_LEN = 12
PHOBERT_MAX_LEN = 64

VAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


@lru_cache(maxsize=1)
def _get_tokenizer():
    return AutoTokenizer.from_pretrained("vinai/phobert-base")


def _encode_question(question):
    segmented = ViTokenizer.tokenize(question)
    encoded = _get_tokenizer()(
        segmented,
        max_length=PHOBERT_MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return encoded["input_ids"].to(DEVICE), encoded["attention_mask"].to(DEVICE)


@lru_cache(maxsize=2)
def _load_model(model_name):
    checkpoint_path = CHECKPOINT_DIR / f"better_{model_name}.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint {checkpoint_path}. "
            "Hãy đặt better_A1.pth và better_A2.pth trong thư mục checkpoints/."
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    vocab = checkpoint["a_vocab"]
    if model_name == "A1":
        model = VQAModelA1(answer_vocab_size=len(vocab), pretrained=False)
    else:
        model = VQAModel_A2(answer_vocab_size=len(vocab), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocab


def _decode(tokens, vocab):
    index_to_word = {index: word for word, index in vocab.items()}
    words = []
    for token in tokens:
        token = int(token)
        if token == vocab.get("<eos>"):
            break
        if token not in (vocab.get("<pad>"), vocab.get("<sos>"), vocab.get("<unk>")):
            words.append(index_to_word.get(token, ""))
    return " ".join(words).strip()


def run_predict_A1_A2(model_name, image_file, question):
    """Run A1 (LSTM) or A2 (Transformer) on one uploaded image and question."""
    model_name = model_name.upper()
    if model_name not in {"A1", "A2"}:
        raise ValueError("model_name must be 'A1' or 'A2'.")
    if not question or not question.strip():
        raise ValueError("Vui lòng nhập câu hỏi.")

    model, vocab = _load_model(model_name)
    model.to(DEVICE)
    try:
        if hasattr(image_file, "seek"):
            image_file.seek(0)
        image = Image.open(image_file).convert("RGB")
        image = VAL_TRANSFORM(image).unsqueeze(0).to(DEVICE)
        question_ids, attention_mask = _encode_question(question.strip())

        with torch.inference_mode():
            image_features = model.image_encoder(image)
            question_features = model.question_encoder(question_ids, attention_mask)
            image_summary, question_summary = model.co_attention(
                image_features, question_features, attention_mask
            )
            combined = torch.cat([image_summary, question_summary], dim=1)

            if model_name == "A1":
                hidden = torch.tanh(model.init_h(combined)).unsqueeze(0)
                cell = torch.tanh(model.init_c(combined)).unsqueeze(0)
                current_token = vocab["<sos>"]
                answer_tokens = []
                for _ in range(MAX_ANSWER_LEN):
                    token = torch.tensor([[current_token]], device=DEVICE)
                    output, hidden, cell = model.decoder(token, hidden, cell)
                    current_token = output[0, 0].argmax().item()
                    if current_token == vocab["<eos>"]:
                        break
                    answer_tokens.append(current_token)
            else:
                fused = model.fusion(combined).unsqueeze(1)
                memory = torch.cat([fused, image_features], dim=1)
                answer_tokens = [vocab["<sos>"]]
                for _ in range(MAX_ANSWER_LEN):
                    token_ids = torch.tensor([answer_tokens], device=DEVICE)
                    output = model.decoder(token_ids, memory)
                    next_token = output[:, -1, :].argmax(dim=-1).item()
                    if next_token == vocab["<eos>"]:
                        break
                    answer_tokens.append(next_token)
                answer_tokens = answer_tokens[1:]

        return _decode(answer_tokens, vocab)
    finally:
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
