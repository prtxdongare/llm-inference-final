from pathlib import Path

from transformers import GPT2LMHeadModel


weights_dir = Path(__file__).resolve().parent.parent / "weights"


model = GPT2LMHeadModel.from_pretrained("gpt2")

for name, param in model.named_parameters():
    print(name, tuple(param.shape))
    values = param.detach().numpy().flatten()
    with (weights_dir / f"{name}.txt").open("w", encoding="utf-8") as f:
        f.write(" ".join(str(v) for v in values))
