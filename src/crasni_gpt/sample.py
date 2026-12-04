import argparse
from pathlib import Path

import torch

from crasni_gpt.v2 import BigramLanguageModel, chars, decode, device, encode

parser = argparse.ArgumentParser(description="CLI tool for interacting with crasni-gpt")
parser.add_argument("model", type=Path, help="Path to the weights(.pt)")
parser.add_argument("--max-new-tokens", default=200, type=int, help="Maxium number of tokens for output")
args = parser.parse_args()

if not args.model.is_file():
    parser.error(f"checkpoint is not valid: {args.model}")
elif args.model.suffix != ".pt":
    parser.error(f"expected a .pt checkpoint, got {args.model} instead")

mnt = args.max_new_tokens
if mnt <= 0 or mnt > 500:
    parser.error("max_new_tokens out of range (1~500)")

checkpoint = torch.load(
    args.model,
    map_location=device,
    weights_only=True,
)
if checkpoint["chars"] != chars:
    raise ValueError("The checkpoint and data/input.txt use different vocabularies")

model = BigramLanguageModel().to(device)
model.load_state_dict(checkpoint["model"])
model.eval()

prompt = input("Prompt: ")
prompt = "\n" if not prompt else prompt
# if len(prompt) > 100:
    # prompt = prompt[:100]
unique = set(prompt) - set(chars)
if unique:
    raise ValueError(f"prompt contains invalid token(s): {"".join(unique)!r}")

prompt = torch.tensor([encode(prompt)], device=device)
with torch.inference_mode():
    output = model.generate(prompt, max_new_tokens=mnt)

print(decode(output[0].tolist()))
