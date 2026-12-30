# SPDX-License-Identifier: Apache-2.0
"""CHECKPOINT REFERENCES. Record the maker's actual chat and rotary angles
for the repeated picture test, including the first position after the prompt."""
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer, Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel, Qwen4MoeTextRotaryEmbedding


def main(root: Path, folder: Path) -> None:
    chart = folder / "bars-plain.png"
    h, w = map(int, (chart / "grid").read_text().split())
    config = Qwen4MoeConfig.from_pretrained(root, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer-compat", local_files_only=True)
    image = {"type": "image", "image": str(chart / "input.png")}
    turns = [{"role": "user", "content": [image, {"type": "text", "text": "Compare with "}, image]}]
    tokens = tokenizer.apply_chat_template(turns, add_generation_prompt=True, enable_thinking=False,
                                           return_tensors="pt", return_dict=True)["input_ids"]
    tokens.int().numpy().tofile(chart / "template")
    media = tokens == config.image_token_id
    assert media.sum() == 2
    ids = tokens.repeat_interleave(torch.where(media[0], h * w, 1), dim=1)
    grids = torch.tensor([[1, 2*h, 2*w]] * 2)
    with torch.device("meta"):
        model = Qwen4MoeModel(config)
    positions, delta = model.get_rope_index(ids, (ids == config.image_token_id).int(), image_grid_thw=grids)
    following = (delta + ids.size(1)).view(1, 1, 1).expand(3, 1, 1)
    positions = torch.cat((positions, following), -1)
    rotation = Qwen4MoeTextRotaryEmbedding(config.text_config)
    cos, sin = rotation(torch.empty((), dtype=torch.float32), positions)
    rows = torch.cat((cos[..., :32], sin[..., :32]), -1)
    rows.numpy().tofile(chart / "angles")
    print("maker rows", rows.shape, "position delta", delta.item())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
