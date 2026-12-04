"""在实际 LFM checkpoint 上，仅改变最后一个 token，检查更早的预测是否随之改变。"""

import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM

from nanovllm_selector.port.explore.judge import checkpoint_sha256
from nanovllm_selector.port.explore.prefix_tv import _fork_model
from nanovllm_selector.port.explore.worker import forwards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cases = json.loads(Path("/inputs.json").read_bytes())
    ids = cases[0]["input_ids"]
    cut = cases[0]["chunk_ends"][0]
    assert cases[0]["chunk_ends"] == [cut, len(ids)] and cut < len(ids) - 1
    model = AutoModelForCausalLM.from_pretrained("/model", dtype=torch.bfloat16, attn_implementation="sdpa",
                                                  local_files_only=True, trust_remote_code=False).to(args.device).eval()
    other = ids.copy()
    other[-1] = (other[-1] + 1) % model.config.vocab_size

    def logits(prompt, widths):
        outputs = []
        def capture(module, args, output):
            outputs.append(output.logits[0].detach().clone())
        with torch.inference_mode():
            branch = _fork_model(model)
            with branch.register_forward_hook(capture):
                forwards(branch, prompt, [], None, [], None, None, prompt_chunks=widths)
        result = torch.cat(outputs).float()
        assert result.shape == (len(ids), model.config.vocab_size)
        return result

    result = {}
    for path, widths in (("full", [len(ids)]), ("chunk", [cut, len(ids) - cut])):
        first, second = logits(ids, widths), logits(other, widths)
        tv = (first.double().softmax(-1) - second.double().softmax(-1)).abs().sum(-1) / 2
        result[path] = dict(first_chunk_max_tv=tv[:cut].max().item(), earlier_suffix_max_tv=tv[cut:-1].max().item(),
                            earlier_suffix_changed=int((tv[cut:-1] > 0).sum()), last_token_tv=tv[-1].item(),
                            per_position_tv=tv.tolist())
    print(json.dumps(dict(checkpoint_sha256=checkpoint_sha256(Path("/model")), device=args.device,
                          transformers=transformers.__version__, torch=str(torch.__version__),
                          dtype=str(model.dtype), input_ids=ids, changed_last_id=other[-1],
                          chunk_ends=cases[0]["chunk_ends"], result=result), indent=2))


if __name__ == "__main__":
    main()
