#!/usr/bin/env python3
"""Run pinned stock BF16 serving observations for a frozen set of token IDs, one request at a time."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import torch
from observations import STUDY_SHA256, VOCAB, ObservationWriter


class HuggingFace:
    def __init__(self, path):
        from transformers import AutoModelForCausalLM

        torch.manual_seed(44)
        torch.cuda.manual_seed_all(44)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        torch.set_num_threads(2)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
                local_files_only=True,
            )
            .eval()
            .to("cuda")
        )

    @torch.inference_mode()
    def run(self, prompt, n, _):
        x = torch.tensor([prompt], dtype=torch.long, device="cuda")
        emitted = []
        for step in range(n):
            scores = self.model(input_ids=x, use_cache=False).logits[0, -1]
            token = int(torch.argmax(scores))
            emitted.append(token)
            if step == 0:
                initial = (
                    scores.float().cpu().contiguous().numpy().astype("<f4", copy=False)
                )
            if step + 1 < n:
                x = torch.cat((x, torch.tensor([[token]], device="cuda")), dim=1)
        return initial, emitted


class ObservePrefill:
    """The v0 engine invokes a custom logits processor after model logits, before sampling."""

    def __init__(self, path):
        self.path = str(path)

    def __call__(self, prompt_token_ids, generated_token_ids, scores):
        if not generated_token_ids:
            with open(self.path, "xb") as f:
                scores[:VOCAB].detach().float().cpu().contiguous().numpy().astype(
                    "<f4", copy=False
                ).tofile(f)
        return scores


class Vllm:
    def __init__(self, path):
        from vllm import LLM

        self.engine = LLM(
            model=str(path),
            tokenizer=str(path),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            tensor_parallel_size=1,
            enforce_eager=True,
            max_model_len=64,
            max_num_seqs=1,
            max_num_batched_tokens=64,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            seed=44,
            gpu_memory_utilization=0.65,
            disable_log_stats=True,
            swap_space=0,
            generation_config="vllm",
            disable_custom_all_reduce=True,
        )

    def run(self, prompt, n, path):
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=0,
            top_p=1,
            top_k=-1,
            max_tokens=n,
            ignore_eos=True,
            detokenize=False,
            logits_processors=[ObservePrefill(path)],
        )
        response = self.engine.generate(
            [{"prompt_token_ids": prompt}], params, use_tqdm=False
        )
        tokens = list(response[0].outputs[0].token_ids)
        logits = np.fromfile(path, dtype="<f4")
        path.unlink()
        return logits, tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["hf-bf16", "vllm-bf16"])
    p.add_argument("model", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--split",
        choices=["calibration", "development", "holdout", "all"],
        default="all",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Only two calibration inputs, with complete 16-step decode on one",
    )
    args = p.parse_args()
    if (
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
        or os.environ.get("VLLM_USE_V1") != "0"
        or os.environ.get("VLLM_ATTENTION_BACKEND") != "FLASH_ATTN"
    ):
        raise ValueError(
            "set frozen serving flags CUBLAS_WORKSPACE_CONFIG=:4096:8, VLLM_USE_V1=0, VLLM_ATTENTION_BACKEND=FLASH_ATTN"
        )
    data = args.study.read_bytes()
    if hashlib.sha256(data).hexdigest() != STUDY_SHA256:
        raise ValueError("unrecognized study")
    rows = [json.loads(line) for line in data.splitlines()]
    if args.smoke:
        rows = [
            r for r in rows if r["split"] == "calibration" and len(r["tokens"]) <= 16
        ][:2]
        rows[0]["rollout"] = True
    elif args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]
    versions = {
        k: importlib.metadata.version(k)
        for k in ("torch", "vllm", "transformers", "numpy", "tokenizers")
    }
    expected = {
        "torch": "2.6.0",
        "vllm": "0.8.5.post1",
        "transformers": "4.52.4",
        "numpy": "2.1.3",
        "tokenizers": "0.21.4",
    }
    if versions != expected or torch.version.cuda != "12.4":
        raise ValueError(f"unexpected runtime {versions}, cuda {torch.version.cuda}")
    engine = HuggingFace(args.model) if args.engine == "hf-bf16" else Vllm(args.model)
    with ObservationWriter(args.out, args.engine, "f32le") as out:
        for row in rows:
            n = 16 if row["rollout"] else 1
            logits, tokens = engine.run(row["tokens"], n, args.out / "active-score.tmp")
            if len(tokens) != n:
                raise ValueError("incorrect greedy rollout length")
            out.add(row, logits, tokens[0], tokens if row["rollout"] else None)
        manifest = out.finish(
            {
                "smoke": args.smoke,
                "split": args.split,
                "versions": versions,
                "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(),
                "capability": torch.cuda.get_device_capability(),
            }
        )
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
