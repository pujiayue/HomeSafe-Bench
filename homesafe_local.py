"""Native local backends for the same frame windows as the API clients."""

import argparse
from pathlib import Path

from homesafe_client import run_dataset
from homesafe_protocol import image_block


def omni_backend(args):
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model_path, tensor_parallel_size=args.tp,
              trust_remote_code=True, limit_mm_per_prompt={"image": 20})
    sampling = SamplingParams(temperature=0, max_tokens=4096)

    def infer(system, user, frames):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": [{"type": "text", "text": user},
                                                 *map(image_block, frames)]}]
        return llm.chat(messages, sampling_params=sampling, use_tqdm=False)[0].outputs[0].text
    return infer


def minicpm_backend(args, version):
    import torch
    from transformers import AutoModel, AutoTokenizer

    load, options = {}, {}
    if version == "4.5":
        load.update(init_vision=True, init_audio=False, init_tts=False)
        options.update(use_tts_template=False, enable_thinking=False, do_sample=False)
    else:
        options.update(tokenizer=AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True),
                       image=None, sampling=False)
    model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, attn_implementation="sdpa",
                                      torch_dtype=torch.bfloat16, **load).eval().to(args.device)

    def infer(system, user, frames):
        messages = [{"role": "user", "content": frames + [system + "\n" + user]}]
        return model.chat(msgs=messages, max_new_tokens=512, use_image_id=False,
                          max_slice_nums=1, **options)
    return infer


def main(version):
    defaults = {"4.5": "openbmb/MiniCPM-o-4_5", "2.6": "openbmb/MiniCPM-o-2_6"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video_dir", type=Path, required=True)
    parser.add_argument("--model_path", default=defaults.get(version), required=version == "omni")
    parser.add_argument("--output_json", type=Path, default=Path(f"results_{version}_delay_time.json"))
    parser.add_argument("--already-stamped", action="store_true")
    if version == "omni":
        parser.add_argument("--tp", type=int, default=1)
    else:
        parser.add_argument("--device", default="cuda")
    parser.add_argument("--retry-format-errors", action="store_true")
    parser.add_argument("--model-revision", help="identity tag for local weights")
    args = parser.parse_args()
    infer = omni_backend(args) if version == "omni" else minicpm_backend(args, version)
    run_dataset(args.video_dir, args.output_json, infer, args.model_path, already_stamped=args.already_stamped,
                backend=dict(kind=version, device=getattr(args, "device", None),
                             tp=getattr(args, "tp", None), revision=args.model_revision),
                retry_format_errors=args.retry_format_errors)
