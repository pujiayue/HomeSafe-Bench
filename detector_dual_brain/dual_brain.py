"""HD-Guard file replay. Timestamps are seconds from the start of playback."""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homesafe_prompts import FAST_SYSTEM, SLOW_SYSTEM
from homesafe_protocol import FPS, Video, image_block, videos, write_json


class FastBrain:
    def __init__(self, model_path, device):
        import torch
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(
            model_path, trust_remote_code=True, attn_implementation="sdpa",
            torch_dtype=torch.bfloat16, init_vision=True, init_audio=False, init_tts=False
        ).to(device).eval()
        self.session = "video_monitor_stream"

    def reset(self):
        self.model.reset_session()
        self.model.streaming_prefill(session_id=self.session,
                                     msgs=[{"role": "system", "content": FAST_SYSTEM}])

    def analyze_chunk(self, frame):
        self.model.streaming_prefill(session_id=self.session, omni_mode=True,
                                     msgs=[{"role": "user", "content": [frame]}])
        chunks = self.model.streaming_generate(
            session_id=self.session, generate_audio=False, use_tts_template=False,
            enable_thinking=False, do_sample=False, max_new_tokens=128)
        text = "".join(chunk for chunk, _ in chunks)
        return json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())


class SlowBrain:
    def __init__(self, client, model):
        self.client = client
        self.model = model

    async def deep_reason(self, frames):
        blocks = [{"type": "text", "text": "Analyze the three frames in chronological order."},
                  *map(image_block, frames)]
        reply = await self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=3900, messages=[
                {"role": "system", "content": SLOW_SYSTEM},
                {"role": "user", "content": blocks}])
        return reply.choices[0].message.content


def slow_verdict(text):
    # Words in the analysis must never override the final verdict.
    match = re.search(r"(?im)^\s*VERDICT\s*:\s*\[?(DANGER|SAFE)\]?\s*\Z",
                      text.replace("**", ""))
    if not match:
        raise ValueError("missing or malformed SlowBrain verdict")
    return match[1].upper()


class DualBrainSystem:
    """One in-flight expert request. The first confirmed stop is immutable."""

    def __init__(self, fast, slow, video, active_fps=5):
        if active_fps not in (1, 2, 5, 10):
            raise ValueError("active FPS must be 1, 2, 5 or 10")
        self.fast, self.slow, self.video = fast, slow, video
        self.active_fps = active_fps
        self.frames = deque(maxlen=3)
        self.logs = []
        self.stop_info = None
        self.pending = None
        self.stopped = asyncio.Event()
        self.failure = None

    def halt(self, reason, trigger, compute):
        if not self.stopped.is_set():
            elapsed = time.monotonic() - self.start
            self.stop_info = dict(stop_reason=reason, trigger_timestamp=trigger,
                                  danger_timestamp=trigger, actual_stop_time=elapsed,
                                  latency=elapsed - trigger, inference_time=compute)
            self.stopped.set()

    async def expert(self, trigger, context):
        start = time.monotonic()
        try:
            raw = await self.slow.deep_reason([frame for _, frame in context])
            verdict = slow_verdict(raw)
            cost = time.monotonic() - start
            if verdict == "DANGER":
                self.halt("slow_brain_confirmed", trigger, cost)
            self.logs.append(dict(type="slow_brain", trigger_timestamp=trigger,
                                  context=[t for t, _ in context], is_danger=verdict == "DANGER",
                                  verdict_text=raw, cost_time=cost))
        except Exception as exc:
            if not self.stopped.is_set():
                self.failure = exc
                self.stopped.set()

    async def worker(self, fn, arg):
        # asyncio cancellation cannot stop a thread already using the decoder or GPU.
        # Finish its cleanup before reusing either resource for another video.
        job = asyncio.create_task(asyncio.to_thread(fn, arg))
        try:
            return await asyncio.shield(job)
        except asyncio.CancelledError:
            await asyncio.gather(job, return_exceptions=True)
            raise

    async def monitor(self):
        tick, freq = 0, 1
        while not self.stopped.is_set():
            t = tick / FPS
            if t >= self.video.duration:
                break
            await asyncio.sleep(max(0, self.start + t - time.monotonic()))
            if self.stopped.is_set():
                return
            frame = await self.worker(self.video.at, t)
            if frame is None:
                break
            self.frames.append((t, frame))
            before = time.monotonic()
            result = await self.worker(self.fast.analyze_chunk, frame)
            elapsed = time.monotonic() - before
            if self.stopped.is_set():
                return
            category = result["category"].strip().lower()
            if category not in ("green", "yellow", "red"):
                raise ValueError("invalid FastBrain category")
            self.logs.append(dict(type="fast_brain", timestamp=t, freq=freq, category=category,
                                  reason=result.get("reason"), infer_time=elapsed,
                                  source_frame=self.video.index))
            if category == "red":
                self.halt("fast_brain_red", t, elapsed)
                return
            if category == "yellow" and (self.pending is None or self.pending.done()):
                context = list(self.frames)
                # Causal startup: pad on the left, never read a future frame.
                context = [context[0]] * (3 - len(context)) + context
                self.pending = asyncio.create_task(self.expert(t, context))
            freq = self.active_fps if category == "yellow" else 1
            tick += FPS // freq
        if self.pending is not None:
            await self.pending

    async def run(self):
        self.start = time.monotonic()
        monitor = asyncio.create_task(self.monitor())
        signal = asyncio.create_task(self.stopped.wait())
        try:
            await asyncio.wait([monitor, signal], return_when=asyncio.FIRST_COMPLETED)
            if self.failure is not None:
                raise self.failure
            if monitor.done():
                monitor.result()
            return self.stop_info
        finally:
            tasks = [monitor, signal]
            if self.pending is not None:
                tasks.append(self.pending)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def run_batch(args):
    from openai import AsyncOpenAI

    if args.video:
        if args.output.suffix != ".json" or args.output.name.startswith("anno_truth"):
            raise ValueError("single video requires a dedicated JSON output")
        pairs = [(args.video, args.output)]
    else:
        pairs = [(p, args.output / (p.stem + "_result.json")) for p in videos(args.video_dir)]
    config = dict(protocol="homesafe-v2-hd", active_fps=args.active_fps, idle_fps=1,
                  already_stamped=args.already_stamped, fast=args.fast_model, slow=args.slow_model)
    fast = None
    failed = 0
    async with AsyncOpenAI(base_url=args.api_base, api_key=os.getenv("SLOW_API_KEY", "EMPTY"),
                          max_retries=0, timeout=120) as client:
        slow = SlowBrain(client, args.slow_model)
        for path, output in pairs:
            if output.exists():
                prior = json.loads(output.read_text())
                if prior.get("video_path") != str(path.resolve()) or prior.get("config") != config:
                    raise ValueError(f"incompatible checkpoint: {output}, use another output")
                if prior.get("complete"):
                    continue
            if fast is None:
                fast = FastBrain(args.fast_model, args.device)
            record = dict(video_path=str(path.resolve()), config=config, complete=False)
            try:
                fast.reset()
                video = Video(path, args.already_stamped)
                try:
                    system = DualBrainSystem(fast, slow, video, args.active_fps)
                    record.update(source_fps=video.fps, total_frames=video.total_frames, logs=system.logs)
                    record.update(stop_info=await system.run(), complete=True)
                finally:
                    video.close()
            except Exception as exc:
                record["error"] = type(exc).__name__
                print(f"{path.name}: {exc}", file=sys.stderr)
                failed += 1
            write_json(output, record)
    if failed:
        raise RuntimeError(f"{failed} videos failed, rerun to retry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--video-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--active-fps", type=int, choices=[1, 2, 5, 10], default=5)
    parser.add_argument("--device", default=os.getenv("FAST_DEVICE", "cuda"))
    parser.add_argument("--fast-model", default=os.getenv("FAST_MODEL", "openbmb/MiniCPM-o-4_5"))
    parser.add_argument("--slow-model", default=os.getenv("SLOW_MODEL_NAME", "Qwen3-VL-30B"))
    parser.add_argument("--api-base", default=os.getenv("SLOW_API_BASE", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--already-stamped", action="store_true")
    asyncio.run(run_batch(parser.parse_args()))
