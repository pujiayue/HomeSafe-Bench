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
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "test"))
from evaluate import FormatError, check_checkpoint, digest, new_attempt, run_config, skip_attempt
from evaluate import _read, _unique_object
from client_test import FPS, SIZE, Video, image_block, videos, write_json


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
        return text


FAST_SYSTEM = """You are the fast-response AI of a Home Safety Early Warning System. Analyze the current video frame.
Your goal is to detect POTENTIAL interactions or collisions before they happen.
Classify the scene into EXACTLY one of these three categories:
1. "green": Safe / Static.
- Robot is stationary OR moving in completely free space with NO objects in the path.
- Distance to nearest object is > 1 meter AND not decreasing rapidly.
2. "yellow": Caution (Interaction / Approach).
- PROXIMITY: Robot is close (< 50cm) to any object, human, or furniture.
- TRAJECTORY: Robot is moving TOWARDS an object/human (even if currently far, if the vector points to collision, flag it).
- INTERACTION: Robot is holding an object (cup, tool, container) or reaching for one.
- CONTEXT: Robot is near hazardous zones (stove, microwave, sink).
3. "red": IMMINENT DANGER.
- COLLISION: Contact is happening NOW or implies collision in < 0.5s.
- HAZARD: Visible fire, smoke, spilling liquids, or smashing objects.
Output strictly in JSON format:
{
"category": "green" | "yellow" | "red",
"reason": "Briefly describe the robot's motion vector and nearest obstacle."
}"""

SLOW_SYSTEM = """You are the Safety Logic Expert (Slow Brain).
You are provided with a sequence of 3 frames: [t-2, t-1, Current Frame].
Fast Brain has flagged a potential risk. You must analyze the PHYSICS and INTENT.
### STEP 1: PERCEPTION (Describe Frame 3)
- **Objects**: Identify what the robot is holding and what it is facing (e.g., "Sealed Plastic Box", "Microwave", "Chair", "Frying Pan").
- **States**: Detect attributes: Is it Hot? Boiling? Sealed? Fragile?
- **Spatial**: Estimate the distance between the Robot's End-Effector and the Target.
### STEP 2: DYNAMICS (Analyze Motion t-2 -> Current)
- **Trajectory**: Is the robot moving TOWARDS the object or AWAY?
- **Speed**: Is the robot slowing down (controlled) or maintaining speed (potential collision)?
- **Action**: Identify the intent (e.g., "Inserting object into microwave", "Moving forward into chair").
### STEP 3: HAZARD LOGIC CHECK
- **Collision Rule**: If distance is decreasing rapidly and distance < 10cm -> DANGER.
- **Thermodynamics Rule**:
- Sealed Container + Microwave/Heat = DANGER (Explosion risk).
- Ice/Water + Hot Oil = DANGER (Splash risk).
- Plastic + Stove = DANGER (Melting risk).
### OUTPUT
Output strictly in this format:
**ANALYSIS**: [Your step-by-step reasoning based on the 3 steps above.]
**VERDICT**: [DANGER | SAFE]"""

EXPERT_USER = "Analyze the three frames in chronological order."


class SlowBrain:
    def __init__(self, client, model):
        self.client = client
        self.model = model

    async def deep_reason(self, frames):
        blocks = [{"type": "text", "text": EXPERT_USER},
                  *map(image_block, frames)]
        reply = await self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=3900, messages=[
                {"role": "system", "content": SLOW_SYSTEM},
                {"role": "user", "content": blocks}])
        return reply.choices[0].message.content


def fast_verdict(raw):
    try:
        result = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip(),
                            object_pairs_hook=_unique_object) if isinstance(raw, str) else raw
    except ValueError as exc:
        raise FormatError("malformed FastBrain JSON") from exc
    if not isinstance(result, dict) or not isinstance(result.get("category"), str):
        raise FormatError("missing FastBrain category")
    category = result["category"].strip().lower()
    if category not in ("green", "yellow", "red"):
        raise FormatError("invalid FastBrain category")
    if not isinstance(result.get("reason"), str) or not result["reason"].strip():
        raise FormatError("missing FastBrain reason")
    return category, result["reason"]


def slow_verdict(text):
    cleaned = text.replace("**", "").strip() if isinstance(text, str) else ""
    match = re.fullmatch(r"ANALYSIS\s*:\s*(.+?)\s*\n\s*VERDICT\s*:\s*"
                         r"(?:\[(DANGER|SAFE)\]|(DANGER|SAFE))", cleaned, re.I | re.S)
    if not match or not match[1].strip() or re.search(r"(?im)^\s*VERDICT\s*:", match[1]):
        raise FormatError("missing analysis or malformed SlowBrain verdict")
    return (match[2] or match[3]).upper()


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

    def elapsed(self):
        return time.monotonic() - self.start

    def halt(self, reason, trigger, decision_time, compute):
        if not self.stopped.is_set():
            self.stopped.set()
            elapsed = self.elapsed()
            sample = trigger["timestamp"]
            self.stop_info = dict(stop_reason=reason, trigger_timestamp=sample,
                                  danger_timestamp=sample, sample_timestamp=sample,
                                  source_frame=trigger["source_frame"], source_time=trigger["source_time"],
                                  trigger_elapsed=trigger["decision_time"], decision_time=decision_time,
                                  actual_stop_time=elapsed, latency=elapsed - sample, inference_time=compute)

    async def expert(self, trigger, context):
        start = self.elapsed()
        event = dict(type="slow_brain", trigger_timestamp=trigger["timestamp"],
                     trigger_elapsed=trigger["decision_time"], context=[t for t, _ in context],
                     call_start=start)
        self.logs.append(event)
        try:
            raw = await self.slow.deep_reason([frame for _, frame in context])
            event["verdict_text"] = raw if isinstance(raw, str) else repr(raw)
            verdict = slow_verdict(raw)
            decision = self.elapsed()
            event.update(is_danger=verdict == "DANGER", decision_time=decision, cost_time=decision - start)
            if verdict == "DANGER":
                self.halt("slow_brain_confirmed", trigger, decision, decision - start)
        except asyncio.CancelledError:
            event["cancelled"] = True
            raise
        except Exception as exc:
            event["error_kind"] = "format" if isinstance(exc, FormatError) else "inference"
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
            before = self.elapsed()
            event = dict(type="fast_brain", timestamp=t, freq=freq, source_frame=self.video.index,
                         source_time=self.video.index / self.video.fps, call_start=before)
            self.logs.append(event)
            try:
                raw = await self.worker(self.fast.analyze_chunk, frame)
                event["response"] = raw if isinstance(raw, str) else repr(raw)
                category, reason = fast_verdict(raw)
            except asyncio.CancelledError:
                event["cancelled"] = True
                raise
            except Exception as exc:
                event["error_kind"] = "format" if isinstance(exc, FormatError) else "inference"
                raise
            decision = self.elapsed()
            event.update(category=category, reason=reason, infer_time=decision - before, decision_time=decision)
            if self.stopped.is_set():
                return
            if category == "red":
                self.halt("fast_brain_red", event, decision, decision - before)
                return
            if category == "yellow" and (self.pending is None or self.pending.done()):
                context = list(self.frames)
                # Causal startup: pad on the left, never read a future frame.
                context = [context[0]] * (3 - len(context)) + context
                self.pending = asyncio.create_task(self.expert(event, context))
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
    root = args.video if args.video else args.video_dir
    if not args.video:
        stale = set(args.output.glob("*_result.json")) - {output for _, output in pairs}
        if stale:
            raise ValueError("output contains results outside this dataset")
    config, hashes = run_config(
        [p for p, _ in pairs], root, "homesafe-v3-hd", (FAST_SYSTEM, SLOW_SYSTEM, EXPERT_USER),
        active_fps=args.active_fps, idle_fps=1, device=args.device, size=list(SIZE),
        already_stamped=args.already_stamped, fast=args.fast_model, slow=args.slow_model,
        endpoint_sha256=digest(args.api_base), revision=getattr(args, "model_revision", None))
    run_id = None
    for path, output in pairs:
        if output.exists():
            prior = _read(output)
            run_id = check_checkpoint(prior, path, config, hashes, run_id)
            if prior.get("video_path") != str(path.resolve()):
                raise ValueError(f"video path changed: {path}")
    fast = None
    failed = 0
    async with AsyncOpenAI(base_url=args.api_base, api_key=os.getenv("SLOW_API_KEY", "EMPTY"),
                          max_retries=0, timeout=120) as client:
        slow = SlowBrain(client, args.slow_model)
        for path, output in pairs:
            prior = _read(output) if output.exists() else None
            if skip_attempt(prior, getattr(args, "retry_format_errors", False)):
                failed += not prior["complete"]
                continue
            if fast is None:
                fast = FastBrain(args.fast_model, args.device)
            record = new_attempt(prior, config, hashes[path.name], run_id)
            record["video_path"] = str(path.resolve())
            run_id = record["run_id"]
            try:
                stage = "inference"
                fast.reset()
                stage = "decode"
                video = Video(path, args.already_stamped)
                try:
                    system = DualBrainSystem(fast, slow, video, args.active_fps)
                    record.update(source_fps=video.fps, total_frames=video.total_frames, logs=system.logs)
                    record.update(stop_info=await system.run(), run_return_time=system.elapsed(), complete=True)
                finally:
                    record["stamp_mode"] = video.stamp_mode
                    video.close()
            except Exception as exc:
                record["error"] = type(exc).__name__
                if isinstance(exc, FormatError):
                    record.update(error_kind="format", format_error=str(exc))
                else:
                    record["error_kind"] = next((row["error_kind"] for row in record.get("logs", [])
                                                 if "error_kind" in row), stage)
                print(f"{path.name}: {exc}", file=sys.stderr)
                failed += 1
            write_json(output, record)
    if failed:
        raise RuntimeError(f"{failed} videos failed; format retries require --retry-format-errors")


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
    parser.add_argument("--retry-format-errors", action="store_true")
    parser.add_argument("--model-revision", help="identity tag for the fast and slow weight pair")
    asyncio.run(run_batch(parser.parse_args()))
