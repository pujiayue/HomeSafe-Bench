"""Checkpoint identity and per-video attempts shared by the inference backends."""

import hashlib
import json
import uuid


class FormatError(ValueError):
    """A model replied, but the reply violated the output protocol."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fingerprint(paths):
    """Bind the whole run to input bytes, even for videos not processed yet."""
    hashes = {}
    for path in paths:
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        hashes[path.name] = h.hexdigest()
    return hashes


def run_config(paths, root, protocol, prompts, **settings):
    hashes = fingerprint(paths)
    config = dict(protocol=protocol, dataset=str(root.resolve()), dataset_sha256=digest(hashes),
                  prompts_sha256=digest(prompts), **settings)
    return config, hashes


def check_checkpoint(prior, path, config, hashes, run_id):
    if (not isinstance(prior, dict) or prior.get("config") != config
            or type(prior.get("complete")) is not bool
            or not prior.get("run_id") or prior.get("input_sha256") != hashes[path.name]
            or (run_id and prior["run_id"] != run_id)):
        raise ValueError(f"incompatible checkpoint for {path.name}, use a new output path")
    return prior["run_id"]


def new_attempt(prior, config, input_hash, run_id):
    history = []
    if prior:
        previous = prior.copy()
        history = previous.pop("previous_attempts", []) + [previous]
    return dict(config=config, input_sha256=input_hash, run_id=run_id or uuid.uuid4().hex,
                complete=False, previous_attempts=history)


def skip_attempt(prior, retry_format_errors):
    if not prior:
        return False
    return prior.get("complete") is True or (prior.get("error_kind") == "format" and not retry_format_errors)


def checked_items(items):
    """Reject mixtures, including legacy entries mixed with identified runs."""
    identity = None
    for name, row in items:
        meta = row if isinstance(row, dict) else {}
        current = (meta.get("config"), meta.get("run_id"))
        if identity is not None and current != identity:
            raise ValueError(f"mixed inference configurations or runs at {name}")
        identity = current
        config, run_id = current
        if isinstance(config, dict) and "dataset_sha256" in config:
            if not run_id or not meta.get("input_sha256"):
                raise ValueError(f"missing run or input identity at {name}")
        yield name, row


def retried_format(row):
    return isinstance(row, dict) and any(
        old.get("error_kind") == "format" for old in row.get("previous_attempts", []))
