"""Evaluate a vision-language API as the policy in LIBERO."""

import argparse
import base64
import io
import json
import os
import re
import time
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from protocol import JsonBlockProtocol
from vendor.pear.controller import MotionController


STEP_LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
CAMERAS = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}
PROMPT_DIRECTORY = Path(__file__).resolve().parent
SYSTEM_TEMPLATE = (PROMPT_DIRECTORY / "system_prompt.md").read_text(encoding="utf-8").strip()
ENVIRONMENT_PROMPT = (PROMPT_DIRECTORY / "environment_prompt.md").read_text(encoding="utf-8").strip()
TURN_REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
PEAR_COMMIT = "b8dbee647068c3e5bfec389e7236d0b29174e6ef"
LIBERO_COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
CAMERA_SIDES = {"left": "right", "right": "left"}


class ModelError(RuntimeError):
    def __init__(self, message, *, retryable=False):
        super().__init__(message)
        self.retryable = retryable


class ModelAPI:
    def __init__(self, args, key):
        self.args = args
        self.key = key
        self.opener = build_opener(ProxyHandler({})) if args.direct else build_opener()

    def __call__(self, messages):
        for attempt in range(self.args.api_retries + 1):
            try:
                return self.request(messages)
            except ModelError as error:
                if not error.retryable or attempt == self.args.api_retries:
                    raise
                delay = 5 * (2 ** attempt)
                print(f"API retry in {delay}s ({error})", flush=True)
                time.sleep(delay)

    def request(self, messages):
        args = self.args
        reasoning = {"effort": args.effort, "context": "all_turns"} if args.replay_reasoning else {"effort": args.effort}
        payload = {"model": args.model, "input": messages, "reasoning": reasoning,
                   "max_output_tokens": args.max_tokens, "store": False}
        if args.replay_reasoning:
            payload["include"] = ["reasoning.encrypted_content"]
        request = Request(args.base_url.rstrip("/") + "/responses", json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        request.add_unredirected_header("Authorization", f"Bearer {self.key}")
        try:
            with self.opener.open(request, timeout=args.timeout) as response:
                result = json.load(response)
        except HTTPError as error:
            # Report only bounded identifier fields from provider errors.
            with error:
                try:
                    detail = json.loads(error.read(16384)).get("error") or {}
                    info = [detail.get(name) for name in ("code", "param", "type")]
                except (ValueError, AttributeError):
                    info = []
            labels = "/".join(s for s in info if isinstance(s, str) and re.fullmatch(r"[\w.\[\]-]{1,64}", s))
            message = f"API returned HTTP {error.code}" + (f" ({labels})" if labels else "")
            raise ModelError(message, retryable=error.code in {429, 500, 502, 503, 504}) from None
        except (URLError, TimeoutError, OSError) as error:
            raise ModelError(f"API connection failed ({type(error).__name__})", retryable=True) from None
        except ValueError:
            raise ModelError("API response was not valid JSON") from None

        try:
            output = result["output"]
            reply = "".join(part["text"] for item in output if item["type"] == "message"
                            for part in item["content"] if part["type"] == "output_text")
            encrypted = [item for item in output if item["type"] == "reasoning" and item.get("encrypted_content")]
            if result.get("status") == "failed":
                raise ModelError("Provider marked the response as failed")
            # Replay full output items when they are self-contained. Explicit text is portable across relay backends.
            history_items = [item for item in output if item["type"] == "message" or item in encrypted] if encrypted else [
                {"role": "assistant", "content": reply}]
            return reply, history_items, {"model": result.get("model"), "usage": result.get("usage"),
                "status": result.get("status"), "reasoning_context": (result.get("reasoning") or {}).get("context"),
                "encrypted_items": len(encrypted)}
        except (AttributeError, IndexError, KeyError, TypeError):
            raise ModelError("API response did not match the selected protocol") from None


def parse_action(reply):
    blocks = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(reply)
    if not blocks:
        raise ValueError("no fenced JSON action")
    action = json.loads(blocks[-1])
    JsonBlockProtocol.check_action(action, MotionController.SCHEMA)
    return action


def observation_message(observation, state):
    from PIL import Image

    content = [{"type": "input_text", "text": JsonBlockProtocol.turn_text(state, TURN_REMINDER)}]
    for name, key in CAMERAS.items():
        image = Image.fromarray(observation[key][::-1, ::-1])
        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG")
            data = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        content.append({"type": "input_text", "text": f"[{name}]"})
        content.append({"type": "input_image", "image_url": data, "detail": "high"})
    return {"role": "user", "content": content}


@lru_cache(maxsize=8)
def blank_frame(width=None, height=None, *, depth=False, **_):
    frame = np.zeros((height or 1, width or 1, 3), dtype=np.uint8)
    return (frame, np.zeros(frame.shape[:2], dtype=np.float32)) if depth else frame


@contextmanager
def skip_render(env):
    render = env.sim.render
    env.sim.render = blank_frame
    try:
        yield
    finally:
        env.sim.render = render


def rollout(env, task, initial_state, api, args):
    env.seed(args.seed)
    env.reset()
    env.set_init_state(initial_state)
    with skip_render(env):
        for _ in range(9):
            env.step([0.0] * 6 + [-1.0])
    observation, _, _, _ = env.step([0.0] * 6 + [-1.0])

    instruction = re.sub(r"\b(left|right)\b", lambda match: CAMERA_SIDES[match[0]], task.language)
    prompt = JsonBlockProtocol.system_prompt(SYSTEM_TEMPLATE, ENVIRONMENT_PROMPT, instruction)
    steps = 0
    log = []
    history = [{"role": "system", "content": prompt}]
    success = bool(env.check_success())
    reason = "success" if success else "turn_limit"
    step_limit = STEP_LIMITS[args.suite]
    for turn in range(args.max_turns):
        if success:
            break
        state = MotionController.state(env, observation)
        history.append(observation_message(observation, state))
        print(f"Request {turn + 1} at simulation step {steps}/{step_limit} (history items {len(history)})", flush=True)
        start = time.monotonic()
        reply, output_items, metadata = api(history)
        record = {"turn": turn + 1, "state": state, "api_seconds": round(time.monotonic() - start, 3), **metadata}
        log.append(record)
        if (metadata.get("usage") or {}).get("total_tokens", 0) >= args.context_tokens:
            reason = "context_limit"
            record["action_valid"] = False
            break
        try:
            action = parse_action(reply)
        except (ValueError, OverflowError) as error:
            reason = "invalid_action"
            record["action_valid"] = False
            record["action_error"] = str(error)
            break

        with skip_render(env):
            observation, native_actions, _, done, feedback = MotionController(env, observation, action).move(step_limit - steps)
        steps += len(native_actions)
        record.update(action_valid=True, action=action, motion=feedback, sim_steps=len(native_actions))
        success = bool(env.check_success())
        print(f"Action {turn + 1} ({feedback}) took {len(native_actions)} steps, total {steps}/{step_limit}, "
              f"API {record['api_seconds']:.1f}s, reasoning {metadata['reasoning_context'] or 'unspecified'} "
              f"(encrypted items {metadata['encrypted_items']})", flush=True)
        if success or done or steps >= step_limit:
            reason = "success" if success else "step_limit" if steps >= step_limit else "simulator_done"
            break
        history.extend(output_items)
        observation = env.env._get_observations(force_update=True)

    return {"success": success, "termination": reason, "sim_steps": steps, "api_calls": len(log), "turns": log}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=os.getenv("LIBERO_API_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--direct", action="store_true", help="connect directly when the inherited proxy is unavailable")
    parser.add_argument("--effort", default="max", help="provider reasoning effort")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--context-tokens", type=int, default=256000)
    parser.add_argument("--replay-reasoning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--api-retries", type=int, default=2, help="additional attempts for transient API errors")
    parser.add_argument("--suite", choices=tuple(STEP_LIMITS), default="libero_spatial")
    parser.add_argument("--task", type=int, action="append", help="task index, repeatable; omission selects the suite")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1, help="initial states per task")
    parser.add_argument("--max-turns", type=int, default=32, help="maximum API requests per episode")
    parser.add_argument("--size", type=int, default=512, help="width and height for each image")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True, help="new directory for evaluation logs")
    args = parser.parse_args()
    if min(args.episodes, args.max_turns, args.max_tokens, args.timeout, args.size, args.context_tokens) <= 0 or min(args.start, args.api_retries) < 0:
        parser.error("episode and API limits must be positive; start and retries must be nonnegative")
    key = os.getenv("LIBERO_API_KEY", "").strip()
    if not key:
        parser.error("set LIBERO_API_KEY for the selected endpoint")
    endpoint = urlsplit(args.base_url)
    if not endpoint.hostname or endpoint.query or endpoint.fragment or endpoint.username or endpoint.password:
        parser.error("use an API base URL such as https://api.openai.com/v1")
    if endpoint.scheme != "https" and not (endpoint.scheme == "http" and endpoint.hostname in {"localhost", "127.0.0.1", "::1"}):
        parser.error("use HTTPS for remote APIs")

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = list(dict.fromkeys(args.task)) if args.task else list(range(suite.n_tasks))
    task_states = {}
    for task_id in task_ids:
        if not 0 <= task_id < suite.n_tasks:
            parser.error(f"task index {task_id} is outside {args.suite}")
        states = suite.get_task_init_states(task_id)
        if args.start + args.episodes > len(states):
            parser.error(f"task {task_id} has {len(states)} initial states")
        task_states[task_id] = states

    args.output.mkdir(parents=True, exist_ok=False)
    config = {key: value for key, value in vars(args).items() if key not in {"output", "task"}}
    config.update(tasks=task_ids, step_limit=STEP_LIMITS[args.suite], system_template=SYSTEM_TEMPLATE,
                  environment_prompt=ENVIRONMENT_PROMPT, history="all", image_encoding="png",
                  camera_detail="high", api="responses", pear_commit=PEAR_COMMIT, libero_commit=LIBERO_COMMIT,
                  robosuite=version("robosuite"), mujoco=version("mujoco"))
    (args.output / "protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    api = ModelAPI(args, key)
    completed = successes = calls = 0
    task_counts = {}
    with (args.output / "episodes.jsonl").open("w", encoding="utf-8", buffering=1) as report:
        for task_id in task_ids:
            task = suite.get_task(task_id)
            env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_id),
                                     camera_heights=args.size, camera_widths=args.size, hard_reset=False)
            try:
                task_counts[task_id] = {"successes": 0, "episodes": 0}
                for trial in range(args.start, args.start + args.episodes):
                    result = rollout(env, task, task_states[task_id][trial], api, args)
                    report.write(json.dumps({"task": task_id, "instruction": task.language,
                                             "initial_state": trial, **result}) + "\n")
                    completed += 1
                    successes += result["success"]
                    calls += result["api_calls"]
                    task_counts[task_id]["episodes"] += 1
                    task_counts[task_id]["successes"] += result["success"]
                    print(f"task={task_id} state={trial} success={int(result['success'])} "
                          f"calls={result['api_calls']} reason={result['termination']}", flush=True)
            finally:
                env.close()
    summary = {"successes": successes, "episodes": completed, "success_rate": successes / completed,
               "api_calls": calls, "by_task": task_counts}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Success rate: {successes}/{completed} ({successes / completed:.1%})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ModelError, FileExistsError) as error:
        raise SystemExit(str(error)) from None
