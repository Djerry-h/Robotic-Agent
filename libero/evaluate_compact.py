"""Evaluate a vision-language API as the policy in LIBERO."""

import argparse
import base64
import io
import json
import math
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from vendor.pear.controller import MotionController


STEP_LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
CAMERAS = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}
SYSTEM_PROMPT = """Control the simulated Franka Panda arm to complete the given task.
Each observation contains the arm state and two images, labeled agentview and wrist.
The state is expressed in the robot base frame. +z is up. In agentview the base is
at the top, +x points toward the bottom, and +y points toward the left. In the
wrist image, when the gripper points straight down at yaw 0, +x points toward the
top and +y toward the right. The state uses centimeters and radians.
Return only one JSON action with exactly this structure:
{"arm":{"x":0,"y":0,"z":0,"roll":0,"pitch":0,"yaw":0},"gripper":{"width":0}}
The values are changes from the current state. Arm translation is in centimeters,
and fixed-axis roll, pitch and yaw changes are in radians. A positive width
change opens the gripper, negative closes it, and zero holds its current command.
The simulator reports new observations after executing each move and ends the
episode automatically on success."""


class ModelError(RuntimeError):
    pass


class ModelAPI:
    def __init__(self, args, key):
        self.args = args
        self.key = key
        self.opener = build_opener(ProxyHandler({})) if args.direct else build_opener()

    def __call__(self, messages):
        args = self.args
        payload = {"model": args.model}
        if args.api == "responses":
            path = "/responses"
            payload.update(input=messages, max_output_tokens=args.max_tokens, store=False)
            if args.effort:
                payload["reasoning"] = {"effort": args.effort}
        else:
            path = "/chat/completions"
            payload.update(messages=messages, max_tokens=args.max_tokens)
            if args.effort:
                payload["reasoning_effort"] = args.effort

        request = Request(args.base_url.rstrip("/") + path, json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        request.add_unredirected_header("Authorization", f"Bearer {self.key}")
        try:
            with self.opener.open(request, timeout=args.timeout) as response:
                result = json.load(response)
        except HTTPError as error:
            # Providers may include submitted credentials or content in their error bodies.
            error.close()
            raise ModelError(f"API returned HTTP {error.code}") from None
        except (URLError, TimeoutError, OSError) as error:
            raise ModelError(f"API connection failed ({type(error).__name__})") from None
        except ValueError:
            raise ModelError("API response was not valid JSON") from None

        try:
            if args.api == "responses":
                reply = "".join(part["text"] for item in result["output"] if item["type"] == "message"
                                for part in item["content"] if part["type"] == "output_text")
                status = result.get("status")
            else:
                choice = result["choices"][0]
                reply = choice["message"].get("content") or ""
                status = choice.get("finish_reason")
            if not isinstance(reply, str):
                raise TypeError
            return reply, {"model": result.get("model"), "usage": result.get("usage"), "status": status}
        except (AttributeError, IndexError, KeyError, TypeError):
            raise ModelError("API response did not match the selected protocol") from None


def parse_action(reply):
    text = reply.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[len("```json\n"):-3].strip()
    action = json.loads(text)
    schema = MotionController.SCHEMA
    if not isinstance(action, dict) or action.keys() != schema.keys():
        raise ValueError("expected an arm and a gripper")
    for part, fields in schema.items():
        values = action[part]
        if not isinstance(values, dict) or set(values) != set(fields):
            raise ValueError(f"incorrect {part} fields")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values.values()):
            raise ValueError(f"invalid {part} value")
    return action


def observation_message(observation, state, protocol, feedback):
    from PIL import Image

    responses = protocol == "responses"
    text_type = "input_text" if responses else "text"
    text = f"Arm state: {json.dumps(state)}"
    if feedback:
        text += f"\nPrevious motion: {feedback}."
    content = [{"type": text_type, "text": text}]
    for name, key in CAMERAS.items():
        image = Image.fromarray(observation[key][::-1, ::-1])
        with io.BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=92)
            data = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        content.append({"type": text_type, "text": name})
        if responses:
            content.append({"type": "input_image", "image_url": data})
        else:
            content.append({"type": "image_url", "image_url": {"url": data}})
    return {"role": "user", "content": content}


def rollout(env, task, initial_state, api, args):
    env.seed(args.seed)
    env.reset()
    env.set_init_state(initial_state)
    for _ in range(10):
        observation, _, _, _ = env.step([0.0] * 6 + [-1.0])

    prefix = [{"role": "system", "content": SYSTEM_PROMPT},
              {"role": "user", "content": f"Task: {task.language}"}]
    steps = 0
    log = []
    history = []
    feedback = None
    success = bool(env.check_success())
    reason = "success" if success else "turn_limit"
    step_limit = STEP_LIMITS[args.suite]
    for turn in range(args.max_turns):
        if success:
            break
        state = MotionController.state(env, observation)
        message = observation_message(observation, state, args.api, feedback)
        start = time.monotonic()
        reply, metadata = api(prefix + history + [message])
        record = {"turn": turn + 1, "state": state, "api_seconds": round(time.monotonic() - start, 3), **metadata}
        log.append(record)
        try:
            action = parse_action(reply)
        except (ValueError, OverflowError):
            reason = "invalid_action"
            record["action_valid"] = False
            break

        observation, native_actions, _, done, feedback = MotionController(env, observation, action).move(step_limit - steps)
        steps += len(native_actions)
        record.update(action_valid=True, action=action, motion=feedback, sim_steps=len(native_actions))
        success = bool(env.check_success())
        if success or done or steps >= step_limit:
            reason = "success" if success else "step_limit" if steps >= step_limit else "simulator_done"
            break
        if args.history:
            history = (history + [message, {"role": "assistant", "content": json.dumps(action)}])[-2 * args.history:]

    return {"success": success, "termination": reason, "sim_steps": steps, "api_calls": len(log), "turns": log}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api", choices=("chat", "responses"), default="chat")
    parser.add_argument("--base-url", default=os.getenv("LIBERO_API_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--direct", action="store_true", help="connect directly when the inherited proxy is unavailable")
    parser.add_argument("--effort", help="provider reasoning effort, when supported")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--suite", choices=tuple(STEP_LIMITS), default="libero_spatial")
    parser.add_argument("--task", type=int, action="append", help="task index, repeatable; omission selects the suite")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1, help="initial states per task")
    parser.add_argument("--max-turns", type=int, default=32, help="maximum API requests per episode")
    parser.add_argument("--history", type=int, default=2, help="prior observation/action pairs to include")
    parser.add_argument("--size", type=int, default=256, help="width and height for each image")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True, help="new directory for evaluation logs")
    args = parser.parse_args()
    if min(args.episodes, args.max_turns, args.max_tokens, args.timeout, args.size) <= 0 or min(args.start, args.history) < 0:
        parser.error("episode and API limits must be positive; start and history must be nonnegative")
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
    config.update(tasks=task_ids, step_limit=STEP_LIMITS[args.suite], system_prompt=SYSTEM_PROMPT)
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
