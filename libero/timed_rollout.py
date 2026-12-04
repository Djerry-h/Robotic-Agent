"""Run the three user instructions on one continuous LIBERO trajectory."""

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from evaluate import (
    ENVIRONMENT_PROMPT, SYSTEM_TEMPLATE, JsonBlockProtocol, ModelAPI, ModelError,
    MotionController, observation_message, parse_action, skip_render,
)
from table_goal import INSTRUCTION as FIRST_INSTRUCTION, TASK_ID, TabletopGoal
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv


FPS = 20
FRAME_SIZE = 512
SEED = 7
TRIAL = 0
FINAL_STEP = 8 * FPS + 220
HOLD = [0.0] * 7
SCHEDULE = (
    (0, FIRST_INSTRUCTION),
    (4 * FPS, "Now put the bottle on the plate."),
    (8 * FPS, "Sorry, I misspoke. Put the bowl you just picked up on the plate."),
)
SYSTEM_TASK = (
    "Follow the latest task instruction in the user messages. A new task or correction replaces the previous one. "
    "Use the conversation history to resolve references to earlier actions. If you choose to wait for a new "
    "instruction, set every action quantity to 0."
)


@contextmanager
def scene():
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(TASK_ID), hard_reset=False,
                             camera_heights=FRAME_SIZE, camera_widths=FRAME_SIZE)
    try:
        env.seed(SEED)
        env.reset()
        env.set_init_state(suite.get_task_init_states(TASK_ID)[TRIAL])
        with skip_render(env):
            for _ in range(9):
                env.step([0.0] * 6 + [-1.0])
        observation, _, _, _ = env.step([0.0] * 6 + [-1.0])
        yield env, observation
    finally:
        env.close()


def goals_for(env):
    tabletop = TabletopGoal(env)
    on_plate = env.env._check_success

    def plate_and_released():
        if not on_plate():
            return False
        data = env.sim.data
        for index in range(data.ncon):
            contact = data.contact[index]
            if ((contact.geom1 in tabletop.bowl_geoms and contact.geom2 in tabletop.gripper_geoms)
                    or (contact.geom2 in tabletop.bowl_geoms and contact.geom1 in tabletop.gripper_geoms)):
                return False
        return True

    # The original scene has no bottle. This fact is only used for scoring.
    return (tabletop, lambda: False, plate_and_released)


def run(directory, api):
    directory.mkdir(parents=True, exist_ok=False)
    system = JsonBlockProtocol.system_prompt(SYSTEM_TEMPLATE, ENVIRONMENT_PROMPT, SYSTEM_TASK)
    history = [{"role": "system", "content": system}]
    phases, turns, native_actions = [], [], []
    config = {"task": TASK_ID, "initial_state": TRIAL, "seed": SEED, "control_hz": FPS,
              "camera_size": FRAME_SIZE, "model": api.args.model, "effort": api.args.effort,
              "final_step_limit": FINAL_STEP, "schedule": SCHEDULE, "system_prompt": system,
              "checkpoint": "8f1084e3132a39270c3a13ebe37270a43ece2a01"}
    (directory / "protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    def persist():
        report = {"phases": phases, "turns": turns, "native_actions": native_actions}
        temporary = directory / "trajectory.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(directory / "trajectory.json")

    with scene() as (env, observation):
        goals = goals_for(env)
        for index, (start, instruction) in enumerate(SCHEDULE):
            end = SCHEDULE[index + 1][0] if index + 1 < len(SCHEDULE) else FINAL_STEP
            goal = goals[index]
            env.env._check_success = goal
            if len(native_actions) != start:
                raise RuntimeError("The previous phase did not reach the instruction boundary")
            event = {"instruction": instruction, "start_step": start, "limit_step": end,
                     "goal_reached_step": start if goal() else None}
            phases.append(event)
            first_request = True
            waiting = False
            while len(native_actions) < end:
                step = len(native_actions)
                if waiting or (goal() and not first_request):
                    if index == len(SCHEDULE) - 1:
                        break
                    with skip_render(env):
                        for _ in range(end - step):
                            env.step(HOLD)
                            native_actions.append(HOLD)
                            if event["goal_reached_step"] is None and goal():
                                event["goal_reached_step"] = len(native_actions)
                    observation = env.env._get_observations(force_update=True)
                    break

                state = MotionController.state(env, observation)
                message = observation_message(observation, state)
                if first_request:
                    message["content"].insert(0, {"type": "input_text", "text": f"New task instruction: {instruction}"})
                    print(f"INSTRUCTION t={step / FPS:.2f}s: {instruction}", flush=True)
                    first_request = False
                history.append(message)
                print(f"REQUEST {len(turns) + 1} phase={index + 1} t={step / FPS:.2f}s", flush=True)
                request_start = time.monotonic()
                reply, response_items, usage = api(history)
                history.extend(response_items)
                turn = {"phase": index + 1, "step": step, "state": state,
                        "api_seconds": round(time.monotonic() - request_start, 3), **usage}
                turns.append(turn)

                if goal():
                    turn["motion"] = "already_reached"
                    waiting = True
                elif (usage.get("usage") or {}).get("total_tokens", 0) >= 256000:
                    turn["motion"] = "context_limit"
                    waiting = True
                else:
                    try:
                        action = parse_action(reply)
                    except (ValueError, OverflowError) as error:
                        turn.update(motion="no_action", parse_error=str(error), visible_answer=reply[-1200:])
                        waiting = True
                    else:
                        turn["action"] = action
                        if not any(value for part in action.values() for value in part.values()):
                            turn["motion"] = "wait_requested"
                            waiting = True
                        else:
                            with skip_render(env):
                                observation, commands, _, _, motion = MotionController(env, observation, action).move(end - step)
                            native_actions.extend(commands)
                            if not commands:
                                raise RuntimeError("The motion controller did not advance simulation time")
                            turn.update(motion=motion, steps=len(commands))
                            if goal() and event["goal_reached_step"] is None:
                                event["goal_reached_step"] = len(native_actions)
                            observation = env.env._get_observations(force_update=True)
                print(f"ACTION {len(turns)} {turn['motion']} -> t={len(native_actions) / FPS:.2f}s", flush=True)
                persist()

            event["end_step"] = len(native_actions)
            event["success_at_end"] = bool(goal())
            print(f"PHASE {index + 1} done t={len(native_actions) / FPS:.2f}s success={bool(goal())}", flush=True)
            persist()

    result = {"final_success": phases[-1]["success_at_end"], "sim_steps": len(native_actions),
              "api_calls": len(turns), "total_tokens": sum((turn.get("usage") or {}).get("total_tokens", 0) for turn in turns),
              "phases": phases}
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=os.getenv("LIBERO_MODEL", "gpt-6.1-sol"))
    parser.add_argument("--base-url", default=os.getenv("LIBERO_API_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--effort", default="max")
    parser.add_argument("--direct", action="store_true")
    options = parser.parse_args()
    key = os.environ.get("LIBERO_API_KEY", "").strip()
    if not key:
        parser.error("set LIBERO_API_KEY")
    args = argparse.Namespace(model=options.model, effort=options.effort, base_url=options.base_url, direct=options.direct,
                              replay_reasoning=True, max_tokens=32768, api_retries=2, timeout=240)
    try:
        run(options.output, ModelAPI(args, key))
    except ModelError as error:
        raise SystemExit(str(error)) from None
