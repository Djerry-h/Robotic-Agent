"""Direct Responses API policy for the shared RoboDojo and RoboTwin interface."""

import base64
import io
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from XPolicyLab.model_template import ModelTemplate


SYSTEM = """Control the two robot arms in a simulator. The user gives the task and may revise it.
At each decision you receive current RGB camera views and the measured robot poses.
An arm pose is [x,y,z,qw,qx,qy,qz] in the simulator's action frame, with xyz in meters.
The gripper value is normalized: 0 closed, 1 open. The simulator executes your waypoint.
Return a single JSON object, e.g. {"left":{"xyz":[0.1,0.2,0.3],"gripper":"open"}}.
You can specify left, right, or both. Within an arm, xyz is an absolute waypoint, quat is
an optional [qw,qx,qy,qz] orientation, and gripper is "open", "close", or "keep".
Omit any arm or field you want to hold. Travel in small increments and check the new view.
Return {"done":true} when you want to stop changing the robot's state."""

SIDES = ("left", "right")


def vector(value, size):
    raw = np.asarray(value)
    if raw.shape != (size,) or raw.dtype.kind not in "fiu":
        raise ValueError(f"Expected a vector of {size} numbers")
    data = raw.astype(np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite robot coordinate")
    return data


def camera_content(vision, size):
    content = []
    calibration = {}
    for name, camera in sorted(vision.items()):
        if "color" not in camera:
            continue
        rgb = np.asarray(camera["color"])
        image = Image.fromarray(rgb).convert("RGB")
        native_size = list(image.size)
        image.thumbnail((size, size))
        stream = io.BytesIO()
        image.save(stream, "JPEG", quality=88)
        encoded = base64.b64encode(stream.getvalue()).decode("ascii")
        content.extend([
            {"type": "input_text", "text": f"RGB camera: {name}"},
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}"},
        ])
        matrices = {
            key: np.asarray(camera[key]).tolist()
            for key in ("intrinsic_matrix", "extrinsic_matrix", "extrinsics_matrix")
            if key in camera
        }
        calibration[name] = {
            "native_width_height": native_size,
            "image_width_height": list(image.size),
            **matrices,
        }
    if not content:
        raise ValueError("The benchmark returned no RGB cameras")
    return content, calibration


class Model(ModelTemplate):
    def __init__(self, cfg):
        super().__init__()
        if cfg.get("action_type") != "ee" or cfg.get("eval_batch"):
            raise ValueError("embodied_api requires single-environment end-effector control")
        self.model_name = os.getenv("EMBODIED_MODEL", "gpt-6.1-sol")
        self.effort = os.getenv("EMBODIED_REASONING_EFFORT", "max")
        self.api_base = os.getenv("EMBODIED_API_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.getenv("LIBERO_API_KEY")
        self.max_calls = int(cfg.get("max_api_calls", 40))
        self.image_size = int(cfg.get("image_size", 384))
        self.max_translation = float(cfg.get("max_translation_m", 0.10))
        if self.max_calls < 0 or self.image_size < 1 or not 0 < self.max_translation <= 0.25:
            raise ValueError("Invalid policy budget, image size or translation limit")
        if self.max_calls and not self.api_key:
            raise ValueError("Set LIBERO_API_KEY, or use max_api_calls=0 for a hold-only check")
        self.instruction_override = os.getenv("EMBODIED_INITIAL_INSTRUCTION")
        schedule_path = os.getenv("EMBODIED_INSTRUCTION_SCHEDULE")
        schedule = json.loads(Path(schedule_path).read_text(encoding="utf-8")) if schedule_path else []
        self.updates = {}
        for item in schedule:
            turn, message = item["after_actions"], item["instruction"]
            if type(turn) is not int or not 0 < turn < self.max_calls or not isinstance(message, str) or not message.strip():
                raise ValueError("Schedule entries require a positive after_actions within budget and a nonempty instruction")
            self.updates.setdefault(turn, []).append(message)
        self.trace_path = os.getenv("EMBODIED_POLICY_TRACE")
        self.episode = 0
        self.reset()

    def reset(self):
        self.episode += 1
        self.obs = None
        self.history = []
        self.calls = 0
        self.holding = False

    def update_obs(self, obs):
        self.obs = obs

    def trace(self, event, **data):
        entry = {"event": event, "episode": self.episode, "api_calls": self.calls, **data}
        if self.trace_path:
            with open(self.trace_path, "a", encoding="utf-8") as log:
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def reply(self):
        payload = {
            "model": self.model_name,
            "instructions": SYSTEM,
            "input": self.history,
            "max_output_tokens": 4096,
            "store": False,
        }
        if self.effort:
            payload["reasoning"] = {"effort": self.effort}
        request = Request(f"{self.api_base}/responses", data=json.dumps(payload).encode(), headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        })
        try:
            with urlopen(request, timeout=180) as response:
                answer = json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"Responses endpoint returned HTTP {error.code}") from None
        if answer.get("status", "completed") != "completed":
            raise RuntimeError(f"Responses API status: {answer.get('status')}")
        reply = "".join(
            block["text"]
            for item in answer.get("output", []) if item["type"] == "message"
            for block in item["content"] if block["type"] == "output_text"
        ).strip()
        self.trace("response", model=answer.get("model"), text=reply)
        if reply.startswith("```"):
            reply = reply.partition("\n")[2].rsplit("```", 1)[0]
        return json.loads(reply)

    def get_action(self):
        if self.obs is None:
            raise RuntimeError("update_obs must precede get_action")
        state = self.obs["state"]
        action = {}
        for side in SIDES:
            pose_key, gripper_key = f"{side}_ee_pose", f"{side}_ee_joint_state"
            action[pose_key] = vector(state[pose_key], 7)
            action[gripper_key] = vector(state[gripper_key], 1).clip(0, 1)
        if self.holding or self.calls == self.max_calls:
            if not self.holding:
                self.trace("budget_hold")
                self.holding = True
            return [action]

        if self.calls == 0:
            instruction = self.instruction_override or self.obs["instruction"]
            self.history.append({"role": "user", "content": instruction})
            self.trace("initial_instruction", instruction=instruction)
        for update in self.updates.get(self.calls, []):
            self.history.append({"role": "user", "content": update})
            self.trace("user_update", instruction=update)
        images, calibration = camera_content(self.obs["vision"], self.image_size)
        observation = {"robot": {key: val.tolist() for key, val in action.items()}, "cameras": calibration}
        self.history.append({"role": "user", "content": [
            {"type": "input_text", "text": "Simulator observation: " + json.dumps(observation)},
            *images,
        ]})
        self.calls += 1
        command = self.reply()
        # Keep dialogue and prior proprioception; send only the latest images on the next request.
        del self.history[-1]["content"][1:]
        self.history.append({"role": "assistant", "content": json.dumps(command)})
        if command == {"done": True}:
            self.holding = not any(turn >= self.calls for turn in self.updates)
            self.trace("model_done", holding=self.holding)
        else:
            self.apply_command(action, command)
        self.trace("action", action={key: val.tolist() for key, val in action.items()})
        return [action]

    def apply_command(self, action, command):
        if not isinstance(command, dict) or not set(command) <= set(SIDES):
            raise ValueError("Expected a left/right action or done")
        for side, fields in command.items():
            if not isinstance(fields, dict) or not set(fields) <= {"xyz", "quat", "gripper"}:
                raise ValueError(f"Invalid fields for {side} arm")
            pose = action[f"{side}_ee_pose"]
            if "xyz" in fields:
                delta = vector(fields["xyz"], 3) - pose[:3]
                distance = float(np.linalg.norm(delta))
                if distance > self.max_translation:
                    delta *= self.max_translation / distance
                pose[:3] += delta
            if "quat" in fields:
                quat = vector(fields["quat"], 4)
                norm = float(np.linalg.norm(quat))
                if norm < 1e-6 or not np.isfinite(norm):
                    raise ValueError("Invalid quaternion")
                pose[3:] = quat / norm
            gripper = fields.get("gripper", "keep")
            if gripper == "keep":
                continue
            if gripper not in ("open", "close"):
                raise ValueError(f"Invalid gripper value: {gripper}")
            action[f"{side}_ee_joint_state"][0] = float(gripper == "open")
