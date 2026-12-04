"""Replay the native actions at simulation speed and label instruction changes."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

from evaluate import CAMERAS, MotionController, skip_render
from timed_rollout import FPS, FRAME_SIZE, SCHEDULE, goals_for, scene


PAD = 16
WIDTH = 2 * FRAME_SIZE + 3 * PAD
HEIGHT = 660
IMAGES_Y = 88
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu")
HEAD = ImageFont.truetype(str(FONT_PATH / "DejaVuSans-Bold.ttf"), 24)
BODY = ImageFont.truetype(str(FONT_PATH / "DejaVuSans.ttf"), 15)


def video_frame(observation, phase, step, model_label, success=None):
    start, instruction = SCHEDULE[phase]
    frame = Image.new("RGB", (WIDTH, HEIGHT), "#101620")
    draw = ImageDraw.Draw(frame)
    draw.text((PAD, 10), "LIBERO-Spatial  /  Task 03", fill="#edf2fa", font=HEAD)
    draw.text((WIDTH - PAD, 16), model_label, anchor="rt", fill="#a9b7cb", font=BODY)
    draw.text((PAD, 43), f"t={start / FPS:g}s   {instruction}", fill="#edf2fa", font=BODY)
    for i, (label, key) in enumerate(zip(("External camera", "Wrist camera"), CAMERAS.values())):
        x = PAD + i * (FRAME_SIZE + PAD)
        draw.text((x, 65), label, fill="#65cbd9", font=BODY)
        frame.paste(Image.fromarray(observation[key][::-1, ::-1]), (x, IMAGES_Y))
    draw.text((PAD, 612), f"Simulation time  {step / FPS:05.2f} s", fill="#edf2fa", font=BODY)
    if success is not None:
        label = "Final goal reached" if success else "Final goal incomplete"
        draw.text((WIDTH - PAD, 612), label, anchor="rt", fill="#edf2fa", font=BODY)
    for i, (marker, _) in enumerate(SCHEDULE):
        x = PAD + i * 115
        color = "#65cbd9" if i == phase else "#a9b7cb"
        draw.text((x, 635), f"{marker / FPS:g}s  Instruction {i + 1}", fill=color, font=BODY)
    return frame


def replay(directory):
    trace = json.loads((directory / "trajectory.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    protocol = json.loads((directory / "protocol.json").read_text())
    model_label = f"{protocol['model']} ({protocol['effort']})"
    actions = trace["native_actions"]
    requested = {turn["step"]: turn["state"] for turn in trace["turns"]}
    boundaries = {step: i for i, (step, _) in enumerate(SCHEDULE)}
    assert [next(turn["step"] for turn in trace["turns"] if turn["phase"] == i + 1)
            for i in range(len(SCHEDULE))] == list(boundaries)
    assert len(actions) == summary["sim_steps"]
    partial_video = directory / "timed-partial.mp4"
    encoder = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(partial_video),
    ], stdin=subprocess.PIPE)
    try:
        with scene() as (env, obs):
            goals = goals_for(env)
            convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
            current_phase = 0
            for step in range(len(actions) + 1):
                if step in boundaries:
                    if step:
                        assert bool(goals[current_phase]()) == summary["phases"][current_phase]["success_at_end"]
                    current_phase = boundaries[step]
                    env.env._check_success = goals[current_phase]
                if step in requested:
                    if step:
                        obs = env.env._get_observations(force_update=True)
                    measured = MotionController.state(env, obs)
                    if measured != requested[step]:
                        raise RuntimeError(f"Replay state mismatch at step {step}: {measured} vs {requested[step]}")
                frames = {key: env.sim.render(camera_name=key.removesuffix("_image"), width=FRAME_SIZE,
                                               height=FRAME_SIZE)[::convention] for key in CAMERAS.values()}
                if step == len(actions):
                    assert bool(goals[-1]()) == summary["final_success"]
                    end_frame = video_frame(frames, current_phase, step, model_label, summary["final_success"])
                    encoder.stdin.write(end_frame.tobytes() * (2 * FPS))
                    end_frame.save(directory / "timed-preview.png")
                    break
                encoder.stdin.write(video_frame(frames, current_phase, step, model_label).tobytes())
                with skip_render(env):
                    obs, _, _, _ = env.step(np.asarray(actions[step]))
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the replay")
        partial_video.replace(directory / "LIBERO-Spatial-Task-03-Timed-Instructions.mp4")
        print(f"Replay verified: all three instruction times and {len(actions)} simulation steps", flush=True)
    finally:
        if not encoder.stdin.closed:
            encoder.stdin.close()
        if encoder.poll() is None:
            encoder.wait()


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
