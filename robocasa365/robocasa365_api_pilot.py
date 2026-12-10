"""Direct vision-language-model control of an official RoboCasa365 task."""

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from robocasa.utils.env_utils import create_env
from robosuite.utils import camera_utils


CAMERAS = ('robot0_agentview_left', 'robot0_agentview_right', 'robot0_eye_in_hand')
CAMERA_NAMES = ('left', 'right', 'wrist')
SIZE = 384
MODEL = os.environ.get('ROBOCASA_MODEL', 'gpt-6.1-sol')
EFFORT = os.environ.get('ROBOCASA_EFFORT', 'max')
SEED = 7
SYSTEM = '''Control a PandaOmron in a simulated kitchen. Each turn you receive the current TCP pose and
three RGB views, with a square marking the projection of the gripper TCP when visible. Each image is 384 by 384.
Choose a single next manipulator waypoint. Reply with only one JSON object in one of these forms:
{"camera":"left","pixel":[u,v],"offset":[dx,dy,dz],"rpy":null,"gripper":"keep","ticks":16}
{"xyz":[x,y,z],"rpy":null,"gripper":"keep","ticks":16}
In the first form the chosen camera can be left, right or wrist. Pixel (u,v) uses u from the left and v from the top.
The visible surface at that pixel is projected to world XYZ, and offset is added in world meters. Aim at free-space
waypoints as needed. The second form is absolute world XYZ in meters. Rpy is world-frame roll, pitch and yaw in radians,
or null to keep the current orientation. Gripper is open, close or keep. Ticks is an integer from 1 to 24, at 20 Hz.
The base stays in its initial area for this pilot. You may plan a sequence of waypoints using observations and the user's
instruction. Use {"done":true} when you have visually checked that the task is complete.'''
RGB_ONLY_SYSTEM = '''Control a PandaOmron in a simulated kitchen. Each turn you receive the current TCP pose
and three 384 by 384 RGB views. When visible, a square marks the current TCP projection.
Choose a single next manipulator waypoint. Reply with only one JSON object:
{"xyz":[x,y,z],"rpy":null,"gripper":"keep","ticks":16}
XYZ is absolute world position in meters. Rpy is world-frame roll, pitch and yaw in radians,
or null to keep the current orientation. Gripper is open, close or keep. Ticks is an integer
from 1 to 24, at 20 Hz. The robot base stays fixed. Use {"done":true} once you have visually
checked that the task is complete.'''


def api(history):
    payload = {'model': MODEL, 'input': history, 'reasoning': {'effort': EFFORT, 'context': 'all_turns'},
               'include': ['reasoning.encrypted_content'], 'max_output_tokens': 12000, 'store': False}
    endpoint = os.environ.get('ROBOCASA_API_BASE_URL', 'https://api.openai.com/v1')
    req = Request(endpoint.rstrip('/') + '/responses', data=json.dumps(payload).encode(),
                  headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['LIBERO_API_KEY']})
    opener = build_opener(ProxyHandler({}))
    for attempt in range(4):
        try:
            with opener.open(req, timeout=180) as response:
                result = json.load(response)
            break
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f'Relay HTTP {error.code}') from None
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
        time.sleep(4 * 2 ** attempt)
    items = [item for item in result['output'] if item['type'] == 'message' or item.get('encrypted_content')]
    reply = ''.join(block['text'] for item in items if item['type'] == 'message'
                    for block in item['content'] if block['type'] == 'output_text')
    assert result.get('model') == MODEL, 'Unexpected relay model label'
    return reply, items


def parse(reply):
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', reply, re.S)
    if match:
        return json.loads(match[1])
    start = reply.find('{')
    if start < 0:
        raise ValueError('No JSON object in response')
    return json.JSONDecoder().raw_decode(reply[start:])[0]


def vector(value, count):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (count,) or not np.isfinite(arr).all():
        raise ValueError('Invalid pose vector')
    return arr


class Kitchen:
    def __init__(self, task, seed, *, rgb_only=False):
        self.rgb_only = rgb_only
        self.system_prompt = RGB_ONLY_SYSTEM if rgb_only else SYSTEM
        np.random.seed(seed)
        self.env = create_env(task, seed=seed, split='target', robots='PandaOmron', camera_names=list(CAMERAS),
                              camera_widths=SIZE, camera_heights=SIZE, camera_depths=not rgb_only,
                              obj_registries=('lightwheel',), render_onscreen=False, generative_textures=False)
        self.obs = self.env.reset()
        self.sim = self.env.sim
        self.robot = self.env.robots[0]
        self.composite = self.robot.composite_controller
        self.controller = self.composite.part_controllers['right']
        self.controller.set_goal_update_mode('achieved')
        self.eef_id = self.robot.eef_site_id['right']
        self.last_gripper = -1.0
        self.steps = 0

    def tcp(self):
        return self.sim.data.site_xpos[self.eef_id].copy(), self.sim.data.site_xmat[self.eef_id].reshape(3,3).copy()

    def camera_transform(self, cam):
        return camera_utils.get_camera_transform_matrix(self.sim, cam, SIZE, SIZE)

    def rgb(self, cam):
        return Image.fromarray(self.obs[cam + '_image'][::-1].copy())

    def model_image(self, cam):
        image = self.rgb(cam)
        draw = ImageDraw.Draw(image)
        for n in range(40, SIZE, 40):
            draw.text((n, 1), str(n), fill='white', stroke_width=1, stroke_fill='black')
            draw.text((1, n), str(n), fill='white', stroke_width=1, stroke_fill='black')
        position, _ = self.tcp()
        projected = self.camera_transform(cam) @ np.r_[position, 1]
        if projected[2] > 0:
            u, v = (projected[:2] / projected[2]).tolist()
            if 4 < u < SIZE - 4 and 4 < v < SIZE - 4:
                draw.rectangle((u-5,v-5,u+5,v+5), outline='#ffef20',width=2)
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=92)
        data = base64.b64encode(buffer.getvalue()).decode('ascii')
        return {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,' + data, 'detail': 'high'}

    def observation(self, note=None):
        position, matrix = self.tcp()
        rpy = Rotation.from_matrix(matrix).as_euler('xyz')
        status = {'tcp_xyz_world_m': position.round(4).tolist(), 'tcp_rpy_world_rad': rpy.round(4).tolist(),
                  'gripper_qpos': np.asarray(self.obs.get('robot0_gripper_qpos', [])).round(4).tolist(),
                  'previous_gripper_command': 'close' if self.last_gripper > 0 else 'open'}
        items = [{'type': 'input_text', 'text': json.dumps(status)}]
        if note:
            items.insert(0, {'type': 'input_text', 'text': note})
        for label, cam in zip(CAMERA_NAMES, CAMERAS):
            items.extend([{'type': 'input_text', 'text': f'Camera {label}'}, self.model_image(cam)])
        return {'role': 'user', 'content': items}

    def waypoint(self, action):
        current, matrix = self.tcp()
        if 'pixel' in action:
            if self.rgb_only:
                raise ValueError('RGB-only mode requires an absolute xyz waypoint')
            u, v = vector(action['pixel'], 2)
            if not (0 < u < SIZE-1 and 0 < v < SIZE-1):
                raise ValueError('Pixel must be inside the image')
            cam = CAMERAS[CAMERA_NAMES.index(action['camera'])]
            depth = self.obs[cam + '_depth'][::-1].reshape((SIZE, SIZE))
            depth_m = float(camera_utils.get_real_depth_map(self.sim, depth[int(round(v)), int(round(u))]))
            goal = (np.linalg.inv(self.camera_transform(cam)) @ [u*depth_m, v*depth_m, depth_m, 1])[:3]
            goal += vector(action.get('offset', [0, 0, 0]), 3)
        else:
            goal = vector(action['xyz'], 3)
        if not np.isfinite(goal).all():
            raise ValueError('Non-finite target')
        delta = goal - current
        distance = float(np.linalg.norm(delta))
        if distance > .50:
            goal = current + delta * (.50 / distance)
        desired = matrix if action.get('rpy') is None else Rotation.from_euler('xyz', vector(action['rpy'], 3)).as_matrix()
        grip = {'close': 1.0, 'open': -1.0, 'keep': self.last_gripper}[action.get('gripper', 'keep')]
        ticks = action.get('ticks', 16)
        if type(ticks) is not int or not 1 <= ticks <= 24:
            raise ValueError('ticks must be an integer in [1,24]')
        return goal, desired, grip, ticks

    def command(self, goal, desired, grip):
        position, matrix = self.tcp()
        axes = self.controller.origin_ori
        if axes is None:
            axes = np.eye(3)
        world_error = Rotation.from_matrix(desired @ matrix.T).as_rotvec()
        change = np.r_[axes.T @ (goal - position), axes.T @ world_error]
        arm = np.clip(.8 * change / self.controller.output_max, -1, 1)
        command = np.zeros(self.env.action_dim)
        indexes = self.composite._action_split_indexes
        lo, hi = indexes['right']
        command[lo:hi] = arm
        lo, hi = indexes['right_gripper']
        command[lo:hi] = grip
        command[-1] = -1
        return command

    def step(self, native):
        self.obs, _, _, _ = self.env.step(native)
        self.steps += 1

    def digest(self):
        return hashlib.sha256(self.sim.get_state().flatten().tobytes()).hexdigest()


def screen(kitchen, task, status):
    image = Image.new('RGB', (1152, 454), '#14242e')
    draw = ImageDraw.Draw(image)
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    title = ImageFont.truetype(font_path, 22)
    small = ImageFont.truetype(font_path, 14)
    draw.text((12, 8), f'RoboCasa365 | {task} | {MODEL} ({EFFORT})', font=title, fill='white')
    draw.text((865, 12), f'{kitchen.steps/20:05.2f} s | {status}', font=small, fill='#bce6ef')
    for i, (label, cam) in enumerate(zip(CAMERA_NAMES, CAMERAS)):
        x = i*SIZE
        image.paste(kitchen.rgb(cam), (x, 43))
        draw.text((x+11, 431), label.upper() + ' CAMERA', font=small, fill='#bce6ef')
    return image


def encoder(path):
    return subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
       '-s', '1152x454', '-r', '20', '-i', '-', '-c:v', 'libx264', '-crf', '20', '-threads', '3',
       '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path], stdin=subprocess.PIPE)


def record(kitchen, task, report):
    assert kitchen.digest() == report['initial_state_sha256'], 'Initial simulator state differs'
    ffmpeg = encoder('robocasa365-api-replay.mp4')
    try:
        ffmpeg.stdin.write(screen(kitchen, task, 'Start').tobytes())
        for native in report['native_actions']:
            kitchen.step(np.asarray(native))
            ffmpeg.stdin.write(screen(kitchen, task, 'Executing').tobytes())
        assert kitchen.digest() == report['final_state_sha256'], 'Final simulator state differs'
        assert bool(kitchen.env._check_success()) == report['success'], 'Final task verdict differs'
        frame = screen(kitchen, task, 'Success' if report['success'] else 'Trial ended')
        for _ in range(40):
            ffmpeg.stdin.write(frame.tobytes())
    finally:
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError('Video encoding failed')
    print('VERIFIED replay', kitchen.steps, report['success'], flush=True)


def rollout(kitchen, opts, video):
    language = kitchen.env.get_ep_meta()['lang']
    history = [{'role': 'system', 'content': kitchen.system_prompt}, {'role': 'user', 'content': language}]
    turns, actions = [], []
    initial = kitchen.digest()
    stop = 'control_budget'
    success = False
    config = {'task': opts.task, 'seed': opts.seed, 'instruction': language, 'model': MODEL, 'effort': EFFORT,
              'benchmark_split': 'target', 'object_registries': ['lightwheel'], 'base_commands': 'fixed',
              'control_hz': 20, 'control_step_budget': opts.steps, 'initial_state_sha256': initial,
              'rgb_only': kitchen.rgb_only}
    video.write(screen(kitchen, opts.task, 'Start').tobytes())
    while kitchen.steps < opts.steps:
        print('API', len(turns)+1, 'step', kitchen.steps, flush=True)
        history.append(kitchen.observation())
        start = time.monotonic()
        reply, items = api(history)
        history.extend(items)
        turn = {'step': kitchen.steps, 'reply': reply, 'wall_seconds': round(time.monotonic()-start,3)}
        turns.append(turn)
        try:
            action = parse(reply)
            if action.get('done') is True:
                stop = 'model_declared_done'
                break
            goal, rotation, grip, ticks = kitchen.waypoint(action)
            turn['target_xyz'] = goal.tolist()
        except (KeyError, TypeError, AttributeError, ValueError, np.linalg.LinAlgError) as error:
            turn['invalid_action'] = str(error)
            goal, rotation = kitchen.tcp()
            grip, ticks = kitchen.last_gripper, 1
        kitchen.last_gripper = grip
        for _ in range(min(ticks, opts.steps-kitchen.steps)):
            native = kitchen.command(goal, rotation, grip)
            kitchen.step(native)
            actions.append(native.tolist())
            video.write(screen(kitchen, opts.task, 'Executing').tobytes())
            if kitchen.env._check_success():
                success, stop = True, 'official_success'
                break
        print('MOTION', kitchen.steps, kitchen.tcp()[0].round(3), 'success', success, flush=True)
        Path('rollout-progress.json').write_text(json.dumps({**config, 'turns': turns, 'native_actions': actions}))
        if success:
            break
    result = {**config, 'ok': True, 'success': bool(kitchen.env._check_success()), 'steps': kitchen.steps,
              'api_calls': len(turns), 'stop': stop, 'final_state_sha256': kitchen.digest(), 'turns': turns,
              'native_actions': actions}
    Path('robocasa365-api-results.json').write_text(json.dumps(result, indent=2)+'\n')
    frame = screen(kitchen, opts.task, 'Success' if result['success'] else 'Trial ended').tobytes()
    for _ in range(30):
        video.write(frame)
    print('RESULT', result['success'], result['steps'], result['stop'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('check', 'run', 'render'))
    parser.add_argument('--task', default='CloseDrawer')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--steps', type=int, default=380)
    parser.add_argument('--rgb-only', action='store_true', help='Disable camera depth and use absolute XYZ actions')
    opts = parser.parse_args()
    report = json.loads(Path('robocasa365-api-results.json').read_text()) if opts.mode == 'render' else None
    rgb_only = report.get('rgb_only', False) if report is not None else opts.rgb_only
    kitchen = Kitchen(opts.task, opts.seed, rgb_only=rgb_only)
    try:
        if opts.mode == 'check':
            print('READY', opts.task, kitchen.env.get_ep_meta()['lang'], kitchen.composite._action_split_indexes,
                  kitchen.env.action_dim, kitchen.controller.input_ref_frame, kitchen.tcp()[0], flush=True)
            screen(kitchen, opts.task, 'Start').save('scene-check.png')
            print('OBS', [(key, value.shape) for key, value in kitchen.obs.items() if 'depth' in key], flush=True)
        elif opts.mode == 'run':
            video = encoder('robocasa365-api-live.mp4')
            try:
                rollout(kitchen, opts, video.stdin)
            finally:
                video.stdin.close()
                if video.wait():
                    raise RuntimeError('Video encoding failed')
        else:
            record(kitchen, opts.task, report)
    finally:
        kitchen.env.close()


if __name__ == '__main__':
    main()
