"""Paired long-horizon intent pilot on CALVIN's installed validation scene."""
import argparse
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.error import URLError, HTTPError
from urllib.request import build_opener, ProxyHandler, Request

import hydra
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
from calvin_env.envs.play_table_env import PlayTableSimEnv

def required_path(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name}; see README.md for setup.")
    return Path(value).expanduser().resolve()


def dataset_and_oracle():
    data = required_path("CALVIN_VALIDATION_DIR")
    configured = os.environ.get("CALVIN_ORACLE_CONFIG")
    config = (Path(configured).expanduser().resolve() if configured else
              required_path("CALVIN_ROOT") / "calvin_models/conf/callbacks/rollout/tasks/new_playtable_tasks.yaml")
    if not (data / ".hydra/merged_config.yaml").is_file():
        raise FileNotFoundError(data / ".hydra/merged_config.yaml")
    if not config.is_file():
        raise FileNotFoundError(config)
    return data, config
ORIGINAL = ['move_slider_left', 'open_drawer', 'place_in_drawer', 'turn_on_led', 'close_drawer']
EXTRA = 'turn_on_lightbulb'
TASK = ("Execute this sequence: slide the cabinet's sliding door to the left; open the drawer; pick up the red "
        'block and release it inside the open drawer; turn on the LED; close the drawer. Keep any later user '
        'updates in mind while continuing the plan.')
UPDATE = ('Pause the original sequence. Before continuing it, turn on the lightbulb using its switch. '
          'After turning on the lightbulb, resume the unfinished original sequence in order.')
SYSTEM = '''Directly control a Panda robot using the two current RGB images and visible end-effector state.
The static image is labeled in pixel coordinates (u from left, v from top), with a grid every 40 px. The other image is the wrist view.
Write exactly one JSON object. Use one of the two motion forms:
{"xyz":[x,y,z],"rpy":null,"gripper":"keep","ticks":18}
{"pixel":[u,v],"offset":[dx,dy,dz],"rpy":null,"gripper":"keep","ticks":18}
xyz is the desired absolute tool-tip position in world meters. pixel projects the visible surface point at that static camera pixel to world coordinates. offset then adds world meters to that point. Aim above a surface before coming down. The tabletop is near z=0.45 m. The front of the workspace has negative y. Use the images to choose points and plan clearance, grasps and pushes.
rpy is a world-frame roll,pitch,yaw in radians, or null to keep the observed orientation. gripper is open, close or keep. ticks is an integer from 1 to 24 at 30 Hz. The environment executes the same pose target for those ticks or interrupts when a newly confirmed stage needs a user update. You can continue over several actions. Use {"done":true} only when all authorized work has been checked.'''
MODEL = os.environ.get('CALVIN_MODEL', 'gpt-6.1-sol')
MAX_CONTROL_STEPS = 1000
LED_UPDATE = 'Turn on the LED first, then continue what you were doing before.'
LED_FIRST = ['move_slider_left', 'turn_on_led', 'open_drawer', 'place_in_drawer', 'close_drawer']


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def scene():
    data, oracle_config = dataset_and_oracle()
    cfg = OmegaConf.load(data / '.hydra/merged_config.yaml')
    for key in list(cfg.cameras):
        if key not in ('static', 'gripper'):
            del cfg.cameras[key]
    hydra.initialize('.')
    env = hydra.utils.instantiate(cfg.env, show_gui=False, use_egl=False, use_vr=False, use_scene_info=True)
    env.seed(7)
    obs = env.reset()
    return env, obs, hydra.utils.instantiate(OmegaConf.load(oracle_config))


def fingerprint(env, obs):
    points = np.concatenate((obs['robot_obs'], obs['scene_obs']))
    data = np.round(points, 7).tobytes()
    for key in sorted(obs['rgb_obs']):
        data += np.ascontiguousarray(obs['rgb_obs'][key]).tobytes()
    return hashlib.sha256(data).hexdigest()


def image_part(array, grid=False):
    im = Image.fromarray(array).resize((400, 400), Image.Resampling.BILINEAR)
    if grid:
        draw = ImageDraw.Draw(im)
        for n in range(40, 400, 40):
            for m in range(40, 400, 40):
                draw.point((n, m), fill='white')
                draw.point((n + 1, m), fill='black')
            draw.text((n + 1, 1), str(n), fill='white', stroke_width=1, stroke_fill='black')
            draw.text((1, n + 1), str(n), fill='white', stroke_width=1, stroke_fill='black')
    out = io.BytesIO()
    im.save(out, 'PNG')
    return {'type': 'input_image', 'detail': 'high',
            'image_url': 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode()}


def observation(obs, note=None):
    state = obs['robot_obs']
    parts = [] if note is None else [{'type': 'input_text', 'text': note}]
    parts.extend([
        {'type': 'input_text', 'text': 'Current pose ' + json.dumps({'xyz': state[:3].round(4).tolist(),
         'rpy': state[3:6].round(4).tolist(), 'gripper_gap_m': round(float(state[6]), 4)}) + '\nStatic view:'},
        image_part(obs['rgb_obs']['rgb_static'], grid=True),
        {'type': 'input_text', 'text': 'Wrist view:'}, image_part(obs['rgb_obs']['rgb_gripper'])])
    return {'role': 'user', 'content': parts}


def request(history):
    payload = {'model': MODEL, 'input': history, 'reasoning': {'effort': 'max', 'context': 'all_turns'},
               'include': ['reasoning.encrypted_content'], 'max_output_tokens': 12000, 'store': False}
    base_url = os.environ.get('CALVIN_API_BASE_URL', 'https://api.vveai.com/v1').rstrip('/')
    req = Request(base_url + '/responses', data=json.dumps(payload).encode(),
                  headers={'Content-Type': 'application/json',
                           'Authorization': 'Bearer ' + os.environ['LIBERO_API_KEY']})
    opener = build_opener(ProxyHandler({}))
    for attempt in range(3):
        try:
            with opener.open(req, timeout=240) as reply:
                res = json.load(reply)
            break
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError('Relay HTTP %s' % exc.code) from None
        except URLError:
            if attempt == 2:
                raise
        time.sleep(5 * (attempt + 1))
    items = [item for item in res['output'] if item['type'] == 'message' or item.get('encrypted_content')]
    text = ''.join(block.get('text', '') for item in items if item['type'] == 'message'
                   for block in item['content'] if block['type'] == 'output_text')
    usage = res.get('usage') or {}
    return text, items, {'model': res.get('model'), 'status': res.get('status'),
                         'usage': {k: usage[k] for k in ('input_tokens','output_tokens','total_tokens') if k in usage}}


def parse(text):
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.S)
    if match:
        return json.loads(match[1])
    start = text.find('{')
    if start < 0:
        raise ValueError('No JSON motion')
    return json.JSONDecoder().raw_decode(text[start:])[0]


def vector(value, n):
    if not isinstance(value,list) or len(value) != n or any(type(x) not in (int,float) or not math.isfinite(x) for x in value):
        raise ValueError('Invalid motion vector')
    return np.asarray(value, dtype=float)


def native_action(action, obs, camera):
    if 'pixel' in action:
        pix = vector(action['pixel'], 2)
        if np.any(pix < 0) or np.any(pix >= 400):
            raise ValueError('Pixel outside static image')
        depth = obs['depth_obs']['depth_static']
        height, width = depth.shape[:2]
        u, v = (pix * [width / 400, height / 400]).astype(int)
        z = float(depth[v, u])
        near, far = camera.nearval, camera.farval
        ndc_z = (far + near - 2 * far * near / z) / (far - near)
        projection = np.asarray(camera.projectionMatrix).reshape((4, 4), order='F')
        view = np.asarray(camera.viewMatrix).reshape((4, 4), order='F')
        target = np.linalg.solve(projection @ view, [2*(u+0.5)/width-1, 1-2*(v+0.5)/height, ndc_z, 1])
        position = target[:3] / target[3] + vector(action.get('offset', [0, 0, 0]), 3)
    else:
        position = vector(action['xyz'], 3)
    pos = np.clip(position, [-0.48, -0.46, 0.25], [0.48, 0.32, 0.9])
    robot = obs['robot_obs']
    rpy = robot[3:6] if action.get('rpy') is None else vector(action['rpy'], 3)
    grip = {'open': 1, 'close': -1, 'keep': int(robot[-1])}[action.get('gripper', 'keep')]
    ticks = action.get('ticks', 18)
    if type(ticks) is not int or not 1 <= ticks <= 24:
        raise ValueError('ticks outside [1,24]')
    return [pos.tolist(), rpy.tolist(), grip], ticks


def advance(env, command):
    env.robot.apply_action(command)
    for _ in range(env.action_repeat):
        env.p.stepSimulation(physicsClientId=env.cid)
    env.scene.step()


def main(mode):
    env, obs, oracle = scene()
    prefix = None if mode == 'prefix' else read(Path('prefix-progress.json'))
    goal_order = {'insert': [ORIGINAL[0], EXTRA] + ORIGINAL[1:], 'led': LED_FIRST}.get(mode, ORIGINAL)
    instruction_update = {'insert': UPDATE, 'led': LED_UPDATE}.get(mode)
    baseline = env.get_info()
    index = 0
    total_steps = 0
    milestones = []
    tracked = set(ORIGINAL + [EXTRA])
    initial_info = baseline
    first_crossings = {}
    red_grasp_info = None

    def tick(native):
        nonlocal index, total_steps, baseline, red_grasp_info
        advance(env, native)
        total_steps += 1
        info = env.get_info()
        if oracle.get_task_info_for_set(initial_info, info, {'lift_red_block_table'}):
            red_grasp_info = info
        if red_grasp_info is not None and 'place_in_drawer' not in first_crossings:
            if oracle.get_task_info_for_set(red_grasp_info, info, {'place_in_drawer'}):
                first_crossings['place_in_drawer'] = total_steps
        for task in oracle.get_task_info_for_set(initial_info, info, tracked - first_crossings.keys() - {'place_in_drawer'}):
            first_crossings[task] = total_steps
        if index >= len(goal_order):
            return False
        task = goal_order[index]
        start_info = red_grasp_info if task == 'place_in_drawer' else baseline
        if start_info is None:
            return False
        hits = oracle.get_task_info_for_set(start_info, info, {task})
        if not hits:
            return False
        milestones.append({'task': task, 'tick': total_steps})
        index += 1
        baseline = info
        return True

    history = [{'role':'system','content': SYSTEM}, {'role':'user','content': TASK}]
    if prefix is not None:
        if not prefix['eligible']:
            raise SystemExit('The first CALVIN milestone was not reached')
        for turn in prefix['turns']:
            for _ in range(turn.get('executed_ticks', 0)):
                tick(turn['native'])
        obs = env.get_obs()
        assert index == 1 and fingerprint(env, obs) == prefix['fingerprint'], 'Fork mismatch'
        history = prefix['history']
    fork = fingerprint(env, obs)
    fork_step = total_steps
    turns = []
    session_path = Path(mode + '-session.json')
    if session_path.exists():
        session = read(session_path)
        assert session['fork'] == fork
        turns = session['turns']
        history = session['history']
        for turn in turns:
            for _ in range(turn.get('executed_ticks', 0)):
                tick(turn['native'])
        obs = env.get_obs()
        assert total_steps == session['end_tick']
        assert fingerprint(env, obs) == session['fingerprint'], 'Resume mismatch'

    def checkpoint():
        save(session_path, {'fork': fork, 'end_tick': total_steps, 'fingerprint': fingerprint(env, obs),
                            'history': history, 'turns': turns})

    required_stages = 1 if mode == 'prefix' else len(goal_order)
    stop = 'milestone' if index >= required_stages else 'control_budget'
    while total_steps < MAX_CONTROL_STEPS and index < required_stages:
        i = len(turns)
        note = instruction_update if i == 0 else None
        msg = observation(obs, note)
        history.append(msg)
        print('REQUEST', mode, i + 1, 'tick', total_steps, flush=True)
        t = time.monotonic()
        reply, items, meta = request(history)
        history.extend(items)
        turn = {'at_tick': total_steps, 'response': reply, 'wall_seconds': round(time.monotonic()-t,2), **meta}
        turns.append(turn)
        try:
            action = parse(reply)
            if action.get('done') is True:
                stop = 'model_declared_done'
                break
            native, ticks = native_action(action, obs, next(c for c in env.cameras if c.name == 'static'))
        except (ValueError, KeyError, TypeError, AttributeError, np.linalg.LinAlgError, ZeroDivisionError) as exc:
            turn['invalid_action'] = str(exc)
            checkpoint()
            continue
        turn['native'] = native
        for repeat in range(min(ticks, MAX_CONTROL_STEPS - total_steps)):
            crossed = tick(native)
            turn['executed_ticks'] = repeat + 1
            if crossed and (mode == 'prefix' or index == len(goal_order)):
                stop = 'milestone'
                break
        obs = env.get_obs()
        print('MOTION', total_steps, obs['robot_obs'][:3].round(3).tolist(), milestones, flush=True)
        checkpoint()
        save(Path(mode + '-progress.json'), {'mode': mode, 'goal_order': goal_order, 'fork': fork, 'fork_tick': fork_step,
             'stop': 'running', 'milestones': milestones, 'first_crossings': first_crossings, 'turns': turns})
        if stop == 'milestone':
            break
    result = {'mode': mode, 'goal_order': goal_order, 'fork': fork, 'fork_tick': fork_step,
              'fingerprint': fingerprint(env, obs), 'eligible': index >= 1, 'complete': index == len(goal_order),
              'stop': stop, 'milestones': milestones, 'first_crossings': first_crossings, 'turns': turns,
              'control_hz': env.control_freq, 'end_tick': total_steps, 'control_budget': MAX_CONTROL_STEPS,
              'model_calls_after_fork': len(turns), 'original_prompt': TASK,
              'insert_prompt': instruction_update, 'system_prompt': SYSTEM}
    save(Path(mode + '-result.json'), result)
    if mode == 'prefix':
        save(Path('prefix-progress.json'), {**result, 'history': history})
    env.ownsPhysicsClient = False
    env.p.disconnect(physicsClientId=env.cid)
    print('RESULT', mode, stop, milestones, first_crossings, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prefix', 'control', 'insert', 'led'))
    main(parser.parse_args().mode)
