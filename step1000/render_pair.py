import argparse
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont
import calvin_intent as experiment

SIZE = (608, 504)
SMALL = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
MEDIUM = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 18)
LARGE = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 25)
TEXT = '#e4edf3'
QUIET = '#adbfc9'
MARK = {'control': '#7ad7ee', 'insert': '#ffca82'}
LABELS = {
    'move_slider_left': 'Slider left',
    'open_drawer': 'Drawer opened',
    'place_in_drawer': 'Red block placed',
    'turn_on_led': 'LED on',
    'turn_on_lightbulb': 'Bulb on',
    'close_drawer': 'Drawer closed'
}

def display(obs, result, tick, final_tick):
    mode = result['mode']
    accent = MARK[mode]
    img = Image.new('RGB', SIZE, '#14212a')
    d = ImageDraw.Draw(img)
    d.text((14, 13), 'Original plan' if mode == 'control' else 'Inserted instruction', font=LARGE, fill=TEXT)
    d.text((478, 18), f'{tick / 30:05.2f} s' if tick <= final_tick else 'END', font=MEDIUM, fill=QUIET)
    d.text((15, 51), 'CALVIN  /  GPT-6.1 Sol (max)  /  1000-step budget', font=SMALL, fill=QUIET)
    static = Image.fromarray(obs['rgb_obs']['rgb_static']).resize((408, 408), Image.Resampling.BICUBIC)
    wrist = Image.fromarray(obs['rgb_obs']['rgb_gripper']).resize((151, 151), Image.Resampling.BICUBIC)
    img.paste(static, (14, 82))
    img.paste(wrist, (437, 115))
    d.text((437, 88), 'Wrist camera', font=SMALL, fill=QUIET)
    d.line((437, 281, 587, 281), fill='#465c68', width=1)
    numbers = obs['scene_obs']
    slider = 'Left' if numbers[0] >= 0.15 else ('Right' if numbers[0] < 0.03 else 'Between')
    drawer = 'Open' if numbers[1] >= 0.12 else ('Closed' if numbers[1] < 0.04 else 'Between')
    d.text((437, 294), f'Slider   {slider}', font=SMALL, fill=TEXT)
    d.text((437, 319), f'Drawer  {drawer}', font=SMALL, fill=TEXT)
    d.text((437, 344), f'Bulb     {"On" if numbers[4] else "Off"}', font=SMALL, fill=accent if numbers[4] else TEXT)
    d.text((437, 369), f'LED      {"On" if numbers[5] else "Off"}', font=SMALL, fill=accent if numbers[5] else TEXT)
    seen = [row for row in result['milestones'] if row['tick'] <= tick]
    d.text((437, 410), f'Stages  {len(seen)}/{len(result["goal_order"])}', font=MEDIUM, fill=accent)
    last = LABELS[seen[-1]['task']] if seen else 'Approaching slider'
    d.text((437, 441), last, font=SMALL, fill=TEXT)
    by_task = {row['task']: row['tick'] for row in result['milestones']}
    bulb_tick = by_task.get('turn_on_lightbulb', final_tick + 1)
    drawer_tick = by_task.get('open_drawer', final_tick + 1)
    if mode == 'insert' and result['fork_tick'] <= tick < bulb_tick:
        d.rectangle((15, 436, 420, 491), fill='#202e36')
        d.text((24, 443), 'User update', font=MEDIUM, fill=accent)
        d.text((24, 469), 'Turn on the bulb, then resume the original plan.', font=SMALL, fill=TEXT)
    elif mode == 'insert' and bulb_tick <= tick < bulb_tick + 63:
        d.rectangle((15, 442, 420, 491), fill='#202e36')
        d.text((24, 456), 'Bulb on  /  Resume the original plan', font=MEDIUM, fill=accent)
    elif mode == 'insert' and drawer_tick <= tick < drawer_tick + 51:
        d.rectangle((15, 442, 420, 491), fill='#202e36')
        d.text((24, 456), 'Back to the original plan: drawer opened', font=MEDIUM, fill=accent)
    if tick >= final_tick:
        d.rectangle((15, 442, 420, 491), fill='#202e36')
        end_label = {'milestone': 'All stages reached', 'control_budget': '1000 control steps reached',
                     'model_declared_done': 'Model declared done'}[result['stop']]
        d.text((24, 456), end_label, font=MEDIUM, fill=accent)
    return img

def render(mode):
    data = experiment.read(Path('calvin-intent-results.json'))
    result = data['runs'][mode]
    final_tick = result['end_tick']
    video_end = max(row['end_tick'] for row in data['runs'].values()) + 60
    commands = [turn['native'] for row in [data['runs']['prefix'], result] for turn in row['turns']
                for _ in range(turn.get('executed_ticks', 0))]
    assert len(commands) == final_tick
    env, obs, _ = experiment.scene()
    encoder = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pixel_format',
        'rgb24', '-video_size', '%dx%d' % SIZE, '-framerate', '15', '-i', 'pipe:0', '-an',
        '-c:v', 'libx264', '-threads', '2', '-crf', '19', '-pix_fmt', 'yuv420p', mode + '-panel.mp4'],
        stdin=subprocess.PIPE)
    previous = 0
    for tick in range(0, video_end + 2, 2):
        arrived = min(tick, final_tick)
        for action_index in range(previous, arrived):
            experiment.advance(env, commands[action_index])
            if action_index + 1 in (result['fork_tick'], final_tick):
                checkpoint = env.get_obs()
                expected = result['fork'] if action_index + 1 == result['fork_tick'] else result['fingerprint']
                assert experiment.fingerprint(env, checkpoint) == expected
        if previous != arrived:
            obs = env.get_obs()
        encoder.stdin.write(display(obs, result, tick, final_tick).tobytes())
        previous = arrived
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('ffmpeg panel encoding failed')
    env.ownsPhysicsClient = False
    env.p.disconnect(physicsClientId=env.cid)
    print(mode, 'verified fork and final physical states,', final_tick, 'executed ticks', flush=True)

if __name__ == '__main__':
    opts = argparse.ArgumentParser()
    opts.add_argument('mode', choices=('control', 'insert'))
    render(opts.parse_args().mode)
