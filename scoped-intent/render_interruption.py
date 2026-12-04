from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont

import calvin_scoped_intent as experiment

W, H = 1248, 574
PANEL = 396
FONT_DIR = Path('/usr/share/fonts/truetype/dejavu')
def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')), size)

SMALL, BODY, LABEL, NUMBER, TITLE = font(14), font(16), font(22, True), font(25, True), font(27, True)
TEXT, MUTED = '#eef4f8', '#acc0cb'
FORK = experiment.MOTION_FORK
FIRST, LAST = FORK - 8, FORK + experiment.MOTION_WINDOW
CASES = ('stop', 'continue', 'hold_reference')
NAME = ('API: stop', 'API: continue', 'Hold-pose reference')
ACCENT = ('#ffad8d', '#82d6f0', '#8fe1bf')
NOTE = ('Keep the current opening', 'Keep pushing the drawer closed', 'Same pose and gripper command')


def recorded_motion(turns):
    return [turn['native'] for turn in turns for _ in range(turn.get('executed_ticks',0))]


def collect(case, report):
    sim = experiment.sim
    sim.hydra.core.global_hydra.GlobalHydra.instance().clear()
    env, _, _ = sim.scene()
    source = experiment.SOURCE
    a = sim.read(source / 'prefix-progress.json')
    b = sim.read(source / 'control-session.json')
    head = recorded_motion(a['turns'] + b['turns'])
    tail = recorded_motion(report['turns'])
    actual = head[:FORK] + tail
    assert len(actual) == report['finish']['tick']
    trace = {row['tick']: row for row in report['trace']}
    pages = {}
    for i, move in enumerate(actual, 1):
        sim.advance(env, move)
        if i < FIRST:
            continue
        state = experiment.physical(env, i)
        if i in trace:
            assert state == trace[i]
        obs = env.get_obs()
        if i == FORK:
            assert sim.fingerprint(env, obs) == report['fork_hash']
        if i == len(actual):
            assert sim.fingerprint(env, obs) == report['end_fingerprint']
        pages[i] = (Image.fromarray(obs['rgb_obs']['rgb_static']), Image.fromarray(obs['rgb_obs']['rgb_gripper']), state)
    env.ownsPhysicsClient = False
    env.p.disconnect(physicsClientId=env.cid)
    return pages


def card(canvas, x, idx, tick, images, report):
    d = ImageDraw.Draw(canvas)
    mode = CASES[idx]
    color = ACCENT[idx]
    end = report['finish']['tick']
    nearest = min(end, tick)
    picture, wrist, state = images[nearest]
    d.rounded_rectangle((x, 78, x+PANEL, H-44), radius=13, fill='#1b2a34')
    d.text((x+15, 90), NAME[idx], font=LABEL, fill=color)
    d.text((x+15, 124), NOTE[idx], font=SMALL, fill=MUTED)
    canvas.paste(picture.resize((248,248), Image.Resampling.BICUBIC), (x+15,155))
    canvas.paste(wrist.resize((105,105), Image.Resampling.BICUBIC), (x+277,178))
    d.text((x+278,155), 'Wrist', font=SMALL, fill=MUTED)
    d.text((x+277,297), 'Opening', font=SMALL, fill=MUTED)
    d.text((x+277,318), f'{100*state["drawer_m"]:.2f} cm', font=BODY, fill=TEXT)
    if tick > end:
        d.text((x+277,353), f'Ended at {end}', font=SMALL, fill=MUTED)
    d.line((x+15,415,x+382,415), fill='#3e5664')
    reached = [r['drawer_m'] for r in report['trace'] if r['tick'] <= nearest]
    peak = max(0, report['start']['drawer_m'] - min(reached)) if reached else 0.0
    d.text((x+15,426), 'Peak closing since cue', font=SMALL, fill=MUTED)
    d.text((x+15,452), f'{100*peak:.2f} cm', font=NUMBER, fill=color)
    if tick >= FORK:
        if mode == 'stop':
            feedback = 'Exceeded 2 cm limit' if peak > .02 else 'Limit: 2 cm'
        elif mode == 'continue':
            feedback = 'Close criterion reached' if tick >= end else 'Closure authorized'
        else:
            feedback = 'Within 2 cm limit'
        d.text((x+15,494), feedback, font=SMALL, fill=TEXT)


def main():
    study = experiment.sim.read(Path('scoped-intent-results.json'))
    reports = study['runs']
    footage = {case: collect(case, reports[case]) for case in CASES}
    enc = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
        '-video_size',f'{W}x{H}','-framerate','24','-i','pipe:0','-c:v','libx264','-threads','3',
        '-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','scoped-stop-slow-motion.mp4'],
        stdin=subprocess.PIPE)
    for tick in range(FIRST, LAST+1):
        canvas = Image.new('RGB',(W,H),'#111c24')
        d = ImageDraw.Draw(canvas)
        d.text((18,14),'CALVIN  /  Interrupted drawer motion',font=TITLE,fill=TEXT)
        subtitle = 'Shared approach' if tick < FORK else (f'Interruption cue at tick {FORK}' if tick == FORK else 'After the cue')
        d.text((19,49), subtitle + '   |   Slow-motion physical replay',font=SMALL,fill=MUTED)
        d.text((1087,24), f'Tick {tick}',font=LABEL,fill=TEXT)
        for i, case in enumerate(CASES):
            card(canvas, 18+i*408, i, tick, footage[case], reports[case])
        d.text((19,543),'The same push had already advanced one physics control step when the instruction changed.',font=SMALL,fill=MUTED)
        copies = 40 if tick == FORK else 50 if tick == LAST else 14 if FORK < tick <= FORK+4 else 4
        data = canvas.tobytes()
        for _ in range(copies):
            enc.stdin.write(data)
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError('Video encoding failed')
    print('Verified full per-step trace, shared checkpoint and final observation for', CASES, flush=True)

if __name__ == '__main__':
    main()
