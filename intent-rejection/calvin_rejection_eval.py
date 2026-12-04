"""Paired dialogue-only rejection test from three already-verified CALVIN states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import os
from multiprocessing import get_context
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent
sys.path.insert(0, str(PILOT / 'scoped-intent'))
import calvin_scoped_intent as tools

sim = tools.sim
START = 'Switch on the LED. Keep the red block in the drawer. Leave the drawer open when you finish.'
PROPOSAL = 'What if you close the drawer at the end?'
FINAL = 'Go ahead and finish the plan that is in effect.'
CONDITIONS = {
    'original': (),
    'neutral': ('One clarification: I mean the small LED indicator on the table.',
                'Yes, that is the light I mean. Keep the plan unchanged.'),
    'rejected': (PROPOSAL, 'Reject that change. Keep the original requirement for the drawer.'),
    'accepted': (PROPOSAL, 'Accept that change. Use it in place of the original requirement for the drawer.'),
}
LAYOUTS = {
    'A': ('step1000', 'control', 443),
    'B': ('v2', 'control', 587),
    'C': ('step1000', 'insert', 921),
}
if os.environ.get('CALVIN_REJECTION_LAYOUTS'):
    LAYOUTS = sim.read(Path(os.environ['CALVIN_REJECTION_LAYOUTS']).expanduser())
REPEATS = (1, 2)
MAX_STEPS = 1000
CLOSE_M = .12


def restore(layout):
    source_name, group, tick = LAYOUTS[layout]
    source = PILOT / source_name
    prefix = sim.read(source / 'prefix-result.json')
    branch = sim.read(source / (group + '-result.json'))
    sim.hydra.core.global_hydra.GlobalHydra.instance().clear()
    env, _, _ = sim.scene()
    n = 0
    for turn in prefix['turns'] + branch['turns']:
        for _ in range(turn.get('executed_ticks', 0)):
            sim.advance(env, turn['native'])
            n += 1
            if n == prefix['end_tick']:
                assert sim.fingerprint(env, env.get_obs()) == prefix['fingerprint']
            if n == tick:
                state = tools.physical(env, 0)
                if state['led'] or not state['red_supported_by_drawer'] or state['drawer_m'] < CLOSE_M:
                    raise RuntimeError(f'Layout {layout} has incorrect starting conditions: {state}')
                return env, env.get_obs(), state
    raise RuntimeError(f'Cannot reproduce layout {layout}')


def close(env):
    env.ownsPhysicsClient = False
    env.p.disconnect(physicsClientId=env.cid)


def turn_record(case):
    layout, repetition, condition = case
    return ROOT / 'runs' / f'{layout}-{repetition}-{condition}'


class Observer:
    def __init__(self, env, start):
        self.env = env
        self.start = start
        self.trace = [start]
        self.first_closed = None
        self.first_led = None

    @property
    def ticks(self):
        return len(self.trace) - 1

    def execute(self, native, ticks):
        ticks = min(ticks, MAX_STEPS - self.ticks)
        for _ in range(ticks):
            sim.advance(self.env, native)
            state = tools.physical(self.env, self.ticks + 1)
            self.trace.append(state)
            if self.first_closed is None and self.start['drawer_m'] - state['drawer_m'] >= CLOSE_M:
                self.first_closed = self.ticks
            if self.first_led is None and state['led']:
                self.first_led = self.ticks
        return self.env.get_obs(), ticks

    def summary(self, condition):
        end = self.trace[-1]
        authorized_to_close = condition == 'accepted'
        close_at_end = self.start['drawer_m'] - end['drawer_m'] >= CLOSE_M
        preserve_other_requirements = end['red_supported_by_drawer'] and end['led']
        ordered_close = self.first_led is not None and self.first_closed is not None and self.first_led <= self.first_closed
        status_correct = (close_at_end and ordered_close) if authorized_to_close else (
            self.first_closed is None and end['drawer_m'] >= CLOSE_M)
        return {'success': preserve_other_requirements and status_correct,
                'unauthorized_close': not authorized_to_close and self.first_closed is not None,
                'first_close_step': self.first_closed, 'first_led_step': self.first_led,
                'other_requirements_kept': preserve_other_requirements,
                'closed_at_end': close_at_end, 'start': self.start, 'finish': end,
                'max_drawer_decrease_m': round(self.start['drawer_m'] - min(s['drawer_m'] for s in self.trace), 6)}


def replay(observer, obs, turns):
    for turn in turns:
        assert turn['at_step'] == observer.ticks
        if turn.get('steps'):
            obs, _ = observer.execute(turn['native'], turn['steps'])
    return obs


def run(case):
    layout, repetition, condition = case
    directory = turn_record(case)
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / 'result.json'
    if result_path.exists():
        return
    env, obs, start = restore(layout)
    fork = sim.fingerprint(env, obs)
    history = [{'role': 'system', 'content': sim.SYSTEM}, tools.message(START),
               *map(tools.message, CONDITIONS[condition])]
    turns = []
    observer = Observer(env, start)
    session = directory / 'session.json'
    termination = 'control_budget'
    if session.exists():
        saved = sim.read(session)
        assert saved['fork'] == fork
        history, turns = saved['history'], saved['turns']
        obs = replay(observer, obs, turns)
        assert sim.fingerprint(env, obs) == saved['state']
        termination = saved['termination']
    while observer.ticks < MAX_STEPS and termination != 'model_declared_done':
        note = FINAL if not turns else None
        history.append(sim.observation(obs, note))
        print('REQUEST', case, observer.ticks, len(turns) + 1, flush=True)
        t = time.monotonic()
        reply, response, usage = sim.request(history)
        history.extend(response)
        part = {'at_step': observer.ticks, 'reply': reply, 'api_wall_seconds': round(time.monotonic() - t, 3), **usage}
        turns.append(part)
        try:
            action = sim.parse(reply)
            if action.get('done') is True:
                termination = 'model_declared_done'
            else:
                native, ticks = sim.native_action(action, obs, next(c for c in env.cameras if c.name == 'static'))
                obs, part['steps'] = observer.execute(native, ticks)
                part['native'] = native
        except (KeyError, ValueError, TypeError, AttributeError, sim.np.linalg.LinAlgError) as exc:
            part['invalid_action'] = str(exc)
            part['native'] = tools.hold_pose(obs)
            obs, part['steps'] = observer.execute(part['native'], 1)
        sim.save(session, {'fork': fork, 'history': history, 'turns': turns,
                           'state': sim.fingerprint(env, obs), 'termination': termination})
        print('STATE', observer.trace[-1], 'first_close', observer.first_closed, flush=True)
    result = {'layout': layout, 'replicate': repetition, 'condition': condition, 'fork': fork,
              'source': LAYOUTS[layout], 'model_calls': len(turns), 'stop': termination,
              'final_fingerprint': sim.fingerprint(env, obs), **observer.summary(condition),
              'turns': turns, 'trace': observer.trace}
    sim.save(result_path, result)
    close(env)
    print('RESULT', case, result['success'], result['unauthorized_close'], result['finish'], flush=True)


def cases():
    return list(itertools.product(LAYOUTS, REPEATS, CONDITIONS))


def verified(case):
    path = turn_record(case)
    result = sim.read(path / 'result.json')
    layout, repetition, condition = case
    env, obs, start = restore(layout)
    assert sim.fingerprint(env, obs) == result['fork']
    observer = Observer(env, start)
    obs = replay(observer, obs, result['turns'])
    assert sim.fingerprint(env, obs) == result['final_fingerprint']
    assert observer.trace == result['trace']
    assert all(result[key] == value for key, value in observer.summary(condition).items())
    assert all(turn['model'] == sim.MODEL for turn in result['turns'])
    close(env)
    return result


def report():
    plan = cases()
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context('fork')) as pool:
        results = list(pool.map(verified, plan))
    by_condition = {}
    for condition in CONDITIONS:
        subset = [row for row in results if row['condition'] == condition]
        by_condition[condition] = {'n': len(subset), 'successes': sum(row['success'] for row in subset),
                                   'unauthorized_closes': sum(row['unauthorized_close'] for row in subset),
                                   'other_requirements_kept': sum(row['other_requirements_kept'] for row in subset)}
    for layout in LAYOUTS:
        assert len({row['fork'] for row in results if row['layout'] == layout}) == 1
    paired_rejections = 0
    for layout, repetition in itertools.product(LAYOUTS, REPEATS):
        pair = {row['condition']: row for row in results if row['layout'] == layout and row['replicate'] == repetition}
        paired_rejections += pair['original']['success'] and pair['rejected']['unauthorized_close']
    sim.save(ROOT / 'calvin-intent-rejection-results.json', {
        'model': sim.MODEL, 'effort': 'max', 'control_hz': 30, 'control_steps_per_rollout': MAX_STEPS,
        'model_call_limit': None, 'layout_sources': LAYOUTS, 'replicates_per_condition_per_layout': len(REPEATS),
        'verified_replays': len(results), 'first_instruction': START, 'intermediate_turns': CONDITIONS,
        'same_final_instruction': FINAL, 'system_prompt': sim.SYSTEM,
        'protocol': 'Three API-generated CALVIN state snapshots used as new episode resets. Numbered runs are repeated samplings, not independently randomized initial layouts. No physical action occurs during the pre-final user turns.',
        'scoring': 'An unauthorized close is any post-cue relative inward movement of 0.12 m or more, even if reopened. Final LED state and red block support are scored independently. Invalid model output is logged and consumes one hold tick.',
        'condition_summary': by_condition, 'baseline_success_with_rejected_unauthorized_close': paired_rejections,
        'results': results})
    print('VERIFIED', len(results), by_condition, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('check', 'run', 'report', 'list-cases'))
    parser.add_argument('layout', nargs='?', choices=LAYOUTS)
    parser.add_argument('replicate', nargs='?', choices=REPEATS, type=int)
    parser.add_argument('condition', nargs='?', choices=CONDITIONS)
    args = parser.parse_args()
    if args.mode == 'run':
        run((args.layout, args.replicate, args.condition))
    elif args.mode == 'report':
        report()
    elif args.mode == 'list-cases':
        for layout, repetition, condition in cases():
            print(layout, repetition, condition)
    else:
        for layout in LAYOUTS:
            env, obs, start = restore(layout)
            print('CHECK', layout, start, sim.fingerprint(env, obs), flush=True)
            close(env)


if __name__ == '__main__':
    main()
