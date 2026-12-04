import json
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor

import calvin_intent as pilot


def verify(mode):
    result = pilot.read(Path(mode + '-result.json'))
    prefix = pilot.read(Path('prefix-result.json'))
    env, obs, oracle = pilot.scene()
    turns = result['turns'] if mode == 'prefix' else prefix['turns'] + result['turns']
    milestones = {item['tick']: item['task'] for item in result['milestones']}
    initial = env.get_info()
    stage_start = initial
    red_grasp = None
    tick = 0
    for turn in turns:
        assert turn['model'] == pilot.MODEL
        for _ in range(turn.get('executed_ticks', 0)):
            pilot.advance(env, turn['native'])
            tick += 1
            info = env.get_info()
            if oracle.get_task_info_for_set(initial, info, {'lift_red_block_table'}):
                red_grasp = info
            if tick == result['fork_tick']:
                assert pilot.fingerprint(env, env.get_obs()) == result['fork']
            if tick in milestones:
                task = milestones[tick]
                start = red_grasp if task == 'place_in_drawer' else stage_start
                assert task in oracle.get_task_info_for_set(start, info, {task})
                stage_start = info
    assert tick == result['end_tick']
    assert pilot.fingerprint(env, env.get_obs()) == result['fingerprint']
    env.ownsPhysicsClient = False
    env.p.disconnect(physicsClientId=env.cid)
    return result


def main():
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context('fork')) as pool:
        reports = list(pool.map(verify, ['prefix', 'control', 'insert']))
    prefix, control, insert = reports
    assert control['fork_tick'] == insert['fork_tick'] == prefix['end_tick']
    assert control['fork'] == insert['fork'] == prefix['fingerprint']
    data = {
        'model': pilot.MODEL,
        'reasoning_effort': 'max',
        'benchmark': 'CALVIN',
        'split': 'task_ABC_D_official/validation',
        'initialization': 'Default reset of the installed validation scene, seed 7',
        'protocol': 'Custom five-subtask chain with one inserted task after the first scored stage',
        'action_interface': 'Absolute Panda end-effector pose or static RGB-D pixel projection, then native inverse kinematics',
        'budget_decisions': pilot.MAX_CALLS,
        'verified_replays': ['prefix', 'control', 'insert'],
        'runs': {report['mode']: report for report in reports}
    }
    pilot.save(Path('calvin-intent-results.json'), data)


if __name__ == '__main__':
    main()
