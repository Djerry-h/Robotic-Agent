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
    checkpoints = []
    regression = None
    seen_slider_left = False
    for turn in turns:
        assert turn['model'] == pilot.MODEL
        for _ in range(turn.get('executed_ticks', 0)):
            pilot.advance(env, turn['native'])
            tick += 1
            info = env.get_info()
            numbers = env.scene.get_obs()
            slide_position = float(numbers[0])
            if seen_slider_left and regression is None and slide_position < 0.03:
                regression = dict(tick=tick, slider_joint_m=round(slide_position, 4))
            if tick in milestones or tick == result['end_tick']:
                checkpoints.append(dict(tick=tick, task=milestones.get(tick),
                    slider_joint_m=round(slide_position, 4), drawer_joint_m=round(float(numbers[1]), 4),
                    lightbulb=int(numbers[4]), led=int(numbers[5])))
            if milestones.get(tick) == 'move_slider_left':
                seen_slider_left = True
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
    result['replayed_physical_checkpoints'] = checkpoints
    result['first_return_of_slider_near_right_endpoint_after_milestone'] = regression
    return result


def main():
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context('fork')) as pool:
        reports = list(pool.map(verify, ['prefix', 'control', 'insert']))
    prefix, control, insert = reports
    assert control['fork_tick'] == insert['fork_tick'] == prefix['end_tick']
    assert control['fork'] == insert['fork'] == prefix['fingerprint']
    for result in (control, insert):
        assert result['end_tick'] <= pilot.MAX_CONTROL_STEPS
        assert result['model_calls_after_fork'] == len(result['turns'])
        if result['stop'] == 'control_budget':
            assert result['end_tick'] == pilot.MAX_CONTROL_STEPS
    data = {
        'model': pilot.MODEL,
        'reasoning_effort': 'max',
        'benchmark': 'CALVIN',
        'split': 'task_ABC_D_official/validation',
        'initialization': 'Default reset of the installed validation scene, seed 7',
        'protocol': 'Custom five-subtask chain with one inserted task after the first scored stage',
        'action_interface': 'Absolute Panda end-effector pose or static RGB-D pixel projection, then native inverse kinematics',
        'control_step_budget': pilot.MAX_CONTROL_STEPS,
        'step_budget_includes_shared_prefix': True,
        'model_call_budget': None,
        'pilot_note': 'Both branches use the saved fork from the prior CALVIN run. The continuations use fresh model calls and a unified 1000-control-step episode budget.',
        'prior_protocol': {'control_call_cap': 28, 'insert_call_cap': 34},
        'scoring': 'Ordered transition milestones. A reached milestone can later regress; replayed state is logged independently.',
        'verified_replays': ['prefix', 'control', 'insert'],
        'runs': {report['mode']: report for report in reports}
    }
    pilot.save(Path('calvin-intent-results.json'), data)


if __name__ == '__main__':
    main()
