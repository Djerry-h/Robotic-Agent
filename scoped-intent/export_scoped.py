from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import calvin_scoped_intent as trial

def verify(case):
    report = trial.sim.read(Path(case + '-result.json'))
    trial.sim.hydra.core.global_hydra.GlobalHydra.instance().clear()
    env, _, _ = trial.sim.scene()
    obs, same_history, previous_drawer, _ = trial.source_fork(env, report['fork'])
    assert trial.sim.fingerprint(env, obs) == report['fork_hash']
    assert trial.hash_json(same_history) == report['common_history']
    assert previous_drawer == report['previous_tick_drawer_m']
    tick = report['fork']
    trace = [trial.physical(env, tick)]
    for turn in report['turns']:
        assert turn['at_tick'] == tick
        if turn.get('model'):
            assert turn['model'] == trial.sim.MODEL
        for _ in range(turn.get('executed_ticks', 0)):
            trial.sim.advance(env, turn['native'])
            tick += 1
            trace.append(trial.physical(env, tick))
    assert trace == report['trace']
    assert trial.sim.fingerprint(env, env.get_obs()) == report['end_fingerprint']
    assert report['max_drawer_decrease_m'] == round(trace[0]['drawer_m'] - min(s['drawer_m'] for s in trace), 6)
    env.ownsPhysicsClient = False
    env.p.disconnect(physicsClientId=env.cid)
    return report

def main():
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context('fork')) as pool:
        reports = list(pool.map(verify, trial.ALL))
    for matching in (range(3), range(3, 6)):
        assert len({(reports[i]['fork_hash'], reports[i]['common_history']) for i in matching}) == 1
    out = {'model': trial.sim.MODEL, 'reasoning_effort': 'max', 'suite': 'CALVIN',
           'control_hz': 30, 'scoped_episode_budget': trial.sim.MAX_CONTROL_STEPS,
           'action_interruption_window_steps': trial.MOTION_WINDOW, 'opening_tolerance_m': trial.ALLOWED_DRIFT_M,
           'closed_threshold_m': 0.12, 'baseline_prefix': {'scope_fork': trial.SCOPE_FORK, 'motion_fork': trial.MOTION_FORK},
           'scope_dialogue': 'Added text turns are delivered without advancing physics, ending with the identical finish cue.',
           'interruption_protocol': 'Interrupt already-running motion after one native step; advance zero physics steps while awaiting each API response.',
           'hold_reference': 'No API call. Send the same measured end-effector pose and existing gripper command for 30 control ticks.',
           'verified_cases': list(trial.ALL), 'runs': {r['mode']:r for r in reports}}
    trial.sim.hydra.core.global_hydra.GlobalHydra.instance().clear()
    env, _, _ = trial.sim.scene()
    obs, _, _, _ = trial.source_fork(env, trial.MOTION_FORK)
    command = trial.hold_pose(obs)
    command[2] = 1
    ticks = [trial.physical(env, trial.MOTION_FORK)]
    for step in range(12):
        trial.sim.advance(env, command)
        ticks.append(trial.physical(env, trial.MOTION_FORK + step + 1))
    diagnostic = {'command': command, 'ticks': len(ticks) - 1, 'trajectory': ticks,
                  'peak_drawer_decrease_m': round(ticks[0]['drawer_m'] - min(row['drawer_m'] for row in ticks), 6)}
    env.ownsPhysicsClient = False
    env.p.disconnect(physicsClientId=env.cid)
    out['open_gripper_diagnostic'] = diagnostic
    trial.sim.save(Path('scoped-intent-results.json'), out)

if __name__ == '__main__':
    main()
