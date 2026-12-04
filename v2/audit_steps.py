from pathlib import Path
import calvin_intent as p
env, obs, _ = p.scene()
prefix = p.read(Path('prefix-result.json'))
path = Path('insert-result.json')
report = p.read(path if path.exists() else Path('insert-progress.json'))
tick = 0
actions = prefix['turns'] + report['turns']
for action in actions:
    for _ in range(action.get('executed_ticks', 0)):
        p.advance(env, action['native'])
        tick += 1
    obs = env.get_state_obs()
    if tick == 65 or tick > 430:
        print(tick, obs['scene_obs'][:6].round(3).tolist(), obs['robot_obs'][:3].round(3).tolist(),
              action['response'][:160].replace('\n', ' '))
