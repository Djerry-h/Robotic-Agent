"""Use the upstream single-environment episode driver for RoboDojo."""

from XPolicyLab.policy.demo_policy.deploy import eval_one_episode as run_episode

__all__ = ["eval_one_episode"]


def eval_one_episode(TASK_ENV, model_client):
    # RoboDojo's client builds its own deploy_cfg without the policy YAML action type.
    TASK_ENV.deploy_cfg["action_type"] = "ee"
    return run_episode(TASK_ENV=TASK_ENV, model_client=model_client)
