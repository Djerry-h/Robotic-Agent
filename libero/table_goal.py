"""Score the counterfactual goal using only simulator state."""

import numpy as np


TASK_ID = 3
BOWL_NAME = "akita_black_bowl_1"
INSTRUCTION = "pick up the black bowl on the cookie box and place it directly on the tabletop"
GOAL_DESCRIPTION = "The target bowl contacts the tabletop's top surface and has been released by the gripper."


class TabletopGoal:
    def __init__(self, env):
        self.sim = env.sim
        model = self.sim.model
        self.bowl = env.env.get_object(BOWL_NAME)
        self.bowl_geoms = {model.geom_name2id(name) for name in self.bowl.contact_geoms}
        self.gripper_geoms = {model.geom_name2id(name) for name in env.robots[0].gripper.contact_geoms}
        self.table_geom = model.geom_name2id("table_collision")
        self.table_site = model.site_name2id("table_top")
        if not self.bowl_geoms or not self.gripper_geoms:
            raise RuntimeError("Missing target bowl or gripper collision geometries")

    def __call__(self):
        data = self.sim.data
        top_z = data.site_xpos[self.table_site, 2]
        supported = False
        for index in range(data.ncon):
            contact = data.contact[index]
            if contact.geom1 in self.bowl_geoms:
                other = contact.geom2
            elif contact.geom2 in self.bowl_geoms:
                other = contact.geom1
            else:
                continue
            if other in self.gripper_geoms:
                return False
            if other == self.table_geom and contact.pos[2] >= top_z - 0.004:
                supported = True
        return supported


def check_goal():
    from evaluate import skip_render
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(TASK_ID), hard_reset=False,
                             camera_heights=128, camera_widths=128)
    try:
        env.seed(7)
        env.reset()
        state = suite.get_task_init_states(TASK_ID)[0]
        env.set_init_state(state)
        goal = TabletopGoal(env)
        with skip_render(env):
            for _ in range(10):
                env.step([0.0] * 6 + [-1.0])
        if goal():
            raise RuntimeError("Goal falsely counted the initial bowl on the cookie box")

        sim = env.sim
        joint = goal.bowl.joints[0]
        table_top = sim.data.site_xpos[goal.table_site].copy()
        for x, y in ((0.0, 0.0), (0.10, 0.22), (0.10, -0.22), (0.20, 0.0), (-0.20, 0.0)):
            env.set_init_state(state)
            pose = sim.data.get_joint_qpos(joint).copy()
            pose[:3] = table_top + np.array([x, y, 0.02 - goal.bowl.bottom_offset[2]])
            sim.data.set_joint_qpos(joint, pose)
            sim.forward()
            with skip_render(env):
                for _ in range(12):
                    env.step([0.0] * 6 + [-1.0])
            if goal():
                print("GOAL VERIFIED: initial bowl on box=False; released bowl on tabletop=True", flush=True)
                return
        raise RuntimeError("Could not verify the goal with a released bowl on a free tabletop location")
    finally:
        env.close()


if __name__ == "__main__":
    check_goal()
