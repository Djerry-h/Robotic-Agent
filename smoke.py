from PIL import Image

from calvin_intent import scene


def main():
    env, obs, _ = scene()
    try:
        for key, image in obs["rgb_obs"].items():
            Image.fromarray(image).save(key + ".png")
        print("CALVIN_READY", env.control_freq, list(obs["rgb_obs"]))
    finally:
        env.ownsPhysicsClient = False
        env.p.disconnect(physicsClientId=env.cid)


if __name__ == "__main__":
    main()
