from pathlib import Path
import gymnasium as gym
import numpy as np


def choose_repeated_action(env: gym.Env, step_in_episode: int) -> tuple[int, int]:
    """Pick an action and how many consecutive steps to repeat it."""
    # Start episodes by accelerating onto the road
    if step_in_episode < 12:
        return 3, 4  # gas

    r = float(env.np_random.random())
    if r < 0.45:
        return 3, int(env.np_random.integers(3, 8))  # sustained gas
    if r < 0.70:
        return 1, int(env.np_random.integers(3, 9))  # sustained steer right
    if r < 0.90:
        return 2, int(env.np_random.integers(3, 9))  # sustained steer left
    if r < 0.95:
        return 0, int(env.np_random.integers(2, 6))  # coast
    return int(env.action_space.sample()), int(env.np_random.integers(1, 4))  # brief random


def collect_dataset(
    target_steps: int = 5000,
    max_steps_per_episode: int = 400,
    continuous: bool = False,
    seed: int = 42,
    out_path: str = "carracing_dataset.npz",
):
    env = gym.make(
        "CarRacing-v3",
        render_mode="rgb_array",
        continuous=continuous,
    )

    obs_list = []
    action_list = []
    next_obs_list = []
    reward_list = []
    done_list = []
    episode_id_list = []

    episode_id = 0
    total_collected = 0

    try:
        while total_collected < target_steps:
            obs, _ = env.reset(seed=seed + episode_id)
            ep_steps = 0
            ep_reward = 0.0

            while total_collected < target_steps and ep_steps < max_steps_per_episode:
                action, repeat = choose_repeated_action(env, ep_steps)

                for _ in range(repeat):
                    if total_collected >= target_steps or ep_steps >= max_steps_per_episode:
                        break

                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    done = bool(terminated or truncated)

                    obs_list.append(obs)
                    action_list.append(action)
                    next_obs_list.append(next_obs)
                    reward_list.append(np.float32(reward))
                    done_list.append(done)
                    episode_id_list.append(np.int32(episode_id))

                    obs = next_obs
                    ep_steps += 1
                    ep_reward += float(reward)
                    total_collected += 1

                    if total_collected % 1000 == 0:
                        print(
                            f"Collected {total_collected}/{target_steps} steps "
                            f"(current ep={episode_id}, ep_reward={ep_reward:+.1f})"
                        )

                    if done:
                        break

                if terminated or truncated:
                    break

            print(
                f"Episode {episode_id} finished: steps={ep_steps}, "
                f"total_ep_reward={ep_reward:+.2f}, total_dataset_steps={total_collected}"
            )
            episode_id += 1
    finally:
        env.close()

    obs_arr = np.asarray(obs_list, dtype=np.uint8)
    action_arr = np.asarray(action_list, dtype=np.int64)
    next_obs_arr = np.asarray(next_obs_list, dtype=np.uint8)
    reward_arr = np.asarray(reward_list, dtype=np.float32)
    done_arr = np.asarray(done_list, dtype=np.bool_)
    episode_id_arr = np.asarray(episode_id_list, dtype=np.int32)

    out_file = Path(out_path)
    np.savez_compressed(
        out_file,
        obs=obs_arr,
        action=action_arr,
        next_obs=next_obs_arr,
        reward=reward_arr,
        done=done_arr,
        episode_id=episode_id_arr,
    )

    size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"\nSaved {total_collected} transitions to {out_file} ({size_mb:.1f} MB)")
    print(f"obs shape: {obs_arr.shape}, dtype: {obs_arr.dtype}")
    print(f"action shape: {action_arr.shape}, dtype: {action_arr.dtype}")


if __name__ == "__main__":
    # Start with target_steps=5000 to check runtime and file size,
    # then increase (e.g., 20000 or 50000) once you are happy with the data.
    collect_dataset(
        target_steps=5000,
        max_steps_per_episode=400,
        continuous=False,
        seed=42,
        out_path="carracing_dataset.npz",
    )