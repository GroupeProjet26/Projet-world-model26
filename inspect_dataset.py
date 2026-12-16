import numpy as np


def inspect_npz(path: str = "carracing_dataset.npz") -> None:
    with np.load(path) as data:
        print("Keys:", list(data.files))

        for key in data.files:
            arr = data[key]
            print(f"\n--- {key} ---")
            print(f"shape: {arr.shape}, dtype: {arr.dtype}")

            if np.issubdtype(arr.dtype, np.floating):
                has_nan = bool(np.isnan(arr).any())
                has_inf = bool(np.isinf(arr).any())
                print(
                    f"min: {arr.min():.4f}, max: {arr.max():.4f}, "
                    f"mean: {arr.mean():.4f}, nan: {has_nan}, inf: {has_inf}"
                )
            elif np.issubdtype(arr.dtype, np.bool_):
                print(f"true_count: {int(arr.sum())} ({arr.mean() * 100:.2f}%)")
            else:
                print(f"min: {arr.min()}, max: {arr.max()}")

        if "action" in data.files:
            actions, counts = np.unique(data["action"], return_counts=True)
            print("\nAction counts:", dict(zip(actions.tolist(), counts.tolist())))

        if "episode_id" in data.files:
            ep_ids, ep_counts = np.unique(data["episode_id"], return_counts=True)
            print(f"Episodes: {len(ep_ids)} | steps per episode min/max: {ep_counts.min()}/{ep_counts.max()}")

        if "obs" in data.files and len(data["obs"]) > 0:
            first_obs = data["obs"][0]
            print(f"Sample obs[0] pixel range: [{first_obs.min()}, {first_obs.max()}]")


if __name__ == "__main__":
    inspect_npz()