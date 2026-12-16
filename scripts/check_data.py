"""Vérifie une partie enregistrée par collect_data.py.

Usage : python check_data.py
        python check_data.py data/nom_joueur/episode_....npz
"""

from pathlib import Path
import sys

import numpy as np

DATA_ROOT = Path(__file__).resolve().parent / "data"


def choose_episode():
    files = sorted(DATA_ROOT.glob("*/episode_*.npz"))
    if not files:
        print("Aucune partie trouvée dans data/<joueur>/.")
        return None

    print("\nParties disponibles :")
    for i, path in enumerate(files, 1):
        print(f"  {i:>3}. {path.relative_to(DATA_ROOT)}")

    answer = input("\nNuméro à vérifier (Entrée = annuler) : ").strip()
    if not answer:
        return None
    if not answer.isdecimal() or not 1 <= int(answer) <= len(files):
        print("Numéro incorrect.")
        return None
    return files[int(answer) - 1]


def main():
    if len(sys.argv) > 2:
        print("Usage : python check_data.py [fichier.npz]")
        return

    path = Path(sys.argv[1]) if len(sys.argv) == 2 else choose_episode()
    if path is None:
        return
    if not path.is_file():
        print(f"Fichier introuvable : {path}")
        return

    with np.load(path, allow_pickle=False) as data:
        needed = {"observations", "actions", "rewards"}
        missing = needed.difference(data.files)
        if missing:
            print(f"Fichier incomplet : champs manquants {sorted(missing)}")
            return

        observations = data["observations"]
        actions = data["actions"]
        rewards = data["rewards"]
        terminated = data["terminated"] if "terminated" in data else None
        truncated = data["truncated"] if "truncated" in data else None
        obs_offsets = data["obs_offsets"] if "obs_offsets" in data else None
        action_offsets = data["action_offsets"] if "action_offsets" in data else None

    n = len(actions)
    merged = obs_offsets is not None and action_offsets is not None
    if merged:
        valid_boundaries = (
            len(obs_offsets) == len(action_offsets)
            and len(obs_offsets) >= 2
            and obs_offsets[0] == action_offsets[0] == 0
            and obs_offsets[-1] == len(observations)
            and action_offsets[-1] == n
            and np.all(np.diff(obs_offsets) == np.diff(action_offsets) + 1)
            and np.all(np.diff(action_offsets) > 0)
        )
    else:
        valid_boundaries = len(observations) == n + 1

    valid = (
        observations.ndim == 4
        and observations.shape[1:] == (96, 96, 3)
        and observations.dtype == np.uint8
        and actions.shape == (n, 3)
        and rewards.shape == (n,)
        and valid_boundaries
        and (terminated is None or terminated.shape == (n,))
        and (truncated is None or truncated.shape == (n,))
    )

    print(f"\nFichier          : {path}")
    print(f"Observations     : {observations.shape} ({observations.dtype})")
    print(f"Actions          : {actions.shape} ({actions.dtype})")
    print(f"Récompenses      : {rewards.shape} ({rewards.dtype})")
    print(f"Transitions      : {n}")
    if merged:
        print(f"Parties fusionnées: {len(action_offsets) - 1}")
    print(f"Récompense totale: {float(np.sum(rewards)):.1f}")
    print(f"Actions non nulles : {int(np.count_nonzero(np.any(actions != 0, axis=1)))}")

    if terminated is not None and truncated is not None and n and not merged:
        print(f"Fin d'épisode    : terminated={bool(terminated[-1])}, truncated={bool(truncated[-1])}")

    if n:
        print("\nPremières actions :")
        for action in actions[:min(3, n)]:
            print(" ", action)

    print("\nVérification :", "OK" if valid else "ERREUR (dimensions incohérentes)")


if __name__ == "__main__":
    main()
