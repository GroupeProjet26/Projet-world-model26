"""Rejoue visuellement une partie enregistrée par collect_data.py.

Usage : python replay_data.py
        python replay_data.py data/nom_joueur/episode_....npz

Commandes : ESPACE = pause / reprise ; Q ou ECHAP = quitter.
"""

from pathlib import Path
import sys

import numpy as np
import pygame

DATA_ROOT = Path(__file__).resolve().parent / "data"
SCALE = 5
FPS = 50


def choose_episode():
    files = sorted(DATA_ROOT.glob("*/episode_*.npz"))
    if not files:
        print("Aucune partie trouvée dans data/<joueur>/.")
        return None

    print("\nParties disponibles :")
    for i, path in enumerate(files, 1):
        print(f"  {i:>3}. {path.relative_to(DATA_ROOT)}")

    answer = input("\nNuméro à rejouer (Entrée = annuler) : ").strip()
    if not answer:
        return None
    if not answer.isdecimal() or not 1 <= int(answer) <= len(files):
        print("Numéro incorrect.")
        return None
    return files[int(answer) - 1]


def main():
    if len(sys.argv) > 2:
        print("Usage : python replay_data.py [fichier.npz]")
        return

    path = Path(sys.argv[1]) if len(sys.argv) == 2 else choose_episode()
    if path is None:
        return
    if not path.is_file():
        print(f"Fichier introuvable : {path}")
        return

    with np.load(path, allow_pickle=False) as data:
        if "observations" not in data:
            print("Fichier incorrect : pas d'observations.")
            return
        observations = data["observations"]

    if observations.ndim != 4 or observations.shape[1:] != (96, 96, 3):
        print(f"Dimensions d'images inattendues : {observations.shape}")
        return

    height, width = observations.shape[1:3]
    pygame.init()
    try:
        screen = pygame.display.set_mode((width * SCALE, height * SCALE))
        pygame.display.set_caption(f"Replay — {path.parent.name} — {path.name}")
        clock = pygame.time.Clock()
        index = 0
        paused = False
        running = True
        print("ESPACE = pause/reprise ; Q = quitter")

        while running and index < len(observations):
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused

            if not running:
                break

            if not paused:
                image = observations[index]
                surface = pygame.surfarray.make_surface(np.transpose(image, (1, 0, 2)))
                screen.blit(pygame.transform.scale(surface, screen.get_size()), (0, 0))
                pygame.display.flip()
                index += 1

            clock.tick(FPS)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
