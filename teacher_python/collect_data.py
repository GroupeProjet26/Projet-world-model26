"""Collecte de trajectoires CarRacing-v3 pour un World Model.

Écran d'accueil : N = nouvelle partie, Q = quitter (commandes affichées).
Fin de partie : S = sauvegarder, N = nouvelle partie, Q = quitter.

Le nom du joueur n'est demandé qu'à la première sauvegarde de la session.
Les sauvegardes suivantes réutilisent ce nom. Sans sauvegarde, aucun nom
n'est nécessaire. Pendant une partie, S permet aussi de sauvegarder,
N de recommencer sans sauvegarder et Q de quitter sans sauvegarder.
Les observations sauvegardées ne contiennent aucun texte dessiné à l'écran.
"""

from datetime import datetime
from pathlib import Path
import re
import unicodedata
from uuid import uuid4

import gymnasium as gym
import numpy as np
import pygame


DATA_ROOT = Path(__file__).resolve().parent / "data"


def player_directory(name):
    """Crée un dossier sûr et stable à partir du nom saisi."""
    normalized = unicodedata.normalize("NFKD", name)
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    identifier = re.sub(r"[^a-z0-9]+", "_", normalized.lower()).strip("_")
    if not identifier:
        return None
    directory = DATA_ROOT / identifier[:40]
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_episode(directory, observations, actions, rewards, terminated, truncated):
    """Enregistre une trajectoire ; son nom unique empêche tout écrasement."""
    if not actions:
        return None

    assert len(observations) == len(actions) + 1
    assert len(actions) == len(rewards) == len(terminated) == len(truncated)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = directory / f"episode_{timestamp}_{uuid4().hex[:8]}.npz"

    np.savez_compressed(
        filename,
        observations=np.asarray(observations, dtype=np.uint8),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminated=np.asarray(terminated, dtype=np.bool_),
        truncated=np.asarray(truncated, dtype=np.bool_),
    )
    print(f"Partie sauvegardée : {filename} ({len(actions)} actions)")
    return filename


def draw_text(surface, font, message, y, color=(255, 255, 255)):
    image = font.render(message, True, color)
    rect = image.get_rect(center=(surface.get_width() // 2, y))
    surface.blit(image, rect)


def draw_screen(screen, background, fonts, mode, typed_name="",
                steps=0, score=0.0, message=""):
    """Dessine uniquement le menu ; n'altère pas les observations de Gymnasium."""
    screen.blit(background, (0, 0))
    tint = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    tint.fill((0, 0, 0, 190))
    screen.blit(tint, (0, 0))
    width, height = screen.get_size()
    title, normal, small = fonts
    center = height // 2
    soft = (210, 216, 226)
    accent = (255, 224, 135)

    if mode == "save_name":
        draw_text(screen, title, "SAUVEGARDER", center - 160)
        draw_text(screen, normal, "Nom du joueur :", center - 70)
        shown = typed_name + "|"  # Position du curseur de saisie.
        draw_text(screen, normal, shown, center - 12, accent)
        draw_text(screen, small, "ENTRÉE : valider et sauvegarder", center + 65, soft)
        draw_text(screen, small, "ÉCHAP : annuler", center + 104, soft)
        if message:
            draw_text(screen, small, message, center + 160, accent)

    elif mode == "welcome":
        draw_text(screen, title, "CAR RACING", center - 160)
        draw_text(screen, normal, "N : Nouvelle partie", center - 35)
        draw_text(screen, normal, "Q : Quitter", center + 22)
        draw_text(screen, small, "Commandes de conduite", center + 115, accent)
        draw_text(screen, small, "↑ Accélérer     ↓ Freiner", center + 155, soft)
        draw_text(screen, small, "← Tourner à gauche     → Tourner à droite", center + 190, soft)

    elif mode in ("finished", "saved"):
        draw_text(screen, title,
                  "PARTIE TERMINÉE" if mode == "finished" else "PARTIE SAUVEGARDÉE",
                  center - 155)
        draw_text(screen, small, f"{steps} actions  |  Récompense : {score:.1f}", center - 92, soft)
        if mode == "finished":
            draw_text(screen, normal, "S : Sauvegarder la partie", center - 10)
        draw_text(screen, normal, "N : Nouvelle partie", center + 52)
        draw_text(screen, normal, "Q : Quitter", center + 114)
        if message:
            draw_text(screen, small, message, center + 180, accent)

    pygame.display.flip()


def main():
    env = gym.make("CarRacing-v3", render_mode="human")
    try:
        observation, _ = env.reset()
        screen = pygame.display.get_surface()
        pygame.display.set_caption("CarRacing-v3 — Collecte de données")
        fonts = (
            pygame.font.SysFont("arial", 52, bold=True),
            pygame.font.SysFont("arial", 32),
            pygame.font.SysFont("arial", 23),
        )
        clock = pygame.time.Clock()

        typed_name = ""
        directory = None
        background = screen.copy()
        mode = "welcome"
        message = ""
        previous_mode = "finished"

        observations = [observation.copy()]
        actions, rewards, terminated_flags, truncated_flags = [], [], [], []

        def new_game():
            """Réinitialise le jeu et les enregistrements (sans sauvegarde)."""
            nonlocal observations, actions, rewards, terminated_flags, truncated_flags, background, mode
            first_observation, _ = env.reset()
            observations = [first_observation.copy()]
            actions, rewards = [], []
            terminated_flags, truncated_flags = [], []
            background = screen.copy()
            mode = "playing"

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break

                if mode == "save_name":
                    if event.type == pygame.TEXTINPUT:
                        typed_name = (typed_name + event.text)[:24]
                        message = ""
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_BACKSPACE:
                            typed_name = typed_name[:-1]
                        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            candidate = typed_name.strip()
                            candidate_directory = player_directory(candidate)
                            if candidate_directory is None:
                                message = "Veuillez saisir un nom valide."
                            else:
                                directory = candidate_directory
                                pygame.key.stop_text_input()
                                filename = save_episode(
                                    directory, observations, actions, rewards,
                                    terminated_flags, truncated_flags,
                                )
                                mode = "saved" if filename else previous_mode
                                message = f"Fichier : {filename.name}" if filename else "Aucune action à sauvegarder."
                        elif event.key == pygame.K_ESCAPE:
                            pygame.key.stop_text_input()
                            mode = previous_mode
                            message = ""
                    continue

                if event.type != pygame.KEYDOWN:
                    continue

                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                    break

                if event.key == pygame.K_n:
                    new_game()
                    message = ""
                    break

                if event.key == pygame.K_s and mode in ("playing", "finished"):
                    if not actions:
                        message = "Aucune action à sauvegarder."
                    elif directory is None:
                        # La première sauvegarde déclenche la demande du nom.
                        previous_mode = mode
                        typed_name = ""
                        message = ""
                        mode = "save_name"
                        pygame.key.start_text_input()
                    else:
                        filename = save_episode(
                            directory, observations, actions, rewards,
                            terminated_flags, truncated_flags,
                        )
                        mode = "saved"
                        message = f"Fichier : {filename.name}"
                    break

            if not running:
                break

            if mode == "playing":
                keys = pygame.key.get_pressed()
                steering = float(keys[pygame.K_RIGHT]) - float(keys[pygame.K_LEFT])
                gas = 1.0 if keys[pygame.K_UP] else 0.0
                brake = 0.8 if keys[pygame.K_DOWN] else 0.0
                action = np.array([steering, gas, brake], dtype=np.float32)

                next_observation, reward, terminated, truncated, _ = env.step(action)
                actions.append(action.copy())
                rewards.append(float(reward))
                observations.append(next_observation.copy())
                terminated_flags.append(terminated)
                truncated_flags.append(truncated)

                # Le rendu de Gymnasium reste intact durant la conduite.
                background = screen.copy()
                if terminated or truncated:
                    mode = "finished"

            else:
                draw_screen(
                    screen, background, fonts, mode,
                    typed_name=typed_name,
                    steps=len(actions),
                    score=sum(rewards),
                    message=message,
                )
                clock.tick(30)

    finally:
        env.close()


if __name__ == "__main__":
    main()
