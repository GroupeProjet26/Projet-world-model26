import numpy as np
import pygame
import gymnasium as gym


env = gym.make("CarRacing-v3", render_mode="human")

observation, info = env.reset()

running = True

print("Commandes :")
print("  ↑ : accélérer")
print("  ↓ : freiner")
print("  ← : tourner à gauche")
print("  → : tourner à droite")
print("  R : recommencer")
print("  Q : quitter")


while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_q:
                running = False

            if event.key == pygame.K_r:
                observation, info = env.reset()

    keys = pygame.key.get_pressed()

    steering = 0.0
    gas = 0.0
    brake = 0.0

    if keys[pygame.K_LEFT]:
        steering = -1.0

    if keys[pygame.K_RIGHT]:
        steering = 1.0

    if keys[pygame.K_UP]:
        gas = 1.0

    if keys[pygame.K_DOWN]:
        brake = 0.8

    action = np.array(
        [steering, gas, brake],
        dtype=np.float32
    )

    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        observation, info = env.reset()


env.close()