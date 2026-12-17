# Feuille de route du projet : Modélisation d'un environnement de jeu (World Model)

Ce document récapitule les différentes étapes à suivre pour collecter les données, compresser les images via des autoencodeurs, et enfin prédire l'évolution du jeu dans l'espace latent.

---

## Étape 1 : Constitution et exploration du jeu de données
* **Collecte :** Jouer et sauvegarder un certain nombre de parties pour constituer votre base de données.
* **Outils à disposition :** Vous disposez déjà des programmes nécessaires pour jouer, sauvegarder, vérifier et regrouper vos parties.
* **Analyse des données :** Prenez le temps de bien observer comment sont représentées les **images** ainsi que les **actions du joueur**.

## Étape 2 : Réalisation d'un premier Autoencodeur (AE)
* **Principe :** Prendre une image du jeu, la compresser à l'aide d'un premier réseau de neurones (**l'encodeur**), puis tenter de reconstruire l'image initiale avec un second réseau (**le décodeur**).
* **Architecture :** Vous aurez notamment besoin d'utiliser des réseaux de neurones convolutifs (**CNN**), en vous appuyant sur les expérimentations réalisées lors du **TP1**.

## Étape 3 : Expérimentations et analyse de l'espace latent
* **Taux de compression :** Tester différentes architectures et tailles d'espace latent (jusqu'à quel point peut-on compresser une image sans perdre trop d'informations critiques ?).
* **Visualisation :** Explorer et visualiser la distribution des représentations des images dans l'espace latent à l'aide de méthodes de réduction de dimension (comme **t-SNE** ou **UMAP**, que nous verrons ensemble).
* **Ressources :** N'oubliez pas de vous référer aux indications données au début dans le *guide des images*.

## Étape 4 : Passage à l'Autoencodeur Variationnel (VAE)
* **Évolution :** Implémenter un autre type d'architecture, appelé **Autoencodeur Variationnel (VAE)**.
* **Évaluation :** Comparer la qualité des reconstructions et la structure de l'espace latent avec celles obtenues lors des étapes précédentes.

## Étape 5 : Prédiction de la dynamique du jeu (World Model)
* **Objectif :** Une fois que vous savez représenter une image dans un espace latent, l'idée est d'apprendre à prédire ce qui va se passer dans le jeu.
* **Fonctionnement :** En connaissant la représentation latente de l'image actuelle ($z_t$) et l'action effectuée par le joueur ($a_t$, ex. : *accélérer, tourner à gauche, etc.*), le modèle doit prédire la représentation de l'image suivante ($\hat{z}_{t+1}$).
* **Modèle :** Pour cette tâche, vous pourrez commencer par entraîner un réseau de neurones relativement simple (ex. : un perceptron multicouche / MLP).

## Étape 6 : Reconstruction et évaluation des prédictions
* **Génération :** Utiliser le **décodeur** entraîné précédemment pour reconstruire l'image à partir de la représentation prédite ($\hat{z}_{t+1}$).
* **Comparaison :** Comparer visuellement et quantitativement cette image prédite avec l'image réellement obtenue dans le jeu à l'instant $t+1$.
