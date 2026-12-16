# Les Fondamentaux du Deep Learning : MLP, Descente de Gradient et CNN

## Introduction

Comment des tableaux d'ombres et de lumières ou de simples coordonnées 2D peuvent-ils être transformés par un algorithme pour détecter un visage ou séparer deux formes entrelacées ? Derrière cette apparente magie du Deep Learning se cache une mécanique d'une grande élégance : la descente de gradient, l'ajustement rigoureux de paramètres et la structuration progressive d'architectures de neurones.

Dans cette leçon guidée, vous allez explorer pas à pas les fondamentaux des réseaux de neurones, la construction d'une chaîne de traitement sans biais et la puissance des réseaux convolutifs pour l'image.

**À la fin de cette leçon, vous serez capable de :**

- Construire et analyser un modèle de réseau de neurones denses (MLP) avec l'API fonctionnelle de Keras.
- Expliciter la mécanique complète de l'apprentissage par descente de gradient, de la propagation avant à la rétropropagation.
- Concevoir une chaîne de traitement rigoureuse évitant le *data leakage* et évaluant les modèles par validation croisée stratifiée.
- Diagnostiquer et combattre le surapprentissage (*overfitting*) à l'aide d'outils de régularisation et de l'arrêt précoce (`EarlyStopping`).
- Structurer un réseau convolutif (CNN) adapté aux images en comprenant le rôle de chaque bloc constitutif (`Conv2D`, `MaxPooling2D`, `Flatten`).

---

## 1. Les fondamentaux des réseaux denses et l'API fonctionnelle Keras

Pour comprendre les réseaux de neurones denses, appelés aussi **MLP** (*Multi-Layer Perceptron*), rien ne vaut un problème visuel et concret : la séparation d'un jeu de données synthétique en 2D comme `make_moons`. Ce jeu de données génère deux demi-cercles entrelacés (les classes `0` et `1`) avec un certain niveau de bruit. Parce que les deux formes s'imbriquent, une simple droite ne peut pas séparer les classes : il faut apprendre une **frontière de décision non linéaire**.

Plutôt que d'empiler des couches à l'aveugle, l'API fonctionnelle de Keras permet de relier explicitement des tenseurs pour concevoir l'architecture :

- **`Input(shape=(2,))`** : Crée un tenseur symbolique qui sert de « prise d'entrée ». Il indique au modèle que chaque exemple est composé de 2 caractéristiques (les coordonnées $x_1, x_2$). Cet objet est déclaré avant d'envoyer les vraies données (`X_train`) afin que Keras calcule à l'avance les dimensions des matrices de poids.
- **`Dense(32, activation="relu", name="h1")(inputs)`** : Instancie une couche cachée de 32 neurones entièrement connectés à l'entrée. Chaque neurone effectue une somme pondérée des entrées, ajoute un biais, puis applique la fonction d'activation **ReLU** ($\max(0, x)$). ReLU annule les valeurs négatives pour casser la linéarité et permettre au réseau d'épouser des formes complexes.
- **`Dense(1, activation="sigmoid", name="output")(x)`** : Représente la couche de sortie avec 1 seul neurone (dans le cadre d'une classification binaire). La fonction **sigmoïde** compresse la sortie sous forme d'une probabilité continue entre $0$ et $1$ (souvent seuillée à $0.5$).

Une fois le modèle assemblé avec `Model(inputs, outputs, name="mlp_moons")`, l'entraînement s'organise en trois notions clés :

1. **Compilation (`compile`)** : On sélectionne l'optimiseur (comme `Adam` avec son taux d'apprentissage), la fonction de perte (`binary_crossentropy`) et la métrique d'évaluation (`accuracy`).
2. **Batch, Step et Epoch** : Les données d'entraînement sont découpées en paquets appelés *batches* (par exemple de 32 exemples). Traiter un *batch* et mettre à jour les poids équivaut à **1 step**. Parcourir l'intégralité du jeu d'entraînement correspond à **1 epoch**.
3. **La mémoire des poids** : Relancer `model.fit()` sur un modèle déjà entraîné poursuit l'apprentissage à partir des poids actuels sans repartir de zéro. Pour comparer deux réglages de manière équitable, il est indispensable de réinstancier un modèle totalement neuf.

---

## 2. Le moteur de l'apprentissage : Forward, Loss et Descente de Gradient

Comment un réseau de neurones ajuste-t-il ses paramètres pour apprendre à classer des données ? L'apprentissage repose sur une grande boucle constituée de trois étapes fondamentales : la propagation avant (*Forward Propagation*), l'évaluation de l'erreur (*Loss*), et la rétropropagation avec descente de gradient (*Backward Propagation*).

### 1. La propagation avant (*Forward Propagation*)

Les données d'entrée $X$ traversent les couches successives du réseau. À chaque neurone, le système calcule une combinaison linéaire des entrées avec ses poids ($\sum W_i X_i + b$), puis lui applique la fonction d'activation. À la sortie finale, le réseau émet une prédiction $\hat{y}$.

### 2. La fonction de perte (*Loss* / Perte)

La fonction de perte $J$ (comme la `binary_crossentropy` ou les moindres carrés) mesure mathématiquement l'écart entre la prédiction $\hat{y}$ du modèle et la vraie étiquette $y$.

> **Attention à ne pas confondre `accuracy` et `loss` :**
>
> - L'**accuracy** est la proportion de prédictions correctes (entre $0.0$ et $1.0$, soit $0\%$ à $100\%$).
> - La **loss** est une mesure continue de l'erreur de confiance. Plus elle est proche de $0$, plus le modèle est performant. Elle n'est pas plafonnée à $1$. Ainsi, la somme de l'accuracy et de la loss n'a aucune raison de valoir $1$.

### 3. La descente de gradient et la rétropropagation (*Backward Propagation*)

L'objectif de l'optimisation est de trouver les poids $W$ qui minimisent la fonction de perte $J$. On imagine la *loss* comme une surface en relief : la descente de gradient calcule la dérivée partielle de $J$ par rapport à chaque poids afin d'obtenir la pente de l'erreur.

En partant de la sortie et en remontant vers l'entrée (la rétropropagation), le réseau applique la règle de mise à jour suivante pour chaque poids :

$$
W_{\text{nouveau}} = W_{\text{actuel}} - \eta \times \frac{\partial J}{\partial W}
$$

où $\eta$ représente le **learning rate** (taux ou pas d'apprentissage) :

- Si le *learning rate* est **trop petit**, la descente est excessivement lente.
- S'il est **trop grand**, l'optimiseur risque de dépasser le minimum et d'osciller sans jamais converger.

### Pourquoi préférer ReLU à Sigmoïde dans les couches cachées ?

Si l'on utilisait la fonction sigmoïde dans les couches cachées, sa dérivée deviendrait extrêmement petite dès que les valeurs s'éloignent de zéro. Lors de la rétropropagation, la multiplication de ces petites dérivées annulerait progressivement le gradient transmis aux premières couches (**problème de disparition du gradient** ou *vanishing gradient*). La fonction **ReLU** résout ce problème en conservant une dérivée constante égale à $1$ pour toutes les valeurs positives.

---

## 3. Construire une chaîne de traitement propre : Éviter le Data Leakage et l'Overfitting

Un modèle qui obtient un excellent score sur ses données d'entraînement peut s'avérer inutile sur le terrain s'il a simplement mémorisé les données au lieu de généraliser. Une méthodologie rigoureuse impose trois étapes de contrôle sanitaire du code.

### 1. Éviter la fuite de données (*Data Leakage*)

La fuite de données se produit lorsque des informations issues du jeu de test s'infiltrent dans l'apprentissage. Par exemple, un outil comme `StandardScaler` calcule la moyenne et l'écart-type des variables pour les normaliser. Il doit impérativement être ajusté (`fit`) **uniquement** sur les données d'entraînement (`X_train`), puis appliqué (`transform`) sur les jeux de validation et de test. Ajuster le scaler sur l'ensemble des données avant le découpage est une erreur classique qui biaise les évaluations.

### 2. Évaluer de manière robuste avec la validation croisée (`StratifiedKFold`)

Un unique découpage train/test peut donner un résultat artificiellement bon ou mauvais selon la chance du tirage. Pour mesurer la réelle capacité de généralisation :

- `StratifiedKFold` découpe les données d'entraînement en $k$ sous-ensembles (ou *folds*), en préservant la proportion exacte de chaque classe.
- À chaque itération, un nouveau *scaler* et un nouveau modèle sont réinitialisés à partir de zéro.
- On calcule ainsi la **moyenne** et l'**écart-type** des performances. Une accuracie moyenne de $77\%$ avec un écart-type de $\pm 20\%$ révèle un modèle très instable, alors qu'un écart-type faible confirme sa fiabilité.
- Le jeu de test final (`X_test`) reste scellé et isolé pour l'évaluation ultime.

### 3. Distinguer et combattre le surapprentissage (*Overfitting*)

Lors de l'entraînement, il convient d'observer trois jeux de données différents :

- **Apprentissage** : effectue la propagation avant et arrière pour mettre à jour les poids.
- **Validation** : n'effectue qu'une propagation avant sur des données non utilisées pour l'ajustement des poids, afin de contrôler la généralisation au fil des *epochs*.
- **Test** : sert à l'évaluation finale indépendante.

Si la perte d'entraînement continue de baisser alors que la perte de validation stagne ou remonte, le modèle fait du **surapprentissage (*overfitting*)** : il apprend le bruit par cœur. À l'inverse, si les performances restent mauvaises sur les deux jeux, le modèle fait du **sous-apprentissage (*underfitting*)** (architecture trop simple ou manque d'époques).

Pour contrer l'*overfitting*, le callback **`EarlyStopping`** surveille la perte de validation (`val_loss`) et interrompt l'entraînement dès qu'elle ne s'améliore plus pendant un nombre défini d'époques (`patience`), tout en restaurant les meilleurs poids obtenus (`restore_best_weights=True`). Une fois validé, on sauvegarde à la fois le *scaler* (`joblib`) et le modèle (`.keras`).

---

## 4. Les Réseaux Convolutifs (CNN) pour le traitement d'images

Passer de coordonnées 2D à des images (par exemple de taille $128 \times 128$ pixels en 3 canaux couleur RVB) change profondément la nature du problème. Si l'on transformait une telle image directement en un vecteur 1D pour l'injecter dans un réseau dense MLP, deux problèmes majeurs surviendraient :

1. **La structure spatiale 2D** (la proximité entre pixels voisins) serait détruite.
2. **Le nombre de paramètres exploserait** instantanément (des millions de poids dès la première couche), provoquant un surapprentissage massif et des calculs saturés.

### Les briques élémentaires d'un CNN

Les réseaux convolutifs (CNN) résolvent ce problème en introduisant des mécanismes d'extraction spatiale :

- **`Conv2D`** : Fait glisser de petites matrices de poids (les filtres, par exemple de taille $3 \times 3$) sur l'image pour calculer des produits scalaires locaux. Dans les premières couches, ces filtres apprennent à repérer des contours et des textures brutes. Dans les couches plus profondes, ils combinent ces éléments pour détecter des formes complexes (yeux, roues, motifs).
- **`MaxPooling2D`** : Réduit la taille spatiale (hauteur et largeur) des cartes de caractéristiques d'un facteur 2 (souvent avec une fenêtre $2 \times 2$) en ne conservant que la valeur maximale. Cela réduit la quantité de calculs futurs et apporte une légère invariance aux petits décalages de l'image.
- **`Flatten`** : Une fois la dimension spatiale suffisamment réduite, `Flatten` déroule le volume 3D final ($\text{hauteur} \times \text{largeur} \times \text{filtres}$) en un vecteur 1D prêt à alimenter les couches denses de classification finale.

### Une architecture progressive et régularisée

Pour construire un CNN efficace et économe en paramètres, on applique une structure en pyramide inversée : on empile des blocs `Conv2D` + `MaxPooling2D` en augmentant progressivement le nombre de filtres ($32 \rightarrow 64 \rightarrow 128$) tout en réduisant les dimensions spatiales.

Pour stabiliser l'apprentissage sur des jeux d'images de taille réduite, deux couches spécialisées s'ajoutent à l'arsenal :

- **`BatchNormalization`** : Normalise les activations intermédiaires au sein de chaque *batch*, ce qui stabilise et accélère grandement la convergence.
- **`Dropout`** : Désactive aléatoirement un pourcentage de neurones (ex. $25\%$ ou $50\%$) lors de chaque *step* d'entraînement. Cela force le réseau à ne pas dépendre excessivement d'un seul neurone et empêche les co-adaptations complexes qui mènent au surapprentissage.

---

## Résumé

Le Deep Learning repose sur une méthodologie rigoureuse : choisir la bonne structure de réseau (dense pour le tabulaire, convolutive pour l'image), régler finement l'optimisation par descente de gradient, et protéger le modèle contre le surapprentissage grâce à une validation croisée étanche.

**Points clés à retenir :**

- **API Fonctionnelle Keras** : `Input()` spécifie la forme de l'entrée symbolique, tandis que `Dense()` et les fonctions d'activation (ReLU pour l'intermédiaire, Sigmoïde/Softmax pour la sortie) construisent la frontière de décision non linéaire.
- **Apprentissage et Gradients** : La *Forward Propagation* calcule la prédiction et la *Loss*, puis la *Backward Propagation* distribue les dérivées de l'erreur pour ajuster les poids via le *learning rate*.
- **Rigueur des prétraitements** : `StandardScaler` doit toujours être ajusté uniquement sur les données d'entraînement. `StratifiedKFold` garantit une évaluation impartiale (moyenne et écart-type) en réinitialisant le modèle à chaque pli.
- **Gestion de l'Overfitting** : La divergence entre la perte d'entraînement et de validation signale le surapprentissage. L'outil `EarlyStopping` permet d'arrêter l'entraînement au sommet de sa capacité de généralisation.
- **Spécificité des CNN** : Les couches `Conv2D` extraient des caractéristiques spatiales locales et `MaxPooling2D` réduit la dimensionnalité, évitant l'explosion de paramètres d'un simple MLP sur les images.
