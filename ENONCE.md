# Projet — Classification d'images : de zéro au transfer learning

Module **Creative Technology — Intelligence Artificielle**
Dépôt de référence : <https://github.com/nathanvid/Creative-Technology>

## Objectif

Refaire, sur un **nouveau jeu de données d'images**, la démarche vue en cours sur CIFAR-10 : explorer les données, les préparer, entraîner un réseau conçu par vous, puis vérifier si un réseau **pré-entraîné** (transfer learning) fait mieux. Chaque choix doit être **justifié**, et les résultats évalués avec des métriques adaptées.

## Étape 0 — Comprendre ce qui a été fait en cours

Avant de commencer, relisez et faites tourner les notebooks du dépôt :

- `seance-1/cifar10.ipynb` : chargement de CIFAR-10, découpage train / validation / test, normalisation par canal, MLP contre CNN, surapprentissage, augmentation de données ;
- `seance-3/01_transfert_learning.ipynb` : ResNet18 pré-entraîné sur ImageNet, backbone gelé + nouvelle tête, fine-tuning partiel et complet.

Vous devez être capables d'expliquer chaque étape de ces notebooks : c'est la base de tout le projet.

## Étape 1 — Choisir un jeu de données

Choisissez un jeu de données de **classification d'images**, proche de CIFAR-10 par la nature des images (photos, plusieurs classes), mais **différent** de celui vu en cours.

Exemples possibles (non exhaustif) : CIFAR-100, STL-10, SVHN, Oxford Flowers 102, Oxford-IIIT Pet, EuroSAT, Intel Image Classification (Kaggle)…

Indiquez la source du jeu de données, le nombre d'images, le nombre de classes et la taille des images.

## Étape 2 — Explorer le jeu de données

Analysez les données **avant** d'entraîner quoi que ce soit :

- **répartition des classes** : le jeu de données est-il équilibré ou déséquilibré ? (histogramme du nombre d'images par classe, sur chaque split) ;
- affichage d'exemples d'images pour chaque classe ;
- taille, format et nombre de canaux des images ;
- tout autre élément pertinent (images en double, classes visuellement proches, qualité des labels…).

**Justifiez votre exploration** : expliquez ce que chaque analyse vous apprend et quelles conséquences elle a sur la suite (choix de la métrique, du découpage, de la fonction de perte, du rééquilibrage éventuel, etc.).

## Étape 3 — Pré-traiter les données

- Découpage **train / validation / test** (le test n'est utilisé qu'une seule fois, à la fin) ;
- **Normalisation** (notamment) : moyenne et écart-type **par canal**, calculés sur le train uniquement. Expliquez pourquoi on normalise et pourquoi ces statistiques ;
- Redimensionnement si nécessaire ;
- Augmentation de données si pertinente (et justifiée).

## Étape 4 — Entraîner un modèle et justifier son architecture

- Construisez et entraînez votre propre réseau (CNN conseillé) ;
- **Justifiez l'architecture** : nombre et type de couches, taille des kernels, pooling, nombre de filtres, régularisation (dropout, batch norm…), nombre de paramètres. Pourquoi ces choix sont-ils adaptés à vos données ?
- Précisez les hyperparamètres d'entraînement (optimiseur, learning rate, batch size, nombre d'epochs) ;
- Suivez les courbes d'entraînement et de validation (TensorBoard ou matplotlib) et commentez le surapprentissage éventuel.

## Étape 5 — Tester le transfer learning

- Cherchez un **réseau pré-entraîné** adapté (par exemple ResNet, EfficientNet, MobileNet… disponibles dans `torchvision.models`) et justifiez votre choix ;
- Adaptez-le à votre jeu de données (nouvelle tête de classification, pré-traitement attendu par le réseau, notamment sa normalisation) ;
- Testez au moins une stratégie, idéalement plusieurs : backbone gelé + tête seule, fine-tuning partiel, fine-tuning complet ;
- **Concluez** : le transfer learning est-il intéressant ici ? Comparez à votre modèle entraîné de zéro en performance, en temps d'entraînement et en quantité de données nécessaire.

## Étape 6 — Évaluer avec les bonnes métriques

Pour chaque modèle (modèle de zéro et modèle(s) en transfer learning), donnez sur le jeu de **test** :

- les courbes de **loss** (train et validation) ;
- l'**accuracy** ;
- le **recall** (par classe et moyen) ;
- la **matrice de confusion**.

Interprétez les résultats : quelles classes sont confondues entre elles, et pourquoi ? Les métriques choisies sont-elles pertinentes au vu de l'équilibre des classes observé à l'étape 2 ?
