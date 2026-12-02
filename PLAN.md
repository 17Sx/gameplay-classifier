# Projet — Reconnaître le jeu vidéo à partir d'une capture d'écran

Plan de travail suivant [ENONCE.md](ENONCE.md). Pour chaque étape : **ce qu'on fait**, **pourquoi**, et **ce que tu dois savoir expliquer à l'oral**.

À partir d'une image de gameplay, le modèle doit dire de quel jeu il s'agit parmi 10 : **Among Us, Apex Legends, Fortnite, Forza Horizon, Free Fire, Genshin Impact, God of War, Minecraft, Roblox, Terraria**.

---

## Étape 0 — Ce qu'on reprend du cours

| Notion du cours | Où | Ce qu'on en réutilise |
|---|---|---|
| Découpage train / val / test, test utilisé une seule fois | `seance-1/cifar10.ipynb` §2 | Même principe, mais on doit le faire nous-mêmes (voir étape 3) |
| Normalisation **par canal** | `seance-1/cifar10.ipynb` §2 | Recalculée sur nos images |
| CNN : localité, partage des poids, calcul des tailles, MLP contre CNN | `seance-1/cifar10.ipynb` §3-4 | Notre modèle « de zéro » |
| Surapprentissage, dropout, augmentation | `seance-1/cifar10.ipynb` §7 | Choix d'augmentations adaptés aux jeux vidéo |
| ResNet18 ImageNet, backbone gelé, fine-tuning, courbe « nb d'images par classe » | `seance-3/01_transfert_learning.ipynb` | Toute l'étape 5 |

**À savoir expliquer :** pourquoi un CNN plutôt qu'un MLP sur des images (biais inductif), et ce que « geler le backbone » veut dire.

---

## Étape 1 — Le jeu de données

- **Source :** [Bingsu/Gameplay_Images](https://huggingface.co/datasets/Bingsu/Gameplay_Images) sur Hugging Face, copie du dataset Kaggle [aditmagotra/gameplay-images](https://www.kaggle.com/datasets/aditmagotra/gameplay-images). Licence **CC-BY 4.0**.
- **Chargement en une ligne :**
  ```python
  from datasets import load_dataset
  ds = load_dataset("Bingsu/Gameplay_Images")   # un seul split "train" de 10 000 images
  ```
- **Contenu :** **10 jeux × 1 000 images = 10 000 images**, toutes en **640×360** (vérifié). Images extraites toutes les quelques secondes de vidéos de gameplay YouTube, en janvier 2022.
- **Poids :** environ **2,5 Go** à télécharger. On le fait une seule fois, puis on garde une version réduite (étape 3).

**Lien avec CIFAR-10 :** même structure (10 classes, ~10 000 images couleur, classes équilibrées). Différence de fond : ce ne sont pas des objets mais des **styles visuels** complets (graphismes, palette de couleurs, interface du jeu).

---

## Étape 2 — Explorer le jeu de données

> **Fait :** [notebooks/01_exploration.ipynb](notebooks/01_exploration.ipynb) (données préparées par [prepare_data.py](prepare_data.py)). Principaux résultats :
> - 1 000 images par jeu, confirmé ;
> - images voisines quasi identiques sur ~50 lignes (jusqu'à ~100 pour Terraria) ;
> - 784 images (7,8 %) ont un quasi-doublon, dont des écrans de chargement qui reviennent 300 lignes plus loin, et des écrans noirs dans 3 jeux ;
> - l'interface fixe de chaque jeu ressort nettement dans l'image moyenne ;
> - **la couleur seule donne 61,3 %** sur le découpage contigu, contre 76,9 % sur un découpage aléatoire : **+15,6 points artificiels** dus aux images voisines.

### Analyses à faire

1. **Répartition des classes.**
   → Résultat attendu (vérifié) : **exactement 1 000 images par jeu**, dataset **parfaitement équilibré**.
   → Conséquence : l'accuracy est une métrique honnête ; une IA qui répond au hasard aurait 10 %.

2. **Format des images.** Toutes en 640×360 (16:9), en couleur (vérifié sur les statistiques du dataset).
   → Conséquence : un seul redimensionnement, le même pour toutes les images.

3. **Ordre des images.** Le dataset est **trié par jeu** (lignes 0-999 = Among Us, 1000-1999 = Apex…). À l'intérieur d'un jeu, des lignes consécutives viennent **de la même vidéo** : sur l'échantillon regardé, les lignes 7000 à 7003 (Minecraft) montrent la même forêt, le même joueur, au même endroit.
   → À mesurer : ressemblance entre images voisines comparée à des images tirées au hasard (par exemple avec un *hash perceptuel* ou la différence moyenne de pixels sur des images réduites).
   → Conséquence **majeure** : un découpage aléatoire mettrait des images de la même scène dans le train **et** le test → score gonflé. D'où le découpage par blocs (étape 3).

4. **Ce qu'il y a vraiment sur les images.** Sur l'échantillon, j'ai vu :
   - **l'interface du jeu (HUD)** : barre d'inventaire et cœurs de Minecraft, mini-carte de Terraria, code de partie d'Among Us ;
   - des **écrans qui ne sont pas du gameplay** : menu d'inventaire de Minecraft, écran d'accueil de Fortnite ;
   - du **texte qui donne directement la réponse** : le logo « FORZA HORIZON 4 » incrusté sur une image ;
   - des éléments ajoutés par les youtubeurs (coordonnées affichées à l'écran).
   → Conséquence : le modèle risque de reconnaître **l'interface ou le logo** plutôt que le jeu lui-même. À discuter, et à vérifier à l'étape 6.

5. **Couleur et luminosité par jeu** (moyenne R, G, B, histogramme de luminosité).
   → Montre que certains jeux ont une « signature » de couleurs (Minecraft vert et brun, Among Us sombre, Fortnite très saturé). Sert aussi pour la normalisation.

6. **Jeux qui se ressemblent** : lister les paires à risque avant d'entraîner.
   → Battle royales à la troisième personne (Fortnite, Free Fire, Apex), jeux « en blocs » (Minecraft, Roblox), jeux 2D (Terraria, Among Us), jeux réalistes (God of War, Forza).

**À savoir expliquer :** pourquoi des images d'une même vidéo dans le train et le test faussent l'évaluation, et pourquoi un modèle qui « lit » le logo n'a pas vraiment appris à reconnaître le jeu.

---

## Étape 3 — Pré-traiter les données

| Choix | Justification |
|---|---|
| **Redimensionner une seule fois** en 144×256 et sauvegarder | Garde le format 16:9 (pas de déformation). 640×360 est trop lourd pour un CNN de zéro sur un portable ; 144×256 garde les formes et les couleurs. On évite de retélécharger et redécoder 2,5 Go à chaque fois |
| **Découpage contigu par jeu** : pour chaque jeu, les 70 % premières lignes en train, les 15 % suivantes en val, les 15 % dernières en test, avec une **marge de 50 images** entre deux parties | Les images voisines viennent de la même vidéo : en coupant en morceaux continus, on limite le partage de scènes entre train et test. La marge de 50 vient de la mesure de l'exploration (§4.2). On teste ainsi sur des passages **jamais vus** |
| **Quasi-doublons retirés** de la validation et du test quand ils existent déjà dans le train | Certains écrans (chargement, menus) reviennent tout au long des vidéos : la marge ne suffit pas. Résultat : 6 750 train / 963 val / 1 183 test, sauvegardé dans `data/split_contigu.pt` |
| **Expérience de contrôle** : refaire l'entraînement avec un découpage **aléatoire** et comparer l'accuracy de test | Déjà vu avec la couleur seule (+15,6 points en aléatoire) : à refaire avec le CNN pour confirmer |
| **Normaliser par canal** avec moyenne et écart-type **calculés sur le train uniquement** | Centrer et réduire stabilise l'apprentissage ; calculer sur le train seul évite toute fuite d'information du test |
| Pour le ResNet : normaliser avec les **statistiques d'ImageNet** | Le réseau pré-entraîné attend des entrées dans cette échelle |
| **Augmentation :** `RandomResizedCrop` (garder 60 à 100 % de l'image) | Le modèle ne voit pas toujours les bords de l'écran (où est l'interface) : il est poussé à regarder **le jeu lui-même** |
| Légère variation de **luminosité / contraste** | Les vidéos YouTube n'ont pas toutes la même qualité ni la même luminosité |
| **Pas** de flip vertical | Aucun jeu ne s'affiche à l'envers |
| Flip horizontal : **à discuter** | Le décor reste crédible, mais l'interface et le texte sont inversés. À tester avec et sans |
| **Pas** de changement de teinte | La palette de couleurs fait partie du style du jeu |

**À savoir expliquer :** pourquoi chaque augmentation « ne change pas la classe », et pourquoi le découpage contigu est plus honnête que le découpage aléatoire ici.

---

## Étape 4 — Modèle entraîné de zéro

> **Fait (étapes 3 et 4) :** [notebooks/02_cnn_from_scratch.ipynb](notebooks/02_cnn_from_scratch.ipynb). Résultats sur le test (découpage contigu) :
> - couleur seule 61,3 % → **MLP 84,6 %** → **CNN 91,4 %** (recall moyen 91,2 %), avec 392 000 paramètres pour le CNN contre 3,7 millions pour le MLP ;
> - points faibles : Roblox (66 %, souvent pris pour Apex) et Free Fire (73 %) ;
> - le même CNN obtient 98,4 % avec un découpage aléatoire : **+7 points artificiels**.

Base : le CNN de la séance 1, adapté à des images bien plus grandes (144×256 contre 32×32).

- **4 blocs** `Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2`, avec 32 → 64 → 128 → 256 filtres.
  Tailles : 144×256 → 72×128 → 36×64 → 18×32 → 9×16.
  → Plus de blocs que sur CIFAR-10 : il faut plus de réductions pour que les neurones de la dernière couche « voient » une grande partie de l'écran.
- **Global average pooling** (9×16 → 1), puis `Dropout(0.3)`, puis `Linear(256, 10)`.
  → Le style d'un jeu est présent **partout** dans l'image (textures, couleurs, rendu) : faire la moyenne sur toute l'image a du sens. Et ça évite un énorme `Flatten` (256×9×16 = 36 864 entrées) qui surapprendrait.
- **Point de comparaison** : le **MLP** de la séance 1 sur les mêmes données.
- Entraînement : AdamW, *cosine schedule*, ~20-30 epochs, on garde le checkpoint de **meilleure accuracy de validation**.
- Suivre `loss/train` et `loss/val` dans TensorBoard et commenter le surapprentissage.

**À savoir expliquer :** le calcul des tailles couche par couche, le nombre de paramètres, et pourquoi le global average pooling convient à une tâche de « style ».

---

## Étape 5 — Transfer learning

> **Fait :** [notebooks/03_transfer_learning.ipynb](notebooks/03_transfer_learning.ipynb) (code partagé dans [commun.py](commun.py)). Résultats sur le test :
> - backbone gelé **90,9 %** (5 130 paramètres entraînés), fine-tuning partiel **95,7 %**, **fine-tuning complet lr 1e-4 : 96,1 %** (meilleur modèle, +4,7 points sur le CNN de zéro) ; avec lr 1e-2 : 79,3 % (features d'ImageNet détruites) ;
> - avec peu de données : +29 points sur le CNN de zéro à 5 images par jeu ; 50 images par jeu suffisent pour égaler le CNN de zéro entraîné sur 675 ;
> - hypothèse « meilleur sur les jeux réalistes » **non confirmée** ; le plus gros gain est sur Roblox (66 → 90 %). Point faible restant : Free Fire (80 %).

- **Réseau : ResNet18 pré-entraîné sur ImageNet** (`torchvision.models.resnet18`).
  Justification : vu en cours, léger (11 M paramètres), entraînable sur un portable ; ses couches détectent bords, textures et couleurs, utiles sur n'importe quelle image.
- **Les vraies questions :**
  1. Avec 1 000 images par jeu, la tâche est peut-être **déjà facile** pour un CNN de zéro. Le transfer learning apporte-t-il encore quelque chose ?
  2. ImageNet, ce sont des **photos réelles**. Le réseau pré-entraîné est-il meilleur sur les jeux **réalistes** (Forza, God of War) que sur les jeux **stylisés** (Among Us, Terraria, Minecraft) ? → à regarder dans le recall par classe.
- **Stratégies à comparer** (comme en séance 3) :
  1. backbone **gelé** + nouvelle tête `Linear(512, 10)` ;
  2. fine-tuning **partiel** (`layer4` + tête) ;
  3. fine-tuning **complet** avec un petit learning rate (1e-4).
- **Courbe d'apprentissage** : accuracy en fonction du nombre d'images d'entraînement par jeu (5, 10, 25, 50, 100, 700), pour le CNN de zéro et pour le ResNet. C'est elle qui permet de **conclure** : avec peu d'images le ResNet devrait écraser le CNN de zéro, avec toutes les images l'écart devrait se réduire.
- **Conclure** sur : performance, temps d'entraînement, données nécessaires.

**À savoir expliquer :** pourquoi geler le backbone protège les features pré-entraînées, et pourquoi un grand learning rate en fine-tuning complet fait chuter la performance.

---

## Complément — Étude d'ablation (dropout, BatchNorm, normalisation interne, couche en plus)

> **Fait :** [notebooks/04_ablation.ipynb](notebooks/04_ablation.ipynb). 7 variantes du CNN de zéro, un seul élément changé à la fois, 15 epochs chacune, même graine. Résultats sur le test :
> - CNN nu 73,5 % → **+ BatchNorm 88,1 % (+14,6 points)** : l'élément le plus utile, il accélère et stabilise l'apprentissage ;
> - dropout final : pas d'effet mesurable en 15 epochs ; **dropout spatial dans les blocs : −8,7 points** (sous-apprentissage) ;
> - **5ᵉ bloc convolutif : 90,8 % (+3,2 points)**, pour 4 fois plus de paramètres ;
> - **LayerNorm à la place de la BatchNorm : 76,0 % (−11,6 points)**, instable : la normalisation des transformers, pas des CNN.

**À savoir expliquer :** ce que fait une BatchNorm (normaliser les activations par canal avec les statistiques du batch, puis γ et β appris), la différence avec une LayerNorm (normalisation image par image), et pourquoi le dropout est désactivé en évaluation.

---

## Étape 6 — Évaluation

Pour chaque modèle (MLP, CNN de zéro, ResNet), sur le **test** (découpage contigu) :

- **Courbes de loss** train / val.
- **Accuracy**.
- **Recall par classe** et **recall moyen (macro)**.
- **Matrice de confusion** 10×10. Confusions attendues : Fortnite / Free Fire / Apex, Minecraft / Roblox.
- **Regarder les erreurs** : afficher les images mal classées. Ce sont souvent des menus, des écrans de chargement ou des écrans noirs : des images où même un humain hésiterait.
- **Bonus — où regarde le modèle ?** Carte d'occlusion ou Grad-CAM : le modèle regarde-t-il le décor, ou l'interface et les logos ?

**À savoir expliquer :** la différence entre accuracy et recall, pourquoi les confusions observées sont « défendables », et ce que l'expérience « découpage aléatoire contre découpage contigu » prouve.
