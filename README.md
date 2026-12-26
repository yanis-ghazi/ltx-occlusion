# Caméra masquée 2 s : LTX-Video contre Kalman

Quand une caméra fixe est masquée pendant 2 secondes, un modèle de génération vidéo utilisé comme prédicteur de scène devine-t-il mieux où sont les piétons qu'une méthode simple ?

Sur MOT17, non : au global, l'image figée, Kalman et LTX-Video font jeu égal. LTX-Video est devant sur les piétons qui marchent à 2 s, mais l'écart reste dans la marge d'une graine à l'autre, et il perd des piétons immobiles que l'image figée garde.

## Protocole

- **Données** : MOT17 train, séquences à caméra fixe 02, 04 et 09, copie FRCNN. Les trois copies DPM / FRCNN / SDP ont été vérifiées identiques (images et vérité terrain). Caméras fixes vérifiées par recalage ORB : décalage maximal de 5,5 / 2,5 / 1,1 px en 1920×1080, contre 753 px pour MOT17-05 (caméra mobile).
- **Fenêtres** : 2 s visibles puis 2 s masquées, sans chevauchement, soit 16 fenêtres. La première de chaque scène sert au réglage des seuils ; les 13 autres sont évaluées.
- **Temps** : passage à 24 fps pour LTX-Video, avec 49 images visibles et 48 générées. Les horizons 0,5 / 1 / 1,5 / 2 s tombent exactement sur des images MOT (30 fps).
- **Méthodes**
  - A : dernière image visible répétée.
  - B : ByteTrack sur les détections de la partie visible (pas sur les annotations), puis prolongation des boîtes par le filtre de Kalman.
  - C : `LTXConditionPipeline`, `Lightricks/LTX-Video-0.9.5`, conditionné par les 49 images visibles, 1024×576, 30 étapes, guidage 3, même prompt neutre partout, graines 0, 1 et 2. Transformer en fp16, autoencodeur en fp32, prompt encodé une fois par T5 sur CPU.
  - Plafond : même détecteur sur la vraie vidéo masquée, à la même résolution.
  - Plafond VAE : vraie vidéo passée dans l'autoencodeur de LTX, sans génération. Il isole ce que l'autoencodeur seul fait perdre.
- **Mesure** : même détecteur (YOLO11x, personnes, 1024×576) sur A, C et les plafonds. Association hongroise avec les annotations, IoU ≥ 0,3 pour toutes les méthodes.
  - Cibles : piétons visibles (visibilité ≥ 0,25) sur la dernière image visible.
  - Les piétons qui entrent pendant le masquage sont comptés à part, ni retrouvés ni inventés.
  - Les classes MOT ignorées (personne statique, distracteur, reflet…) ne comptent pas comme inventées.
  - Erreur de position : distance entre centres divisée par la hauteur de la boîte vraie.
  - Un piéton est dit immobile s'il se déplace de moins de 0,25 fois sa hauteur en 2 s.
- **Réglages figés sur les fenêtres mises de côté**
  - Seuil du détecteur : 0,10 (meilleur F1 du plafond).
  - ByteTrack : seuil 0,25, et prolongation des pistes perdues depuis 15 images au plus (meilleur F1 de B).
  - Prompt : fixé avant toute mesure.
- **Pas de fuite** : le modèle ne reçoit que des images jusqu'à la dernière visible. C'est vérifié par des tests (`tests/test_leakage.py`) et par une assertion à chaque fenêtre.

## Résultats

13 fenêtres, 319 piétons à suivre. Pour LTX-Video, moyenne des 3 graines.

**Fraction de piétons retrouvés**

| | 0,5 s | 1 s | 1,5 s | 2 s | inventés à 2 s |
|---|---|---|---|---|---|
| A image figée | 0,77 | 0,67 | 0,59 | 0,50 | 162 |
| B Kalman | 0,74 | 0,69 | 0,58 | 0,48 | 120 |
| C LTX-Video | 0,77 | 0,68 | 0,57 | 0,52 | 95 |
| Plafond | 0,89 | 0,90 | 0,90 | 0,88 | 29 |
| Plafond VAE | 0,84 | 0,86 | 0,86 | 0,83 | 31 |

À 2 s, LTX-Video donne 0,49, 0,54 ou 0,55 selon la graine.

**À 2 s, selon que le piéton bouge ou non**

| | qui marchent (140) | immobiles (143) |
|---|---|---|
| A image figée | 0,26 | 0,74 |
| B Kalman | 0,44 | 0,53 |
| C LTX-Video | 0,51 (écart-type entre graines 0,08) | 0,54 (0,04) |

![Piétons retrouvés et erreur de position selon le temps](assets/error_vs_time.png)

L'erreur de position (à droite) n'est calculée que sur les piétons retrouvés. La faible erreur de A à 2 s vient de ce qu'elle ne retrouve presque plus que des immobiles.

**Exemples.** Chaque image montre, de haut en bas, 0,5 s, 1 s et 2 s après le masquage. Colonnes : vidéo réelle, Kalman, LTX-Video (graine 0). En vert la vérité terrain, en rouge les prédictions.

Échec, MOT17-02 images 122 à 242 (LTX-Video retrouve 0,33 des piétons à 2 s) : les silhouettes du premier plan se déforment et des boîtes apparaissent là où il n'y a personne.

![Échec MOT17-02](assets/MOT17-02_0122.jpg)

Cas médian, MOT17-04 (0,47) :

![Cas médian MOT17-04](assets/MOT17-04_0243.jpg)

Réussite, MOT17-09 (1,00) :

![Réussite MOT17-09](assets/MOT17-09_0364.jpg)

## Limites

- **Peu de données.** Trois scènes et 13 fenêtres, voisines dans le temps donc corrélées. MOT17-04 fournit 261 des 319 piétons. Aucune conclusion statistique n'est possible : les écarts entre A, B et C sont du même ordre que la variation entre graines.
- **Une première version de B était mal configurée.** Les seuils de ByteTrack étaient liés au seuil du détecteur (0,10), ce qui cassait l'association des détections à faible score. Elle donnait 0,68 / 0,63 / 0,52 / 0,46. La correction a été réglée sur les fenêtres mises de côté, mais après avoir vu les résultats de test : le biais possible est signalé ici.
- **B ne prédit que les piétons qui ont une piste active.** Un piéton détecté par intermittence, sans piste, est perdu, alors que A garde toutes les détections. C'est la principale raison du retard de B sur les immobiles.
- **Seuil du détecteur au bord de la grille.** Le seuil retenu (0,10) est aussi le seuil minimal de détection, donc la plus petite valeur testable.
- **Un seul réglage de LTX-Video.** Une seule version (0.9.5 2B), un seul prompt, 30 étapes, guidage 3, 1024×576. Aucun autre modèle n'a été testé. diffusers 0.43 affiche un avertissement sur le calendrier de débruitage, qui vient du réglage par défaut de `LTXConditionPipeline`.
- **Coût de l'autoencodeur** : 4 à 6 points de piétons retrouvés, avant toute génération.
- **La mesure porte sur la présence et la position, pas sur l'identité.** Un modèle peut garder le bon nombre de piétons en les échangeant entre eux.
- **Détecteur non adapté.** YOLO11x est pré-entraîné sur COCO, sans réentraînement sur MOT17. Les petits piétons de MOT17-04 sont en partie perdus à cause de la résolution : c'est ce que mesure le plafond.
- **Licences.** MOT17 est sous CC BY-NC-SA 3.0, usage non commercial. Le dépôt ne contient pas les données, seulement trois planches d'exemples dérivées de MOT17 (Milan et al., 2016), partagées sous la même licence. LTX-Video a sa propre licence de poids ouverts. Ultralytics est sous AGPL-3.0.

## Reproduire

Sur Kaggle, avec GPU T4 x2 et Internet activé, dans l'ordre :

1. `notebooks/step1_one_window.ipynb` : une seule fenêtre, pour mesurer le temps de génération et vérifier la précision fp16.
2. `notebooks/step3_all_windows.ipynb` : réglage du détecteur, puis toutes les fenêtres, avec un pipeline par GPU et une reprise possible.
3. `notebooks/step3b_fix_kalman.ipynb` : réglage de ByteTrack et nouveau calcul de B, à partir des sorties de l'étape 3.

Pour chaque notebook, ajouter ce dépôt en entrée sous forme de dataset Kaggle.

Une génération prend en moyenne 254 s sur un T4 (39 générations, aucun NaN ni image noire). Le run complet a pris 1 h 56 sur deux T4.

Tests (CPU, sans GPU) :

```
pip install numpy scipy pandas opencv-python-headless matplotlib pytest
pytest
```
