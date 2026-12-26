# Stencil — notes orales

Durée : 5 minutes, page de garde comprise. Les annexes sont réservées aux questions.

V1, V2 et V2.1 : expliquer le schéma, puis passer à la courbe sans prolonger le temps prévu. Les courbes montrent chaque version séparément ; la comparaison globale vient après V4.

## Page de garde — 10 s · 0:00–0:10

Nous étudions les optimisations du stencil, de la référence séquentielle à une extension CPU et GPU, en comparant temps et énergie.

## 1. Version naïve et protocole — 20 s · 0:10–0:30

Chaque nouvelle cellule est la valeur centrale plus la somme pondérée des neuf cellules du voisinage, lues au pas précédent. Les bords restent fixes. Sur Miriel : six tailles, cent pas, cinq répétitions. Les calculs sont comparés au naïf avec une tolérance absolue de dix puissance moins trois.

## 2. Inversion des boucles — 25 s · 0:30–0:55

Le tableau est stocké par lignes. Dans la référence, les accès sont espacés d'une largeur de tableau. Inverser les boucles du calcul et de la recopie rend les accès contigus et améliore la localité spatiale. À 1024, le temps descend de 1182 à 318 millisecondes. **Passer à la courbe** : V1 atteint 5,9 GFLOP/s à 1024, puis 4,1 à 4096.

## 3. AVX2 — 25 s · 0:55–1:20

Dans le profil séquentiel à mille pas, la boucle dominante occupe 90,2 pour cent du temps et n'est pas vectorisée ; l'auto-vectorisation était désactivée. MAQAO estime un potentiel SIMD de 3,94. AVX2 traite huit flottants à la fois, puis les restes en scalaire. **Passer à la courbe** : à 1024, le gain mesuré face à V1 est de 3,51, avec 20,8 GFLOP/s. Le potentiel MAQAO et le gain mesuré ont des périmètres distincts.

## 4. AVX2 avec Ping-Pong — 20 s · 1:20–1:40

Deux buffers alloués une seule fois suppriment les recopies intermédiaires : on échange leurs pointeurs. Une copie finale reste parfois nécessaire. **Passer à la courbe** : à 1024, le temps descend à 66,6 millisecondes. À 2048, il augmente de 32 pour cent face à V2 : la chute de débit est visible, mais sa cause n'est pas établie.

## 5. Tâches et granularité StarPU — 30 s · 1:40–2:10

Une tâche calcule une bande et lit ses voisines. StarPU gère les dépendances ; on attend la fin des tâches à chaque pas. Le double buffer est conservé, sans intrinsics AVX2. À douze workers, vingt-quatre bandes donnent le meilleur débit parmi les trois granularités étudiées à 1024. À 2048, elles restent légèrement meilleures que quarante-huit : 47,1 contre 44,6 GFLOP/s. Les quarante-huit bandes gagnent à seize workers, mais leur choix dans la campagne à douze workers n'est pas optimal partout.

## 6. Scalabilité — 20 s · 2:10–2:30

À 1024, douze workers donnent le meilleur temps mesuré : 42,7 millisecondes, contre environ 56 à seize ou vingt-quatre workers. Cela appuie le réglage commun à douze workers. Il ne convient pas à toutes les tailles : le maximum est à six workers pour 512, et à vingt-quatre pour 2048. La granularité a été étudiée séparément, sur vingt pas.

## 7. StarPU CPU avec AVX2 et comparaison CPU — 40 s · 2:30–3:10

**Premier affichage — fonctionnement.** Nous combinons plusieurs tâches sur les cœurs et huit flottants à la fois dans chaque tâche. À 1024, le temps passe de 50,8 à 27,5 millisecondes : un gain de 1,85. À 4096, l'amélioration n'est que de six pour cent. Les accès mémoire et les synchronisations sont des pistes, sans preuve permettant de les départager.

**Deuxième affichage — graphique global.** À 1024, le débit passe de 1,6 GFLOP/s pour le naïf à 28,2 pour AVX2 avec ping-pong, puis 68,4 pour StarPU avec AVX2. Le gain face au naïf atteint quarante-trois. Les courbes montrent que l'effet des optimisations dépend de la taille.

## 8. Énergie sur Miriel — 40 s · 3:10–3:50

À 1024, la référence naïve consomme environ 225 joules. V2.1 descend à 120 joules, soit une baisse de 47 pour cent ; V4 à 203 joules, soit une baisse de 10 pour cent. Entre V2.1 et V4, le calcul est 2,42 fois plus rapide mais l'énergie augmente de 69 pour cent, avec une puissance moyenne de 95 contre 155 watts. V2.1 présente donc ici le meilleur compromis énergétique des trois. Attention au périmètre : le temps concerne run(), tandis que LIKWID inclut le processus complet et la vérification naïve. L'énergie du noyau seul n'est pas isolée.

## 9. Extension hybride — 35 s · 3:50–4:25

L'extension hybride est mesurée sur Sirocco avec une Tesla K40m. Le codelet dispose d'une implémentation CPU AVX2 et d'une implémentation CUDA. Les blocs CUDA contiennent trente-deux par huit threads : huit warps de trente-deux threads. Un warp parcourt des colonnes contiguës. StarPU gère les dépendances et les transferts ; DMDA utilise des modèles de calcul et de transfert pour répartir les tâches. À 4096, près de 98 pour cent des tâches vont au GPU : la contribution des deux ressources n'est pas équilibrée.

## 10. Performances et énergie sur Sirocco — 35 s · 4:25–5:00

À 4096, DMDA atteint environ quatre-vingt-dix GFLOP/s, soit 2,5 fois la référence CPU de Sirocco. EAGER est meilleur à 1024, DMDA à 4096 : la taille et l'ordonnanceur comptent. Le gain de vitesse ne réduit pas ici l'énergie du processus : environ 17,2 kilojoules pour l'hybride, contre 13,3 pour le CPU seul. L'efficacité est donc inférieure. Ces comparaisons restent internes à Sirocco. Les optimisations améliorent le temps, mais leur intérêt énergétique doit être évalué séparément.

# Repères pour les questions

- **Mesures** : cent pas et cinq répétitions pour les comparaisons ; vingt pas et trois répétitions pour la granularité. Chaque métrique est calculée par répétition, puis moyennée. La moyenne des ratios n'est pas le ratio des moyennes.
- **Opérations** : travail utile conventionnel F = 18 × (N−2)² × I ; débit F / temps de run() ; puissance CPU E / durée LIKWID ; efficacité F / E.
- **Localité** : l'inversion porte sur les boucles du calcul et de la recopie. Les boucles sur les neuf coefficients conservent leur ordre.
- **AVX2 / MAQAO** : chargements non alignés, multiplication et addition séparées, puis stockage ; fin de ligne scalaire. Le profil séquentiel à 1024 et mille pas a été compilé avec l'auto-vectorisation désactivée. La boucle dominante couvre 90,226 % du temps profilé, avec un taux de vectorisation de 0 %. Le potentiel global de vectorisation des opérations flottantes vaut 3,9364. Ce modèle optimiste ne vectorise pas les instructions mémoire ; il ne prédit pas directement le gain de run() mesuré sur cent pas.
- **Ping-pong** : les deux buffers ont leurs conditions aux limites ; le résultat est recopié à la fin uniquement s'il n'est pas dans le tableau attendu. La parité du nombre de pas et les largeurs non multiples de huit sont des points de contrôle de validation.
- **StarPU** : une tâche reçoit trois bandes en lecture et une bande en écriture. Elle ne lit que le voisinage nécessaire dans les bandes adjacentes. L'attente globale à chaque pas limite le recouvrement entre itérations.
- **Granularité** : à douze workers, débits pour 24 / 48 / 96 bandes : 16,43 / 9,49 / 5,00 à 512 ; 38,03 / 35,52 / 19,35 à 1024 ; 47,12 / 44,61 / 40,17 à 2048. À 2048 et seize workers : 30,18 / 58,87 / 43,22 GFLOP/s. L'étude ne couvre pas 4096 : les 48 bandes au-delà de 1024 restent un réglage de campagne, sans preuve d'optimalité à 4096.
- **12 workers** : à 1024, 42,70 ms contre 55,81 à seize workers et 56,27 à vingt-quatre, dans l'étude de scalabilité à 24 bandes. À 2048 et 48 bandes : 150,33 ms à douze workers contre 95,63 à vingt-quatre. Ces mesures ne sont pas celles de la campagne principale, qui donne 50,8 ms pour V3 à 1024.
- **Dispersion** : certaines mesures StarPU à 2048 sont très variables. Les courbes moyennes ne suffisent pas à établir une cause aux anomalies.
- **CUDA** : grille 2D et boucle en y avec un pas égal au nombre de threads couverts par la grille ; un thread calcule une cellule à chaque passage. Stream asynchrone StarPU ; opérations flottantes produit et somme séparées.
- **Énergie hybride** : CPU et DRAM mesurés avec LIKWID, GPU par intégration trapézoïdale de la puissance NVML. Les valeurs hybrides annoncées sont approximatives. La vérification naïve est incluse dans le périmètre énergétique.
- **Validation** : comparaison au naïf sur toutes les cellules et tolérance absolue de 10⁻³. Les tests rectangulaires, les fins SIMD et les itérations paires ou impaires sont des points de contrôle distincts des mesures de performance.
