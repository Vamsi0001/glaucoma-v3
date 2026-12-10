# Data card

| | ACRIMA | DRISHTI-GS | LAG |
|---|---|---|---|
| Source | FISABIO, Valencia, Spain | Aravind Eye Hospital, India | Beijing Tongren (Li et al. CVPR 2019) |
| Photos | 705 | 101 | 4,854 |
| Glaucoma / normal | 396 / 309 | 70 / 31 | 1,711 / 3,143 |
| Image | disc crop, JPG | full fundus, PNG | full fundus, 500x500 JPG |
| Extra labels | none | disc + cup soft maps, CDR | doctors' attention maps (112x112); 3 missing |
| Use | Set 1, Set 2 | Set 1, Set 2, disc U-Net training | Set 1, Set 2, explainability |

Notes: attention maps are used for explainability only, never for training.
