# Wormhole Transportation Network (SpOC 2, ESA)

Projekt në lëndën Dizajni dhe Analiza e Algoritmeve.

Problemi: 12 anije duhet të kalojnë një rrjet me 10 000 nyje dhe ~2 milionë skaje (vrima krimbi) drejt një nyjeje destinacioni.
Çdo skaj ka mesatare (mund të jetë negative) dhe variancë. Të gjitha anijet duhet të mbërrijnë brenda një dritareje kohore 1,
dhe minimizohet varianca më e madhe e një anijeje (objektivi J). Rivizitat e nyjeve shumëfishojnë variancën me 10.

Faqja e problemit: https://optimise.esa.int/challenge/spoc-2-wormhole-transportation-network/About

## Metoda

1. Relaksim Lagrange: pesha e skajit `w = variancë + λ · mesatare`, ku λ kontrollon shumën e mesatareve të rrugës.
2. DP prapa (relaksuar) llogarit koston e mbetur `H[r][v]` si heuristikë.
3. Beam search me heuristikën H, pa nyje të përsëritura dhe me nyjet e anijeve të mëparshme të bllokuara.
4. Bisektim mbi λ për secilën anije, që koha e mbërritjes të bjerë në dritaren [-0.5, 0.5].
5. Anijet rrugëzohen njëra pas tjetrës (rendi `10,0,11,1,9,2` jep rezultat më të mirë).

## Rezultati

J = 350.48, me të gjitha kufizimet e plotësuara (origjina, rruga e vlefshme, dritarja). Detajet janë te raporti.

## Përdorimi

```
pip install numpy networkx matplotlib loguru
python wormhole_beam_solver.py data/spoc2/wormholes/database.npz zgjidhja.npy --order 10,0,11,1,9,2
```

`database.npz` merret nga faqja e problemit (nuk është përfshirë këtu).

Verifikimi me kodin zyrtar të ESA-s (`udp.py`):

```python
import numpy as np
from udp import udp
print(udp.pretty(np.load("zgjidhja.npy")))
```

## Skedarët

- `wormhole_beam_solver.py`: zgjidhësi
- `zgjidhja.npy`: kromozomi i zgjidhjes (6000 numra)
- `Raporti.pdf`: raporti i projektit
