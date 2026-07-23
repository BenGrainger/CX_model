# Dual-EB (mirror) exploration — experiment log

A fork exploring what happens when the Drosophila **reduced** central-complex circuit
(P-EG ↔ E-PG recurrence + Δ7 global inhibition, **P-EN removed**) is given a **second,
mirror-image ellipsoid body**. Worked 2026-07-05 → 2026-07-13.

## How to run
```bash
conda activate base            # needs matplotlib; the `knossos` env does NOT have it
python dual_eb/ring_model.py --cols 7 --mirror     # (runs from repo root or from dual_eb/)
```
Figures are written to `dual_eb/figures/`. Scripts write **un-prefixed** names (e.g.
`ring_7wedge_hemi.png`); the `NNN_` prefix is added when archiving, to preserve run order —
so a fresh run lands un-prefixed and gets renamed to the next number here.

## Files
| file | what it is |
|---|---|
| `cx_setup.py` | registers the `cx_model` package (repo folder is `CX_model-main`, package is `cx_model`) |
| `reduced_8wedge.py` | 8-wedge single-EB reduced circuit from the **loaded** HPC realization idx2342 (+ shared helpers) |
| `dualeb_8wedge.py` | 8-wedge **dual-EB mirror** on the loaded realization |
| `breaksym_8wedge.py` | 8-wedge tonic-bias sweep (symmetry-breaking attempt) |
| `ring_model.py` | **programmatic N-wedge** reduced circuit — the main workhorse (single/dual-EB, rotation, inhibition, copy-map, cue-side). Magnitudes matched to idx2342. |
| `ring_hemi.py` | **hemisphere-resolved** rewiring (phase 2): two independent ipsilateral rings, no cross-talk. Population 1 of the "2 populations" plan. |
| `ring_twopop.py` | population 1 + **population 2**: a contralateral `cP-EG` crossing (PB→opposite EB, mirror ordering) that links the two rings. |

The two EBs share the same neurons (no new cells); "EB2" is the mirror-coordinate view of
the same E-PG population. Only the **EB limb (P-EG→E-PG)** is mirrored — E-PG's *input*
doubles; its PB output is unchanged. `mir(w) = (offset − w) % N`.

---

## Experiments, in order

**1. Reduced circuit recap (8-wedge, single-EB)** — `reduced_8wedge.py` → `figures/001_reduced_8wedge.png`
Recap of notebook §4. The reduced fly circuit holds a bump: cue → persists through dark →
resists competing cues. Baseline before adding anything.

**2. Dual-EB mirror (8-wedge)** — `dualeb_8wedge.py` → `figures/002_dualeb_8wedge.png`
Added the mirror second EB, `mir(w)=(8−w)%8` (fixes wedges 0 and 4). **The bump collapses**
into a broad, saturated, mirror-symmetric hump pinned on fixed wedge 4 — cue-invariant.

**3. Symmetry-breaking bias sweep (8-wedge)** — `breaksym_8wedge.py` → `figures/003_breaksym_8wedge_biassweep.png`
Tonic bias to E-PG wedge 3 (0→40 nA) × mirror gain. **Bias can't pull the bump off the fixed
axis** — the symmetric attractor is rigid.

**4. 7-wedge reduced circuit (single-EB)** — `ring_model.py --cols 7` → `figures/004_ring_7wedge_single.png`
Rebuilt the circuit programmatically at N wedges, magnitudes matched to idx2342 (E-PG→P-EG
+26.6, P-EG→E-PG +23.2, E-PG→Δ7 +22.5, Δ7→Δ7 −15.9, Δ7→P-EG −20.2). Clean single-wedge WTA
bump; persists; resists competing cues.

**5. 7-wedge dual-EB mirror** — `ring_model.py --cols 7 --mirror` → `figures/005_ring_7wedge_dualeb.png`
`mir(w)=(7−w)%7` has **one** fixed wedge (0). **No collapse** (unlike 8 wedges): cue w3 → sharp
bump at the adjacent mirror pair {3,4}; persists; resists. → *odd wedge count avoids the collapse.*

**6. Competing cues first (7-wedge dual-EB)** — `ring_model.py --cols 7 --mirror --competing-first` → `figures/006_ring_7wedge_dualeb_compfirst.png`
From dark, two competing cues (w1,w5): **WTA picks one** ({1,6} = cue 1 + its reflection),
suppresses cue 5. A later single cue at w3 **can't dislodge it** (incumbency).

**7. Copy-map, analytic** — `ring_model.py --cols 7 --copy-map` → `figures/007_ring_7wedge_copymap.png`
All 49 (cue × mirror-offset) combos. home=c, reflection=(r−c)%7. **7 single-bump combos**
(the `2c≡r` diagonal), **42 doubled**. One "lucky" un-doubled heading per mirror ordering.

**8. Rotation sweep (7-wedge dual-EB)** — `ring_model.py --cols 7 --rotate-sweep` → `figures/008_ring_7wedge_rotsweep.png`
Rotating the mirror ring only **relocates** which single heading is un-doubled (the fixed
wedge moves); the only qualitatively different case is **cue landing on the axis** → single bump.

**9. Pairwise inhibition, cue w3** — `ring_model.py --cols 7 --mirror --pairwise` → `figures/009_ring_7wedge_dualeb_pairwise.png`
Anti-phase "opposite-column" inhibition (offset ±3). **No effect on cue w3** — its reflection
(w4) is adjacent, in the excited centre, not the inhibited zone.

**10. Pairwise inhibition, cue w2** — `ring_model.py --cols 7 --mirror --pairwise --cue 2` → `figures/010_ring_7wedge_dualeb_pairwise_cue2.png`
Now the reflection (w5) *is* opposite → the inhibition hits it, but **home and reflection
mutually annihilate** and the whole bump dies. (Later competing cues then set {1,6}.)

**11. Reflection-matched inhibition, cue w3** — `ring_model.py --cols 7 --mirror --refl-inhib` → `figures/011_ring_7wedge_dualeb_reflinhib.png`
Inhibition that tracks the reflection for every heading (E-PG[w]→P-EG[mir(w)]). At −20 it
**annihilates the whole bump** — home and reflection are a symmetric pair, so inhibiting one
inhibits the other. Only the cue distinguishes them, and the wiring can't see it.

**12. One-sided cue** — `ring_model.py --cols 7 --mirror --cue-side left` → `figures/012_ring_7wedge_dualeb_cueleft.png`
Cuing only the left PB: **no effect** — the bilateral EB limb (P-EG→both E-PG hemispheres)
re-symmetrizes within a couple synapses; the reflection still forms.

---

## Phase 2 — hemisphere-resolved rewiring (`ring_hemi.py`)

**13. Two unlinked ipsilateral rings** — `ring_hemi.py` → `figures/013_ring_7wedge_hemi.png`
Population 1 of the "2 populations" plan. Split the collapsed ring into a **left** and a
**right** ring, each an ipsilateral PB↔EB loop (same-wedge EB limb) with its **own** broad Δ7
inhibition — **no cross-hemisphere edges** (connectivity is block-diagonal, 42 neurons). Cue
L@2 and R@5: EB_L holds a single bump at wedge 2, EB_R at wedge 5, fully **independent** — no
reflection, no cross-talk. Confirms the ipsilateral loop sustains on its own (matched weights).

**14. Two populations — contralateral crossing links the rings** — `ring_twopop.py` → `figures/014_ring_7wedge_twopop.png`
Added **population 2**: a separate contralateral P-EG-like relay (`cP-EG`) that reads a PB
glomerulus on one side and writes the **opposite** EB at the mirror wedge `mir(w)=N−1−w`
(reflection pairing 1↔7, 2↔6, 3↔5, 4 fixed). Each cP-EG projects to only that one EB. Cue
**left only @2**: EB_L holds a bump at 2, EB_R holds a bump at `mir(2)=4` driven purely by the
crossing. **One clean bump per EB** — the heading's copy is quarantined in the contralateral EB
(distinct population), not doubled within a ring. 56 neurons. This is the resolution to the
mirror-doubling problem: split the both-EB neuron into two one-EB neuron types.

**15. Same-wedge cue on both sides → doubling** — `ring_twopop.py --cue-l 2 --cue-r 2` → `figures/015_ring_7wedge_twopop_samewedge.png`
Cuing the *same wedge number* on both sides feeds each ring two inconsistent signals: its direct
cue (@2) plus the contralateral crossing carrying the other side's cue (→ `mir(2)=4`). Result:
**two bumps per EB** (at 2 and 4). Same-wedge input is the wrong way to specify one heading here.

**16. Mirror-symmetric heading cue → coherent** — `ring_twopop.py --heading 2` (= L@2, R@`mir(2)`=4) → `figures/016_ring_7wedge_twopop_heading.png`
A single heading in this mirror-crossed architecture lives at mirror wedges. Cuing L@2 + R@4 makes
each ring's direct cue and its incoming crossing **agree** → **one clean bump per EB** (EB_L@2,
EB_R@4) — the coherent two-halves/one-heading state (Drosophila-like). `--heading h` is now the
standard cue (drives L@h, R@mir(h)).

**17. Whole-circuit view; single cue → dark → double cue** — `ring_twopop.py --full` → `figures/017_ring_7wedge_twopop_singledouble.png`
004-style whole-circuit figure: connectivity + cue L/R + input spikes + **E-PG raster (L/R)** +
**cP-EG raster (L/R)** + rate heatmaps of all 8 cell groups. Protocol (mirror-symmetric headings):
single cue heading 2 → dark → double cue headings 0,5. **Finding: the circuit is multi-stable, not
WTA.** Single cue → coherent heading (EB_L@2, EB_R@4), persists. Double cue → the two new headings
are *added*, not competed — **three headings coexist** (0,2,5), each a coherent pair, all persist.
Per-hemisphere broad Δ7 sharpens each bump but enforces no global winner; the crossing reinforces
every established heading. Uniqueness across headings would need coupled/stronger inhibition.

**18. Uniqueness restored — structured cross-coupled Δ7** — `ring_twopop.py --full --structured-d7` → `figures/018_ring_7wedge_twopop_structured_wta.png`
Making Δ7 global-but-flat did NOT restore WTA (even ×3 inhibition, E/I 0.61 → still 3 headings) —
uniform inhibition can't starve a competitor whose coherent pair self-reinforces through the
crossing. Two ingredients fix it: (a) **structured** heading-space Δ7 — Δ7[h] pools heading h
(EB_L@h + EB_R@mir(h)) and inhibits *distal* headings while **sparing itself** (self-sparing is
what flat global lacked); (b) that inhibition must reach the **crossing relay (cP-EG)**, not just
P-EG — otherwise a competitor stays alive via the crossing, bypassing the inhibited P-EG. With
both (hole=1, w=20, matched recurrent weights): single cue → heading 2; **double cue (0,5) blocked,
incumbent holds**. Experiment-4 uniqueness, now with the crossing intact. `d7_mode` in
`build_two_pop` = 'structured' (default) | 'global' (flat, comparison). Δ7 is a single
heading-indexed pool of N cells (total 7N = 49 neurons; the earlier per-hemisphere Δ7 dropped).

**19. Mirror vs symmetric crossing** — `ring_twopop.py --full --symmetric` → `figures/019_ring_7wedge_twopop_symmetric.png`
Added a `crossing="mirror"|"symmetric"` switch to `build_two_pop`. **Mirror** (default): the crossing
+ Δ7 relate left↔right by reflection `mir(w)=N−1−w` (`L_k↔R_k`) → the two EB copies are reflections
(cue heading 2 → EB_L@2, EB_R@4) that move oppositely — the fly arrangement, carries a turn signal.
**Symmetric**: replace `mir` with identity (`L_k↔R_(8−k)`) → the two copies are identical, same wedge
(EB_L@2, EB_R@2), move together, rotation-blind. Uniqueness holds in both. In the matrix the crossing
/ Δ7 right-side blocks are anti-diagonal (mirror) vs diagonal (symmetric). Toggle via `--symmetric`;
default unchanged.

**20. cE-PG vs cP-EG crossing relay** — `ring_twopop.py --symmetric --cepg --full` → `figures/020_ring_7wedge_twopop_cepg.png`
Added a `relay="cpeg"|"cepg"` switch to `build_two_pop` (+ `--cepg`). Default **cP-EG**: the crossing
writes the *contralateral EB* (`E-PG_L → cP-EG_L → E-PG_R`) → double **EB** copy. **cE-PG**: the crossing
is an E-PG-type neuron that writes the *contralateral PB* (`E-PG_L → cE-PG_L → P-EG_R`) → the fly-style
double **PB** representation (one EB wedge → both PB halves, cf. `reduced_8wedge`). **Finding:** in this
reduced holding circuit the two are *functionally equivalent* — a one-sided cue (`--cue-l 2 --cue-r -1`)
still lights the contralateral EB in both cases, because cE-PG's `P-EG_R` then drives `E-PG_R` via the
ipsi `P-EG→E-PG` return (`EB_L→PB_R→EB_R`). So the choice is about **biological accuracy / which neuron
the schematic should draw**, not steady-state dynamics. Figure block relabels cP-EG→cE-PG when `--cepg`.

**21. Interlaced (offset) crossing → rotation** — `ring_twopop.py --symmetric --cepg --interlace 1 --full` → `figures/021_ring_7wedge_twopop_cepg_interlace1.png`
Added `--interlace k` (`interlace=` in `build_two_pop`): shifts the contralateral target by k columns
(`cm(w)+k`), i.e. the fly's ~1-glomerulus interleaving of the two PB copies. **Result: it converts the
holding circuit into a ROTATING one** — a single coherent bump travels continuously around the ring
(clear diagonal streaks in the E-PG / cE-PG rasters); the epoch-averaged readout looks "uniform ~36 Hz"
because it's time-averaging a moving bump. So the offset isn't cosmetic — fed into the recurrence it acts
as a built-in **rotation drive** (what P-EN does in the fly), which is why the fly pairs the offset
double-representation with a P-EN population. `interlace=0` (default) = the holding behaviour of exp 19-20.

**22. Add cP-EG anchor to the interlaced cE-PG — does NOT stop rotation** — `ring_twopop.py --symmetric --cepg --add-cpeg --interlace 1 --full` → `figures/022_ring_7wedge_twopop_both_interlace1.png`
Added `relay="both"` (`--add-cpeg` with `--cepg`): the crossing relay does BOTH the interlaced cE-PG
(EB→contra PB, offset k) AND the non-offset cP-EG (EB→contra EB, anchor). **Result: the bump still
rotates** (diagonal streaks persist). The cP-EG couples EB_L↔EB_R at the *same* wedge, so it's satisfied
while both rings rotate *in sync* — it keeps L/R coherent but doesn't oppose the drift *within* a ring.
It also pushes E/I to ~0.93 (hotter). **Takeaway:** rotation is driven by the offset feeding the
recurrent loop; a plain coupling can't cancel it. To HOLD you need equal-and-opposite offsets
(L→R = +k, R→L = −k) that cancel with no turn signal — i.e. a **P-EN-style** mechanism, not cP-EG.

## Where it stands / next
Phase 1: the reflection can't be removed by any symmetric mechanism (doubling within one ring).
Phase 2: splitting into two populations (ipsi ring + contra crossing) puts the two copies in
**separate EBs**, each a clean single bump — the working architecture. Open threads: test with
both sides cued (consistent vs conflicting headings), competing cues, persistence/uniqueness,
and whether/how to add pairwise inhibition or a rotation (P-EN-like) population next.
