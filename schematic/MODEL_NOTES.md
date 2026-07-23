# Crab central-complex model & schematic — reference notes

Written to give a new session the same granular understanding of the wiring, the
computational model, and the poster schematic. Read this first, then the code it
points to.

---

## 1. Provenance & big picture

- **Fork** of Kakaria & de Bivort (2017), *"Ring Attractor Dynamics Emerge from a
  Spiking Model of the Entire Protocerebral Bridge"* — the Drosophila **reduced**
  central-complex ring attractor (E-PG ↔ P-EG recurrence + Δ7 global inhibition,
  P-EN removed).
- **Goal of this fork:** propose a **crab head-direction circuit** and, in
  particular, a **Δ6 (PB–PB interneuron) connectivity** scheme.
- **Two deliverables:**
  1. a spiking (LIF) computational model in `dual_eb/` (see §5);
  2. a poster **schematic** in `schematic/cx_schematic.py` (see §6).

---

## 2. Neuropils & coordinate conventions

- **PB (protocerebral bridge):** 14 glomeruli in two halves. The user's convention,
  read left→right, is **`L7 L6 L5 L4 L3 L2 L1 | R1 R2 R3 R4 R5 R6 R7`** — Left on the
  left, Right on the right, with **L1 and R1 flanking the midline**. (Confirmed
  repeatedly; both panels use this order.)
- **PCXN:** the columnar neuropil = the **two EBs** (EB1/EB2) in the model — the
  ellipsoid-body / columnar region that the PB projects to and from. Middle column
  of the wiring schematic.
- **CB (central body):** downstream target; drawn as **two horizontally-offset
  copies** (a left copy offset right, a right copy offset left).
- **Model "wedge" index** is `0..6` (7 wedges per ring, per hemisphere). The mapping
  between a wedge index and an anatomical column is a *convention* (see §4).

---

## 3. Neuron types / projection classes (crab nomenclature)

The schematic's colour code and the crab names the user uses:

| crab name | direction | Drosophila analogue | colour |
|---|---|---|---|
| **PPC** | PCXN → ipsilateral PB | E-PG | green |
| **PPC** | PB → ipsilateral PCXN | P-EG / P-EN (ipsi) | green |
| **PPCP** | PB → contralateral PCXN | cP-EG (the crossing) | blue |
| **PPCP** | PB → ipsilateral PCXN | cP-EG ipsilateral branch | blue **dashed** |
| **Δ6** | PB → PB (local inhibition) | Δ7 / Pintr | see §4 |
| PPCP + PPC **tertiary CB projection** | PCXN → CB (crossed) | — | grey dashed |

So **PPC ≈ the ipsilateral columnar type (green)** and **PPCP ≈ the
contralateral-projecting columnar type (blue, = cP-EG)**. Both PPC and PPCP also
send a **tertiary** projection onward to the **CB** (drawn crossed: left EB → right
CB, right EB → left CB).

> ⚠️ I do **not** know the literal expansion of the acronyms **PPC / PPCP** — ask the
> user. Everything else about them (direction, colour, analogue) is settled.

---

## 4. The Δ6 interneuron rule (the core proposal)

- **7 Δ6 interneurons**, one per heading. Each pools an **INPUT PAIR** of PB
  glomeruli: **L_k and R_(8−k)**. Named **L-then-R**:
  `L1 R7, L2 R6, L3 R5, L4 R4, L5 R3, L6 R2, L7 R1`.
  The two inputs are "Δ6" apart — roughly **opposite phase** across the bridge.
- **OUTPUT = "in-phase driven, opposite-phase inhibition."** Concretely, with the
  cell indexed by heading `h` and target wedge `w`, it inhibits **where circular
  distance `cd(h,w) = min(|h−w|, 7−|h−w|) > 1`** — i.e. it **spares itself and its
  two immediate neighbours (`hole = 1`)** and inhibits the **other 4** wedges, on
  **both** the L and R sides (and, in the model, on both the ipsi driver P-EG **and**
  the crossing relay cP-EG).
- Net shape: **localized input (one heading) → broad, self-sparing inhibition** =
  a Mexican-hat that yields **winner-take-all** uniqueness.

---

## 5. Computational model — `dual_eb/ring_twopop.py`

`build_two_pop(cols=7, cross=True, d7_mode="structured", hole=1, w_inh_struct=20.0,
crossing="mirror"|"symmetric")`.

- **`crossing="symmetric"` (cm = identity) is the ACTUAL crab wiring** (user-confirmed).
  `"mirror"` (`mir(w)=N-1-w`, pairing 1↔7) was the exploration that preceded it.
- **Layout** (total `7N = 49` for N=7): `P-EG_L/R`, `E-PG_L/R`, `Δ7` (N cells),
  `cP-EG_L/R`.
- **Population 1 — two unlinked ipsilateral rings** (the holding circuit):
  `E-PG_h[w] → P-EG_h[w]` (+26.6) and `P-EG_h[w] → E-PG_h[w]` (+23.2), per hemisphere.
- **Population 2 — contralateral crossing relay** (`relay="cpeg"|"cepg"`, `--cepg`):
  - **`cpeg` (default) — cP-EG:** reads the EB one side, writes the **opposite EB**:
    `E-PG_L[w] → cP-EG_L[w] → E-PG_R[cm(w)]` (symmetric R→L). Double **EB** copy.
  - **`cepg` — cE-PG:** an E-PG-type crossing that writes the **opposite PB**:
    `E-PG_L[w] → cE-PG_L[w] → P-EG_R[cm(w)]`. Double **PB** representation (one EB
    wedge → both PB halves — the fly-style picture from `reduced_8wedge`).
  - **Finding (exp 20):** in this reduced holding circuit the two are *functionally
    equivalent* — a one-sided cue still lights the contralateral EB either way, because
    cE-PG's `P-EG_R` then drives `E-PG_R` via the ipsi `P-EG→E-PG` return
    (`EB_L→PB_R→EB_R`). So **cE-PG vs cP-EG is a biological-accuracy / schematic choice,
    not a dynamics change** — cE-PG is the more faithful crossing to *draw*.
  Either way the crossing links the two rings so one heading = a coherent pair; the copy
  lives in a distinct population (no within-ring doubling).
- **`interlace=k` (`--interlace k`, exp 21):** offset the contralateral target by k columns
  (`cm(w)+k`) — the fly's ~1-glomerulus interleaving of the two copies. **This converts the
  holding circuit into a ROTATING one:** a single bump travels continuously around the ring.
  So the offset is a built-in rotation drive (what P-EN does) — the model has no P-EN, so any
  interlace ≠ 0 makes it precess. `interlace=0` (default) = the stable holding attractor.
- **Structured Δ7 = the Δ6 rule** (`d7_mode="structured"`): `Δ7[h]` pools
  `E-PG_L[h] + E-PG_R[cm(h)]` and inhibits **both P-EG and cP-EG** at every `h'` with
  `cd(h,h') > hole`. Inhibiting the **crossing relay cP-EG** (not just P-EG) is what
  restores uniqueness — otherwise a competitor survives via the crossing. Flat/global
  Δ7 does **not** give WTA here.
- **Magnitudes** matched to fly HPC realization **idx2342**: E-PG→P-EG +26.6,
  P-EG→E-PG +23.2, E-PG→Δ7 +22.5, Δ7→Δ7 −15.9, Δ7→P-EG −20.2; one tuned inhibition
  weight (−20).
- **Sim:** `simulate_lif`, Poisson cue input (`poisson_sample`, PSC 5 nA), firing-rate
  readout = `gaussian_filter1d` of spike onsets. Result: cue → **one clean bump per
  EB**, persists through dark, resists competing cues (incumbency / WTA).
- Related: `dual_eb/ring_hemi.py` (population 1 only), `dual_eb/ring_model.py`
  (programmatic N-wedge single/dual-EB), `dual_eb/EXPERIMENTS.md` (ordered log —
  read for the full story), `dual_eb/reduced_8wedge.py` (loaded fly realization).

---

## 6. The schematic — `schematic/cx_schematic.py`

Two-panel figure. `ROTATE = True` rotates the **whole wiring panel 90°** via one
affine transform (geometry rotates; **text stays upright** because glyph orientation
isn't driven by the transform).

**Left panel — "Putative crab head direction circuit"** (rotated so PB is on top):
- Columns: **CB (2 offset copies) — PCXN — PB**, stacked top→bottom after rotation.
- Projections colour-coded: **green = PPC**, **blue = PPCP** (solid contra, dashed
  ipsi branch); **grey dashed** = PCXN↔CB tertiary (crossed, 2 arbours: blue+green).
- **Δ6 interneurons = 7 colour-coded ovals above the PB** (copies of the right-panel
  nodes, no names), fed by **one "in" + one "out" thin arrow per PB hemisphere**.
- Neuropil labels (**PB, PCXN, CB, "delta 6 interneurons"**) are **grey, on the left**.
- Inline **PPC** (green) / **PPCP** (blue) labels next to the leftmost arrows (no legend).

**Right panel — "Proposed PB–PB (Δ6) interneuron connectivity"** + subheading
**"in phase driven, opposite phase inhibition"**:
- **Top = input diagram** (14 boxes → 7 interneurons, solid arrows); **bottom =
  output diagram** (interneurons → boxes).
- **Okabe–Ito colour-blind-safe palette**, 7 colours (see `PALETTE7` /`CMAP`).
- Outputs **greyed except the exemplar `L4 R4`**, whose **orange** output arrows are
  brought **to front with a white outline**, plus **dashed "input" arrows** from the
  L4/R4 boxes into the L4 R4 node (bold "input" labels, white bg, in front of grey).

**Drawing gotchas (important — cost hours):**
- `FancyBboxPatch`, `Rectangle`, `Ellipse` **do NOT rotate cleanly** under the affine
  transform — they render offset ("phantom"). Use **Path-based geometry**: `round_box`
  (rounded rects), 60-pt **polygon ovals**, and **line segments** for cell dividers.
- The figure uses **fixed margins** (`subplots_adjust`, `savefig` **without**
  `bbox_inches="tight"` and **without** `tight_layout` for the 2-panel case) so that
  **adding text never rebalances the panels**. Do not reintroduce tight-crop.
- Δ6 panel is drawn in **SVG-like coords** (`H=975`, `fy(y)=H−y` flips y). Box centres
  are **compressed** via `XMAP`; the whole panel is **mirrored** via `mx=1912−x` so it
  reads **L→R**; interneuron names are swapped to **L-then-R** via `swap()`.
- `PALETTE7` (module level) is the shared 7-colour interneuron palette used by both
  panels.

---

## 7. Environment & running

- **Env: conda `base`** (has numpy/scipy/matplotlib). **Not `knossos`** (no matplotlib).
- Render: `conda activate base && python cx_schematic.py` → `cx_schematic.{png,pdf,svg}`.
- Insect comparison: `cx_schematic_insect.py`; Δ6 source data: `delta6_plot.py`.
- Package: repo folder is `CX_model-main`, package is `cx_model`, registered via
  `cx_setup.py`. **The working dir is not itself a git repo**; the GitHub push happens
  from the sibling clone `~/Desktop/crab_CX_model/CX_model_push` (branch
  `crab-dual-eb`, remote `https://github.com/BenGrainger/CX_model.git`).

---

## 8. Conventions the user has confirmed

- **Symmetric** crossing = the actual crab wiring (not mirror).
- PB glomeruli **L7..L1 | R1..R7**, Left on the left.
- Δ6 interneuron naming is **L-then-R** (`L_k R_(8−k)`).
- Functional caption of the Δ6 motif = **"in-phase driven, opposite-phase inhibition."**
- Poster styling: colour-blind-safe palette, bold thick lines, arrow tips graze their
  PCXN targets, keep the figure on fixed margins.

## Open / to confirm with the user
- Literal expansion of **PPC / PPCP**.
- Whether `L4 R4` (exemplar) + the greying of the other outputs are final or illustrative.
