# Paper: *Learning the Sieve*

IEEE conference-format draft (IEEEtran, two-column) of the Track C / TorusNet
work. Every number in it comes from the three-seed Kaggle run recorded in
`track_c_torusnet/output/`.

| file | what |
|---|---|
| `main.tex` | the paper |
| `refs.bib` | bibliography (three entries need checking, see below) |
| `figures/phase_lock_seed{0,1,2}.png` | frequency-recovery figures, extracted from the run |

## Building it

**Overleaf (recommended).** New Project → Upload Project → zip this folder.
Then Menu → Compiler → **pdfLaTeX**, Main document → `main.tex`. Overleaf runs
BibTeX automatically.

**Locally** (needs TeX Live or MiKTeX):

```
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Figures 2 and 4 are drawn with `pgfplots` from inline data, so they need no
external files and restyle cleanly. Figure 1 is TikZ. Figure 3 is the PNG.

## Before you submit — checklist

1. **Fill the author block.** Authors are Roshni Kumari and Hemanvitha
   Pullela (Jamshedpur, India). Replace `INSTITUTION NAME`,
   `FIRST.AUTHOR@EMAIL` and `SECOND.AUTHOR@EMAIL` in `main.tex`. Use
   institutional addresses where you have them. Keep placeholders free of
   `[`: a line starting with `[` right after `\\` is swallowed as a spacing
   argument and renders in the wrong place.
2. **Fix the repository URL** in the Reproducibility section.
3. **Verify five references.** Entries in `refs.bib` marked `% VERIFY` were
   found by literature search and their author/title/venue were *not*
   confirmed against the real papers:
   - `ood2026feature`, `freqlens2026`, `lee2024sparse`, `kakkar2026neuralsieve`,
     `egri2006compositional`
   Open each, confirm the details, and replace `TODO Author`. Do not submit
   with a `TODO Author` in the bibliography.
4. **Re-check the daggered rows in Table IV.** The ablation rows marked
   `$\dagger$` come from *earlier single-seed runs*, not the three-seed
   protocol. Either re-run them under the current protocol (cheap now: set
   `SNAP_CLOCKS=False` etc., files no longer collide) or keep the footnote.
   The BitGRU row is likewise from the earlier run.
5. **Check the venue's AI-assistance policy** and disclose as required.
6. **Run a similarity check.** The prose is original, but confirm against your
   institution's threshold.

## Honesty notes baked into the draft

Two caveats are stated explicitly in the paper rather than buried, because a
reviewer will find them anyway and they are more persuasive when volunteered:

- **Auxiliary labels name the primes.** During training the model is told, for
  each of 168 named primes, whether it divides `n`. So it discovers *how* to
  compute divisibility from a raw integer, not *which* numbers are prime from
  nothing. The `USE_AUX=False` run is named as the key open experiment.
- **Snapping encodes a prior** (integer periods) and uses the head's prime `p`.
  The accuracy gate means it only ever completes precision the network already
  demonstrated, but it is still a prior.

## Writing order used

Per the drafting guidance: figures and tables were built from the run data
first, then Method and Results, then Introduction and Related Work, and the
Abstract and Title last. The Introduction ends with a three-bullet contribution
list.
