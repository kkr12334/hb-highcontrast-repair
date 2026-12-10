# Departures from PROTOCOL_SPE10.md

1. **Figure 4, panel (a), reads the data file.** Section 4.5 says the figure and the table are made "from the stored
   JSON files only". The numbers in the figure, the table and the text are, but the drawing of the sand mask in panel
   (a) and its inset is rebuilt by `05_figure.py` from `data/spe_perm.dat` with the frozen `spe10lib` (the same
   window, threshold and mesh as the prediction), because the records do not store the mask cell by cell. The
   straddled nodes Z drawn in the panel are read from `PREDICTION.json`.

2. **Figure 4 and Table 6 restyled after the runs (7 Dec 2026).** `05_figure.py` now uses the fonts, colours and line
   styles of Figure 1 of the paper (STIX text and mathematics; the high region grey on a white low region; one accent
   colour for Z, the d failing directions and the standard split; black for J_H and J_*), and writes Table 6 with four
   decimals: binary64 estimates truncated and certified bounds rounded up, so that an estimate never prints above
   its bound. It reads the same records and the same data file; no number changed, and `SUMMARY.json` is
   byte-identical. The digests of the outputs as first produced remain in `SHA256SUMS_RESULT.txt`;
   `../EQUIVALENCE.txt` lists the changed files (`05_figure.py`, `fig_spe10.pdf`, `table_spe10.tex`; the fourth,
   the preview image `fig_spe10_preview.png`, is not released since 9 Dec, and 05_figure.py writes it) with their
   original and current digests, and `tools/verify_hashes.py` reports them as
   `ORIGINAL`.

Nothing else departs from the protocol: the selection ran once, the prediction was hashed before any eigenvalue was
computed, every check of section 4 was evaluated as written and passed, and the fallback window was not needed.

The refined runs of steps 7 and 8 (about a million unknowns) have their own protocol, `PROTOCOL_SPE10_LARGE.md`, and
did not depart from it: its three checks passed, and the Ritz residuals at C = 1e8 (up to 1.6e-5) are reported, as it
says, not required. After those runs finished, `05_figure.py` and `06_write_tex.py` were extended to add their two
r = 9 rows to Table 6 and a paragraph to the draft of Section 10; `../EQUIVALENCE.txt` declares the changed files.
