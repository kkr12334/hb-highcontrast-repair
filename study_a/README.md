# Study A: the 1,440 certificates of the polynomial construction

Copied unchanged from the code and data release OFW_NO v2.0.1 (doi:10.5281/zenodo.24045984), where the full pipeline
of this study (scan, runner, launchers) and its protocol are archived; the exact frozen originals are in
doi:10.5281/zenodo.24046031.

| path | content |
|---|---|
| `records/carch/C01 ... C15/` | the 15 certificate sessions: 1,440 rows (90 masks x 4 pairs x 4 contrasts), each with its run manifest |
| `records/t01/` | the timing session |
| `records/CONFIRM_MANIFEST_S.json` | the 90 registered masks (SHA-256 672024c3...a21c); Study B uses the same masks |
| `inputs/` | two development records read by the figure script |
| `scripts/` | analysis and figure scripts; each takes its input paths on the command line |
| `expected/` | their stored outputs |

From this folder:

```
python -I scripts/paper_tables_rev1.py records/carch records/t01 PAPER_TABLES_REV1_2026-11-06.json
python -I scripts/cert_information_rev1.py records/carch
python -I scripts/cert_information.py records/carch records/t01/CONFIRM_OUT_T01/CONFIRM_MANIFEST_confirmation.json
python -I scripts/setup_ceiling_rev1.py records/t01
mkdir fig
python -I scripts/make_figures.py inputs/L1_CHECK_2026-10-25.json inputs/IR1_SPECTRA_KR1.json records/carch records/t01 fig
python -I scripts/make_domain_figure.py ../pipeline fig
```

Each JSON output equals the file of the same name in `expected/` byte for byte, up to line endings (Python on Windows
writes CRLF).
