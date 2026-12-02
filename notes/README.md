# Notes

- `PLAN.md` — the diagnosis so far and the success criteria C1–C5, written before the new
  decoders were run (after the E0/E1 diagnosis runs). The single-commit history of this branch
  does not record that order.
- `BRIEF.md` — the working brief: problem statement, facts about the SUTURE code, the candidate
  design and the attribution rules.
- `verify1_result.json` — outputs of three independent review passes (re-derivation of the
  diagnosis, re-implementation of the decoder, code and leak audit), unedited apart from local
  paths. They were written against the library snapshot
  `verify/code_audit/_snapshot_trajlib_cf67b609.py`, before the KV and family runs and before
  the final `st_hbmas` mode, so file counts and line numbers in them refer to that state.

The experiment numbers in `PLAN.md` (E3 = KV suite, E4 = hard-edge ladder) are not the prefixes
of the result files: `results/e3_soft_*` are the stochastic soft-ladder chains and
`results/e4_kv_paper_fast.csv` is the KV suite. The hard-edge ladder was not run (REPORT 4.4).
