# Contact Timing and Bimanual Spreading in Garment Policies Learned from Wearable Demonstrations

Jeong Hwan Lee · 7 December 2026

[Download the English paper (PDF)](report_en.pdf) · [Read online](report_en.md) · [LaTeX source](report_en.tex)

Nine pages including references, with 10 figures and 9 tables. The paper uses the two-column IEEEtran conference format. To build the PDF, run `tectonic report_en.tex` from this directory.

The width curve in the physical deployment section can be regenerated from the public MP4 with Python 3 and FFmpeg. From the repository root, run `python3 report/measure_spread.py --csv spread_by_frame.csv`. At the central cutoff the first and last exported frames span 141 and 251 pixels. [Analysis code](measure_spread.py) · [Method and figure](report_en.md#measuring-the-shirt-separately-from-the-jaws) · [Proposed matched physical test](report_en.md#a-discriminating-next-experiment)

[Archive audit, per-run ledger and paired marker errors](evidence/README.md) · [Reproduce the archive totals](evidence/reproduce.py)

[Project overview](../README.md) · [Earlier English editions](archive/)
