# SPSS graph practice with synthetic PreGAN+ placeholders

**No PreGAN+ benchmark was run for this demo.** Do not report these differences as research results, compute performance gains or test significance.

![Six charts with synthetic placeholders](synthetic_demo.png)

Open synthetic_demo.sps in IBM SPSS Statistics. Set the working directory to this folder or replace the GET FILE path with the absolute path to synthetic_demo.sav. Run all commands. The PDF and PNG are Python previews. The CSV mirrors the SAV.

The proposed series contains all 150 PROPOSED_RISK_AWARE rows from final_600. The synthetic series randomly resamples 30 whole rows with replacement per scenario from Round Robin, Least Loaded and Fixed Threshold using seed 2026. The source_run field identifies the donor. These draws are unpaired and do not model PreGAN+.

Response time uses the same run-level mean latency as the overall chart. Migrations are summed over 150 rows per series. Recovery averages exclude missing times. All other bars are unweighted means of runs.

Regenerate with Python 3.12, pandas, matplotlib and pyreadstat using `python generate.py`. The script checks the SAV round trip against the generated data.

[View the six separate charts](six_graphs/README.md). Run `python six_graphs.py` to regenerate the PNGs, standalone HTML and six-page PDF from the CSV.

Open [six_graphs.spv](six_graphs/six_graphs.spv) in the Viewer for six static figures. The archive was checked using GNU PSPP, not IBM SPSS. Run synthetic_demo.sps for editable SPSS charts in a fresh output window. SPSS styling may differ.
