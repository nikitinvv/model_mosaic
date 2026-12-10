# mosaic_modeling

    pipeline/    19-BM mosaic reconstruction (Polaris): tiles -> gains + stitch + fold + Paganin -> FBP -> figures.
                 Submit datasets/marmoset_hr/run_levels.pbs (settings at the top; steps in levels_steps.sh). The Polaris copy
                 (/eagle/APS_IRI/vnikitin/marmoset_s4_alcf/code) is kept identical to this folder.
    modeling/    the simulation chain (step00..step8, processing/, iohdf5/, tests/; see modeling/README.md)
                 and the earlier stitch/Paganin/FBP tools for the tomo nodes (stitch_fold.py,
                 step7_paganin_large.py, step8_fbp_fold.py, pipeline_common.sh, gio/ for /gdata access).
    datasets/    per-dataset run scripts and notes (marmoset, marmoset_hr, mouse, big_sandstone*, ...).
    docs/        notes.
