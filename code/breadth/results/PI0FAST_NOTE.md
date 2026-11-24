# pi0-FAST (openpi pi0_fast_libero): dropped, did not reproduce (23 Nov 2026)

Pilot (libero_spatial, tasks 0-1, 5 rollouts each, official openpi main.py settings, replan 5): reached-by-cap 3/10, successful-at-cap 1/10
(published libero_spatial about 96%). Replan 10 on task 0: 0/5. Inference 1.2 s/call solo, about 4 s under 5 clients.

Symptom: at a real start state the server returns absolute actions with x about 1.9, y about 1.0 (pi05 returns 0.03). The decoded normalized
actions are out of [-1, 1] (x about 2.1). The generated text "Action: <loc0511><loc0568>..." contains a non-loc token (not in the FAST
range) mid-sequence, which corrupts the DCT decode.

Checked, all fine / no effect:
- checkpoint integrity: all 16 files match GCS sizes (gcsfs listing);
- norm stats: consistent with extra_delta_transform=True training (action rot mean is minus state rot mean), inference chain has DeltaActions/AbsoluteActions;
- FAST tokenizer: HF physical-intelligence/fast last changed Jan 2025; encode/decode round trip works;
- model code: diff of pi0_fast.py / gemma_fast.py between the Feb 2025 commit (007e2b9) and our HEAD (215abfb) is only the sampling loop (temperature 0 unaffected); transforms diff is shape-padding only;
- numerics: JAX CPU float32 gives the same actions as GPU;
- input variants (no 180 rotation, swapped cameras, zeroed gripper state, other prompt) all change the output but none gives in-range actions;
- state in range of the norm stats, float32 vs float64 state: identical.
Not tested: training-set frames from physical-intelligence/libero through the checkpoint (would separate model vs sim-observation mismatch); constrained decoding.
Cause unresolved; excluded from the table.
