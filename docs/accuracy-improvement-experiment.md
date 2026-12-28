# Experimental accuracy improvements (not yet benchmarked)

## Existing baseline

The saved E1 (Adam, BCE + Dice, 128×128, 20 epochs) history records a
best validation Dice of **0.8626** at threshold **0.5**.
Existing *validation threshold optimization* reports Dice **0.8629** and
IoU **0.7727** at threshold **0.45**; the independent saved
bootstrap test summary reports mean Dice **0.8579** and IoU **0.7675**.

These existing measurements are references, **not results from the new model**.
The existing AdamW, Dice-only, and BCE-only experiment histories did not beat
E1 at the fixed 0.5 threshold. Improvements are not guaranteed.

## Experimental hypothesis

Try attention-gated skip connections and residual convolution blocks to
improve small-area/edge segmentation. Increase input resolution to 256×256
to preserve more boundary information. Use AdamW with a lower learning rate
and early stopping. This changes several factors at once: if it improves,
run an ablation to identify which changes helped.

**Important:** this model has different parameters and cannot load
the original U-Net checkpoint. It is not wired into the production
FastAPI/ONNX pipeline.

## Run

Install the project's ML development dependencies and obtain the Oxford-IIIT
Pet dataset in the same paths used by the baseline. From the project root:

```bash
python -m pytest tests/test_attention_unet.py -q
python -m scripts.train_attention_unet
```

This experiment writes its separate checkpoint to
`artifacts/models/attention_unet_256_experiment.pth` and history beside it.
Do **not** overwrite the existing production checkpoint or ONNX model.

## Evaluation protocol

1. Keep the existing seeded train/validation/test split.
2. Reproduce the baseline and compare **validation Dice and IoU** using the
   *same* evaluation masks and threshold of 0.5 initially.
3. Tune the new model's threshold on validation data only (e.g. 0.3–0.7).
4. Report pixel accuracy and precision/recall as secondary metrics.
5. Freeze architecture, settings, and threshold before evaluating test data
   once. Use per-image paired comparisons and bootstrap confidence intervals.
6. Measure CPU/ONNX latency before proposing deployment; 256×256 and attention
   may materially increase inference cost.
7. For attribution, compare baseline at 256×256 and attention at 128×128
   under matched training budgets.

## Future model acceptance criteria

Only claim improved accuracy after a reproducible, out-of-sample comparison.
Keep the deployed ONNX model and API unchanged until the new architecture
has been trained, validated, exported, and performance-tested.
