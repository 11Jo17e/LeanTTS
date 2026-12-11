# Validate an exported ONNX bundle

After running `export_onnx.sh`, compare the exported stream with the CPU
PyTorch checkpoint used for export. Install the PyTorch dependencies with
`python -m pip install '.[training]'` and run from the repository root.

```bash
python onnx/validate.py --model ./models/hanzi-base8 \
  --checkpoint ./checkpoints/hanzi-base8.pt --reference-audio ./reference.wav \
  --reference-text "This is the transcript of the reference recording." \
  --text "This sentence should span multiple streaming blocks." --seconds 3.2
```

Both executions use the same RedAE ONNX graphs and the same initial noise.
The comparison checks mono PCM block boundaries, the exact sample count,
finite values, and sample-level RMSE. A nonzero exit status indicates a
failed check. The default RMSE limit is `0.001` in float PCM units. Use
`--max-pcm-rmse` to override it.

Run this for each exported preset with at least one Chinese and one English
prompt. A duration longer than 1.6 seconds exercises the first 8-frame block,
a full 32-frame block, and a subsequent block. This check measures numerical
agreement between inference backends using their shared codec.
