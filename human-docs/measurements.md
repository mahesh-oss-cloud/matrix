# Training checklist

1. Choose a [supported model and GPU](supported-matrix.md). Use the Hopper image
   on H100 or H200 and Blackwell on B200 or B300.
2. Start with FSDP2. Use [the layout table](../agent-docs/parallelism/README.md#stacking-the-dimensions)
   to select a valid combination. EP shares ranks with data parallelism. The engine
   rejects simultaneous TP and CP and limits PP to standalone, PP with EP or PP with pure ETP.
3. Check the attention backend for the family. The [Qwen3.5 recipe](../examples/sft/qwen3_5/qwen3.5-35b-a3b-ultrachat-ep.yaml)
   uses eight expert ranks and FlashAttention 2 for packed rows. Review [Liger settings](performance.md#levers-that-help)
   before enabling fused linear cross-entropy. Check grouped expert GEMM and Liger
   together with the [family parity test](../tests/gpu/kernels/test_family_kernel_stack_numerics.py).
4. Use the [checkpoint guide](checkpoints.md) for the save mode. Merge sharded EP
   saves and pipeline stages where required before [testing the native loader](onboarding.md).

## Compare three engines

Use the same hardware, dataset revision and order, model revision, precision, loss mask,
optimizer and effective batch. Run warmup first. Time the same number of real, unpadded
tokens across all workers, counting each batch once. Include synchronization at both
boundaries. Repeat at least three times per engine. Keep raw logs and check training
quality separately.

```bash
matrix throughput measurements.json --output rates.json
```

Supply a JSON array with one record each for matrix, trl and megatron_bridge.
This Python example shows the input layout. Fill the variables with measured values.

```python
import json
from pathlib import Path

def save_measurements(workload, observations):
    rows = [
        {"engine": engine, "version": version, "workload": workload, "seconds": times}
        for engine, version, times in observations
    ]
    Path("measurements.json").write_text(json.dumps(rows), encoding="utf-8")
```

Each workload object needs string fields model, data, precision, gpu, method and packing.
Use positive integers for gpus, sequence, global_batch, tokens and warmup_steps.
Include other shared settings such as optimizer and loss mask in the same object.
Seconds is a list of elapsed times for complete timed intervals after warmup.

The [comparison](../packages/matrix/src/matrixlab/throughput.py) requires identical
workload objects. It divides tokens by median elapsed seconds and GPU count, then
divides the Matrix rate by each baseline rate. A ratio below one means Matrix ran
slower. Results rely on the submitted data. Retain engine versions and logs with
any published ratios. [Historical comparisons](performance.md) describe different releases.
