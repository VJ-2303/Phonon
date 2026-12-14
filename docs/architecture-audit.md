# PHONON architecture audit

## Checks

Run `make check` with PyTorch installed. The model suite checks the 195,861,040
parameter count on the meta device. The numerical tests use smaller models.

- The rotary test rotates the previous state directly and adds half of each
  trapezoid endpoint. It checks two groups across a partial last chunk against
  the cumulative phase implementation, including input and projection gradients.
- The memory test compares reads and final memory against sequential writes
  using the pre-decay prediction error. It checks derivatives with respect to
  the input, initial memory, KVQ and gate weights.
- The tiny model gives identical CPU parameter gradients with activation
  checkpointing off, half and full on a fully masked batch.
- The fully masked loss test checks unequal reply lengths, terminators and
  zero padding. At lower mask rates, training averages over masked bytes per
  example and caps inverse noise weights at five. Validation instead divides
  by all real target bytes and uses uncapped inverse noise. Training loss
  should not be interpreted as the validation ELBO estimate.

## Numerical probes

On an RTX 2000 Ada with PyTorch 2.11.0+cu128, the eager tiny model used full
checkpointing, seed 4, batch 2, 36 context bytes and 16 fully masked target
bytes. Draw IDs uniformly from [4, 256) on CUDA after initializing the model
on CPU and moving it to CUDA. Run the same weights and batch in both modes.
FP32 and BF16 losses were 5.81855 and 5.81836. All parameter gradients were
finite, with cosine similarity 0.99971 across the flattened vectors. Peak
allocated memory was 23,802,880 bytes across the probe. This single backward
comparison did not measure throughput. PyTorch warned that mixed RMSNorm
input and weight dtypes prevented fused execution.

## Findings and implications

1. **Cubic saturation is effectively inactive.** In `phonon/model.py`,
   the block normalizes each oscillator before multiplying it by
   `(squared_norm - 1)`. The product vanishes for unit vectors and for zero
   vectors. With the CPU equivalent of the probe above and checkpointing off,
   the two FP32 gamma gradient norms were 5.05e-10 and 3.14e-10.
   BF16 rounding can produce a larger residual. Treat the current mechanism
   as directional dynamics. If amplitude regulation matters, test a variant
   that preserves amplitude separately before changing the production model.
2. **Padding can decay incoming memory.** With seed 4 on CPU, initialize
   the tiny model and draw a 2 by 52 input as above, then draw one standard
   normal 2 by 16 by 16 state per layer. Prepending three byte-1 patches
   changed first-layer final memory by 0.597% in relative Frobenius norm.
   Zero keys prevent writes, but the minimum forgetting rate remains 0.002
   per patch. Empty initial memory gave only rounding differences.
   Training starts empty and chat aligns with spaces. Mask decay on invalid
   patches before using padded batches with carried state.
3. **Long training and chat exercise different memory paths.** Long training
   rebuilds memory inside each sampled window. Chat carries only the fast
   weights between calls. The wave convolution and rotary state restart,
   and the oscillator coupling can see adjacent patches and the entire
   window mean. A single long forward pass therefore does not reproduce
   streaming chat. Measure multi-turn recall separately from denoising.
4. **Tiny training skips Muon.** Its matrices fall below the optimizer's
   minimum dimension of 128. The standalone optimizer test exercises Muon,
   but tiny overfitting cannot establish full-size optimizer stability.

Proceed with the tiny overfit experiment as a baseline. Keep the model
unchanged for that comparison and evaluate free generation separately
from masked reconstruction. These checks do not establish convergence
or long-run stability at 196M parameters.

## Follow-up after GPU profiling

The padding result above describes the original code. Invalid patches now
have both write and forgetting gates set to zero. The regression test checks
logits and carried state across a chunk boundary. RMSNorm now casts the scale
for the operation and retains a float32 master parameter.

For fresh models deeper than two blocks, the initial rotary output projection
is scaled by `1 / (rank * sqrt(2 * layers))`. This empirical choice addresses
depth-dependent gradient growth. It leaves the tiny preset's initialization
and saved parameter names unchanged. Checkpoint loading overwrites the
initialization. Earlier BF16 checkpoints can produce different numerics
because of RMSNorm precision. See [GPU measurements](gpu-baseline.md).
