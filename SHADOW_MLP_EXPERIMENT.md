# Shadow MLP attention-replacement experiment

## Question

Can an MLP trained alongside a GPT-2-style transformer learn each attention
block's input-output function well enough to replace attention after training?

This repository's four-layer reversed-addition model is a controlled first
test. Every attention block gets an independent **shadow MLP**. On a normal
teacher forward pass, shadow layer `l` observes the normalized residual stream
that attention receives and regresses the attention residual update that is
added back to the stream.

Both sides of the shadow loss are detached from the transformer. Therefore:

- the transformer is trained only by answer-token cross entropy;
- each shadow is trained only by attention-output MSE;
- the transformer cannot change its representation merely to become easier for
  a shadow to imitate.

## Necessary control: what counts as an MLP input?

A token-wise MLP cannot generally represent attention. Its output at position
`t` sees only the vector at `t`; causal self-attention can read every position
through `t`. Two shadow architectures make that distinction testable:

- `tokenwise`: the negative control, an ordinary position-independent MLP;
- `causal-prefix`: flattens the prefix through `t`, zero-pads it to the fixed
  model context, appends an output-position embedding, and applies a shared MLP.

The causal-prefix model is still feed-forward, but it has the same causal
information boundary as attention. It is fixed-context, parameter-heavy, and
not claimed to be faster. Success would show functional approximation on the
tested distribution, not that attention is unnecessary in general.

## Primary measurements

The evaluator uses exactly the same examples for every intervention and writes:

1. per-layer MSE, MSE relative to attention-output power, and cosine similarity;
2. the same fidelity metrics restricted to positions that predict answer tokens;
3. teacher task loss, digit accuracy, exact teacher-forced accuracy, and exact
   greedy accuracy;
4. one-layer-at-a-time swaps;
5. progressive swaps of layers `0`, `0:1`, ..., all layers.

Local MSE is not the final criterion. Shadow errors alter the input distribution
seen by later shadows, so all-layer greedy accuracy is the decisive replacement
test.

## Run the paired online experiment

Install and test once:

```bash
uv sync --group dev
uv run pytest -q
```

Then run both shadows with matched transformer and data seeds:

```bash
uv run python shadow_mlp_experiment.py \
  --width 3 --steps 20000 --batch-size 256 \
  --shadow-kind tokenwise --shadow-hidden-dim 256 \
  --seed 1 --data-seed 11 --eval-seed 29 --eval-examples 1000 \
  --device cpu

uv run python shadow_mlp_experiment.py \
  --width 3 --steps 20000 --batch-size 256 \
  --shadow-kind causal-prefix --shadow-hidden-dim 256 \
  --seed 1 --data-seed 11 --eval-seed 29 --eval-examples 1000 \
  --device cpu
```

Repeat with at least three model seeds. Use the same model seed, data seed, and
training command across the two shadow kinds. Because shadow gradients are
isolated and use a separate optimizer, the paired teachers follow the same task
training trajectory.

`artifacts/shadow_mlp/<kind>-seed-<seed>/final.pt` contains both the teacher and
shadows plus optimizer and generator state. `final-evaluation.json` contains the
fidelity and swap results. Both paths are ignored by Git.

## Fixed-teacher control

Online shadows chase a moving target. Distill a completed ordinary addition
checkpoint while holding the teacher fixed to distinguish optimization against
a moving function from representational capacity:

```bash
uv run python shadow_mlp_experiment.py \
  --teacher-checkpoint ../addition_gpt2_transformer_lens/checkpoints/widths-3-seed-1.pt \
  --freeze-teacher \
  --width 3 --steps 20000 --batch-size 256 \
  --shadow-kind causal-prefix --shadow-hidden-dim 256 \
  --seed 1 --data-seed 11 --eval-seed 29 --eval-examples 1000 \
  --device cpu --output-dir artifacts/shadow_mlp_fixed_teacher
```

For a length-OOD test, reevaluate any experiment checkpoint at width four:

```bash
uv run python shadow_mlp_experiment.py --phase evaluate \
  --checkpoint artifacts/shadow_mlp/causal-prefix-seed-1/final.pt \
  --width 3 --eval-width 4 --eval-examples 1000 --device cpu
```

Interpret this relative to the teacher's own width-four result. A shadow cannot
preserve a capability the teacher does not have.

## Decision table

| Observation | Interpretation |
|---|---|
| Token-wise fails; causal-prefix succeeds | Cross-token context, not merely nonlinear capacity, is essential. |
| Fidelity is poor even with a fixed teacher | More capacity, a better objective, or a more structured sequence mixer is needed. |
| Single swaps work; progressive swaps collapse | Compounding error / off-teacher distribution shift is the main obstacle. |
| All swaps retain IID accuracy but fail width OOD | The shadows approximated or memorized the restricted task distribution, not attention's general algorithm. |
| All swaps retain greedy IID and OOD accuracy | Strong evidence of successful replacement for this model and tested domain; still compare parameters and latency before making an efficiency claim. |

If single swaps work but all swaps fail, the next experiment should train with
scheduled shadow substitution or end-to-end shadow fine-tuning while keeping the
teacher frozen. That is a second hypothesis; it should not be mixed into this
first clean function-approximation test.
