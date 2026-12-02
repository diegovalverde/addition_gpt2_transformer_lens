# Shadow MLP attention-replacement experiment

## Question

Can an MLP trained alongside a GPT-2-style transformer learn each attention
block's input-output function well enough to replace attention after training?

This repository's four-layer reversed-addition model is a controlled first
test. Every attention block gets an independent **shadow MLP**. On a normal
teacher forward pass, shadow layer `l` observes LayerNorm's pre-affine normalized
residual stream and regresses the attention residual update that is added back
to the stream.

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

## Exact causal-prefix tensor interface

Let `B` be batch size, `T` the current sequence length, `D` the residual width,
and `C` the maximum context. At transformer layer `l`, the shadow reads

```text
X_l = blocks.l.ln1.hook_normalized
shape: [B, T, D]
```

This hook is LayerNorm's centered, unit-scale value before its learned scale and
bias. Attention constructs queries, keys, and values from
`ln1.w * X_l + ln1.b`; assuming nonzero scale entries, that is an invertible
per-feature transformation with the same information. The trained shadow reads
`X_l` itself. For output position `t`, causal attention may use
`X_l[:, 0:t+1, :]` and may not use later positions. The causal-prefix shadow is
given exactly that available prefix:

```text
prefix_l,t = flatten(X_l[:, 0:t+1, :])
padded_l,t = concat(prefix_l,t, zeros for positions t+1:C)
features_l,t = concat(padded_l,t, learned_position_embedding[t])
```

Its shapes are:

```text
prefix_l,t:   [B, (t + 1) * D]
padded_l,t:   [B, C * D]
position:     [B, D]
features_l,t: [B, (C + 1) * D]
```

One shared MLP within layer `l` maps those features to one residual-width
vector:

```text
shadow_l,t = Linear_D(GELU(Linear_H(features_l,t)))
shape: [B, D]
```

Stacking all positions gives `shadow_l` with shape `[B, T, D]`. There is one
independent shadow MLP per transformer layer; weights are shared across sequence
positions within that layer, but not across layers.

For the current addition model, `D=128`, `C=30`, and the default hidden width is
`H=256`. Each position therefore presents `30*128 + 128 = 3968` values to its
shadow, and receives a 128-value prediction.

The regression target is

```text
target_l = blocks.l.hook_attn_out
shape: [B, T, D]
```

This target is after all attention heads have been mixed and the attention
output projection has been applied, but before the result is added to the
residual stream. The experiment does not ask the shadow to reproduce queries,
keys, values, attention probabilities, or individual head outputs. Its loss is
the mean squared error between `shadow_l` and `target_l`, averaged over layers,
batch items, positions, and residual dimensions.

Both `X_l` and `target_l` are detached for the shadow loss. Consequently, shadow
training cannot alter the teacher's representations. During an intervention,
`shadow_l` is returned in place of `target_l` at `hook_attn_out`, so the rest of
the transformer receives the same tensor shape at the same residual-addition
point.

The information boundary is the same, but the inductive bias is not. Attention
performs content-dependent query/key comparisons and naturally supports varying
lengths. The prefix MLP receives an ordered, fixed-size flattened tensor and can
learn arbitrary dense interactions within `C`; it is larger, tied to that
context, and may memorize position- or task-specific behavior. During
teacher-forced training it sees correct preceding answer tokens. During greedy
replacement it sees the model's generated tokens, so early shadow errors can
move later layers and positions off the training distribution.

## True attention-free inference

`addition_gpt.attention_free.AttentionFreeTransformer` builds a separate module
tree containing only:

- token and positional embeddings;
- the exact pre-affine normalization used as each shadow's input;
- one trained causal-prefix shadow per layer;
- the original layer-2 normalization and transformer MLP per layer;
- final normalization and unembedding.

It registers no attention module or attention parameter. Its block computation
is:

```text
shadow_input = pre_affine_normalize(residual)
residual_mid = residual + shadow(shadow_input)
residual_out = residual_mid + original_mlp(ln2(residual_mid))
```

Export and run it with:

```bash
uv run python attention_free_inference.py \
  --checkpoint artifacts/shadow_mlp/causal-prefix-seed-1/final.pt \
  --export artifacts/shadow_mlp/causal-prefix-seed-1/attention-free.pt \
  --problem 123+456 --problem 999+1 --device cpu
```

For seed 1, the exported model has 4,747,023 parameters, contains no parameter
whose name includes `attn`, exactly matches the all-shadow hook path's logits,
and scores 1,000/1,000 greedy IID additions. On one local CPU measurement at
batch 256 and sequence length 14, ordinary attention took 32.2 ms per forward
and the attention-free model took 19.0 ms. This preliminary latency result is
hardware-, batch-, and implementation-specific; the attention-free model still
has 5.9 times as many parameters as the 801,039-parameter teacher.

## Study design

### Research questions

1. **Local learnability:** can a shadow predict an attention residual update on
   the teacher's activation distribution?
2. **Context necessity:** does a causal-prefix shadow outperform a token-wise
   shadow, including a parameter-matched token-wise control?
3. **Functional replaceability:** does task behavior survive a single swap and
   then an all-layer swap?
4. **Moving-target cost:** is a shadow trained against a frozen, completed
   teacher better than one trained online beside a changing teacher?
5. **Generalization:** does replacement survive rare arithmetic strata, operand
   range shifts, and a longer sequence length?

### Phase 0: qualify the teacher and instrumentation

- Run a no-replacement forward pass and verify that inserting observation hooks
  leaves logits bit-identical.
- Verify causality by perturbing future input positions and checking that earlier
  causal-prefix outputs do not change. This is covered by the unit tests.
- Require at least 95% IID greedy exact-answer accuracy from the teacher before
  interpreting replacement accuracy. If the teacher misses this gate, tune or
  extend teacher training without inspecting shadow replacement outcomes.
- Record transformer and shadow parameter counts. A successful approximation is
  not an efficiency result unless latency and memory also improve.

### Phase 1: paired online-training pilot

Use three seeds for the pilot and five for a confirmatory run. Within a seed,
hold the transformer seed, data seed, batches, optimizer, and schedule fixed.
Run these conditions:

| Condition | Shadow | Hidden width | Purpose |
|---|---:|---:|---|
| T256 | token-wise | 256 | Cheap context-free negative control |
| T4096 | token-wise | 4096 | Parameter-matched context-free control |
| C256 | causal-prefix | 256 | Primary same-information-boundary student |

The 4096-wide token-wise condition has exactly the same parameters per layer as
the 256-wide causal-prefix shadow for `D=128` and `C=30`. This prevents a causal
prefix win from being attributed only to its larger first layer.

The transformer is constructed before its shadows, shadow gradients are
detached, and each side has its own optimizer. Thus paired teachers should
follow the same task-learning trajectory. Confirm this by comparing their saved
teacher state dictionaries or logits.

### Phase 2: fixed-teacher capacity control

Repeat T256, T4096, and C256 using one completed teacher checkpoint with
`--freeze-teacher`. This separates failure to chase a nonstationary teacher from
failure of the MLP function class. If C256 still has poor fidelity, run a
predeclared causal-prefix capacity sweep at hidden widths 64, 256, and 1024.
Do not tune width using all-layer replacement accuracy; select it using a
validation activation-fidelity set, then perform replacement evaluation once.

### Phase 3: causal replacement interventions

For each trained condition and seed, evaluate on identical generated examples:

- teacher attention everywhere;
- exactly one shadowed layer at a time;
- progressive prefixes of shadowed layers;
- all layers shadowed.

The primary estimand is the paired change in greedy exact-answer accuracy:

```text
delta_all = all_shadow_greedy_accuracy - teacher_greedy_accuracy
```

Declare strong IID replacement only if the five-seed mean `delta_all` is no
worse than -1 percentage point and no seed is worse than -3 points. Report every
seed, the paired mean, and a seed-level uncertainty interval. Do not treat the
thousands of examples within one trained model as independent model replicates.

### Phase 4: evaluation strata and distribution shifts

Run all replacement modes on:

- IID examples from a fresh generator seed;
- carry examples;
- units-to-tens carry-chain examples;
- any carry-dependency-chain examples;
- a declared operand range, when the teacher was trained on a restricted range;
- width four after width-three training.

Carry subsets are diagnostic strata, not true OOD sets, unless they were
explicitly excluded from training. Width four is a genuine length shift, but it
must be interpreted relative to the teacher's own width-four accuracy. The
standard 20,000-step width-three stream samples more examples than the finite
ordered-pair universe, so fresh random IID batches are not a strict unseen-pair
test. Any claim about function generalization requires a reserved hash split or
a structured holdout.

### Phase 5: conditional follow-up for compounding error

Run this phase only if single-layer swaps work but progressive or all-layer
swaps fail. Train shadows with scheduled substitution or fine-tune them
end-to-end on task loss while the original transformer is frozen. Keep the clean
teacher-forced distillation results as the baseline; this follow-up tests a new
hypothesis about off-teacher activation distributions.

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
  --shadow-kind tokenwise --shadow-hidden-dim 4096 \
  --seed 1 --data-seed 11 --eval-seed 29 --eval-examples 1000 \
  --device cpu --output-dir artifacts/shadow_mlp_parameter_matched

uv run python shadow_mlp_experiment.py \
  --width 3 --steps 20000 --batch-size 256 \
  --shadow-kind causal-prefix --shadow-hidden-dim 256 \
  --seed 1 --data-seed 11 --eval-seed 29 --eval-examples 1000 \
  --device cpu
```

Use three model seeds for the pilot and five for confirmation. Use the same
model seed, data seed, and training command across shadow conditions. Because
shadow gradients are isolated and use a separate optimizer, the paired teachers
follow the same task training trajectory.

`artifacts/shadow_mlp/<kind>-seed-<seed>/final.pt` contains both the teacher and
shadows plus optimizer and generator state. Evaluation files are named by split
and width, for example `final-evaluation-iid-w3-seed29.json`. Both paths are
ignored by Git.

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

Structured evaluations use the same checkpoint and do not overwrite each
other:

```bash
uv run python shadow_mlp_experiment.py --phase evaluate \
  --checkpoint artifacts/shadow_mlp/causal-prefix-seed-1/final.pt \
  --width 3 --eval-split carry --eval-examples 1000 --device cpu

uv run python shadow_mlp_experiment.py --phase evaluate \
  --checkpoint artifacts/shadow_mlp/causal-prefix-seed-1/final.pt \
  --width 3 --eval-split carry-dependency-chain \
  --eval-examples 1000 --device cpu
```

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
