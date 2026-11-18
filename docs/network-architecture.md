# Reading the trained network (what's actually in the `.onnx` file)

This page is for someone who has opened one of this project's exported `.onnx` files (in
[Netron](https://netron.app) or similar) and is looking at a wall of boxes labeled `gemm`, `relu`,
`i.activation`, `h_out.mul`, and so on, wondering what any of it means. It assumes no prior ML/RL
background — if a term here isn't defined inline, check `glossary.md` first.

It walks through the exact graph below, exported from generation 7 of the
`multi-step-2026-10-31-recurrent-cold-256x3` run (`runs/multi-step-2026-10-31-recurrent-cold-256x3/
checkpoints-recurrent-lstm/onnx/generation-000000007/model.onnx`). Your own export will look
identical in shape — only the learned numbers inside each box differ by generation.

![The recurrent actor-critic network, as exported to ONNX and rendered by Netron. Two mirrored branches (policy on the left, value on the right) each run: observation → three Gemm+ReLU layers → an LSTM cell (four gates: i, f, g, o) → an output head. The policy head ends in softmax over 21 actions; the value head ends in a single number.](images/recurrent-actor-critic-graph-gen7.png)

## Where this file came from

`mc-rsi-trainer` trains a policy (see `glossary.md`'s **Policy** entry) using `cRL-go`'s PPO
algorithm, driving a live `mc-agent` bot. Periodically it exports the current policy's weights to
ONNX — a standard, framework-neutral format for describing a neural network's structure and
weights — so it can be inspected (in Netron, as you're doing) or run standalone, without needing
this project's own training code. See `plans/23-ONNX-support.md` for the exporter's design, and the
`manifest.json` sitting next to your `model.onnx` for the plain-language summary (observation size,
action count, hidden width) that doesn't show up in the graph itself.

## The big picture: two networks pretending to be one

Reinforcement learning here uses an **actor-critic** design (see `cRL-go/docs/
07-actor-critic-and-generalized-advantage-estimation.md` for the full math): one network decides
what to do (the "actor," labeled `policy` throughout the graph), and a second network estimates how
good the current situation is (the "critic," labeled `value`). The critic is only used during
training, to judge whether an action turned out better or worse than expected — it has no say in
what the bot actually does.

The important, easy-to-miss detail: **these are two separate networks that happen to share one
input**, not one network with two small heads tacked on the end. Everything prefixed `policy_` and
everything prefixed `value_` has its own weights, trained independently. That's why the graph is a
fully mirrored pair of towers rather than one trunk that splits late — in the code
(`cRL-go/pkg/actorcritic/recurrent.go`), these are `PolicyTrunk`/`PolicyLSTM` and
`ValueTrunk`/`ValueLSTM`, both built by `NewRecurrentParams`.

Both branches follow the same two-stage shape. The rest of this page explains one branch (`policy`)
— `value` is identical, just with its own numbers.

## Stage 1: the encoder ("trunk") — `hidden0` → `hidden1` → `hidden2`

```
observation (86 numbers) -> Gemm -> ReLU -> Gemm -> ReLU -> Gemm -> ReLU -> (256 numbers)
```

Each `*.gemm` box is a matrix multiply ("**GE**neral **M**atrix **M**ultiply" — the standard name
for "a layer of a neural network" in ONNX terms): it takes the input vector, multiplies it by a
learned weight matrix (`B` in the box, e.g. `256×86` for the first layer), and adds a learned bias
(`C`, e.g. `256`). `transB = 1` just means the weight matrix is stored transposed — an
implementation detail, not something that changes what the layer does.

Each `relu` box then zeroes out any negative numbers. This non-linearity is what lets three stacked
layers learn more than a single layer could — without it, three matrix multiplies in a row would
mathematically collapse into one.

This run uses 3 hidden layers of width 256 (hence the run directory's `256x3`) — configured by
`trainer-config-recurrent.json`'s `"hidden_size": 256` and `run-flags.json`'s `"hidden-layers": 3`,
and threaded through to `actorcritic.NewRecurrentParams(rng, observationSize, hiddenSize,
actionSpace, numHiddenLayers)` in `cmd/rsi-train/main.go`. Think of this stage as "boil the raw,
86-number observation down into a 256-number internal summary of what matters right now."

## Stage 2: the LSTM — the tangle of `i`, `f`, `g`, `o` boxes

The second stage is a **recurrent** layer (an LSTM, "Long Short-Term Memory") — it has *memory*
across time steps, unlike stage 1. `policy_h_in` and `policy_c_in` are the agent's memory from the
*previous* step, fed back in as graph inputs; `policy_h_out`/`policy_c_out` are the updated memory,
fed into the *next* step. This is why you see extra inputs/outputs beyond `observation`/`policy` —
a non-recurrent model wouldn't have them.

Each of the four named gates answers one question, computed from the stage-1 output (`a`, 256
numbers) and the previous hidden state (`h_in`, 256 numbers) — the actual formulas
(`cRL-go/pkg/actorcritic/recurrent_network.go`):

| Gate | Formula | Question it answers |
|---|---|---|
| `f` (forget) | `sigmoid(Wx·a + Wh·h_in + b)` | How much of the old memory (`c_in`) to keep? |
| `i` (input) | `sigmoid(Wx·a + Wh·h_in + b)` | How much of the new info to let in? |
| `g` (candidate) | `tanh(Wx·a + Wh·h_in + b)` | What does the new memory content look like? |
| `o` (output) | `sigmoid(Wx·a + Wh·h_in + b)` | How much of the updated memory to expose now? |

(The `*.wx_gemm` and `*.wh_gemm` boxes are the `Wx·a` and `Wh·h_in` halves of each formula,
combined by the following `*.add`; `*.activation` is the sigmoid or tanh.) Sigmoid squashes a
number into (0, 1) — useful as a "how much" gate — while tanh squashes into (-1, 1) — useful for
representing a signed memory value.

These combine in two steps you can see at the bottom of each tower:

- **`c_out.add`**: `c_out = f * c_in + i * g` — forget part of the old memory, add in the new
  candidate, weighted by how much to let in.
- **`h_out.mul`**: `h_out = o * tanh(c_out)` — the gated, squashed memory becomes this step's
  output.

One detail worth knowing if a freshly-initialized model's behavior ever looks surprising: the
forget gate's bias starts at `1.0` (not `0`, like every other bias here), a deliberate choice
(`recurrent.go`, citing Jozefowicz et al. 2015) so an untrained LSTM starts out *retaining* memory by
default (`sigmoid(1) ≈ 0.73`) rather than discarding roughly half of it every step
(`sigmoid(0) = 0.5`) — the latter makes early training much harder to get off the ground.

Why have memory at all here? A single observation is a snapshot — it can't capture "I'm two blocks
into digging toward ore" or "I already tried going this way." The LSTM lets the policy carry that
kind of short-term context across steps instead of reacting to each frame in isolation.

## The two output heads

- **`policy.gemm` (256 → 21) → `policy.softmax` → `policy`**: 21 numbers that sum to 1 — a
  probability distribution over the bot's 21 possible actions (see below). The training/inference
  code samples from this distribution to pick what the bot does next.
- **`value.gemm` (256 → 1) → `value`**: a single number estimating how good the current situation
  is. Used only during training (to compute how much better or worse an action turned out than
  expected); the bot doesn't consult it to decide what to do.

## What's actually in the 86-number `observation`

The input isn't a camera image or anything like it — it's 86 hand-computed numbers, mostly
*distance/direction to a relevant target* plus *flags for which task is currently active*, each
scaled to a small range (distances ÷16 blocks, angles ÷180°, etc.). Defined in
`mc-agent/rlenv/observation.go` (`observationSize = 86`, built by `buildObservation`). Roughly, by
index range:

- **0–8**: pose & vitals — distance/direction to the current goal, yaw, pitch, health, food,
  saturation
- **9–16**: mine-target info, craft readiness, and goal-conditioning flags (which of
  goto/mine/craft the bot is currently being asked to do — see `glossary.md`'s
  **Goal-conditioning** entry)
- **17–85**: per-task target state for every other task kind the curriculum can pose — chain-task
  inventory, buried-ore exploration signal, sleep/night state, equip/pickup/fly/mount/combat/
  follow/place targets, and the newer combat and portal tasks (creeper, spear-charge, mace-smash,
  nether/end portal)

The practical upshot: stage 1's job isn't "learn what a tree looks like," it's "combine whichever
of these task-specific signals are currently relevant into one useful summary" — which is also why
goal-conditioning flags matter so much here: they tell the network *which task* the rest of the
observation should be read as being about.

## What the 21-way `policy` output picks between

Defined in `mc-agent/rlenv/action.go` (`NumActions = 21`), in this order:

```
0 Wait            7 UseItem              14 Follow
1 GoToTarget      8 PickUpItem           15 StopFollow
2 Mine            9 FlyTo                16 KillCreeperForGunpowder
3 Craft          10 Mount                17 SpearChargeWithApproach
4 Place          11 Dismount             18 MaceSmashWithApproach
5 Sleep          12 VehicleJump          19 UsePortal
6 Equip          13 Combat               20 LightPortal
```

`policy.softmax`'s output is "given everything I see, how likely should each of these be?" Each
entry is a high-level behavior (e.g. `Mine`), not a single keypress — the actual game logic for
carrying it out lives in `mc-agent`, outside this network entirely.

## A short cheat-sheet for reading any node in this graph

| Netron box | Meaning |
|---|---|
| `*.gemm` | Matrix multiply + bias (`B`=weights, `C`=bias) — one dense layer |
| `*.relu` | Zero out negative values (the stage-1 non-linearity) |
| `*.wx_gemm` / `*.wh_gemm` | The "new input" / "old memory" halves of one LSTM gate's formula |
| `*.add` | Combine the two gemm halves above, or combine gate outputs |
| `*.activation` | Sigmoid (gates `i`/`f`/`o`) or tanh (gate `g`, and squashing `c_out`) |
| `*.mul` | Element-wise multiply (gating: "how much of this to keep") |
| `*_h_in` / `*_c_in` | This step's incoming memory (hidden state / cell state) |
| `*_h_out` / `*_c_out` | This step's outgoing memory, fed into the *next* call |
| `*.softmax` | Turn raw scores into a probability distribution summing to 1 |

## Going deeper

- `glossary.md` — definitions of Policy, Observation, Action, Goal-conditioning, and other terms
  used above without re-explaining them.
- `architecture.md` — how this network fits into the larger three-repo training system.
- `plans/23-ONNX-support.md` — why this export exists and exactly which ops the exporter emits.
- `cRL-go/docs/07-actor-critic-and-generalized-advantage-estimation.md` — the actor-critic math.
- `cRL-go/pkg/actorcritic/recurrent.go` and `recurrent_network.go` — the Go source this graph is a
  literal translation of.
- `mc-agent/rlenv/observation.go` and `action.go` — the full observation/action definitions.
