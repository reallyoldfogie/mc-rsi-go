# cmd/rsi-train: PBT candidates + MAP-Elites archive (docs/plans/26)

```bash
go run ./cmd/rsi-train -run-config docs/examples/rsi-train-run-config-sample.json
```

`rsi-train-run-config-sample.json` is a `-run-config` file (`docs/plans/22-run-config-file.md`) -
a flat JSON object of `{"flag-name": value}` pairs, one key per `cmd/rsi-train` flag with its
leading `-` dropped. **Every flag `cmd/rsi-train` registers works this way automatically** -
there's no separate config schema to keep in sync; `parseFlags` applies each key via the same
`flag.FlagSet` a command-line argument would use (`fs.Lookup`/`fs.Set`), so a key is only rejected
if it doesn't name a real flag. A key starting with `_` (several in the sample) is a documentation
comment, same convention as `curriculum.json`'s own `_comment` keys - JSON has no native comment
syntax.

The sample demonstrates the flags this session's work added for using the MAP-Elites archive
and PBT-style parallel candidates together (`docs/plans/26`, Phases 3/4b/4c), plus one unrelated
memory-pressure fix found along the way:

- **`student-candidates`** (Phase 3): train N Student candidates per round instead of one, each
  against its own slice of `-parallel-envs`, promoting whichever beats the Teacher by the
  largest margin. `1` (the default) is today's unchanged single-candidate behavior.
- **`seed-candidates-from-archive`** (Phase 4c): with `student-candidates > 1`, seed candidates
  1..N-1 from sampled archive cells instead of always cloning the Teacher - candidate 0 always
  still clones the Teacher regardless, so this only ever adds diversity, never removes the
  baseline. `false` (the default) seeds every candidate from the Teacher.
- **`archive-explore-every-rounds`** (Phase 4b/4c): every Nth round, train one extra round
  against a sampled archive cell; if that winner also beats the real Teacher (a cross-check, no
  extra training), it's promoted into the main lineage and the Teacher it displaced is archived
  in turn. `0` (the default) disables this.
- **`go-mem-limit`**: a soft target for the Go garbage collector (`runtime/debug.SetMemoryLimit`),
  so it reclaims memory before RSS climbs as high as it naturally would between collections -
  worth setting on a host with little RAM headroom above what a run needs (found live
  2026-11-19, after a WSL crash traced to exactly this). GOMEMLIMIT syntax: an integer plus a
  unit (`B`/`KiB`/`MiB`/`GiB`/`TiB`) - no decimals (`2.5GiB` is rejected at startup; use
  `2560MiB`). A `GOMEMLIMIT` environment variable set on the process always overrides this value.

All four default to today's exact pre-`docs/plans/26` behavior (or, for `go-mem-limit`, to the Go
runtime's own unset-limit default), so adding this file's keys (or leaving any of them out) only
ever opts further into these features, never changes anything by surprise. Requires a real
Minecraft server reachable at `rsi-train-mc-agent-config-sample.json`'s `connection`/`rcon`
addresses (adjust those for your own server, same as the combat samples below) -
`checkpoint-dir`/`metrics-addr` point at a scratch
location by default, safe to run without touching any other checkpoint directory on disk.

`rsi-train-mc-agent-config-sample.json` itself has one addition worth calling out:
**`memory.backend: "bbolt"`**. mc-agent's default world-memory backend (`"none"`, used when this
whole `memory` section is omitted) disables world-memory entirely - a caller opts in explicitly
instead of silently getting `"json"`'s cost (below). `"json"` rewrites each agent's entire
accumulated sighting history on every single new sighting - found live 2026-11-19 to dominate
allocation churn with many parallel agents (pprof'd at ~34GB of `json.MarshalIndent`/`bytes.Clone`
over one process's lifetime). `bbolt` avoids that whole-file-rewrite cost and needs no new
dependency. Worth setting for any multi-agent `rsi-train` run; switching backends starts each
agent's sighting cache fresh (no migration from old `memory/*.json` files) - this only affects
mc-agent's own remembered-block-location cache, never the RL policy/checkpoint.

With `"json"` or `"bbolt"`, each agent also runs an ambient scan loop for its whole lifetime
(mc-agent's `agent/memory_scan.go`) that periodically ray-traces its own visible blocks and feeds
them through a dedup cache into the store - without it, the store would only ever fill while
something else (e.g. this trainer's own spectator `/agents/world` worldstream) happened to be
ray-tracing the same agent for an unrelated reason, which for an unattended run can mean never.
`memory.scan_radius`/`memory.scan_interval_seconds` (both optional, default 16 blocks/2s) tune its
cost - deliberately smaller/slower than worldstream's own spectator defaults (radius 24, 1s),
since this runs for every agent continuously rather than one agent while a human watches.

### Inspecting the bbolt world-memory store

`bbolt` (the backend, and the `bbolt` CLI used below - `go install
go.etcd.io/bbolt/cmd/bbolt@latest`) locks its file exclusively for as long as the owning agent
process has it open, so a second process - including the CLI itself - can't even open it
read-only while training is running. Copy the file out first; a plain `cp` doesn't need the lock:

```bash
cp memory/<AgentName>.bbolt /tmp/snapshot.bbolt
```

Values are plain JSON (or plain text for one bucket - see below), fully readable; only the *keys*
are binary-encoded (item name + position, packed for ordered range scans), so list them as hex and
re-feed each one to `get`:

```bash
bbolt keys /tmp/snapshot.bbolt sightings --format hex | while read -r k; do
  bbolt get /tmp/snapshot.bbolt sightings "$k" --parse-format hex
done
```

Each line comes back like `{"ItemOrBlockName":"minecraft:dirt","Position":{"X":2560,"Y":-2,"Z":-78,"Dimension":""},"ObservedAt":"...","Container":null}` -
pipe through `jq` to prettify or filter (e.g. `... | jq 'select(.ItemOrBlockName=="minecraft:iron_ore")'`).

Same pattern for the other buckets, swapping the bucket name:
- `sightings` - loose block sightings, JSON `memorystore.Sighting`.
- `container_sightings` - chest/container slot contents, same JSON shape.
- `reservations` - build-footprint claims, JSON `{"Position":...,"StructureID":...}`.
- `loose_position_index` - the reverse index (position to item name); values here are a **plain
  string**, not JSON.

For just a bucket-size overview instead of a full dump:

```bash
for b in $(bbolt buckets /tmp/snapshot.bbolt); do
  echo "$b: $(bbolt keys /tmp/snapshot.bbolt "$b" | wc -l)"
done
```

# Combat training/competition sample configs

Two-phase flow: **train** (self-play, produces frozen checkpoints) then
**compete** (a tournament bracket plays those checkpoints against each
other, pure inference, no further learning).

## 1. Train (produces checkpoints)

```bash
go run ./cmd/rsi-pvp-train -config docs/examples/pvp-train-sample.json -metrics-addr :9400
```

Requires a running Minecraft server reachable at the address in
`mc-agent-config.json` (see `testing/README.md` for spinning one up, or
point it at any server you already run). Runs until `training.duration`
elapses (10 minutes in the sample - long enough to produce a non-trivial
checkpoint, nowhere near full convergence). Trains one match, two 2-member
teams (red vs blue). Checkpoints land at
`<checkpoint_root>/<match id>/<participant id>.json` - with this sample,
`./checkpoints/arena-1/red1.json`, `./checkpoints/arena-1/red2.json`, etc.

`-metrics-addr` is optional; when set, it also serves a live 3D view of
both teams fighting at `/dashboard` (plus `/metrics`).

## 2. Compete (plays the checkpoints in a bracket)

```bash
go run ./cmd/rsi-pvp-compete -config docs/examples/pvp-compete-sample.json -dashboard-addr :9500
```

`pvp-compete-sample.json`'s two competitors (red and blue, both 2-member
teams - a single pairing, straight to the final) each reference a
checkpoint path under `./checkpoints/arena-1/` - the exact files step 1
produces. If you used a different `checkpoint_root`/match ID, or already
have checkpoints from elsewhere, just point `checkpoint_path` at those
files instead; nothing else needs to change. Add more competitors
(copy the `red`/`blue` block, give it a new `id`) for a larger bracket -
each needs its own checkpoints, e.g. from a second training run with
different team names.

`-dashboard-addr` is optional; when set it serves the live scoreboard at
`/`, bracket status JSON at `/status`, the live 3D agent view at
`/dashboard`, and Prometheus metrics at `/metrics`.

## Notes

- Both configs' `server.world.mc_agent_config` point at the same
  `mc-agent-config.json` - adjust its `connection`/`rcon` fields for your
  own server (address, RCON password, offline-mode name/UUID if not
  using Microsoft auth).
- `arena.containment: "soft_area"` actively teleports anyone who wanders
  past `arena.radius` back to center; `"world_border"` uses vanilla's
  own world border command instead (only sensible for a single match per
  server, since it's not per-match-scoped).
- A flat, decoration-free world is strongly recommended for combat -
  `ConnectManagedParticipant`'s arena-origin resolution has no
  ground-safety check, and a spawn point on top of tree canopy means
  every reset teleports bots right back onto it (found live: this can
  make every game resolve almost instantly via fall damage, not combat).
  If launching your own test server via `itzg/minecraft-server`, set
  `LEVEL_TYPE=FLAT`.
- `pvp-train-sample.json`'s `trainer_config` point at a deliberately tiny
  `crlconfig.Settings` - enough to produce a *valid, loadable* checkpoint
  quickly for trying this out, not a realistic training recipe. A real
  run should use production-scale rollout/batch sizes (see
  `docs/plans/19-combat-pvp-training.md`).
