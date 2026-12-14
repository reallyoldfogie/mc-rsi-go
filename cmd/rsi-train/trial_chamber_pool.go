package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"sync"

	"github.com/reallyoldfogie/mc-agent/agent"
	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

// trialChamberPoolCenters generates size placement centers for
// loadOrDiscoverRealTrialChamberPool, spaced spacing blocks apart along Z
// from base - the same far-Z-placement convention
// configs/trial-coop-example.json already uses for a template region no
// bot's own working area (now or after a future -parallel-envs increase)
// will ever reach. spacing is validated by parseFlags (>=
// 2*realTrialChamberMaxDistanceFromCenter) before this ever runs, so no
// two generated chambers' own jigsaw pieces can overlap.
func trialChamberPoolCenters(base [3]float64, size, spacing int) [][3]float64 {
	centers := make([][3]float64, size)
	for i := 0; i < size; i++ {
		centers[i] = [3]float64{base[0], base[1], base[2] + float64(i*spacing)}
	}
	return centers
}

// loadOrDiscoverRealTrialChamberPool is loadOrDiscoverRealTrialChamber's
// own pool-of-N counterpart: places/discovers (or reuses a verified cache
// entry for) every center in centers, returning one layout per center in
// the same order. cacheFile holds the whole pool as one JSON array; each
// entry is matched back to its own Center (realTrialChamberLayout's own
// doc comment) rather than assumed positional, so a pool-size/base/
// spacing change rediscovers exactly the chambers that no longer match
// instead of reusing a stale entry at the wrong location.
func loadOrDiscoverRealTrialChamberPool(ctx context.Context, rconAddress, rconPassword string, version testenv.MinecraftVersion, centers [][3]float64, cacheFile string, searchRadius, searchStep, minY, maxY int) ([]*realTrialChamberLayout, error) {
	var cached []*realTrialChamberLayout
	if cacheFile != "" {
		if data, err := os.ReadFile(cacheFile); err == nil {
			if jsonErr := json.Unmarshal(data, &cached); jsonErr != nil {
				log.Printf("loadOrDiscoverRealTrialChamberPool: %s did not parse as a layout list (%v) - rediscovering every chamber", cacheFile, jsonErr)
				cached = nil
			}
		}
	}

	rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
	if err != nil {
		return nil, fmt.Errorf("dialing RCON for real trial chamber pool discovery: %w", err)
	}
	defer func() { _ = rcon.Close() }()

	layouts := make([]*realTrialChamberLayout, len(centers))
	for i, center := range centers {
		if cachedLayout := findCachedChamberLayout(cached, center); cachedLayout != nil && verifyRealTrialChamberLayout(ctx, rcon, cachedLayout) {
			log.Printf("loadOrDiscoverRealTrialChamberPool: chamber %d/%d using cached layout: spawner at %v, vault at %v", i+1, len(centers), cachedLayout.SpawnerPos, cachedLayout.VaultPos)
			layouts[i] = cachedLayout
			continue
		}
		layout, err := placeAndDiscoverRealTrialChamber(ctx, rcon, rconAddress, rconPassword, version, center, searchRadius, searchStep, minY, maxY)
		if err != nil {
			return nil, fmt.Errorf("chamber %d/%d: %w", i+1, len(centers), err)
		}
		layouts[i] = layout
	}

	if cacheFile != "" {
		data, err := json.MarshalIndent(layouts, "", "  ")
		if err != nil {
			return nil, fmt.Errorf("marshaling real trial chamber pool layouts for %s: %w", cacheFile, err)
		}
		if err := os.WriteFile(cacheFile, data, 0o644); err != nil {
			log.Printf("loadOrDiscoverRealTrialChamberPool: writing cache to %s: %v (continuing without a cache - next startup will rediscover)", cacheFile, err)
		}
	}
	return layouts, nil
}

// findCachedChamberLayout returns whichever entry of cached has the exact
// Center given, or nil if none does.
func findCachedChamberLayout(cached []*realTrialChamberLayout, center [3]float64) *realTrialChamberLayout {
	for _, l := range cached {
		if l != nil && l.Center == center {
			return l
		}
	}
	return nil
}

// trialChamberPool is the mutex-protected random allocator described in
// docs/plans/28-trial-chamber-readiness.md gap 6's multi-chamber pass:
// every trial_spawner_clear[_ominous]/unlock_vault episode draws a
// currently-unoccupied chamber at random (acquire) and gives it back
// (release) once that episode's Reset moves on to a different task or a
// different chamber - see applyChamberAssignment, this pool's one real
// caller.
type trialChamberPool struct {
	mu       sync.Mutex
	layouts  []*realTrialChamberLayout
	occupied []bool
}

func newTrialChamberPool(layouts []*realTrialChamberLayout) *trialChamberPool {
	return &trialChamberPool{layouts: layouts, occupied: make([]bool, len(layouts))}
}

// acquire picks uniformly at random among this pool's currently
// unoccupied chambers (using rng - normally the caller's own per-bot
// rng, so a seeded run stays reproducible), marks it occupied, and
// returns it. ok is false, with idx/layout left at their zero values,
// if every chamber is already occupied - the caller falls back to no
// chamber for that one episode rather than blocking.
func (p *trialChamberPool) acquire(rng *rand.Rand) (idx int, layout *realTrialChamberLayout, ok bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	var free []int
	for i, occ := range p.occupied {
		if !occ {
			free = append(free, i)
		}
	}
	if len(free) == 0 {
		return 0, nil, false
	}
	idx = free[rng.IntN(len(free))]
	p.occupied[idx] = true
	return idx, p.layouts[idx], true
}

// release frees idx (as returned by a prior acquire) back to the pool.
// idx < 0 (held's own "nothing held" sentinel - see applyChamberAssignment)
// is a no-op, not a panic.
func (p *trialChamberPool) release(idx int) {
	if idx < 0 {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.occupied[idx] = false
}

// trialChamberPoolTaskKinds are the task Kind/Name strings (pkg/curriculum/
// rlenvadapter/adapter.go) applyChamberAssignment draws a pool chamber
// for - every other task kind leaves override untouched.
var trialChamberPoolTaskKinds = map[string]bool{
	"trial_spawner_clear":         true,
	"trial_spawner_clear_ominous": true,
	"unlock_vault":                true,
}

// applyChamberAssignment layers a per-episode real-chamber-pool draw onto
// override for trial_spawner_clear[_ominous]/unlock_vault episodes -
// extracted out of the TaskSelector closure in connectEnvironmentRange so
// it's directly unit-testable (matching this file's own existing pattern:
// extractQuotedField/mobTypeFromSpawnerConfig are standalone and tested
// the same way). *held tracks which pool index this bot currently
// occupies across calls (-1 = none): every call first releases whatever
// the previous episode held, so a chamber is never occupied longer than
// one episode, then acquires a fresh one only if taskName names a
// chamber-using kind. Returns the newly assigned layout (nil if taskName
// doesn't use the pool, or the pool is exhausted) so the caller can also
// update whatever accessor its own Seeder reads.
//
// For trial_spawner_clear[_ominous], overrides CombatTargetMobType to the
// assigned chamber's own discovered MobType - different chambers have
// different vanilla-picked mob types, so the curriculum's own sampled
// value (trialSpawnerClearTask.ToOverride's default) would otherwise be
// wrong for whichever chamber actually gets drawn. unlock_vault points
// ResetOrigin at the chamber's own vault approach tile (vaultApproachPos
// - one block off VaultPos itself, which is solid) instead of
// SpawnerPos; it has no mob type to override. Also sets SkipAreaReset
// (mc-agent v0.0.145+) on
// every actual assignment, so a run that also sets -clone-area-from
// (for mine_buried/chain_mine, say) never clones/clears that template
// onto the real chamber's own position for this one episode - see that
// field's own doc comment (rlenv/task.go). This is what makes trial-
// chamber tasks safe to mix into the same curriculum as clone-area-from
// tasks at all; -trial-chamber-real-pool-size and -clone-area-from are
// no longer mutually exclusive at the flag level because of it.
//
// On pool exhaustion (every chamber already occupied by other bots),
// leaves override.ResetOrigin nil - the bot falls back to its own normal
// ResetOrigin for that one episode rather than blocking - and logs it so
// an operator can size the pool up (see -trial-chamber-real-pool-size's
// own help text).
// vaultApproachPos returns the walkable tile one block off vaultPos in
// facing's own direction, instead of vaultPos itself - a real vault's
// own block coordinate is solid (confirmed live via RCON on two
// different real chambers: the vault block itself never matched
// #minecraft:air, while the one block toward its discovered facing did,
// with clear air above it too and solid floor below - the vault's own
// "front" approach tile). Teleporting straight onto vaultPos instead
// suffocates the bot immediately ("death.attack.inWall") before the
// episode ever gets a chance to use the vault - this is what caused
// unlock_vault's climbing failure rate, confirmed by 10 of the last 11
// death events in a live run landing in the same second as an
// unlock_vault task-start marker for that same bot. facing is one of
// realTrialChamberVaultFacings ("north"/"south"/"east"/"west" -
// Minecraft's own HorizontalDirectionalBlock convention: north is -Z,
// south is +Z, east is +X, west is -X); an unrecognized value leaves
// vaultPos unchanged rather than guessing, since discoverVaultFacing
// only ever returns one of those four.
func vaultApproachPos(vaultPos [3]float64, facing string) [3]float64 {
	approach := vaultPos
	switch facing {
	case "north":
		approach[2]--
	case "south":
		approach[2]++
	case "east":
		approach[0]++
	case "west":
		approach[0]--
	}
	return approach
}

func applyChamberAssignment(override *rlenv.TaskOverride, taskName string, pool *trialChamberPool, rng *rand.Rand, held *int) *realTrialChamberLayout {
	if pool == nil {
		return nil
	}
	if *held >= 0 {
		pool.release(*held)
		*held = -1
	}
	if !trialChamberPoolTaskKinds[taskName] {
		return nil
	}
	idx, layout, ok := pool.acquire(rng)
	if !ok {
		log.Printf("applyChamberAssignment: real trial chamber pool exhausted (every chamber already occupied) - this %s episode falls back to its own normal ResetOrigin; consider raising -trial-chamber-real-pool-size", taskName)
		return nil
	}
	*held = idx
	// SkipAreaReset (mc-agent v0.0.145+) stops this episode's
	// cloneArea/clearArea from running at all - without it, a run that
	// also sets -clone-area-from (mine_buried/chain_mine's own ore
	// template) would paste that template straight onto this real
	// chamber's own geometry every time a chamber-using episode is
	// drawn. Only set on an actual assignment (not on pool exhaustion
	// above, which falls back to this episode's normal ResetOrigin and
	// must clone/clear exactly like any other non-chamber episode).
	override.SkipAreaReset = true
	// SkipResetJitter (mc-agent v0.0.146+) stops -auto-reset-origin's own
	// default ±2-block Jitter from perturbing this episode's ResetOrigin
	// after it's set below. Both branches point at a single walkable
	// tile surrounded by solid terrain on every other side (the vault's
	// approach tile, or the spawner's own room) - that jitter is meant
	// for a generic open working area and has no tolerance here at all;
	// confirmed live, 2026-12-14: it was still causing "suffocated in a
	// wall" deaths on both unlock_vault and trial_spawner_clear[_ominous]
	// resets even after vaultApproachPos fixed the approach tile itself.
	override.SkipResetJitter = true
	if taskName == "unlock_vault" {
		origin := vaultApproachPos(layout.VaultPos, layout.VaultFacing)
		override.ResetOrigin = &origin
	} else {
		origin := layout.SpawnerPos
		override.ResetOrigin = &origin
		override.CombatTargetMobType = layout.MobType
	}
	return layout
}

// realTrialChamberPoolSeeder returns an rlenv.EpisodeSeeder that resets
// the real trial_spawner and vault of whichever chamber (if any)
// applyChamberAssignment most recently assigned this bot - read via
// activeLayout, the same mutex-guarded-accessor pattern
// connectEnvironmentRange already uses for taskForEpisode/goalForEpisode
// - then delegates to fallback (craftIngredientSeeder, in every real
// caller) for everything else - mine/craft ingredient-giving, and
// whatever Environment.Reset's own internal seeding already does
// unconditionally whenever Config.Seeder is non-nil (combat-mob
// tracking, vault-key giving, trial-omen seeding - see
// craftIngredientSeeder's own doc comment). When activeLayout returns
// nil (this episode's task didn't draw a chamber), the chamber-reset
// step is skipped entirely and this delegates straight to fallback,
// identical to a bot that never had this feature enabled at all. Dials
// its own RCON connection per call rather than sharing one across calls:
// N environments' Reset calls run concurrently (see
// connectEnvironmentRange's own doc comment), and an RCON connection
// isn't documented as safe for concurrent use.
//
// Best effort, matching cloneArea's own precedent (rlenv/environment.go,
// mc-agent): a reset failure is logged, never fails the episode - a
// transient RCON hiccup shouldn't abort a long training run, and the
// worst case (a dirty spawner/vault/leftover mob) just makes one episode
// harder, not wrong.
func realTrialChamberPoolSeeder(rconAddress, rconPassword string, version testenv.MinecraftVersion, activeLayout func() *realTrialChamberLayout, fallback rlenv.EpisodeSeeder) rlenv.EpisodeSeeder {
	return func(ctx context.Context, seedAgent rlenv.SeedAgent, cfg rlenv.Config) error {
		if layout := activeLayout(); layout != nil {
			rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
			if err != nil {
				log.Printf("realTrialChamberPoolSeeder: dialing RCON: %v (leaving the assigned chamber's trial_spawner/vault state from the previous occupant as-is)", err)
			} else {
				if err := resetRealTrialChamberBlocks(ctx, rcon, layout); err != nil {
					log.Printf("realTrialChamberPoolSeeder: %v", err)
				}
				if err := resetRealTrialChamberVault(ctx, rcon, layout); err != nil {
					log.Printf("realTrialChamberPoolSeeder: %v", err)
				}
				_ = rcon.Close()
			}
		}
		if fallback != nil {
			return fallback(ctx, seedAgent, cfg)
		}
		return nil
	}
}
