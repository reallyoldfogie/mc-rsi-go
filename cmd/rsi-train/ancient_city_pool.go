package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"strings"
	"sync"

	"github.com/reallyoldfogie/mc-agent/agent"
	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

// ancientCityPoolCenters mirrors trialChamberPoolCenters exactly - size
// placement centers spaced spacing blocks apart along Z from base, the
// same far-Z-placement convention, validated by parseFlags the same way
// (>= 2*ancientCityMaxDistanceFromCenter) before this ever runs.
func ancientCityPoolCenters(base [3]float64, size, spacing int) [][3]float64 {
	centers := make([][3]float64, size)
	for i := 0; i < size; i++ {
		centers[i] = [3]float64{base[0], base[1], base[2] + float64(i*spacing)}
	}
	return centers
}

// loadOrDiscoverAncientCityPool mirrors
// loadOrDiscoverRealTrialChamberPool exactly, one layer down
// (ancientCityLayout instead of realTrialChamberLayout) - places/
// discovers (or reuses a verified cache entry for) every center in
// centers, returning one layout per center in the same order.
func loadOrDiscoverAncientCityPool(ctx context.Context, rconAddress, rconPassword string, version testenv.MinecraftVersion, centers [][3]float64, cacheFile string, searchRadius, searchStep, searchYStep, minY, maxY int) ([]*ancientCityLayout, error) {
	var cached []*ancientCityLayout
	if cacheFile != "" {
		if data, err := os.ReadFile(cacheFile); err == nil {
			if jsonErr := json.Unmarshal(data, &cached); jsonErr != nil {
				log.Printf("loadOrDiscoverAncientCityPool: %s did not parse as a layout list (%v) - rediscovering every chamber", cacheFile, jsonErr)
				cached = nil
			}
		}
	}

	rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
	if err != nil {
		return nil, fmt.Errorf("dialing RCON for ancient city pool discovery: %w", err)
	}
	defer func() { _ = rcon.Close() }()

	layouts := make([]*ancientCityLayout, len(centers))
	for i, center := range centers {
		if cachedLayout := findCachedAncientCityLayout(cached, center); cachedLayout != nil && verifyAncientCityLayout(ctx, rcon, cachedLayout) {
			log.Printf("loadOrDiscoverAncientCityPool: chamber %d/%d using cached layout: anchor at %v", i+1, len(centers), cachedLayout.AnchorPos)
			layouts[i] = cachedLayout
			continue
		}
		layout, err := placeAndDiscoverAncientCity(ctx, rcon, rconAddress, rconPassword, version, center, searchRadius, searchStep, searchYStep, minY, maxY)
		if err != nil {
			return nil, fmt.Errorf("chamber %d/%d: %w", i+1, len(centers), err)
		}
		layouts[i] = layout
	}

	if cacheFile != "" {
		data, err := json.MarshalIndent(layouts, "", "  ")
		if err != nil {
			return nil, fmt.Errorf("marshaling ancient city pool layouts for %s: %w", cacheFile, err)
		}
		if err := os.WriteFile(cacheFile, data, 0o644); err != nil {
			log.Printf("loadOrDiscoverAncientCityPool: writing cache to %s: %v (continuing without a cache - next startup will rediscover)", cacheFile, err)
		}
	}
	return layouts, nil
}

// findCachedAncientCityLayout mirrors findCachedChamberLayout exactly.
func findCachedAncientCityLayout(cached []*ancientCityLayout, center [3]float64) *ancientCityLayout {
	for _, l := range cached {
		if l != nil && l.Center == center {
			return l
		}
	}
	return nil
}

// ancientCityPool mirrors trialChamberPool exactly - a mutex-protected
// random allocator: every warden-avoid episode draws a currently-
// unoccupied chamber at random (acquire) and gives it back (release)
// once that episode's Reset moves on to a different task or chamber.
type ancientCityPool struct {
	mu       sync.Mutex
	layouts  []*ancientCityLayout
	occupied []bool
}

func newAncientCityPool(layouts []*ancientCityLayout) *ancientCityPool {
	return &ancientCityPool{layouts: layouts, occupied: make([]bool, len(layouts))}
}

// acquire mirrors trialChamberPool.acquire exactly.
func (p *ancientCityPool) acquire(rng *rand.Rand) (idx int, layout *ancientCityLayout, ok bool) {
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

// release mirrors trialChamberPool.release exactly.
func (p *ancientCityPool) release(idx int) {
	if idx < 0 {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.occupied[idx] = false
}

// isWardenAvoidMobType normalizes mobType the same way mc-agent's own
// isWardenMobType does (rlenv/avoid_profiles.go: trim a leading
// "minecraft:", case-insensitive) so this matches whatever casing/prefix
// convention a curriculum config's avoid_mob_types entry happens to use,
// not just one exact spelling.
func isWardenAvoidMobType(mobType string) bool {
	normalized := strings.ToLower(strings.TrimPrefix(strings.ToLower(mobType), "minecraft:"))
	return normalized == "warden"
}

// applyAncientCityAssignment is applyChamberAssignment's own shape
// (trial_chamber_pool.go) for the Ancient City pool: layers a per-
// episode real-structure draw onto override for "avoid" episodes whose
// drawn mob type is the Warden - every other task (including every other
// avoid mob type) leaves override untouched. *held tracks which pool
// index this bot currently occupies across calls (-1 = none), released
// at the start of every call before a fresh draw, same as
// applyChamberAssignment.
//
// Only ResetOrigin (plus SkipAreaReset/SkipResetJitter, same reasoning
// as applyChamberAssignment's own doc comment) is set here - there is no
// mob type to override the way trial_spawner_clear's CombatTargetMobType
// needs: AvoidTargetMobType is already "warden" by construction (that's
// the gate this function itself checks), set by avoidTask.ToOverride()
// before this is ever called.
func applyAncientCityAssignment(override *rlenv.TaskOverride, taskName string, pool *ancientCityPool, rng *rand.Rand, held *int) *ancientCityLayout {
	if pool == nil {
		return nil
	}
	if *held >= 0 {
		pool.release(*held)
		*held = -1
	}
	if taskName != "avoid" || !isWardenAvoidMobType(override.AvoidTargetMobType) {
		return nil
	}
	idx, layout, ok := pool.acquire(rng)
	if !ok {
		log.Printf("applyAncientCityAssignment: ancient city pool exhausted (every chamber already occupied) - this avoid-warden episode falls back to its own normal ResetOrigin; consider raising -ancient-city-pool-size")
		return nil
	}
	*held = idx
	// Same reasoning as applyChamberAssignment's own SkipAreaReset/
	// SkipResetJitter comment: only set on an actual assignment, and the
	// anchor tile (directly above the discovered shrieker) has no
	// tolerance for a generic open-working-area jitter.
	override.SkipAreaReset = true
	override.SkipResetJitter = true
	origin := ancientCityResetOrigin(layout)
	override.ResetOrigin = &origin
	return layout
}

// ancientCityPoolSeeder mirrors realTrialChamberPoolSeeder exactly -
// resets the sculk_shrieker of whichever chamber (if any)
// applyAncientCityAssignment most recently assigned this bot, read via
// activeLayout, then delegates to fallback for everything else (which,
// in every real caller, is itself whatever trial-chamber-pool wrapping
// (if any) already wraps craftIngredientSeeder - see
// connectEnvironmentRange's own Seeder-chaining comment). Best effort,
// same as realTrialChamberPoolSeeder: a reset failure is logged, never
// fails the episode.
func ancientCityPoolSeeder(rconAddress, rconPassword string, version testenv.MinecraftVersion, activeLayout func() *ancientCityLayout, fallback rlenv.EpisodeSeeder) rlenv.EpisodeSeeder {
	return func(ctx context.Context, seedAgent rlenv.SeedAgent, cfg rlenv.Config) error {
		if layout := activeLayout(); layout != nil {
			rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
			if err != nil {
				log.Printf("ancientCityPoolSeeder: dialing RCON: %v (leaving the assigned chamber's sculk_shrieker state from the previous occupant as-is)", err)
			} else {
				if err := resetAncientCityBlocks(ctx, rcon, layout); err != nil {
					log.Printf("ancientCityPoolSeeder: %v", err)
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
