package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/curriculum"
)

// This file replaces trial_chamber_seed.go's hand-authored functional
// blocks with a real, vanilla-generated Trial Chamber - docs/plans/
// 28-trial-chamber-readiness.md (local to mc-rsi-trainer, untracked) gap
// 6's open "real geometry" item, confirmed live by
// testing/place_trial_chambers_live_test.go (TestPlaceVanillaTrialChambersStructureLive).
// "/place structure minecraft:trial_chambers <pos>" (PlaceCommand.java,
// source-confirmed) runs the identical code path vanilla's own chunk
// generator uses for natural world generation - real rooms, corridors,
// copper/tuff architecture, a real trial_spawner wired into a real room
// with vanilla's own randomly-chosen mob-type config. Nothing is
// extracted or committed - the server generates it live, at runtime,
// from its own bundled code.
//
// Generated ONCE per trainer process (not per episode, per the user's
// own direction - a fresh ~256-chunk generation every Reset would
// dwarf every other per-episode cost by orders of magnitude): every
// episode instead resets just the discovered trial_spawner block's own
// blockstate+NBT back to pristine in place, plus kills any mobs/items
// left over from the previous episode nearby - the same "restore to a
// known-good state" goal cloneArea serves for the ore template, done
// without ever moving a single block, since the real structure's own
// geometry never needs healing (nothing mines or breaks it - only the
// spawner's own internal state changes during an episode).
//
// Deliberately covers only trial_spawner_clear[_ominous] (gap 1/5), not
// unlock_vault (gap 3): Config.ResetOrigin (where the bot teleports back
// to every Reset, and where TrialSpawnerSearchRadius/UnlockVaultSearchRadius
// both search FROM via agent.FindVisibleBlock - a real line-of-sight
// check, not a blind distance one) is one fixed Config-level value, not
// overridable per task kind the way TaskOverride's own fields are. A
// real Trial Chamber's spawner and reward vault are almost always in
// different rooms, often without mutual line of sight - unlike the old
// hand-placed blocks, deliberately set 12 blocks apart in open air
// specifically so one shared ResetOrigin could see both. Pointing
// ResetOrigin at the real spawner (what trial_spawner_clear needs) gives
// no such guarantee for the vault. Not resolved here - the existing
// hand-placed-blocks path (trial_chamber_seed.go) remains the only way
// to train unlock_vault, real-structure or not.

// realTrialChamberLayout is what discoverRealTrialChamberSpawner finds
// and loadOrDiscoverRealTrialChamber caches to disk: enough to both
// locate the real, already-generated trial_spawner again (SpawnerPos)
// and reset it to the exact same configuration vanilla itself gave it
// (MobType/NormalConfig/OminousConfig) - read off the real block, never
// guessed or hand-authored, so this works for whichever mob type
// vanilla's own pool-alias randomization happened to pick, not just
// trial_chamber_seed.go's hardcoded "zombie".
type realTrialChamberLayout struct {
	SpawnerPos    [3]float64 `json:"spawner_pos"`
	MobType       string     `json:"mob_type"`
	NormalConfig  string     `json:"normal_config"`
	OminousConfig string     `json:"ominous_config"`
}

// realTrialChamberMaxDistanceFromCenter is
// data/minecraft/worldgen/structure/trial_chambers.json's own
// max_distance_from_center (extracted from the 1.21.11 server jar,
// source-confirmed) - how far from the given placement position a real
// Trial Chamber's own pieces can land. Both the forceload box below and
// discoverRealTrialChamberSpawner's own default search radius are sized
// from this real number, not a guess.
const realTrialChamberMaxDistanceFromCenter = 116

// realTrialChamberForceloadMargin is ForceLoadCommand.java's own
// MAX_CHUNKS=256 cap, expressed as a half-width (in blocks) that still
// fits one single "forceload add" call. 128 (an exact multiple of 16)
// looks like it should give 16 chunks per side, but a center±128 box
// lands its own edges exactly ON a chunk boundary on both sides,
// inclusive chunk-counting then spans 17 chunks (289 total) rather than
// 16 - found live, 2026-12-11 (TestRealTrialChamberPlaceDiscoverResetLive
// failing with "maximum 256, but specified 289"). 120 keeps both edges
// mid-chunk, landing on exactly 16 chunks (256) - confirmed live,
// TestPlaceVanillaTrialChambersStructureLive - and is still comfortably
// past realTrialChamberMaxDistanceFromCenter (116).
const realTrialChamberForceloadMargin = 120

// defaultTrialChamberRealSearchRadius/Step/MinY/MaxY are
// -trial-chamber-real-search-radius/-step/-min-y/-max-y's own defaults
// - see those flags' own help text in main.go for the reasoning
// (max_distance_from_center plus margin; real room size vs. RCON round-
// trip cost; trial_chambers.json's own start_height).
//
// MinY/MaxY are wider than trial_chambers.json's own start_height
// (-40..-20 absolute) might suggest: that range is only where the
// structure's own *start* piece lands - jigsaw expansion from there can
// reach well above or below it (bounded by max_distance_from_center,
// which trial_chambers.json doesn't document as XZ-only), and a first
// live attempt at the original, narrower -48..-16 range
// (TestRealTrialChamberPlaceDiscoverResetLive, 2026-12-11) found nothing
// in 6125 scanned cells. -64 is this flat world's own bedrock floor;
// RCON round trips turned out to be cheap enough locally (~0.3ms each,
// the same run's own log) that both a wider Y range and a finer step
// stayed a sub-minute one-time cost even after widening.
const (
	defaultTrialChamberRealSearchRadius = 140
	defaultTrialChamberRealSearchStep   = 4
	defaultTrialChamberRealMinY         = -64
	defaultTrialChamberRealMaxY         = 16
)

// placeRealTrialChamberOnce forceloads the area around center and places
// a real minecraft:trial_chambers structure there via RCON - the exact
// mechanism testing/place_trial_chambers_live_test.go
// (TestPlaceVanillaTrialChambersStructureLive) already proved live.
// Duplicated here rather than imported: that test lives in a _test.go
// file, which Go's own tooling never allows a non-test package (this
// one) to import.
func placeRealTrialChamberOnce(ctx context.Context, rconAddress, rconPassword string, version testenv.MinecraftVersion, center [3]float64) error {
	rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
	if err != nil {
		return fmt.Errorf("dialing RCON to place real trial chamber: %w", err)
	}
	defer func() { _ = rcon.Close() }()

	cx, cz := int(math.Floor(center[0])), int(math.Floor(center[2]))
	m := realTrialChamberForceloadMargin
	forceloadResp, err := rcon.Exec(ctx, fmt.Sprintf("forceload add %d %d %d %d", cx-m, cz-m, cx+m, cz+m))
	if err != nil {
		return fmt.Errorf("forceload add around real trial chamber center: %w", err)
	}
	log.Printf("placeRealTrialChamberOnce: forceload add -> %q", forceloadResp)
	if strings.Contains(forceloadResp, "Too many chunks") {
		return fmt.Errorf("placeRealTrialChamberOnce: forceload box exceeded the 256-chunk limit: %q", forceloadResp)
	}

	placeCmd := fmt.Sprintf("place structure minecraft:trial_chambers %d %d %d", cx, int(math.Floor(center[1])), cz)
	deadline := time.Now().Add(5 * time.Minute)
	var placeResp string
	for {
		placeResp, err = rcon.Exec(ctx, placeCmd)
		if err != nil {
			return fmt.Errorf("place structure minecraft:trial_chambers: %w", err)
		}
		if !strings.Contains(placeResp, "not loaded") {
			break
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("placeRealTrialChamberOnce: chunks around (%d, %d) never finished loading/generating; last response: %q", cx, cz, placeResp)
		}
		log.Printf("placeRealTrialChamberOnce: place structure -> %q (chunks still loading, retrying)", placeResp)
		time.Sleep(5 * time.Second)
	}
	log.Printf("placeRealTrialChamberOnce: place structure -> %q", placeResp)
	if strings.Contains(placeResp, "Failed to place structure") {
		return fmt.Errorf("placeRealTrialChamberOnce: vanilla reported no structure pieces generated: %q", placeResp)
	}
	if !strings.Contains(placeResp, "Generated structure") {
		return fmt.Errorf("placeRealTrialChamberOnce: unexpected RCON response, neither success nor documented failure: %q", placeResp)
	}
	return nil
}

// extractQuotedField finds `name: "value"` inside an RCON "data get
// block" SNBT-ish response (the same shape every live test in this repo
// already parses, e.g. `{..., normal_config: "minecraft:trial_chamber/
// melee/zombie/normal", ...}`) and returns value.
func extractQuotedField(resp, name string) (string, bool) {
	marker := name + `: "`
	i := strings.Index(resp, marker)
	if i < 0 {
		return "", false
	}
	rest := resp[i+len(marker):]
	j := strings.Index(rest, `"`)
	if j < 0 {
		return "", false
	}
	return rest[:j], true
}

// mobTypeFromSpawnerConfig extracts the mob-type segment from a real
// trial_spawner's own normal_config value (e.g.
// "minecraft:trial_chamber/melee/zombie/normal" -> "minecraft:zombie",
// "minecraft:trial_chamber/small_melee/cave_spider/normal" ->
// "minecraft:cave_spider") - the second-to-last "/"-separated segment,
// regardless of which of vanilla's own category directories
// (melee/small_melee/ranged) the real, randomly-chosen spawner piece
// came from. Returns ("", false) if normalConfig doesn't have the
// expected shape.
func mobTypeFromSpawnerConfig(normalConfig string) (string, bool) {
	parts := strings.Split(normalConfig, "/")
	if len(parts) < 2 {
		return "", false
	}
	mob := parts[len(parts)-2]
	if mob == "" {
		return "", false
	}
	return "minecraft:" + mob, true
}

// notABlockEntityResponse is vanilla's own RCON text for "data get
// block" at a position holding an ordinary block (stone, air, a plain
// wall) rather than a block entity - confirmed live, 2026-12-11: every
// probe outside the real structure's own footprint returns exactly this
// (not some per-block-type compound), so it's the cheap, reliable "is
// there anything built here at all" signal probeBlockEntityAt's two
// callers both lean on.
const notABlockEntityResponse = "The target block is not a block entity"

// probeBlockEntityAt issues one "data get block" RCON round trip and
// classifies it: isSpawner (and the fields spawnerHit below needs) if
// it's the real trial_spawner being searched for, isBlockEntity if it's
// any *other* real block entity (a landmark worth a closer look -
// decorated pots, hoppers, dispensers and the like are common
// throughout trial_chambers' own corridor/room pieces, confirmed live),
// or neither if it's ordinary terrain.
func probeBlockEntityAt(ctx context.Context, rcon testenv.RCONHelper, x, y, z int) (resp string, isSpawner, isBlockEntity bool, err error) {
	resp, err = rcon.Exec(ctx, fmt.Sprintf("data get block %d %d %d", x, y, z))
	if err != nil {
		return "", false, false, fmt.Errorf("data get block (%d,%d,%d): %w", x, y, z, err)
	}
	if strings.Contains(resp, notABlockEntityResponse) || resp == "" {
		return resp, false, false, nil
	}
	return resp, strings.Contains(resp, `id: "minecraft:trial_spawner"`), true, nil
}

// spawnerFromBlockEntityResponse turns a confirmed trial_spawner "data
// get block" response into a realTrialChamberLayout - reads the mob
// type and both wave configs straight off the real block rather than
// reconstructing them (see this file's own top-of-file doc comment for
// why: vanilla's own pool-alias randomization picked this spawner's mob
// type, not trial_chamber_seed.go's hardcoded table).
func spawnerFromBlockEntityResponse(resp string, x, y, z int) (*realTrialChamberLayout, error) {
	normalConfig, ok := extractQuotedField(resp, "normal_config")
	if !ok {
		return nil, fmt.Errorf("found trial_spawner at (%d,%d,%d) but could not parse normal_config from %q", x, y, z, resp)
	}
	ominousConfig, _ := extractQuotedField(resp, "ominous_config")
	mobType, ok := mobTypeFromSpawnerConfig(normalConfig)
	if !ok {
		return nil, fmt.Errorf("found trial_spawner at (%d,%d,%d) but could not derive a mob type from normal_config %q", x, y, z, normalConfig)
	}
	return &realTrialChamberLayout{
		SpawnerPos:    [3]float64{float64(x), float64(y), float64(z)},
		MobType:       mobType,
		NormalConfig:  normalConfig,
		OminousConfig: ominousConfig,
	}, nil
}

// realTrialChamberFineStep/Radius are discoverRealTrialChamberSpawner's
// own second-pass parameters (not exposed as flags - the coarse pass's
// radius/step/minY/maxY are the only knobs an operator needs): once the
// coarse pass finds ANY real block entity (a landmark - a corridor's
// decorated pot, a dispenser, a hopper), a block-by-block fine pass
// around it is cheap (one real room/corridor's own neighborhood, not
// the whole structure) and far more likely to actually land on a
// trial_spawner than hoping the coarse grid itself did.
const (
	realTrialChamberFineStep   = 1
	realTrialChamberFineRadius = 20
)

// discoverRealTrialChamberSpawner finds the real minecraft:trial_spawner
// "/place structure" generated inside the chamber around center - there
// is no RCON primitive to ask "find the nearest block of type X"
// directly (/locate structure only resolves structure-set placement
// candidates, not individual block entities inside an already-generated
// one, and /fill's own replace-counting would destroy the very block
// being searched for), so this does the straightforward, read-only
// alternative in two passes:
//
//  1. A coarse grid (radius/step/minY/maxY) over the whole volume,
//     stopping immediately on a direct trial_spawner hit.
//  2. Whenever the coarse pass finds any *other* real block entity (a
//     landmark - see realTrialChamberFineStep/Radius's own doc comment),
//     a tight, block-by-block pass around it.
//
// A pure single-pass coarse scan (step 8, the whole -64..16 Y range)
// was tried first and came up empty live, 2026-12-11
// (TestRealTrialChamberPlaceDiscoverResetLive) despite coarse hits on a
// real decorated_pot and hopper nearby in the very same run - the
// structure was there, the spawner itself just never landed on a grid
// point. This two-pass design is the fix: a trial_spawner is a tiny
// target to hit blindly from far away, but trivial to find once a
// landmark has already narrowed the search to one real room's
// neighborhood.
func discoverRealTrialChamberSpawner(ctx context.Context, rcon testenv.RCONHelper, center [3]float64, radius, step, minY, maxY int) (*realTrialChamberLayout, error) {
	cx, cz := int(math.Floor(center[0])), int(math.Floor(center[2]))
	var checked int
	// visited dedupes fine passes: a corridor's own several landmarks
	// (a pot every few blocks) would otherwise each trigger a redundant
	// fine scan of overlapping ground.
	var visited [][3]int
	alreadyVisited := func(x, y, z int) bool {
		for _, v := range visited {
			dx, dy, dz := v[0]-x, v[1]-y, v[2]-z
			if dx*dx+dy*dy+dz*dz <= realTrialChamberFineRadius*realTrialChamberFineRadius {
				return true
			}
		}
		return false
	}

	for y := minY; y <= maxY; y += step {
		for x := cx - radius; x <= cx+radius; x += step {
			for z := cz - radius; z <= cz+radius; z += step {
				if ctx.Err() != nil {
					return nil, ctx.Err()
				}
				resp, isSpawner, isBlockEntity, err := probeBlockEntityAt(ctx, rcon, x, y, z)
				if err != nil {
					return nil, fmt.Errorf("discoverRealTrialChamberSpawner (coarse): %w", err)
				}
				checked++
				if isSpawner {
					layout, err := spawnerFromBlockEntityResponse(resp, x, y, z)
					if err != nil {
						return nil, fmt.Errorf("discoverRealTrialChamberSpawner (coarse): %w", err)
					}
					log.Printf("discoverRealTrialChamberSpawner: found real minecraft:trial_spawner at (%d,%d,%d) mobType=%s after checking %d cells (coarse pass)", x, y, z, layout.MobType, checked)
					return layout, nil
				}
				if !isBlockEntity || alreadyVisited(x, y, z) {
					continue
				}
				visited = append(visited, [3]int{x, y, z})
				log.Printf("discoverRealTrialChamberSpawner: coarse landmark at (%d,%d,%d) (%q) - running a fine pass nearby", x, y, z, resp)
				layout, fineChecked, err := fineScanForSpawner(ctx, rcon, x, y, z)
				checked += fineChecked
				if err != nil {
					return nil, fmt.Errorf("discoverRealTrialChamberSpawner (fine, around landmark %d,%d,%d): %w", x, y, z, err)
				}
				if layout != nil {
					log.Printf("discoverRealTrialChamberSpawner: found real minecraft:trial_spawner at %v mobType=%s after checking %d cells total (fine pass around landmark %d,%d,%d)", layout.SpawnerPos, layout.MobType, checked, x, y, z)
					return layout, nil
				}
			}
		}
	}
	return nil, fmt.Errorf("discoverRealTrialChamberSpawner: no minecraft:trial_spawner found in %d cells (coarse+fine) around (%d,?,%d) (radius %d, step %d, y %d..%d, %d landmark(s) fine-scanned) - see this function's own doc comment", checked, cx, cz, radius, step, minY, maxY, len(visited))
}

// fineScanForSpawner does discoverRealTrialChamberSpawner's own
// block-by-block second pass around one coarse landmark, in a cube of
// side 2*realTrialChamberFineRadius+1 centered on it.
func fineScanForSpawner(ctx context.Context, rcon testenv.RCONHelper, lx, ly, lz int) (*realTrialChamberLayout, int, error) {
	r := realTrialChamberFineRadius
	var checked int
	for y := ly - r; y <= ly+r; y += realTrialChamberFineStep {
		for x := lx - r; x <= lx+r; x += realTrialChamberFineStep {
			for z := lz - r; z <= lz+r; z += realTrialChamberFineStep {
				if ctx.Err() != nil {
					return nil, checked, ctx.Err()
				}
				resp, isSpawner, _, err := probeBlockEntityAt(ctx, rcon, x, y, z)
				if err != nil {
					return nil, checked, err
				}
				checked++
				if !isSpawner {
					continue
				}
				layout, err := spawnerFromBlockEntityResponse(resp, x, y, z)
				if err != nil {
					return nil, checked, err
				}
				return layout, checked, nil
			}
		}
	}
	return nil, checked, nil
}

// verifyRealTrialChamberLayout re-checks a cached layout's SpawnerPos
// still holds a real minecraft:trial_spawner before trusting it -
// guards against a stale cache left over from a world that was wiped or
// regenerated since the cache file was written.
func verifyRealTrialChamberLayout(ctx context.Context, rcon testenv.RCONHelper, layout *realTrialChamberLayout) bool {
	x, y, z := int(layout.SpawnerPos[0]), int(layout.SpawnerPos[1]), int(layout.SpawnerPos[2])
	resp, err := rcon.Exec(ctx, fmt.Sprintf("data get block %d %d %d", x, y, z))
	if err != nil {
		log.Printf("verifyRealTrialChamberLayout: data get block (%d,%d,%d): %v (treating cache as stale)", x, y, z, err)
		return false
	}
	return strings.Contains(resp, `id: "minecraft:trial_spawner"`)
}

// loadOrDiscoverRealTrialChamber is the trainer-startup entry point: if
// cacheFile already holds a layout whose spawner still checks out live,
// use it (skipping both the ~256-chunk generation and the discovery
// scan entirely - the whole point of generating once, not every
// episode, extended to not even every trainer *restart* against an
// already-set-up persistent world). Otherwise places a fresh real
// chamber and discovers it, writing the result to cacheFile (if set) for
// next time. cacheFile == "" disables caching (always rediscovers) -
// fine for a short-lived test, costly for a real training run restarted
// often (see docs/plans/28-trial-chamber-readiness.md's own "Use
// restart-at-epoch-boundary endpoint" workflow note).
func loadOrDiscoverRealTrialChamber(ctx context.Context, rconAddress, rconPassword string, version testenv.MinecraftVersion, center [3]float64, cacheFile string, searchRadius, searchStep, minY, maxY int) (*realTrialChamberLayout, error) {
	rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
	if err != nil {
		return nil, fmt.Errorf("dialing RCON for real trial chamber discovery: %w", err)
	}
	defer func() { _ = rcon.Close() }()

	if cacheFile != "" {
		if data, err := os.ReadFile(cacheFile); err == nil {
			var cached realTrialChamberLayout
			if jsonErr := json.Unmarshal(data, &cached); jsonErr != nil {
				log.Printf("loadOrDiscoverRealTrialChamber: %s did not parse as a layout (%v) - rediscovering", cacheFile, jsonErr)
			} else if verifyRealTrialChamberLayout(ctx, rcon, &cached) {
				log.Printf("loadOrDiscoverRealTrialChamber: using cached layout from %s: spawner at %v, mobType=%s", cacheFile, cached.SpawnerPos, cached.MobType)
				return &cached, nil
			} else {
				log.Printf("loadOrDiscoverRealTrialChamber: cached layout in %s no longer resolves to a real trial_spawner - rediscovering", cacheFile)
			}
		}
	}

	if err := placeRealTrialChamberOnce(ctx, rconAddress, rconPassword, version, center); err != nil {
		return nil, err
	}
	layout, err := discoverRealTrialChamberSpawner(ctx, rcon, center, searchRadius, searchStep, minY, maxY)
	if err != nil {
		return nil, err
	}

	if cacheFile != "" {
		data, err := json.MarshalIndent(layout, "", "  ")
		if err != nil {
			return nil, fmt.Errorf("marshaling real trial chamber layout for %s: %w", cacheFile, err)
		}
		if err := os.WriteFile(cacheFile, data, 0o644); err != nil {
			log.Printf("loadOrDiscoverRealTrialChamber: writing cache to %s: %v (continuing without a cache - next startup will rediscover)", cacheFile, err)
		}
	}
	return layout, nil
}

// realTrialChamberCleanupRadius is how far from the spawner
// resetRealTrialChamberBlocks clears non-player entities before each
// episode - generous enough to cover a real room (reported 19-29 blocks
// per side) without reaching into a neighboring one.
const realTrialChamberCleanupRadius = 24

// resetRealTrialChamberBlocks restores layout's real trial_spawner to
// its pristine blockstate+NBT (ominous=false,
// trial_spawner_state=waiting_for_players, and the exact normal_config/
// ominous_config vanilla itself gave it at generation time - read off
// the real block by discoverRealTrialChamberSpawner, not reconstructed
// from a hand-authored table the way trial_chamber_seed.go's
// zombieTrialSpawnerBlock is) and kills any mob/item/XP-orb left over
// from the previous episode nearby. Same /setblock ... replace mechanism
// as placeOneBlock (trial_chamber_seed.go) - a block-entity's own NBT is
// fully replaced by what's given, not merged, so this resets every
// other internal field (spawn timers, registered players, spawned-mob
// counts) to that block type's own defaults too, not just the four
// fields named here.
func resetRealTrialChamberBlocks(ctx context.Context, rcon testenv.RCONHelper, layout *realTrialChamberLayout) error {
	x, y, z := int64(layout.SpawnerPos[0]), int64(layout.SpawnerPos[1]), int64(layout.SpawnerPos[2])
	nbt := fmt.Sprintf(`{id:"minecraft:trial_spawner",normal_config:%s,ominous_config:%s}`,
		strconv.Quote(layout.NormalConfig), strconv.Quote(layout.OminousConfig))
	cmd := "minecraft:trial_spawner[ominous=false,trial_spawner_state=waiting_for_players]" + nbt
	if _, err := rcon.SetBlock(ctx, x, y, z, cmd, "replace").Exec(ctx); err != nil {
		return fmt.Errorf("resetting real trial_spawner at (%d,%d,%d): %w", x, y, z, err)
	}
	if _, err := rcon.Exec(ctx, fmt.Sprintf(
		"execute positioned %d %d %d run kill @e[distance=..%d,type=!minecraft:player]",
		x, y, z, realTrialChamberCleanupRadius,
	)); err != nil {
		return fmt.Errorf("clearing leftover entities around real trial_spawner at (%d,%d,%d): %w", x, y, z, err)
	}
	return nil
}

// realTrialChamberSeeder returns an rlenv.EpisodeSeeder that resets
// layout's real trial_spawner in place before every episode, then
// delegates to fallback (craftIngredientSeeder, in every real caller) for
// everything else - mine/craft ingredient-giving, and whatever
// Environment.Reset's own internal seeding already does unconditionally
// whenever Config.Seeder is non-nil (combat-mob tracking, vault-key
// giving, trial-omen seeding - see craftIngredientSeeder's own doc
// comment). Dials its own RCON connection per call rather than sharing
// one across calls: N environments' Reset calls run concurrently (see
// connectEnvironmentRange's own doc comment), and an RCON connection
// isn't documented as safe for concurrent use.
//
// Best effort, matching cloneArea's own precedent (rlenv/environment.go,
// mc-agent): a reset failure is logged, never fails the episode - a
// transient RCON hiccup shouldn't abort a long training run, and the
// worst case (a dirty spawner/leftover mob) just makes one episode
// harder, not wrong.
func realTrialChamberSeeder(rconAddress, rconPassword string, version testenv.MinecraftVersion, layout *realTrialChamberLayout, fallback rlenv.EpisodeSeeder) rlenv.EpisodeSeeder {
	return func(ctx context.Context, seedAgent rlenv.SeedAgent, cfg rlenv.Config) error {
		rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
		if err != nil {
			log.Printf("realTrialChamberSeeder: dialing RCON: %v (leaving the real trial_spawner's state from the previous episode as-is)", err)
		} else {
			if err := resetRealTrialChamberBlocks(ctx, rcon, layout); err != nil {
				log.Printf("realTrialChamberSeeder: %v", err)
			}
			_ = rcon.Close()
		}
		if fallback != nil {
			return fallback(ctx, seedAgent, cfg)
		}
		return nil
	}
}

// applyRealTrialChamberMobType overrides pool's TrialSpawnerMobTypes
// with the mob type actually discovered inside the real structure -
// unlike trial_chamber_seed.go's hand-placed blocks (where the operator
// chooses the mob type and seedTrialChamberStructures builds a matching
// block), the real structure's own mob type is decided by vanilla's own
// pool-alias randomization at generation time and only known after the
// fact. Logs the override so a curriculum config's own
// trial_spawner_mob_types value (if any) is never silently ignored.
func applyRealTrialChamberMobType(pool *curriculum.Pool, mobType string) {
	if pool == nil {
		return
	}
	if len(pool.TrialSpawnerMobTypes) > 0 && (len(pool.TrialSpawnerMobTypes) != 1 || pool.TrialSpawnerMobTypes[0] != mobType) {
		log.Printf("applyRealTrialChamberMobType: overriding curriculum trial_spawner_mob_types %v with %q (the real structure's own discovered spawner type)", pool.TrialSpawnerMobTypes, mobType)
	}
	pool.TrialSpawnerMobTypes = []string{mobType}
}
