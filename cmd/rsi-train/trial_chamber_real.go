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
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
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

// realTrialChamberLayout is what discoverRealTrialChamber finds and
// loadOrDiscoverRealTrialChamber/loadOrDiscoverRealTrialChamberPool cache
// to disk: enough to both locate the real, already-generated
// trial_spawner and vault again (SpawnerPos/VaultPos) and reset the
// spawner to the exact same configuration vanilla itself gave it
// (MobType/NormalConfig/OminousConfig) - read off the real block, never
// guessed or hand-authored, so this works for whichever mob type
// vanilla's own pool-alias randomization happened to pick, not just
// trial_chamber_seed.go's hardcoded "zombie". The vault's own config
// (key_item/loot_table) isn't stored here - unlike the spawner, every
// real vault's config is vanilla's own static default
// (VaultConfig.DEFAULT, source-confirmed), identical to
// trial_chamber_seed.go's existing plainVaultBlock() shape, so
// resetRealTrialChamberVault doesn't need anything chamber-specific to
// reset it correctly.
//
// Center is this chamber's own placement center (the pool's i-th
// generated center, for a pool of more than one) - stored so a cache
// entry can be matched back to the flag-configured center it belongs to
// rather than assumed positional, and so a config change (pool size,
// spacing, base) that no longer produces this exact center makes the
// entry correctly ignored as stale instead of silently reused for the
// wrong location.
type realTrialChamberLayout struct {
	Center        [3]float64 `json:"center"`
	SpawnerPos    [3]float64 `json:"spawner_pos"`
	MobType       string     `json:"mob_type"`
	NormalConfig  string     `json:"normal_config"`
	OminousConfig string     `json:"ominous_config"`
	VaultPos      [3]float64 `json:"vault_pos"`
	VaultFacing   string     `json:"vault_facing"`
}

// realTrialChamberMaxDistanceFromCenter is
// data/minecraft/worldgen/structure/trial_chambers.json's own
// max_distance_from_center (extracted from the 1.21.11 server jar,
// source-confirmed) - how far from the given placement position a real
// Trial Chamber's own pieces can land. Both the forceload box below and
// discoverRealTrialChamberSpawner's own default search radius are sized
// from this real number, not a guess.
const realTrialChamberMaxDistanceFromCenter = 116

// defaultTrialChamberRealPoolSpacing is -trial-chamber-real-pool-spacing's
// own default: comfortably past the minimum 2*realTrialChamberMaxDistanceFromCenter
// (232) this file's own validation requires, so consecutive pool chambers'
// pieces can never overlap.
const defaultTrialChamberRealPoolSpacing = 300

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

// blockEntityKind classifies a "data get block" response: "" if it's
// ordinary terrain (not a block entity at all), "trial_spawner"/"vault"
// if it's one of the two real block entities discoverRealTrialChamber
// is looking for, or "other" for any other real block entity (a
// landmark worth a closer look - decorated pots, hoppers, dispensers and
// the like are common throughout trial_chambers' own corridor/room
// pieces, confirmed live).
func blockEntityKind(resp string) string {
	if strings.Contains(resp, notABlockEntityResponse) || resp == "" {
		return ""
	}
	switch {
	case strings.Contains(resp, `id: "minecraft:trial_spawner"`):
		return "trial_spawner"
	case strings.Contains(resp, `id: "minecraft:vault"`):
		return "vault"
	default:
		return "other"
	}
}

// probeBlockEntityAt issues one "data get block" RCON round trip and
// classifies it via blockEntityKind.
func probeBlockEntityAt(ctx context.Context, rcon testenv.RCONHelper, x, y, z int) (resp, kind string, err error) {
	resp, err = rcon.Exec(ctx, fmt.Sprintf("data get block %d %d %d", x, y, z))
	if err != nil {
		return "", "", fmt.Errorf("data get block (%d,%d,%d): %w", x, y, z, err)
	}
	return resp, blockEntityKind(resp), nil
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

// realTrialChamberFineStep/Radius are discoverRealTrialChamber's own
// second-pass parameters (not exposed as flags - the coarse pass's
// radius/step/minY/maxY are the only knobs an operator needs): once the
// coarse pass finds ANY real block entity (a landmark - a corridor's
// decorated pot, a dispenser, a hopper), a block-by-block fine pass
// around it is cheap (one real room/corridor's own neighborhood, not
// the whole structure) and far more likely to actually land on a
// trial_spawner or vault than hoping the coarse grid itself did.
const (
	realTrialChamberFineStep   = 1
	realTrialChamberFineRadius = 20
)

// chamberDiscoveryState accumulates discoverRealTrialChamber's own
// in-progress findings across both the coarse and fine passes, so
// either pass can feed a hit into the same place and the scan can keep
// going until *both* the spawner and the vault are found (not just
// whichever one a single probe happened to hit first).
type chamberDiscoveryState struct {
	spawner *realTrialChamberLayout
	vault   *[3]float64
}

func (s *chamberDiscoveryState) complete() bool {
	return s.spawner != nil && s.vault != nil
}

// absorb feeds one probe's result into s - resp/kind as returned by
// probeBlockEntityAt. Returns an error only for a malformed trial_spawner
// response (spawnerFromBlockEntityResponse's own parse failure); a vault
// hit needs no parsing at all (see realTrialChamberLayout's own doc
// comment for why).
func (s *chamberDiscoveryState) absorb(resp, kind string, x, y, z int) error {
	switch kind {
	case "trial_spawner":
		if s.spawner != nil {
			return nil
		}
		layout, err := spawnerFromBlockEntityResponse(resp, x, y, z)
		if err != nil {
			return err
		}
		s.spawner = layout
		log.Printf("discoverRealTrialChamber: found real minecraft:trial_spawner at (%d,%d,%d) mobType=%s", x, y, z, layout.MobType)
	case "vault":
		if s.vault != nil {
			return nil
		}
		pos := [3]float64{float64(x), float64(y), float64(z)}
		s.vault = &pos
		log.Printf("discoverRealTrialChamber: found real minecraft:vault at (%d,%d,%d)", x, y, z)
	}
	return nil
}

// discoverRealTrialChamber finds the real minecraft:trial_spawner and
// minecraft:vault "/place structure" generated inside the chamber around
// center - there is no RCON primitive to ask "find the nearest block of
// type X" directly (/locate structure only resolves structure-set
// placement candidates, not individual block entities inside an
// already-generated one, and /fill's own replace-counting would destroy
// the very block being searched for), so this does the straightforward,
// read-only alternative in two passes:
//
//  1. A coarse grid (radius/step/minY/maxY) over the whole volume.
//  2. Whenever the coarse pass finds any real block entity at all (a
//     landmark - see realTrialChamberFineStep/Radius's own doc comment,
//     including a direct spawner/vault hit, which also gets a fine pass
//     around it in case the other target is nearby too), a tight,
//     block-by-block pass around it.
//
// Keeps scanning (coarse cells, and the fine pass around each landmark)
// until both targets are found or the whole grid is exhausted - a pure
// single-pass coarse scan (step 8, the whole -64..16 Y range) was tried
// first and came up empty live, 2026-12-11
// (TestRealTrialChamberPlaceDiscoverResetLive) despite coarse hits on a
// real decorated_pot and hopper nearby in the very same run - the
// structure was there, the spawner itself just never landed on a grid
// point. This two-pass design is the fix: a trial_spawner or vault is a
// tiny target to hit blindly from far away, but trivial to find once a
// landmark has already narrowed the search to one real room's
// neighborhood.
func discoverRealTrialChamber(ctx context.Context, rcon testenv.RCONHelper, center [3]float64, radius, step, minY, maxY int) (*realTrialChamberLayout, error) {
	cx, cz := int(math.Floor(center[0])), int(math.Floor(center[2]))
	var checked int
	var state chamberDiscoveryState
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

	for y := minY; y <= maxY && !state.complete(); y += step {
		for x := cx - radius; x <= cx+radius && !state.complete(); x += step {
			for z := cz - radius; z <= cz+radius && !state.complete(); z += step {
				if ctx.Err() != nil {
					return nil, ctx.Err()
				}
				resp, kind, err := probeBlockEntityAt(ctx, rcon, x, y, z)
				if err != nil {
					return nil, fmt.Errorf("discoverRealTrialChamber (coarse): %w", err)
				}
				checked++
				if kind == "" || alreadyVisited(x, y, z) {
					continue
				}
				if err := state.absorb(resp, kind, x, y, z); err != nil {
					return nil, fmt.Errorf("discoverRealTrialChamber (coarse): %w", err)
				}
				if state.complete() {
					break
				}
				visited = append(visited, [3]int{x, y, z})
				log.Printf("discoverRealTrialChamber: coarse landmark at (%d,%d,%d) (%q) - running a fine pass nearby", x, y, z, resp)
				fineChecked, err := fineScanForLandmarks(ctx, rcon, x, y, z, &state)
				checked += fineChecked
				if err != nil {
					return nil, fmt.Errorf("discoverRealTrialChamber (fine, around landmark %d,%d,%d): %w", x, y, z, err)
				}
			}
		}
	}
	if !state.complete() {
		return nil, fmt.Errorf("discoverRealTrialChamber: did not find both a trial_spawner (found=%v) and a vault (found=%v) in %d cells (coarse+fine) around (%d,?,%d) (radius %d, step %d, y %d..%d, %d landmark(s) fine-scanned) - see this function's own doc comment", state.spawner != nil, state.vault != nil, checked, cx, cz, radius, step, minY, maxY, len(visited))
	}
	layout := *state.spawner
	layout.VaultPos = *state.vault
	layout.VaultFacing = discoverVaultFacing(ctx, rcon, int(layout.VaultPos[0]), int(layout.VaultPos[1]), int(layout.VaultPos[2]))
	layout.Center = center
	log.Printf("discoverRealTrialChamber: complete after checking %d cells total - spawner %v, vault %v facing=%s", checked, layout.SpawnerPos, layout.VaultPos, layout.VaultFacing)
	return &layout, nil
}

// realTrialChamberVaultFacings are minecraft:vault's own four possible
// HorizontalDirectionalBlock.FACING values - "data get block" (used
// everywhere else in this file) only returns a block entity's NBT, never
// its blockstate properties (no "facing"/"ominous"/"vault_state" ever
// appears in any dump this file parses), so discoverVaultFacing probes
// all four via "execute if block ... minecraft:vault[facing=X] run ..."
// instead - the one condition that matches is the real one.
var realTrialChamberVaultFacings = []string{"north", "south", "east", "west"}

// discoverVaultFacing finds which of realTrialChamberVaultFacings the
// real vault at (x,y,z) actually has, so resetRealTrialChamberVault's own
// /setblock ... replace never silently rotates it back to a default
// facing (unspecified blockstate properties in a /setblock call take
// that block type's own default, not whatever the block already had).
// Falls back to the first facing (logged) if, somehow, none of the four
// conditions matches - defensive only, never observed live.
func discoverVaultFacing(ctx context.Context, rcon testenv.RCONHelper, x, y, z int) string {
	for _, facing := range realTrialChamberVaultFacings {
		resp, err := rcon.Exec(ctx, fmt.Sprintf(
			"execute if block %d %d %d minecraft:vault[facing=%s] run data get block %d %d %d",
			x, y, z, facing, x, y, z,
		))
		if err != nil {
			log.Printf("discoverVaultFacing: execute if block (%d,%d,%d) facing=%s: %v", x, y, z, facing, err)
			continue
		}
		if strings.Contains(resp, `id: "minecraft:vault"`) {
			return facing
		}
	}
	log.Printf("discoverVaultFacing: none of %v matched the real vault at (%d,%d,%d) - defaulting to %q", realTrialChamberVaultFacings, x, y, z, realTrialChamberVaultFacings[0])
	return realTrialChamberVaultFacings[0]
}

// fineScanForLandmarks does discoverRealTrialChamber's own block-by-block
// second pass around one coarse landmark, in a cube of side
// 2*realTrialChamberFineRadius+1 centered on it, feeding any hit into
// state and stopping early once state.complete().
func fineScanForLandmarks(ctx context.Context, rcon testenv.RCONHelper, lx, ly, lz int, state *chamberDiscoveryState) (int, error) {
	r := realTrialChamberFineRadius
	var checked int
	for y := ly - r; y <= ly+r && !state.complete(); y += realTrialChamberFineStep {
		for x := lx - r; x <= lx+r && !state.complete(); x += realTrialChamberFineStep {
			for z := lz - r; z <= lz+r && !state.complete(); z += realTrialChamberFineStep {
				if ctx.Err() != nil {
					return checked, ctx.Err()
				}
				resp, kind, err := probeBlockEntityAt(ctx, rcon, x, y, z)
				if err != nil {
					return checked, err
				}
				checked++
				if kind == "" {
					continue
				}
				if err := state.absorb(resp, kind, x, y, z); err != nil {
					return checked, err
				}
			}
		}
	}
	return checked, nil
}

// verifyRealTrialChamberLayout re-checks a cached layout's SpawnerPos and
// VaultPos still hold a real minecraft:trial_spawner/minecraft:vault
// before trusting it - guards against a stale cache left over from a
// world that was wiped or regenerated since the cache file was written.
func verifyRealTrialChamberLayout(ctx context.Context, rcon testenv.RCONHelper, layout *realTrialChamberLayout) bool {
	check := func(pos [3]float64, wantID string) bool {
		x, y, z := int(pos[0]), int(pos[1]), int(pos[2])
		resp, err := rcon.Exec(ctx, fmt.Sprintf("data get block %d %d %d", x, y, z))
		if err != nil {
			log.Printf("verifyRealTrialChamberLayout: data get block (%d,%d,%d): %v (treating cache as stale)", x, y, z, err)
			return false
		}
		return strings.Contains(resp, `id: "`+wantID+`"`)
	}
	return check(layout.SpawnerPos, "minecraft:trial_spawner") && check(layout.VaultPos, "minecraft:vault")
}

// realTrialChamberDiscoveryRetries bounds how many times
// placeAndDiscoverRealTrialChamber retries placing+discovering one
// chamber before giving up on it. Needed because
// discoverRealTrialChamber's landmark-triggered fine pass has a real,
// measured ~50% per-attempt miss rate live when the only landmark the
// coarse grid happens to hit sits in a different room than the
// trial_spawner itself, which can be far enough away that even the
// fine pass's own radius never reaches it - see
// docs/bugs/trial-chamber-pool-discovery-flaky-empty-scan.md for the
// live evidence. Confirmed from PlaceCommand.java's decompiled source
// (createStructureStart takes serverWorld.getSeed() plus the target
// ChunkPos as its only randomness inputs) that re-placing at the exact
// same (x,y,z) would reproduce the identical, already-failed layout -
// so each retry nudges the X coordinate instead of simply trying
// again at the same spot.
const realTrialChamberDiscoveryRetries = 3

// realTrialChamberRetryXOffset is the per-retry X nudge -
// realTrialChamberMaxDistanceFromCenter's own 116 doubled, so attempt
// N's structure can never overlap attempt N-1's (the same margin
// trialChamberPoolCenters's own Z spacing uses, applied along X
// instead since every pool chamber already shares one X coordinate
// and a retry's X nudge is purely a within-this-one-chamber-slot
// scratch move, not a second pool slot).
const realTrialChamberRetryXOffset = 2 * realTrialChamberMaxDistanceFromCenter

// placeAndDiscoverRealTrialChamber places and discovers one chamber at
// center, retrying up to realTrialChamberDiscoveryRetries times at a
// nudged X coordinate if discovery keeps failing (see
// realTrialChamberDiscoveryRetries's own doc comment for why nudging X
// is the right retry shape, instead of simply trying the same spot
// again). The returned layout's Center is always the original center
// given, regardless of which attempt actually succeeded, so callers
// that cache/match layouts by Center (findCachedChamberLayout) see
// this chamber's own slot identity, not an internal retry artifact.
func placeAndDiscoverRealTrialChamber(ctx context.Context, rcon testenv.RCONHelper, rconAddress, rconPassword string, version testenv.MinecraftVersion, center [3]float64, searchRadius, searchStep, minY, maxY int) (*realTrialChamberLayout, error) {
	var lastErr error
	for attempt := 0; attempt < realTrialChamberDiscoveryRetries; attempt++ {
		attemptCenter := center
		attemptCenter[0] += float64(attempt) * realTrialChamberRetryXOffset
		if err := placeRealTrialChamberOnce(ctx, rconAddress, rconPassword, version, attemptCenter); err != nil {
			lastErr = err
			log.Printf("placeAndDiscoverRealTrialChamber: attempt %d/%d placing at %v failed: %v", attempt+1, realTrialChamberDiscoveryRetries, attemptCenter, err)
			continue
		}
		layout, err := discoverRealTrialChamber(ctx, rcon, attemptCenter, searchRadius, searchStep, minY, maxY)
		if err != nil {
			lastErr = err
			log.Printf("placeAndDiscoverRealTrialChamber: attempt %d/%d discovering at %v failed: %v", attempt+1, realTrialChamberDiscoveryRetries, attemptCenter, err)
			continue
		}
		layout.Center = center
		return layout, nil
	}
	return nil, fmt.Errorf("giving up after %d attempt(s): %w", realTrialChamberDiscoveryRetries, lastErr)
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
				log.Printf("loadOrDiscoverRealTrialChamber: using cached layout from %s: spawner at %v, vault at %v, mobType=%s", cacheFile, cached.SpawnerPos, cached.VaultPos, cached.MobType)
				return &cached, nil
			} else {
				log.Printf("loadOrDiscoverRealTrialChamber: cached layout in %s no longer resolves to a real trial_spawner/vault - rediscovering", cacheFile)
			}
		}
	}

	layout, err := placeAndDiscoverRealTrialChamber(ctx, rcon, rconAddress, rconPassword, version, center, searchRadius, searchStep, minY, maxY)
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

// resetRealTrialChamberVault restores layout's real vault to its
// pristine blockstate+NBT (ominous=false, vault_state=inactive, facing
// preserved from discovery - see discoverVaultFacing's own doc comment
// for why that can't just be omitted - and the static default key_item/
// loot_table, identical to trial_chamber_seed.go's plainVaultBlock())
// and kills any leftover entities nearby, mirroring
// resetRealTrialChamberBlocks. The real vault's own config is always
// this same static default (see realTrialChamberLayout's own doc
// comment), unlike the spawner's per-chamber MobType/NormalConfig/
// OminousConfig, so nothing chamber-specific is needed here beyond
// position and facing.
func resetRealTrialChamberVault(ctx context.Context, rcon testenv.RCONHelper, layout *realTrialChamberLayout) error {
	x, y, z := int64(layout.VaultPos[0]), int64(layout.VaultPos[1]), int64(layout.VaultPos[2])
	nbt := `{id:"minecraft:vault",config:{key_item:{id:"minecraft:trial_key",count:1},loot_table:"minecraft:chests/trial_chambers/reward"}}`
	cmd := fmt.Sprintf("minecraft:vault[facing=%s,ominous=false,vault_state=inactive]", layout.VaultFacing) + nbt
	if _, err := rcon.SetBlock(ctx, x, y, z, cmd, "replace").Exec(ctx); err != nil {
		return fmt.Errorf("resetting real vault at (%d,%d,%d): %w", x, y, z, err)
	}
	if _, err := rcon.Exec(ctx, fmt.Sprintf(
		"execute positioned %d %d %d run kill @e[distance=..%d,type=!minecraft:player]",
		x, y, z, realTrialChamberCleanupRadius,
	)); err != nil {
		return fmt.Errorf("clearing leftover entities around real vault at (%d,%d,%d): %w", x, y, z, err)
	}
	return nil
}
