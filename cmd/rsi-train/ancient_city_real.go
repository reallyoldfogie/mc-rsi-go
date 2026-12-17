package main

import (
	"context"
	"fmt"
	"log"
	"math"
	"strings"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

// This file is trial_chamber_real.go's own methodology (docs/plans/
// 28-trial-chamber-readiness.md gap 6) applied to docs/plans/
// 29-ancient-city-readiness.md's gap 6 (local to mc-rsi-trainer,
// untracked): a real, vanilla-generated minecraft:ancient_city structure
// placed once per trainer process via RCON "/place structure", not a
// hand-authored stand-in. Every "avoid"-kind episode whose drawn mob type
// is the Warden (applyAncientCityAssignment, ancient_city_pool.go)
// teleports into whichever pool chamber it's assigned, rather than every
// bot sharing one fixed structure.
//
// Open design question the plan doc itself flagged and left unresolved
// at implementation time, settled here: an Ancient City has no single
// spawner-like block entity the way a Trial Chamber's trial_spawner is -
// the two named candidates were the central reinforced-deepslate frame
// (plain terrain, not a block entity, so it needs a block-TYPE scan
// rather than discoverRealTrialChamber's block-ENTITY scan) or a
// representative sculk-sensor/shrieker cluster. Chosen: the first
// minecraft:sculk_shrieker block entity found - it's a real block
// entity (so the existing coarse+fine block-entity scan this file
// otherwise copies verbatim from trial_chamber_real.go needs no new scan
// mechanism at all), it's also exactly the primitive docs/plans/29 gap
// 1's own sculk-warning-level mirror (rlenv/environment.go,
// mc-agent) is built around, so anchoring every avoid-warden episode next
// to one gives that observation field something real to react to from
// the very first step, and (per ancient_city.json's own
// start_pool/start_jigsaw_name) shriekers are a load-bearing part of the
// structure's own intended design, not an optional decoration that might
// be missing from a given generation the way a specific side room could
// be.
//
// What this file deliberately does NOT build: a Warden-spawning step.
// rlenv.Config.AvoidTargetMobType already drives agent.SeedAvoidMob
// (rlenv/seed.go, agent/rl_seed.go) unconditionally inside Environment.Reset
// whenever that field is set, summoning a live Warden near the bot via
// RCON "summon" and tearing it down again next Reset via clearAvoidMob -
// this is the exact same mechanism every other avoid-kind mob type
// already relies on, completely independent of which structure (real or
// none) the bot happens to be standing in. Duplicating that here would
// both be redundant and risk fighting the existing mechanism (e.g. two
// different "where to put the mob" decisions disagreeing). This file's
// only job is placement/discovery/reset of the STRUCTURE itself and
// picking the one ResetOrigin anchor point inside it.
type ancientCityLayout struct {
	Center    [3]float64 `json:"center"`
	AnchorPos [3]float64 `json:"anchor_pos"`
	// Waterlogged is the discovered minecraft:sculk_shrieker's own
	// waterlogged blockstate property at AnchorPos - "data get block"
	// (used everywhere else in this file) never returns blockstate
	// properties, only block-entity NBT (confirmed throughout this
	// repo's live tests, same limitation discoverVaultFacing's own doc
	// comment in trial_chamber_real.go names), so
	// discoverAncientCityWaterlogged probes it the same way
	// discoverVaultFacing probes a vault's facing: via "execute if
	// block ... run ...". Preserved here (not assumed false) so
	// resetAncientCityBlocks never silently dries out a shrieker that
	// actually generated submerged.
	Waterlogged bool `json:"waterlogged"`
}

// ancientCityMaxDistanceFromCenter is
// data/minecraft/worldgen/structure/ancient_city.json's own
// max_distance_from_center (extracted from the 1.21.11 server jar,
// source-confirmed) - identically 116 to trial_chambers.json's own value
// (realTrialChamberMaxDistanceFromCenter), a coincidence rather than a
// shared constant, so named and documented separately here in case a
// future Mojang update changes one but not the other.
const ancientCityMaxDistanceFromCenter = 116

// defaultAncientCityPoolSpacing mirrors
// defaultTrialChamberRealPoolSpacing's own reasoning: comfortably past
// the minimum 2*ancientCityMaxDistanceFromCenter (232) this file's own
// validation requires, so consecutive pool chambers' pieces can never
// overlap.
const defaultAncientCityPoolSpacing = 300

// ancientCityForceloadMargin mirrors realTrialChamberForceloadMargin's own
// reasoning exactly (identical underlying max_distance_from_center, see
// ancientCityMaxDistanceFromCenter's own doc comment) - 120 keeps both
// forceload-box edges mid-chunk (16 chunks, 256 total, under
// ForceLoadCommand.java's own MAX_CHUNKS cap) rather than landing exactly
// on a chunk boundary and spanning 17.
const ancientCityForceloadMargin = 120

// defaultAncientCitySearchRadius/Step/MinY/MaxY mirror
// defaultTrialChamberRealSearchRadius/Step/MinY/MaxY's own defaults and
// reasoning - ancient_city.json's own start_height is a single fixed
// -27 (unlike trial_chambers.json's own -40..-20 range), but jigsaw
// expansion from that start piece can still reach well above or below it
// the same way trial chambers' own expansion does, so the same wide,
// already-live-proven -64..16 margin is reused here rather than a
// narrower range derived from the single start_height value alone.
const (
	defaultAncientCitySearchRadius = 140
	defaultAncientCitySearchStep   = 4
	defaultAncientCityMinY         = -64
	defaultAncientCityMaxY         = 16
)

// defaultAncientCitySearchYStep is discoverAncientCity's coarse pass's Y
// increment, kept separate from (and much finer than) its X/Z step
// (defaultAncientCitySearchStep). Root-caused live 2026-12-17
// (docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md): a
// coarse pass that steps by the same amount on all three axes only
// catches a given single-block landmark (a sculk_shrieker/sensor/chest,
// each exactly one block) if its position happens to land exactly on
// the grid on EVERY axis at once - probability 1/step^3 per landmark,
// independent of how many real landmarks actually exist nearby. A live
// run with 27 real landmarks well inside the search radius still caught
// only 1 of them at step=4 (1/64 per-landmark odds), consistent with
// this model (expected hits ~27/64=0.42) rather than a placement or
// margin problem. Y-stepping by 1 instead removes that axis from the
// product entirely - every landmark's Y is then always sampled exactly,
// leaving only the X/Z 1/step^2 term - at a cost that is only linear in
// the Y range (not cubic the way shrinking the X/Z step would be): going
// from step 4 to 1 on this axis alone takes the coarse pass from
// 71*71*21=105,891 cells to 71*71*81=408,681 (radius 140, Y range
// -64..16) - about 3.9x more RCON round trips, confirmed live to still
// finish in roughly two minutes given this host's own measured RCON
// throughput (~175k round trips in ~50s), comfortably inside this
// function's callers' existing multi-minute timeouts. Finer-stepping X
// or Z instead would cost quadratically more for the same per-axis
// payoff (step 4->2 is already 4x on just those two axes combined,
// before Y even improves) - Y is the cheap axis to make exact here only
// because it's the one dimension discoverAncientCity's own loop doesn't
// square.
const defaultAncientCitySearchYStep = 1

// ancientCityResetOrigin returns the walkable tile ResetOrigin should
// point at for layout: one block above the discovered sculk_shrieker's
// own block coordinate. mc-data-gen's own registry data for
// minecraft:sculk_shrieker (data/1.21.11/blocks/minecraft/
// sculk_shrieker.json) confirms its collision box only spans Y 0 to 0.5
// within its own cell - a shrieker is generated flush with a room's
// floor, with that room's own open space starting immediately above it,
// the same "solid reference block, approach is the open air next to/
// above it" reasoning vaultApproachPos already relies on for a Trial
// Chamber's vault.
func ancientCityResetOrigin(layout *ancientCityLayout) [3]float64 {
	origin := layout.AnchorPos
	origin[1]++
	return origin
}

// placeAncientCityOnce is placeRealTrialChamberOnce for
// minecraft:ancient_city - same forceload-then-place-with-retry-on-
// "not loaded" mechanism, duplicated rather than shared for the same
// reason placeRealTrialChamberOnce itself gives (this repo's own live
// placement test lives in a _test.go file Go's tooling never lets a
// non-test package import).
func placeAncientCityOnce(ctx context.Context, rconAddress, rconPassword string, version testenv.MinecraftVersion, center [3]float64) error {
	rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
	if err != nil {
		return fmt.Errorf("dialing RCON to place ancient city: %w", err)
	}
	defer func() { _ = rcon.Close() }()

	cx, cz := int(math.Floor(center[0])), int(math.Floor(center[2]))
	m := ancientCityForceloadMargin
	forceloadResp, err := rcon.Exec(ctx, fmt.Sprintf("forceload add %d %d %d %d", cx-m, cz-m, cx+m, cz+m))
	if err != nil {
		return fmt.Errorf("forceload add around ancient city center: %w", err)
	}
	log.Printf("placeAncientCityOnce: forceload add -> %q", forceloadResp)
	if strings.Contains(forceloadResp, "Too many chunks") {
		return fmt.Errorf("placeAncientCityOnce: forceload box exceeded the 256-chunk limit: %q", forceloadResp)
	}

	// Set the real minecraft:deep_dark biome before placing, per the
	// user's own request (2026-12-15) - purely cosmetic (checked directly
	// against decompiled SculkPatchFeature.java/SculkShriekerBlock.java/
	// SculkShriekerBlockEntity.java: none of them reference biome at all,
	// and deep_dark's own worldgen/biome/deep_dark.json has an entirely
	// empty "monster" spawner list, same as every other category - biome
	// has zero bearing on whether the sculk feature generates or a
	// shrieker can summon a Warden), but worth doing anyway for ambient
	// fidelity (fog, music, particles) for anyone inspecting a placed
	// city live. Ordering (before vs. after placement) doesn't matter
	// mechanically either, since /place structure's own biome check is
	// already bypassed for forced placement (this doc's earlier findings)
	// - done before, matching what was asked.
	fillBiomeResp, err := rcon.Exec(ctx, fmt.Sprintf("fillbiome %d %d %d %d %d %d minecraft:deep_dark",
		cx-m, defaultAncientCityMinY, cz-m, cx+m, defaultAncientCityMaxY, cz+m))
	if err != nil {
		return fmt.Errorf("fillbiome deep_dark around ancient city center: %w", err)
	}
	log.Printf("placeAncientCityOnce: fillbiome -> %q", fillBiomeResp)

	placeCmd := fmt.Sprintf("place structure minecraft:ancient_city %d %d %d", cx, int(math.Floor(center[1])), cz)
	deadline := time.Now().Add(5 * time.Minute)
	var placeResp string
	for {
		placeResp, err = rcon.Exec(ctx, placeCmd)
		if err != nil {
			return fmt.Errorf("place structure minecraft:ancient_city: %w", err)
		}
		if !strings.Contains(placeResp, "not loaded") {
			break
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("placeAncientCityOnce: chunks around (%d, %d) never finished loading/generating; last response: %q", cx, cz, placeResp)
		}
		log.Printf("placeAncientCityOnce: place structure -> %q (chunks still loading, retrying)", placeResp)
		time.Sleep(5 * time.Second)
	}
	log.Printf("placeAncientCityOnce: place structure -> %q", placeResp)
	if strings.Contains(placeResp, "Failed to place structure") {
		return fmt.Errorf("placeAncientCityOnce: vanilla reported no structure pieces generated: %q", placeResp)
	}
	if !strings.Contains(placeResp, "Generated structure") {
		return fmt.Errorf("placeAncientCityOnce: unexpected RCON response, neither success nor documented failure: %q", placeResp)
	}
	return nil
}

// ancientCityBlockEntityKind classifies a "data get block" response the
// same way blockEntityKind does for a Trial Chamber: "" for ordinary
// terrain (not a block entity at all, including notABlockEntityResponse),
// "sculk_shrieker" for this file's own chosen anchor target, or "other"
// for any other real block entity (a sculk_catalyst, sculk_sensor,
// chest, barrel, etc. - all common throughout an Ancient City's own
// rooms/bridges and each still useful as a coarse-pass landmark worth a
// fine pass around, exactly as blockEntityKind's own "other" case already
// established for Trial Chambers).
func ancientCityBlockEntityKind(resp string) string {
	if strings.Contains(resp, notABlockEntityResponse) || resp == "" {
		return ""
	}
	if strings.Contains(resp, `id: "minecraft:sculk_shrieker"`) {
		return "sculk_shrieker"
	}
	return "other"
}

// probeAncientCityBlockEntityAt issues one "data get block" RCON round
// trip and classifies it via ancientCityBlockEntityKind - the Ancient
// City counterpart to probeBlockEntityAt (trial_chamber_real.go), kept
// separate (rather than reusing that function's own trial-chamber-
// specific classification) so each file's own target kind stays explicit
// at the call site.
func probeAncientCityBlockEntityAt(ctx context.Context, rcon testenv.RCONHelper, x, y, z int) (resp, kind string, err error) {
	resp, err = rcon.Exec(ctx, fmt.Sprintf("data get block %d %d %d", x, y, z))
	if err != nil {
		return "", "", fmt.Errorf("data get block (%d,%d,%d): %w", x, y, z, err)
	}
	return resp, ancientCityBlockEntityKind(resp), nil
}

// ancientCityDiscoveryState accumulates discoverAncientCity's own
// in-progress findings - the single-target counterpart to
// chamberDiscoveryState (which tracks two targets, a spawner and a
// vault).
type ancientCityDiscoveryState struct {
	anchor *[3]float64
}

func (s *ancientCityDiscoveryState) complete() bool { return s.anchor != nil }

// absorb feeds one probe's result into s - resp is unused (a
// sculk_shrieker needs no parsing at all, unlike a Trial Chamber's
// trial_spawner, which carries its own mob-type config), kept as a
// parameter anyway to mirror chamberDiscoveryState.absorb's own
// signature shape.
func (s *ancientCityDiscoveryState) absorb(resp, kind string, x, y, z int) {
	if kind != "sculk_shrieker" || s.anchor != nil {
		return
	}
	pos := [3]float64{float64(x), float64(y), float64(z)}
	s.anchor = &pos
	log.Printf("discoverAncientCity: found real minecraft:sculk_shrieker at (%d,%d,%d)", x, y, z)
}

// ancientCityFineStep/Radius mirror realTrialChamberFineStep/Radius's own
// values and reasoning exactly - once the coarse pass finds any real
// block entity at all, a tight, block-by-block pass around it is cheap
// and far more likely to land on the actual sculk_shrieker target than
// hoping the coarse grid itself did.
const (
	ancientCityFineStep   = 1
	ancientCityFineRadius = 20
)

// discoverAncientCity is discoverRealTrialChamber's own two-pass
// (coarse grid, then a fine pass around every coarse landmark) design,
// simplified to a single target (one sculk_shrieker, rather than a
// spawner AND a vault) - see that function's own doc comment for why the
// two-pass shape exists at all (a direct coarse hit on the real target is
// unreliable at any reasonable grid step; a landmark-triggered fine pass
// is what actually finds it in practice). yStep is deliberately a
// separate, much finer parameter than step (the X/Z grid spacing) - see
// defaultAncientCitySearchYStep's own doc comment for why.
func discoverAncientCity(ctx context.Context, rcon testenv.RCONHelper, center [3]float64, radius, step, yStep, minY, maxY int) (*ancientCityLayout, error) {
	cx, cz := int(math.Floor(center[0])), int(math.Floor(center[2]))
	var checked int
	var state ancientCityDiscoveryState
	var visited [][3]int
	alreadyVisited := func(x, y, z int) bool {
		for _, v := range visited {
			dx, dy, dz := v[0]-x, v[1]-y, v[2]-z
			if dx*dx+dy*dy+dz*dz <= ancientCityFineRadius*ancientCityFineRadius {
				return true
			}
		}
		return false
	}

	for y := minY; y <= maxY && !state.complete(); y += yStep {
		for x := cx - radius; x <= cx+radius && !state.complete(); x += step {
			for z := cz - radius; z <= cz+radius && !state.complete(); z += step {
				if ctx.Err() != nil {
					return nil, ctx.Err()
				}
				resp, kind, err := probeAncientCityBlockEntityAt(ctx, rcon, x, y, z)
				if err != nil {
					return nil, fmt.Errorf("discoverAncientCity (coarse): %w", err)
				}
				checked++
				if kind == "" || alreadyVisited(x, y, z) {
					continue
				}
				state.absorb(resp, kind, x, y, z)
				if state.complete() {
					break
				}
				visited = append(visited, [3]int{x, y, z})
				log.Printf("discoverAncientCity: coarse landmark at (%d,%d,%d) (%q) - running a fine pass nearby", x, y, z, resp)
				fineChecked, err := fineScanForAncientCityLandmark(ctx, rcon, x, y, z, &state)
				checked += fineChecked
				if err != nil {
					return nil, fmt.Errorf("discoverAncientCity (fine, around landmark %d,%d,%d): %w", x, y, z, err)
				}
			}
		}
	}
	if !state.complete() {
		return nil, fmt.Errorf("discoverAncientCity: did not find a minecraft:sculk_shrieker in %d cells (coarse+fine) around (%d,?,%d) (radius %d, step %d, y-step %d, y %d..%d, %d landmark(s) fine-scanned) - see this function's own doc comment", checked, cx, cz, radius, step, yStep, minY, maxY, len(visited))
	}
	layout := &ancientCityLayout{AnchorPos: *state.anchor, Center: center}
	layout.Waterlogged = discoverAncientCityWaterlogged(ctx, rcon, int(layout.AnchorPos[0]), int(layout.AnchorPos[1]), int(layout.AnchorPos[2]))
	log.Printf("discoverAncientCity: complete after checking %d cells total - anchor %v waterlogged=%v", checked, layout.AnchorPos, layout.Waterlogged)
	return layout, nil
}

// discoverAncientCityWaterlogged finds whether the real sculk_shrieker at
// (x,y,z) actually generated with waterlogged=true, the same "execute if
// block ... run data get block" probing technique discoverVaultFacing
// uses for a vault's facing (see that function's own doc comment for why:
// "data get block" never returns blockstate properties, only block-entity
// NBT). Falls back to false (logged) if, somehow, neither condition
// matches - defensive only, never observed live.
func discoverAncientCityWaterlogged(ctx context.Context, rcon testenv.RCONHelper, x, y, z int) bool {
	resp, err := rcon.Exec(ctx, fmt.Sprintf(
		"execute if block %d %d %d minecraft:sculk_shrieker[waterlogged=true] run data get block %d %d %d",
		x, y, z, x, y, z,
	))
	if err != nil {
		log.Printf("discoverAncientCityWaterlogged: execute if block (%d,%d,%d) waterlogged=true: %v", x, y, z, err)
	} else if strings.Contains(resp, `id: "minecraft:sculk_shrieker"`) {
		return true
	}
	log.Printf("discoverAncientCityWaterlogged: waterlogged=true didn't match at (%d,%d,%d) - defaulting to false", x, y, z)
	return false
}

// fineScanForAncientCityLandmark is fineScanForLandmarks (trial_chamber_
// real.go) for a single target instead of two - see that function's own
// doc comment for the cube-around-one-landmark shape.
func fineScanForAncientCityLandmark(ctx context.Context, rcon testenv.RCONHelper, lx, ly, lz int, state *ancientCityDiscoveryState) (int, error) {
	r := ancientCityFineRadius
	var checked int
	for y := ly - r; y <= ly+r && !state.complete(); y += ancientCityFineStep {
		for x := lx - r; x <= lx+r && !state.complete(); x += ancientCityFineStep {
			for z := lz - r; z <= lz+r && !state.complete(); z += ancientCityFineStep {
				if ctx.Err() != nil {
					return checked, ctx.Err()
				}
				resp, kind, err := probeAncientCityBlockEntityAt(ctx, rcon, x, y, z)
				if err != nil {
					return checked, err
				}
				checked++
				if kind == "" {
					continue
				}
				state.absorb(resp, kind, x, y, z)
			}
		}
	}
	return checked, nil
}

// verifyAncientCityLayout re-checks a cached layout's AnchorPos still
// holds a real minecraft:sculk_shrieker before trusting it - guards
// against a stale cache left over from a world that was wiped or
// regenerated since the cache file was written, same as
// verifyRealTrialChamberLayout.
func verifyAncientCityLayout(ctx context.Context, rcon testenv.RCONHelper, layout *ancientCityLayout) bool {
	x, y, z := int(layout.AnchorPos[0]), int(layout.AnchorPos[1]), int(layout.AnchorPos[2])
	resp, err := rcon.Exec(ctx, fmt.Sprintf("data get block %d %d %d", x, y, z))
	if err != nil {
		log.Printf("verifyAncientCityLayout: data get block (%d,%d,%d): %v (treating cache as stale)", x, y, z, err)
		return false
	}
	return strings.Contains(resp, `id: "minecraft:sculk_shrieker"`)
}

// ancientCityDiscoveryRetries/RetryXOffset mirror
// realTrialChamberDiscoveryRetries/RetryXOffset's own values and
// reasoning exactly (identical underlying max_distance_from_center - see
// ancientCityMaxDistanceFromCenter's own doc comment) - a landmark-
// triggered fine pass has the same kind of real, non-zero per-attempt
// miss rate trial chambers measured live, and PlaceCommand.java's
// decompiled source confirms the same determinism argument applies here
// too (createStructureStart takes only the world seed and the target
// ChunkPos as randomness inputs), so each retry nudges X by the same
// margin rather than retrying the identical, already-failed spot.
const (
	ancientCityDiscoveryRetries = 3
	ancientCityRetryXOffset     = 2 * ancientCityMaxDistanceFromCenter
)

// placeAndDiscoverAncientCity mirrors placeAndDiscoverRealTrialChamber's
// own retry-with-X-nudge shape exactly - see that function's own doc
// comment.
func placeAndDiscoverAncientCity(ctx context.Context, rcon testenv.RCONHelper, rconAddress, rconPassword string, version testenv.MinecraftVersion, center [3]float64, searchRadius, searchStep, searchYStep, minY, maxY int) (*ancientCityLayout, error) {
	var lastErr error
	for attempt := 0; attempt < ancientCityDiscoveryRetries; attempt++ {
		attemptCenter := center
		attemptCenter[0] += float64(attempt) * ancientCityRetryXOffset
		if err := placeAncientCityOnce(ctx, rconAddress, rconPassword, version, attemptCenter); err != nil {
			lastErr = err
			log.Printf("placeAndDiscoverAncientCity: attempt %d/%d placing at %v failed: %v", attempt+1, ancientCityDiscoveryRetries, attemptCenter, err)
			continue
		}
		layout, err := discoverAncientCity(ctx, rcon, attemptCenter, searchRadius, searchStep, searchYStep, minY, maxY)
		if err != nil {
			lastErr = err
			log.Printf("placeAndDiscoverAncientCity: attempt %d/%d discovering at %v failed: %v", attempt+1, ancientCityDiscoveryRetries, attemptCenter, err)
			continue
		}
		layout.Center = center
		return layout, nil
	}
	return nil, fmt.Errorf("giving up after %d attempt(s): %w", ancientCityDiscoveryRetries, lastErr)
}

// ancientCityCleanupRadius mirrors realTrialChamberCleanupRadius's own
// value and reasoning - generous enough to cover a real room without
// reaching into a neighboring one. docs/plans/29-ancient-city-
// readiness.md itself flags an Ancient City's full footprint as likely
// larger again than a Trial Chamber's (unmeasured at plan-writing time);
// this is deliberately the per-room cleanup radius, not a footprint-sized
// one, so that risk doesn't apply here the same way it would to
// -ancient-city-pool-spacing.
const ancientCityCleanupRadius = 24

// resetAncientCityBlocks restores layout's discovered sculk_shrieker to
// a pristine blockstate (can_summon=true, shrieking=false, waterlogged
// preserved from discovery - see ancientCityLayout.Waterlogged's own doc
// comment) and kills any mob/item left over from the previous episode
// nearby - same /setblock ... replace + kill shape as
// resetRealTrialChamberBlocks. Unlike a trial_spawner, a sculk_shrieker
// carries no block-entity NBT of its own worth resetting (mc-data-gen's
// own registry data for it lists only blockstate properties, no schema
// for a custom NBT compound), so this is blockstate-only.
func resetAncientCityBlocks(ctx context.Context, rcon testenv.RCONHelper, layout *ancientCityLayout) error {
	x, y, z := int64(layout.AnchorPos[0]), int64(layout.AnchorPos[1]), int64(layout.AnchorPos[2])
	cmd := fmt.Sprintf("minecraft:sculk_shrieker[can_summon=true,shrieking=false,waterlogged=%v]", layout.Waterlogged)
	if _, err := rcon.SetBlock(ctx, x, y, z, cmd, "replace").Exec(ctx); err != nil {
		return fmt.Errorf("resetting ancient city sculk_shrieker at (%d,%d,%d): %w", x, y, z, err)
	}
	if _, err := rcon.Exec(ctx, fmt.Sprintf(
		"execute positioned %d %d %d run kill @e[distance=..%d,type=!minecraft:player]",
		x, y, z, ancientCityCleanupRadius,
	)); err != nil {
		return fmt.Errorf("clearing leftover entities around ancient city anchor at (%d,%d,%d): %w", x, y, z, err)
	}
	return nil
}
