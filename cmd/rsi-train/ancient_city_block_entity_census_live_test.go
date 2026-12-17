package main

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"sort"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

// ancientCityBlockEntityID pulls the "minecraft:xxx" id out of a raw "data
// get block" response - ancientCityBlockEntityKind (ancient_city_real.go)
// deliberately collapses every non-shrieker block entity to "other" for the
// production discovery pipeline's own purposes, which is exactly why
// TestAncientCityBlockEntityCensusLive needs this separate, more detailed
// extraction: to see what "other" actually was at each hit, not just that
// it was something.
//
// A mob_spawner's own response nests a second, unrelated "id" field
// (SpawnData.entity.id, e.g. "minecraft:zombie" - what mob it spawns)
// *before* the block entity's own outer "id" field (e.g.
// "minecraft:mob_spawner") in the returned text, so the first match is the
// wrong one; vanilla's own field ordering consistently puts the block
// entity's own id last, so take the last match instead.
var ancientCityBlockEntityIDPattern = regexp.MustCompile(`id: "(minecraft:[a-z_]+)"`)

func ancientCityBlockEntityID(resp string) string {
	m := ancientCityBlockEntityIDPattern.FindAllStringSubmatch(resp, -1)
	if m == nil {
		return "(unparsed: " + resp + ")"
	}
	return m[len(m)-1][1]
}

// TestAncientCityBlockEntityCensusLive is a follow-up diagnostic for
// docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md, prompted by
// a direct challenge to this investigation's "maybe this generation just
// has zero shriekers" theory: an entire Ancient City containing literally
// none of its chests, sculk sensors, sculk catalysts, *or* shriekers would
// be surprising on its own, independent of any shrieker-specific placement
// odds. TestAncientCityShriekerDistanceFromSpawnerLive already ran an
// 80-radius/step-4 scan around the known real spawner at (3116,-12,2924)
// (same seed+center, deterministic reproduction - see that test's own doc
// comment) but discarded every non-shrieker hit via `if kind !=
// "sculk_shrieker" { continue }`, including the spawner's own re-detection
// at the scan's center. This test runs the identical volume but tallies
// every distinct block-entity id it finds, to see what is actually there.
func TestAncientCityBlockEntityCensusLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see testing/mcserver_live_test.go's own doc comment for why this repo uses that gate without reading the file)")
	}

	port := freeTCPPortForTest(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "AncientCityCensus",
		Version: "1.21.11",
	}
	settings.RCON.Address = fmt.Sprintf("127.0.0.1:%d", freeTCPPortForTest(t))

	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Minute)
	defer cancel()

	server, err := rsitesting.EnsureServer(ctx, &settings, rsitesting.WithExtraEnv(map[string]string{
		"SEED": "4242424242",
	}))
	if err != nil {
		t.Fatalf("EnsureServer: %v", err)
	}
	t.Cleanup(func() { _ = server.Close(context.Background()) })

	version := testenv.MinecraftVersion(server.Version)
	center := [3]float64{3008, 0, 3008}

	if err := prewarmAncientCityChunks(ctx, settings.RCON.Address, settings.RCON.Password, version, center); err != nil {
		t.Fatalf("prewarmAncientCityChunks: %v", err)
	}
	if err := placeAncientCityOnce(ctx, settings.RCON.Address, settings.RCON.Password, version, center); err != nil {
		t.Fatalf("placeAncientCityOnce: %v", err)
	}

	// Known from TestAncientCityDiscoveryOnRealTerrainLive's own log, same
	// seed+center - the coarse scan's one real landmark hit. ancientCityForceloadMargin
	// (120) around `center` doesn't fully cover an 80-radius scan centered on
	// this spawner instead (it's offset from center by more than
	// 120-radius=40 blocks in both X and Z) - prewarm a second box directly
	// around the spawner too, so none of this scan's cells land outside the
	// force-loaded area and get misread as real landmarks (see
	// ancientCityBlockEntityKind's doc comment: it only recognizes "The
	// target block is not a block entity", not "That position is not
	// loaded").
	const (
		lx, ly, lz = 3116, -12, 2924
		radius     = 80
		step       = 4
	)
	if err := prewarmAncientCityChunks(ctx, settings.RCON.Address, settings.RCON.Password, version, [3]float64{lx, ly, lz}); err != nil {
		t.Fatalf("prewarmAncientCityChunks (around spawner): %v", err)
	}

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, version)
	if err != nil {
		t.Fatalf("DialRCON: %v", err)
	}
	t.Cleanup(func() { _ = rcon.Close() })

	tally := map[string]int{}
	var hits []string
	checked := 0
	// The overworld's build limit is Y -64..320; ly-radius (-92) goes below
	// that and gets "That position is out of this world!" back, another
	// RCON error string ancientCityBlockEntityKind doesn't recognize either
	// - clamp rather than add a third special case.
	minY := ly - radius
	if minY < -64 {
		minY = -64
	}
	for y := minY; y <= ly+radius; y += step {
		for x := lx - radius; x <= lx+radius; x += step {
			for z := lz - radius; z <= lz+radius; z += step {
				if ctx.Err() != nil {
					t.Fatalf("context expired after checking %d cells: %v", checked, ctx.Err())
				}
				resp, kind, err := probeAncientCityBlockEntityAt(ctx, rcon, x, y, z)
				if err != nil {
					t.Fatalf("probeAncientCityBlockEntityAt(%d,%d,%d) after %d cells: %v", x, y, z, checked, err)
				}
				checked++
				if kind == "" {
					continue
				}
				id := ancientCityBlockEntityID(resp)
				tally[id]++
				hits = append(hits, fmt.Sprintf("(%d,%d,%d): %s", x, y, z, id))
			}
		}
	}
	t.Logf("checked %d cells (radius %d, step %d) around known spawner (%d,%d,%d)", checked, radius, step, lx, ly, lz)
	t.Logf("found %d block entities total, %d distinct kinds", len(hits), len(tally))

	var kinds []string
	for k := range tally {
		kinds = append(kinds, k)
	}
	sort.Strings(kinds)
	for _, k := range kinds {
		t.Logf("  %s: %d", k, tally[k])
	}
	for _, h := range hits {
		t.Logf("  hit %s", h)
	}

	if len(hits) == 0 {
		t.Fatalf("found zero block entities of any kind in %d cells around the known spawner - this would mean the spawner itself didn't even re-detect at its own coordinate, which would point at a bug in this scan rather than the structure", checked)
	}
}
