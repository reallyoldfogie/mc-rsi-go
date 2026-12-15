package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

// TestAncientCityShriekerDistanceFromSpawnerLive is a one-off diagnostic
// for docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md's own
// "landmark found, too far away" hypothesis - TestAncientCityDiscoveryOnRealTerrainLive
// (same file set) already found, on real terrain with SEED=4242424242,
// a real minecraft:mob_spawner at (3116,-12,2924) near a structure
// placed at (3008,0,3008), but discoverAncientCity's own 20-block fine
// pass from that landmark never reached a sculk_shrieker. Placement is
// deterministic for a fixed seed+chunk position (confirmed from
// decompiled PlaceCommand.executePlaceStructure -> createStructureStart,
// which derives the jigsaw layout from serverWorld.getSeed() and the
// target ChunkPos only), so re-placing at the exact same center with the
// exact same seed reproduces the exact same structure, including that
// same spawner - this test does one coarser-step (4, matching the main
// scan's own coarse step) but much wider (radius 80) scan centered
// directly on that already-known spawner coordinate, looking only for a
// sculk_shrieker, to measure how far away the real one actually is (if
// it's within this radius at all) rather than inferring distance
// indirectly through more blind full-volume scans.
func TestAncientCityShriekerDistanceFromSpawnerLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see testing/mcserver_live_test.go's own doc comment for why this repo uses that gate without reading the file)")
	}

	port := freeTCPPortForTest(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "AncientCityShriekerDist",
		Version: "1.21.11",
	}
	settings.RCON.Address = fmt.Sprintf("127.0.0.1:%d", freeTCPPortForTest(t))

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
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

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, version)
	if err != nil {
		t.Fatalf("DialRCON: %v", err)
	}
	t.Cleanup(func() { _ = rcon.Close() })

	// Known from TestAncientCityDiscoveryOnRealTerrainLive's own log, same
	// seed+center - the coarse scan's one real landmark hit.
	const (
		lx, ly, lz = 3116, -12, 2924
		radius     = 80
		step       = 4
	)
	var nearest *[3]int
	var nearestDist2 int
	checked := 0
	for y := ly - radius; y <= ly+radius; y += step {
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
				if kind != "sculk_shrieker" {
					continue
				}
				dx, dy, dz := x-lx, y-ly, z-lz
				d2 := dx*dx + dy*dy + dz*dz
				if nearest == nil || d2 < nearestDist2 {
					pos := [3]int{x, y, z}
					nearest = &pos
					nearestDist2 = d2
				}
				t.Logf("found sculk_shrieker at (%d,%d,%d): %q", x, y, z, resp)
			}
		}
	}
	t.Logf("checked %d cells (radius %d, step %d) around known spawner (%d,%d,%d)", checked, radius, step, lx, ly, lz)
	if nearest == nil {
		t.Fatalf("no sculk_shrieker found within %d blocks (step %d) of the known spawner at (%d,%d,%d) - either it's further still, or this generation's shrieker placement failed independently of the spawner's", radius, step, lx, ly, lz)
	}
	t.Logf("nearest sculk_shrieker to the known spawner: %v, straight-line distance %.1f blocks", *nearest, math.Sqrt(float64(nearestDist2)))
}
