package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

// TestAncientCityDiscoveryOnRealTerrainLive is a diagnostic, not a
// regression test: docs/bugs/ancient-city-pool-discovery-fails-despite-
// retry.md found discoverAncientCity failing 3/3 attempts under this
// repo's usual flat GeneratorSettingsDeepStoneBand world, with a strong
// signal (2 of 3 attempts found zero block entities of any kind in the
// whole search volume) that the structure itself is severely truncated,
// not merely hard to find. Decompiled 1.21.11 source
// (PlaceCommand.executePlaceStructure) confirms the command's own pos
// argument's Y is discarded entirely (only its chunk X/Z survives, via
// `new ChunkPos(pos)`) - the structure's real jigsaw expansion is driven
// by the world's real chunkGenerator/biomeSource/noiseConfig, which a
// custom flat preset (one forced biome, uniform terrain, no real noise)
// makes maximally degenerate for a structure whose pool pieces terrain-
// match against real height variance. This test swaps the flat preset
// for a real generated (default overworld type) world with a fixed SEED
// for reproducibility, otherwise running the exact same
// place-then-discover path and parameters as
// TestAncientCityPlaceDiscoverResetLive, to see whether that alone fixes
// it - confirming or refuting the "flat world is hostile to Ancient City
// jigsaw placement" theory empirically rather than from source reading
// alone.
func TestAncientCityDiscoveryOnRealTerrainLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see testing/mcserver_live_test.go's own doc comment for why this repo uses that gate without reading the file)")
	}

	port := freeTCPPortForTest(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "AncientCityTerrainDiag",
		Version: "1.21.11",
	}
	settings.RCON.Address = fmt.Sprintf("127.0.0.1:%d", freeTCPPortForTest(t))

	// Real terrain generation (noise, caves) under a fixed seed is slower
	// to settle than a flat world and placeAncientCityOnce's own
	// "not loaded" retry loop already budgets up to 5 minutes on its own
	// - give the whole test comfortably more room than the flat test's
	// 10-minute budget.
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()

	// Deliberately NO LEVEL_TYPE/GENERATOR_SETTINGS override here - that
	// is the entire point of this test. SEED pins it for reproducibility
	// across reruns of this diagnostic.
	server, err := rsitesting.EnsureServer(ctx, &settings, rsitesting.WithExtraEnv(map[string]string{
		"SEED": "4242424242",
	}))
	if err != nil {
		t.Fatalf("EnsureServer: %v", err)
	}
	t.Cleanup(func() { _ = server.Close(context.Background()) })

	version := testenv.MinecraftVersion(server.Version)
	// Same nominal center as the flat test, for a direct, apples-to-
	// apples comparison against docs/bugs/
	// ancient-city-pool-discovery-fails-despite-retry.md's own failures.
	centers := ancientCityPoolCenters([3]float64{3008, 0, 3008}, 1, defaultAncientCityPoolSpacing)
	cacheFile := filepath.Join(t.TempDir(), "ancient-city-layouts.json")

	// Pre-warm the first attempt's chunk area before handing off to the
	// real place-then-discover pipeline: mc-client-test-go's own RCON
	// Exec hardcodes a 10s per-command context
	// (mc-client-test-go/testenv/rcon.go:140), fine for a flat world's
	// near-instant chunk generation but too short for a real, noise-
	// generated world's first-ever generation of a brand new 256-chunk
	// area (confirmed live: every attempt's own "forceload add" timed out
	// at the RCON socket level, "read packet size: ... i/o timeout", not
	// a server-side "not loaded" text response placeAncientCityOnce's own
	// retry loop already knows how to wait out - a different failure
	// mode). Patiently retrying the exact same forceload add call here,
	// not touching the shared RCON client's timeout (used by many other
	// callers) or placeAncientCityOnce's own logic.
	if err := prewarmAncientCityChunks(ctx, settings.RCON.Address, settings.RCON.Password, version, centers[0]); err != nil {
		t.Fatalf("prewarmAncientCityChunks: %v", err)
	}

	layouts, err := loadOrDiscoverAncientCityPool(ctx, settings.RCON.Address, settings.RCON.Password, version, centers,
		cacheFile, defaultAncientCitySearchRadius, defaultAncientCitySearchStep, defaultAncientCitySearchYStep, defaultAncientCityMinY, defaultAncientCityMaxY)
	if err != nil {
		t.Fatalf("loadOrDiscoverAncientCityPool on real (non-flat) terrain: %v", err)
	}
	if len(layouts) != 1 {
		t.Fatalf("got %d layouts, want 1", len(layouts))
	}
	t.Logf("discovered ancient city sculk_shrieker anchor at %v waterlogged=%v on real terrain",
		layouts[0].AnchorPos, layouts[0].Waterlogged)
}

// prewarmAncientCityChunks issues the same "forceload add" box
// placeAncientCityOnce issues (idempotent - redone there harmlessly once
// this already-warm) in a patient retry loop, redialing a fresh RCON
// connection each attempt (a connection that just timed out mid-read is
// not assumed safe to reuse) rather than relying on mc-client-test-go's
// shared 10s per-Exec timeout to be long enough for a brand new, real
// (non-flat) world's first-ever generation of this area.
func prewarmAncientCityChunks(ctx context.Context, rconAddress, rconPassword string, version testenv.MinecraftVersion, center [3]float64) error {
	cx, cz := int(center[0]), int(center[2])
	m := ancientCityForceloadMargin
	cmd := fmt.Sprintf("forceload add %d %d %d %d", cx-m, cz-m, cx+m, cz+m)

	deadline := time.Now().Add(10 * time.Minute)
	var lastErr error
	for time.Now().Before(deadline) {
		rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
		if err != nil {
			return fmt.Errorf("prewarmAncientCityChunks: dial: %w", err)
		}
		resp, err := rcon.Exec(ctx, cmd)
		_ = rcon.Close()
		if err == nil {
			log.Printf("prewarmAncientCityChunks: %q -> %q", cmd, resp)
			return nil
		}
		lastErr = err
		log.Printf("prewarmAncientCityChunks: %q failed (%v), retrying - real terrain generation can take a while on first touch", cmd, err)
	}
	return fmt.Errorf("prewarmAncientCityChunks: gave up after 10m: %w", lastErr)
}
