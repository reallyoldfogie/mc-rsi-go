package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

// TestAncientCityPlaceDiscoverResetLive is the live-server verification
// for ancient_city_real.go/ancient_city_pool.go - docs/plans/
// 29-ancient-city-readiness.md gap 6, mirroring
// TestRealTrialChamberPlaceDiscoverResetLive's own shape exactly.
// Exercises the whole pipeline end to end against a real server: place a
// real minecraft:ancient_city structure, discover its real
// minecraft:sculk_shrieker anchor by scanning (no coordinates hand-picked
// anywhere in this test), confirm a second loadOrDiscoverAncientCityPool
// call reuses the cache instead of re-placing/re-discovering, then reset
// the discovered shrieker's blockstate and confirm the reset actually
// took (not just that the RCON call didn't error).
func TestAncientCityPlaceDiscoverResetLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see testing/mcserver_live_test.go's own doc comment for why this repo uses that gate without reading the file)")
	}

	port := freeTCPPortForTest(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "AncientCitySmoke",
		Version: "1.21.11",
	}
	// Explicit RCON port, not EnsureServer's resolveRCONAddress default of
	// 25575 - found live 2026-12-15: that default collides whenever this
	// repo's own persistent dev server (docker-compose's mc-1-21-11, which
	// also binds 25575) is already running, failing container start with
	// "port is already allocated" before this test's own assertions ever
	// run.
	settings.RCON.Address = fmt.Sprintf("127.0.0.1:%d", freeTCPPortForTest(t))

	// Placing (~256 fresh chunks) plus a full discovery scan can take a
	// while - same wide budget as the trial chamber live test.
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	opts := []rsitesting.ServerOption{rsitesting.WithExtraEnv(map[string]string{
		"LEVEL_TYPE":         "FLAT",
		"GENERATOR_SETTINGS": rsitesting.GeneratorSettingsDeepStoneBandAncientCity,
		// Overriding this file's own harness-wide DIFFICULTY=peaceful
		// default (testing/mcserver.go) - peaceful blocks all hostile
		// mob spawning outright, which would silently defeat any live
		// inspection of this test's server for real Warden-spawning
		// behavior (found live 2026-12-15, docs/bugs/ancient-city-pool-
		// discovery-fails-despite-retry.md). This test itself doesn't
		// exercise mob spawning, but a kept-alive instance
		// (MC_RSI_TRAINER_KEEP_SERVER) is routinely used for exactly
		// that kind of manual inspection.
		"DIFFICULTY": "hard",
	})}
	// ANCIENT_CITY_PLACE_DISCOVER_RESET_DATA_DIR bind-mounts /data to a
	// host directory instead of this test's usual anonymous, torn-down-
	// with-the-container volume - unset by default (this test runs
	// routinely, not just for manual diagnostics), but set it to an
	// absolute, empty host directory to leave the world on disk for
	// post-mortem inspection (e.g. with cmd/ancient-city-block-sampler or
	// cmd/ancient-city-region-census) if this test's own discovery ever
	// reproduces the zero-landmarks failure documented in
	// docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md's "run
	// E" - which this test's own t.Cleanup would otherwise tear down
	// before anyone could look.
	if dataDir := os.Getenv("ANCIENT_CITY_PLACE_DISCOVER_RESET_DATA_DIR"); dataDir != "" {
		opts = append(opts, rsitesting.WithDataDir(dataDir))
	}

	// GeneratorSettingsDeepStoneBandAncientCity, not the plain
	// GeneratorSettingsDeepStoneBand: see
	// docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md - the
	// plain preset's fully solid stone band entombs the whole structure
	// (confirmed empirically, 0.0% air across its footprint), which is why
	// this test originally failed 3/3 live. The AncientCity variant carves
	// an air gap at the structure's own measured real extent so its rooms
	// are actually open.
	server, err := rsitesting.EnsureServer(ctx, &settings, opts...)
	if err != nil {
		t.Fatalf("EnsureServer: %v", err)
	}
	t.Cleanup(func() { _ = server.Close(context.Background()) })

	version := testenv.MinecraftVersion(server.Version)
	centers := ancientCityPoolCenters([3]float64{3008, 0, 3008}, 1, defaultAncientCityPoolSpacing)
	cacheFile := filepath.Join(t.TempDir(), "ancient-city-layouts.json")

	layouts, err := loadOrDiscoverAncientCityPool(ctx, settings.RCON.Address, settings.RCON.Password, version, centers, cacheFile,
		defaultAncientCitySearchRadius, defaultAncientCitySearchStep, defaultAncientCitySearchYStep, defaultAncientCityMinY, defaultAncientCityMaxY)
	if err != nil {
		t.Fatalf("loadOrDiscoverAncientCityPool (first call, should place+discover): %v", err)
	}
	if len(layouts) != 1 {
		t.Fatalf("got %d layouts, want 1", len(layouts))
	}
	layout := layouts[0]
	t.Logf("discovered ancient city sculk_shrieker anchor at %v waterlogged=%v", layout.AnchorPos, layout.Waterlogged)

	if _, err := os.Stat(cacheFile); err != nil {
		t.Fatalf("expected loadOrDiscoverAncientCityPool to write a cache file at %s: %v", cacheFile, err)
	}

	layouts2, err := loadOrDiscoverAncientCityPool(ctx, settings.RCON.Address, settings.RCON.Password, version, centers, cacheFile,
		defaultAncientCitySearchRadius, defaultAncientCitySearchStep, defaultAncientCitySearchYStep, defaultAncientCityMinY, defaultAncientCityMaxY)
	if err != nil {
		t.Fatalf("loadOrDiscoverAncientCityPool (second call, should hit the cache): %v", err)
	}
	if layouts2[0].AnchorPos != layout.AnchorPos {
		t.Fatalf("cached layout %+v does not match freshly discovered layout %+v", layouts2[0], layout)
	}

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, version)
	if err != nil {
		t.Fatalf("DialRCON: %v", err)
	}
	t.Cleanup(func() { _ = rcon.Close() })

	if err := resetAncientCityBlocks(ctx, rcon, layout); err != nil {
		t.Fatalf("resetAncientCityBlocks: %v", err)
	}

	// Blockstate properties aren't part of "data get block"'s own
	// response (same limitation the trial chamber live test's own
	// comment names), so verifying the reset took needs a connected
	// bot's own client-side read, the proven GetBlockPropertiesAt
	// mechanism.
	botSettings := settings
	botSettings.Connection.Name = "AncientVerify"
	a, err := connectAgent(ctx, botSettings, "", t.TempDir())
	if err != nil {
		t.Fatalf("connectAgent: %v", err)
	}
	t.Cleanup(func() { closeConnectedAgent(a) })
	blockReader, ok := a.(interface {
		GetBlockPropertiesAt(ix, iy, iz int) (props map[string]string, loaded bool)
	})
	if !ok {
		t.Fatalf("connected agent does not satisfy GetBlockPropertiesAt")
	}
	teleporter, ok := a.(interface {
		TeleportTo(ctx context.Context, x, y, z float64) error
	})
	if !ok {
		t.Fatalf("connected agent does not satisfy TeleportTo")
	}
	origin := ancientCityResetOrigin(layout)
	if err := teleporter.TeleportTo(ctx, origin[0], origin[1], origin[2]); err != nil {
		t.Fatalf("teleporting verification bot to the anchor's own ResetOrigin: %v", err)
	}

	x, y, z := int(layout.AnchorPos[0]), int(layout.AnchorPos[1]), int(layout.AnchorPos[2])
	var props map[string]string
	deadline := time.Now().Add(15 * time.Second)
	for {
		var loaded bool
		props, loaded = blockReader.GetBlockPropertiesAt(x, y, z)
		if loaded && len(props) > 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("GetBlockPropertiesAt never returned loaded properties for (%d,%d,%d) within budget (last: loaded=%v props=%v)", x, y, z, loaded, props)
		}
		time.Sleep(500 * time.Millisecond)
	}
	t.Logf("post-reset blockstate -> %v", props)
	if props["can_summon"] != "true" || props["shrieking"] != "false" {
		t.Fatalf("resetAncientCityBlocks did not restore can_summon=true,shrieking=false at (%d,%d,%d): got %v", x, y, z, props)
	}
}
