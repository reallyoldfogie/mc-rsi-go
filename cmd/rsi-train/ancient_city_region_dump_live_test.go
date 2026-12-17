package main

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

// envFloatOr parses ANCIENT_CITY_REGION_DUMP_CENTER_X/Z overrides (used to
// place several independent structures for the same diagnostic without
// needing a separate test function per center) - see
// TestAncientCityPlaceForRegionDumpLive's own doc comment for why multiple
// independent placements matter here.
func envFloatOr(name string, def float64) float64 {
	v := os.Getenv(name)
	if v == "" {
		return def
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		panic(fmt.Sprintf("%s: %v", name, err))
	}
	return f
}

func envStringOr(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}

// TestAncientCityPlaceForRegionDumpLive is a one-off diagnostic for
// docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md, prompted by
// a direct challenge to every RCON-polling-based census so far: rather than
// probing individual coordinates over RCON (slow, and already shown once
// this session to be a source of its own classification bugs - see
// TestAncientCityBlockEntityCensusLive's history), this test places the
// same structure (same seed+center as every other diagnostic in this file
// set, for direct comparability) against a server whose /data is bind-
// mounted to a real host directory, then issues "save-all flush" so every
// touched chunk is written to its .mca region file on disk before the
// container is torn down. A separate, standalone tool
// (cmd/rsi-train/ancient-city-region-census, or the equivalent script run
// from the scratchpad) then reads those region files directly via
// github.com/Tnze/go-mc/save - the same library mc-terrain-maps-go already
// uses for its own region-file reading - to get an authoritative,
// RCON-independent census of every block entity actually written to disk,
// to cross-check against every RCON-based result so far (most pointedly:
// TestAncientCityBlockEntityCensusLive's finding of exactly one block
// entity, the known spawner, anywhere in an 80-block radius).
func TestAncientCityPlaceForRegionDumpLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see testing/mcserver_live_test.go's own doc comment for why this repo uses that gate without reading the file)")
	}

	dataDir := os.Getenv("ANCIENT_CITY_REGION_DUMP_DIR")
	if dataDir == "" {
		t.Fatal("ANCIENT_CITY_REGION_DUMP_DIR must be set to an absolute, empty host directory to bind-mount as /data - this test's whole point is leaving the world files there for post-mortem inspection after it ends")
	}

	port := freeTCPPortForTest(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "AncientCityRegionDump",
		Version: "1.21.11",
	}
	settings.RCON.Address = fmt.Sprintf("127.0.0.1:%d", freeTCPPortForTest(t))

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()

	seed := envStringOr("ANCIENT_CITY_REGION_DUMP_SEED", "4242424242")
	server, err := rsitesting.EnsureServer(ctx, &settings,
		rsitesting.WithDataDir(dataDir),
		rsitesting.WithExtraEnv(map[string]string{
			"SEED": seed,
		}),
	)
	if err != nil {
		t.Fatalf("EnsureServer: %v", err)
	}
	t.Cleanup(func() { _ = server.Close(context.Background()) })

	version := testenv.MinecraftVersion(server.Version)
	center := [3]float64{
		envFloatOr("ANCIENT_CITY_REGION_DUMP_CENTER_X", 3008),
		0,
		envFloatOr("ANCIENT_CITY_REGION_DUMP_CENTER_Z", 3008),
	}
	t.Logf("placing at center %v with seed %q", center, seed)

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
	defer rcon.Close()

	resp, err := rcon.Exec(ctx, "save-all flush")
	if err != nil {
		t.Fatalf("save-all flush: %v", err)
	}
	t.Logf("save-all flush -> %q", resp)
	// save-all is asynchronous server-side; give it a moment before the
	// container (and its RCON connection) goes away.
	time.Sleep(5 * time.Second)

	t.Logf("world data left on disk at %s for post-mortem region-file inspection (seed=%s, structure placed at %v)", dataDir, seed, center)
}
