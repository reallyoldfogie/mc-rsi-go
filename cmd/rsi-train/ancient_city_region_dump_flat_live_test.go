package main

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

// TestAncientCityPlaceForRegionDumpFlatLive is
// TestAncientCityPlaceForRegionDumpLive's flat-world counterpart, for a
// direct empirical answer to a specific question raised against
// docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md: when
// "/place structure minecraft:ancient_city" is forced into this repo's
// usual flat GeneratorSettingsDeepStoneBand preset (solid stone from
// y=-63 to y=-5), do the structure's own rooms correctly come out as air
// (the template's blocks, including its own explicit air, always
// overwrite whatever was there - confirmed by reading
// StructureTemplate.place()/process() and checking that none of
// ancient_city's own processor lists, ancient_city_generic_degradation /
// _walls_degradation / _start_degradation, apply
// BlockIgnoreStructureProcessor.IGNORE_AIR), or does some of the interior
// end up left as solid stone? Same seed/center as every other
// region-dump diagnostic in this doc set, for direct comparability -
// only the world generator differs.
func TestAncientCityPlaceForRegionDumpFlatLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see testing/mcserver_live_test.go's own doc comment for why this repo uses that gate without reading the file)")
	}

	dataDir := os.Getenv("ANCIENT_CITY_REGION_DUMP_FLAT_DIR")
	if dataDir == "" {
		t.Fatal("ANCIENT_CITY_REGION_DUMP_FLAT_DIR must be set to an absolute, empty host directory to bind-mount as /data - this test's whole point is leaving the world files there for post-mortem inspection after it ends")
	}

	port := freeTCPPortForTest(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "AncientCityRegionDumpFlat",
		Version: "1.21.11",
	}
	settings.RCON.Address = fmt.Sprintf("127.0.0.1:%d", freeTCPPortForTest(t))

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	// ANCIENT_CITY_REGION_DUMP_FLAT_CARVED=1 switches to
	// GeneratorSettingsDeepStoneBandAncientCity (an air gap carved into the
	// stone band at the structure's own measured Y range, see that
	// constant's own doc comment) instead of the original, fully-solid
	// GeneratorSettingsDeepStoneBand - default stays the original preset so
	// this test keeps reproducing the originally-reported bug unless asked
	// not to.
	generatorSettings := rsitesting.GeneratorSettingsDeepStoneBand
	presetName := "original GeneratorSettingsDeepStoneBand (fully solid stone band)"
	if os.Getenv("ANCIENT_CITY_REGION_DUMP_FLAT_CARVED") != "" {
		generatorSettings = rsitesting.GeneratorSettingsDeepStoneBandAncientCity
		presetName = "GeneratorSettingsDeepStoneBandAncientCity (air gap carved at Y=[-54,-20])"
	}

	server, err := rsitesting.EnsureServer(ctx, &settings,
		rsitesting.WithDataDir(dataDir),
		rsitesting.WithExtraEnv(map[string]string{
			"LEVEL_TYPE":         "FLAT",
			"GENERATOR_SETTINGS": generatorSettings,
		}),
	)
	if err != nil {
		t.Fatalf("EnsureServer: %v", err)
	}
	t.Cleanup(func() { _ = server.Close(context.Background()) })

	version := testenv.MinecraftVersion(server.Version)
	center := [3]float64{3008, 0, 3008}
	t.Logf("placing at center %v on flat world, preset: %s", center, presetName)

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

	t.Logf("world data left on disk at %s for post-mortem census/block inspection, center %v, flat world", dataDir, center)
}
