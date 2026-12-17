package main

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

// ancientCityLocateCoordsRe matches vanilla's "/locate structure" success
// message's bracketed "[x, y, z]" coordinate text (LocateCommand.sendCoordinates,
// "chat.coordinates") - Y is always the literal "~" for a structure locate
// (LocateCommand.executeLocateStructure passes includeY=false), so only X/Z
// are captured.
var ancientCityLocateCoordsRe = regexp.MustCompile(`\[(-?\d+), ~, (-?\d+)\]`)

// TestAncientCityLocateNaturalGenerationLive is this session's decisive
// test of the terrain-adaptation-timing theory in
// docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md's newest
// update: every prior diagnostic forced the structure into an arbitrary
// location via "/place structure" against terrain that had already been
// fully shaped by an earlier "forceload add" with no ancient-city
// awareness, which (per decompiled Structure.java/StructureWeightSampler)
// skips the structure's own "beard_box" terrain-adaptation carve-out -
// that carve-out only runs if a StructureStart is known for a chunk
// *before* its noise/terrain shaping happens, which natural generation
// guarantees but forced placement-after-the-fact cannot.
//
// This test instead uses "/locate structure minecraft:ancient_city", which
// (per decompiled LocateCommand.executeLocateStructure ->
// ChunkGenerator.locateStructure) runs the *same* real biome/placement
// eligibility checks natural generation itself uses, to find a genuinely
// eligible coordinate - then simply forceloads that area with no manual
// "/place structure" call at all, so the chunk there generates through
// the normal, correctly-ordered pipeline (terrain shaping sees the real
// structure start before it runs; the structure's own placement, and the
// ancient_city/deep_dark biome's sculk decoration passes, all happen
// exactly as they would for a player walking up to a real one).
//
// This requires GENERATE_STRUCTURES=true, overriding
// testing/mcserver.go's own test-harness default of "false" (confirmed by
// reading that file: it exists specifically to suppress *natural*
// structure generation noise, e.g. villages/mineshafts, for RL episodes -
// but it also gates ChunkGenerator.generateFeatures's own
// structureStart.place() call, confirmed via decompiled source, which
// would otherwise silently skip ever placing the very structure this test
// is trying to observe generate naturally). None of the other
// region-dump/census diagnostics so far were affected by this flag, since
// they all used "/place structure" (PlaceCommand.java has no reference to
// shouldGenerateStructures at all) - this is the first diagnostic this
// session where it actually matters.
func TestAncientCityLocateNaturalGenerationLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see testing/mcserver_live_test.go's own doc comment for why this repo uses that gate without reading the file)")
	}

	dataDir := os.Getenv("ANCIENT_CITY_LOCATE_DUMP_DIR")
	if dataDir == "" {
		t.Fatal("ANCIENT_CITY_LOCATE_DUMP_DIR must be set to an absolute, empty host directory to bind-mount as /data - this test's whole point is leaving the world files there for post-mortem census")
	}

	port := freeTCPPortForTest(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "AncientCityLocateDiag",
		Version: "1.21.11",
	}
	settings.RCON.Address = fmt.Sprintf("127.0.0.1:%d", freeTCPPortForTest(t))

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()

	seed := envStringOr("ANCIENT_CITY_LOCATE_DUMP_SEED", "4242424242")
	server, err := rsitesting.EnsureServer(ctx, &settings,
		rsitesting.WithDataDir(dataDir),
		rsitesting.WithExtraEnv(map[string]string{
			"SEED":                seed,
			"GENERATE_STRUCTURES": "true",
		}),
	)
	if err != nil {
		t.Fatalf("EnsureServer: %v", err)
	}
	t.Cleanup(func() { _ = server.Close(context.Background()) })

	version := testenv.MinecraftVersion(server.Version)

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, version)
	if err != nil {
		t.Fatalf("DialRCON: %v", err)
	}

	var locateResp string
	deadline := time.Now().Add(2 * time.Minute)
	for {
		locateResp, err = rcon.Exec(ctx, "locate structure minecraft:ancient_city")
		if err == nil {
			break
		}
		if time.Now().After(deadline) {
			rcon.Close()
			t.Fatalf("locate structure minecraft:ancient_city: gave up after retries: %v", err)
		}
		t.Logf("locate structure minecraft:ancient_city failed (%v), retrying", err)
		time.Sleep(2 * time.Second)
		rcon.Close()
		rcon, err = agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, version)
		if err != nil {
			t.Fatalf("DialRCON (retry): %v", err)
		}
	}
	rcon.Close()
	t.Logf("locate structure minecraft:ancient_city -> %q", locateResp)

	m := ancientCityLocateCoordsRe.FindStringSubmatch(locateResp)
	if m == nil {
		t.Fatalf("could not parse coordinates out of locate response %q", locateResp)
	}
	x, err := strconv.Atoi(m[1])
	if err != nil {
		t.Fatalf("parsing located X %q: %v", m[1], err)
	}
	z, err := strconv.Atoi(m[2])
	if err != nil {
		t.Fatalf("parsing located Z %q: %v", m[2], err)
	}
	center := [3]float64{float64(x), 0, float64(z)}
	t.Logf("locate found an eligible ancient_city at x=%d z=%d - forceloading that area with NO /place structure call, to let it generate naturally", x, z)

	if err := prewarmAncientCityChunks(ctx, settings.RCON.Address, settings.RCON.Password, version, center); err != nil {
		t.Fatalf("prewarmAncientCityChunks: %v", err)
	}

	rcon, err = agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, version)
	if err != nil {
		t.Fatalf("DialRCON: %v", err)
	}
	defer rcon.Close()

	resp, err := rcon.Exec(ctx, "save-all flush")
	if err != nil {
		t.Fatalf("save-all flush: %v", err)
	}
	t.Logf("save-all flush -> %q", resp)

	t.Logf("world data left on disk at %s for post-mortem census (run cmd/ancient-city-region-census against it, centered at x=%d z=%d), seed=%s", dataDir, x, z, seed)
}
