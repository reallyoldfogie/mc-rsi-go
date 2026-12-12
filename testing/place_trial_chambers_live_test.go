package testing

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	"github.com/stretchr/testify/require"
)

// TestPlaceVanillaTrialChambersStructureLive is the live-server check for
// docs/plans/28-trial-chamber-readiness.md (local to mc-rsi-trainer and
// untracked) gap 6's open "real geometry" item: can a real, full,
// vanilla-generated Trial Chamber (the actual jigsaw-assembled copper/
// tuff architecture, not just the two functional blocks
// cmd/rsi-train/trial_chamber_seed.go hand-places) be produced at a
// chosen location via RCON, without extracting or redistributing any
// Mojang asset data - the exact problem that forced that hand-authored
// fallback in the first place (see the plan's gap 6 section's own git-
// history note)?
//
// "/place structure <id> <pos>" (PlaceCommand.java, decompiled
// 1.21.11 server source, source-confirmed) runs
// Structure.createStructureStart + StructureStart.place - the identical
// code path the chunk generator itself uses for natural world
// generation. Nothing is captured or committed anywhere; the server
// generates the structure live, from its own bundled code, exactly as if
// a player had walked into a fresh chunk and triggered it naturally.
// The command's own success/failure feedback already checks
// structureStart.hasChildren() server-side (same file), so a clean
// "Generated structure" RCON response is a direct, vanilla-verified
// signal that real pieces were placed - not something this test has to
// re-derive by scanning for blocks itself.
//
// data/minecraft/worldgen/structure/trial_chambers.json (extracted from
// the same server jar every other live test in this package already
// relies on for version data) gives the one number that matters for
// sizing the forceload call up front: max_distance_from_center: 116 -
// the structure's pieces can land up to 116 blocks from the given origin
// in any horizontal direction. ForceLoadCommand.java's own MAX_CHUNKS=256
// caps a single "forceload add" call, so the box below (±120 blocks,
// chunk-aligned) is the largest square that both covers that 116-block
// bound with margin and still fits in one call (16x16=256 chunks
// exactly - ForceLoadCommand.java's own check is "> 256", so 256 itself
// is allowed).
func TestPlaceVanillaTrialChambersStructureLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see mcserver_live_test.go's own doc comment for why this package uses that gate without reading the file)")
	}

	port := freeTCPPort(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "PlaceChamberSmoke",
		Version: "1.21.11",
	}

	// Generating up to 256 previously-untouched chunks (terrain plus the
	// structure itself) is slower than this package's other, narrower
	// live tests - a wider budget than their usual 5 minutes.
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()

	server, err := EnsureServer(ctx, &settings, WithExtraEnv(map[string]string{
		"LEVEL_TYPE":         "FLAT",
		"GENERATOR_SETTINGS": GeneratorSettingsDeepStoneBand,
	}))
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = server.Close(context.Background())
	})

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, testenv.MinecraftVersion(server.Version))
	require.NoError(t, err)
	t.Cleanup(func() { _ = rcon.Close() })

	// Chunk-aligned (3008 = 188*16) and far from (0,0,0) - every other
	// live test in this package works near the origin; a distant,
	// dedicated point avoids any chance of this test's own 256-chunk
	// forceload area ever overlapping another's, same spacing
	// discipline parallelenv/pvp already use for their own working
	// areas.
	const centerX, centerZ = 3008, 3008
	// Y is accepted by the command's own 3-arg syntax but unused for
	// vertical placement - trial_chambers.json's own start_height
	// (uniform, -40 to -20 absolute) decides that internally
	// (PlaceCommand.java's executePlaceStructure only derives a
	// ChunkPos, an X/Z value, from the given BlockPos). 0 is just a
	// syntactically valid placeholder.
	const placeY = 0
	const margin = 120

	forceloadResp, err := rcon.Exec(ctx, fmt.Sprintf(
		"forceload add %d %d %d %d",
		centerX-margin, centerZ-margin, centerX+margin, centerZ+margin,
	))
	require.NoError(t, err)
	t.Logf("forceload add -> %q", forceloadResp)
	require.NotContains(t, forceloadResp, "Too many chunks",
		"forceload box exceeded ForceLoadCommand.java's own 256-chunk MAX_CHUNKS limit - margin/alignment math above is wrong")

	placeCmd := fmt.Sprintf("place structure minecraft:trial_chambers %d %d %d", centerX, placeY, centerZ)

	// setChunkForced (ForceLoadCommand.java) only marks chunk tickets;
	// actually generating up to 256 fresh chunks before PlaceCommand's
	// own throwOnUnloadedPos considers them "loaded" takes real time -
	// retry on exactly that failure text (argument.pos.unloaded, same
	// server jar's en_us.json) rather than guessing a fixed sleep.
	var placeResp string
	deadline := time.Now().Add(5 * time.Minute)
	for {
		placeResp, err = rcon.Exec(ctx, placeCmd)
		require.NoError(t, err)
		if !strings.Contains(placeResp, "not loaded") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("chunks around (%d, %d) never finished loading/generating within budget; last response: %q", centerX, centerZ, placeResp)
		}
		t.Logf("place structure -> %q (chunks still loading, retrying)", placeResp)
		time.Sleep(5 * time.Second)
	}
	t.Logf("place structure minecraft:trial_chambers -> %q", placeResp)

	// commands.place.structure.failed/.success (en_us.json, same server
	// jar) - "Failed to place structure" vs "Generated structure
	// "<id>" at <x>, <y>, <z>". Checking the real text rather than just
	// require.NoError: the command can run successfully (no RCON/
	// network error) and still report vanilla's own generation failure
	// (structureStart.hasChildren() == false).
	require.NotContains(t, placeResp, "Failed to place structure",
		"vanilla itself reports no structure pieces were generated - trial_chambers may need a biome this flat world doesn't have, or a wider forceload margin")
	require.Contains(t, placeResp, "Generated structure",
		"unexpected RCON response shape - not vanilla's own documented success or failure text")

	t.Logf("real vanilla Trial Chamber generated at (%d, ?, %d) via /place structure - resolves docs/plans/28 gap 6's open \"real geometry\" item without redistributing any Mojang asset data", centerX, centerZ)
}
