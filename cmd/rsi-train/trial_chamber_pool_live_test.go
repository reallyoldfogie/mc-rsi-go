package main

import (
	"context"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

// TestRealTrialChamberPoolPlaceDiscoverLive is the live-server
// verification for trial_chamber_pool.go - docs/plans/
// 28-trial-chamber-readiness.md (local to mc-rsi-trainer, untracked) gap
// 6's multi-chamber pass. Places and discovers a small pool of real
// chambers (3 - enough to prove "more than one" without the ~256-chunk
// generation cost of a production-sized pool), confirms every chamber is
// distinct and a cache round-trip reuses all of them, then exercises the
// allocator end to end: two simulated concurrent draws never land on the
// same occupied chamber, and a full acquire -> reset -> release ->
// reacquire cycle works against the real server (mirroring
// TestRealTrialChamberPlaceDiscoverResetLive's own single-chamber
// reset verification, just reached through the pool instead of a fixed
// layout).
func TestRealTrialChamberPoolPlaceDiscoverLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see testing/mcserver_live_test.go's own doc comment for why this repo uses that gate without reading the file)")
	}

	port := freeTCPPortForTest(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "ChamberPoolSmoke",
		Version: "1.21.11",
	}

	// 3 chambers' worth of placement+discovery is roughly 3x
	// TestRealTrialChamberPlaceDiscoverResetLive's own single-chamber
	// budget.
	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Minute)
	defer cancel()

	server, err := rsitesting.EnsureServer(ctx, &settings, rsitesting.WithExtraEnv(map[string]string{
		"LEVEL_TYPE":         "FLAT",
		"GENERATOR_SETTINGS": rsitesting.GeneratorSettingsDeepStoneBand,
	}))
	if err != nil {
		t.Fatalf("EnsureServer: %v", err)
	}
	t.Cleanup(func() { _ = server.Close(context.Background()) })

	version := testenv.MinecraftVersion(server.Version)
	const poolSize = 3
	centers := trialChamberPoolCenters([3]float64{3008, 0, 3008}, poolSize, defaultTrialChamberRealPoolSpacing)
	cacheFile := filepath.Join(t.TempDir(), "real-trial-chamber-pool.json")

	layouts, err := loadOrDiscoverRealTrialChamberPool(ctx, settings.RCON.Address, settings.RCON.Password, version, centers, cacheFile,
		defaultTrialChamberRealSearchRadius, defaultTrialChamberRealSearchStep, defaultTrialChamberRealMinY, defaultTrialChamberRealMaxY)
	if err != nil {
		t.Fatalf("loadOrDiscoverRealTrialChamberPool (first call, should place+discover every chamber): %v", err)
	}
	if len(layouts) != poolSize {
		t.Fatalf("got %d layouts, want %d", len(layouts), poolSize)
	}
	seenSpawners := map[[3]float64]bool{}
	for i, l := range layouts {
		t.Logf("chamber %d: spawner %v mobType=%s; vault %v facing=%s", i, l.SpawnerPos, l.MobType, l.VaultPos, l.VaultFacing)
		if seenSpawners[l.SpawnerPos] {
			t.Fatalf("chamber %d's spawner position %v was already seen in another chamber - chambers should be distinct", i, l.SpawnerPos)
		}
		seenSpawners[l.SpawnerPos] = true
		if l.Center != centers[i] {
			t.Errorf("chamber %d's Center = %v, want %v", i, l.Center, centers[i])
		}
	}

	if _, err := os.Stat(cacheFile); err != nil {
		t.Fatalf("expected loadOrDiscoverRealTrialChamberPool to write a cache file at %s: %v", cacheFile, err)
	}

	layouts2, err := loadOrDiscoverRealTrialChamberPool(ctx, settings.RCON.Address, settings.RCON.Password, version, centers, cacheFile,
		defaultTrialChamberRealSearchRadius, defaultTrialChamberRealSearchStep, defaultTrialChamberRealMinY, defaultTrialChamberRealMaxY)
	if err != nil {
		t.Fatalf("loadOrDiscoverRealTrialChamberPool (second call, should hit the cache for every chamber): %v", err)
	}
	for i := range layouts {
		if layouts2[i].SpawnerPos != layouts[i].SpawnerPos || layouts2[i].MobType != layouts[i].MobType {
			t.Fatalf("chamber %d: cached layout %+v does not match freshly discovered layout %+v", i, layouts2[i], layouts[i])
		}
	}

	// Allocator correctness against the real, discovered layouts: two
	// simulated bots never draw the same occupied chamber.
	pool := newTrialChamberPool(layouts)
	rngA := rand.New(rand.NewPCG(1, 1))
	rngB := rand.New(rand.NewPCG(2, 2))
	idxA, _, okA := pool.acquire(rngA)
	idxB, _, okB := pool.acquire(rngB)
	if !okA || !okB {
		t.Fatalf("expected both acquires to succeed with a pool of %d chambers: okA=%v okB=%v", poolSize, okA, okB)
	}
	if idxA == idxB {
		t.Fatalf("both acquires returned the same index %d", idxA)
	}
	pool.release(idxA)
	pool.release(idxB)

	// Full acquire -> reset -> release -> reacquire cycle against the
	// real server, mirroring TestRealTrialChamberPlaceDiscoverResetLive's
	// own single-chamber reset verification.
	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, version)
	if err != nil {
		t.Fatalf("DialRCON: %v", err)
	}
	t.Cleanup(func() { _ = rcon.Close() })

	rngC := rand.New(rand.NewPCG(3, 3))
	idxC, layoutC, ok := pool.acquire(rngC)
	if !ok {
		t.Fatalf("acquire after releasing both A and B: ok = false, want true")
	}

	if err := resetRealTrialChamberBlocks(ctx, rcon, layoutC); err != nil {
		t.Fatalf("resetRealTrialChamberBlocks: %v", err)
	}
	if err := resetRealTrialChamberVault(ctx, rcon, layoutC); err != nil {
		t.Fatalf("resetRealTrialChamberVault: %v", err)
	}

	botSettings := settings
	botSettings.Connection.Name = "PoolVerifyBot"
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
	if err := teleporter.TeleportTo(ctx, layoutC.SpawnerPos[0], layoutC.SpawnerPos[1], layoutC.SpawnerPos[2]+1); err != nil {
		t.Fatalf("teleporting verification bot next to the assigned chamber's spawner: %v", err)
	}

	x, y, z := int(layoutC.SpawnerPos[0]), int(layoutC.SpawnerPos[1]), int(layoutC.SpawnerPos[2])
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
	if props["ominous"] != "false" || props["trial_spawner_state"] != "waiting_for_players" {
		t.Fatalf("resetRealTrialChamberBlocks did not restore ominous=false,trial_spawner_state=waiting_for_players at (%d,%d,%d): got %v", x, y, z, props)
	}

	pool.release(idxC)
	// idxA and idxB were already released above, so the whole pool (not
	// just idxC) is free here - any index is a valid reacquire, this
	// only checks that releasing genuinely makes a chamber available
	// again rather than leaving it stuck occupied.
	if _, _, ok := pool.acquire(rand.New(rand.NewPCG(4, 4))); !ok {
		t.Fatalf("reacquire after release: ok = false, want true (release should make a chamber available again)")
	}

	// applyChamberAssignment end to end against this same pool/layout,
	// confirming the exact override shape connectEnvironmentRange's own
	// TaskSelector closure would produce for a trial_spawner_clear draw.
	held := -1
	var override rlenv.TaskOverride
	assigned := applyChamberAssignment(&override, "trial_spawner_clear", pool, rand.New(rand.NewPCG(5, 5)), &held)
	if assigned == nil {
		t.Fatalf("applyChamberAssignment returned nil - expected a free chamber to still be available")
	}
	if override.ResetOrigin == nil || *override.ResetOrigin != assigned.SpawnerPos {
		t.Fatalf("override.ResetOrigin = %v, want &%v (assigned.SpawnerPos)", override.ResetOrigin, assigned.SpawnerPos)
	}
	if override.CombatTargetMobType != assigned.MobType {
		t.Fatalf("override.CombatTargetMobType = %q, want %q (assigned chamber's own discovered mob type)", override.CombatTargetMobType, assigned.MobType)
	}
	pool.release(held)
}
