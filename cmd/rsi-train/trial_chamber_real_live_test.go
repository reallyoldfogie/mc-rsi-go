package main

import (
	"context"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

// freeTCPPortForTest mirrors rsitesting's own freeTCPPort (an unexported
// _test.go helper there, so it isn't importable from here) - same
// net.Listen-then-close approach.
func freeTCPPortForTest(t *testing.T) int {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("freeTCPPortForTest: %v", err)
	}
	defer func() { _ = l.Close() }()
	return l.Addr().(*net.TCPAddr).Port
}

// TestRealTrialChamberPlaceDiscoverResetLive is the live-server
// verification for trial_chamber_real.go - docs/plans/
// 28-trial-chamber-readiness.md (local to mc-rsi-trainer, untracked)
// gap 6's "real geometry" item, finished per the user's own direction to
// generate once rather than every episode. Exercises the whole pipeline
// end to end against a real server: place a real minecraft:trial_chambers
// structure, discover its real trial_spawner AND vault by scanning (no
// coordinates hand-picked anywhere in this test), confirm a second
// loadOrDiscoverRealTrialChamber call reuses the cache instead of
// re-placing/re-discovering, then reset the discovered spawner's and
// vault's blockstate+NBT and confirm each reset actually took (not just
// that the RCON call didn't error).
func TestRealTrialChamberPlaceDiscoverResetLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see testing/mcserver_live_test.go's own doc comment for why this repo uses that gate without reading the file)")
	}

	port := freeTCPPortForTest(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "RealChamberSmoke",
		Version: "1.21.11",
	}

	// Placing (~256 fresh chunks) plus a full discovery scan can take a
	// while - wider budget than this repo's narrower live tests.
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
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
	center := [3]float64{3008, 0, 3008}
	cacheFile := filepath.Join(t.TempDir(), "real-trial-chamber-layout.json")

	layout, err := loadOrDiscoverRealTrialChamber(ctx, settings.RCON.Address, settings.RCON.Password, version, center, cacheFile,
		defaultTrialChamberRealSearchRadius, defaultTrialChamberRealSearchStep, defaultTrialChamberRealMinY, defaultTrialChamberRealMaxY)
	if err != nil {
		t.Fatalf("loadOrDiscoverRealTrialChamber (first call, should place+discover): %v", err)
	}
	t.Logf("discovered real trial_spawner at %v mobType=%s normalConfig=%s ominousConfig=%s; vault at %v facing=%s", layout.SpawnerPos, layout.MobType, layout.NormalConfig, layout.OminousConfig, layout.VaultPos, layout.VaultFacing)

	if _, err := os.Stat(cacheFile); err != nil {
		t.Fatalf("expected loadOrDiscoverRealTrialChamber to write a cache file at %s: %v", cacheFile, err)
	}

	layout2, err := loadOrDiscoverRealTrialChamber(ctx, settings.RCON.Address, settings.RCON.Password, version, center, cacheFile,
		defaultTrialChamberRealSearchRadius, defaultTrialChamberRealSearchStep, defaultTrialChamberRealMinY, defaultTrialChamberRealMaxY)
	if err != nil {
		t.Fatalf("loadOrDiscoverRealTrialChamber (second call, should hit the cache): %v", err)
	}
	if layout2.SpawnerPos != layout.SpawnerPos || layout2.MobType != layout.MobType {
		t.Fatalf("cached layout %+v does not match freshly discovered layout %+v", layout2, layout)
	}

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, version)
	if err != nil {
		t.Fatalf("DialRCON: %v", err)
	}
	t.Cleanup(func() { _ = rcon.Close() })

	x, y, z := int64(layout.SpawnerPos[0]), int64(layout.SpawnerPos[1]), int64(layout.SpawnerPos[2])

	if err := resetRealTrialChamberBlocks(ctx, rcon, layout); err != nil {
		t.Fatalf("resetRealTrialChamberBlocks: %v", err)
	}

	// Blockstate (ominous/trial_spawner_state) isn't part of "data get
	// block"'s own response (confirmed throughout this repo's live
	// tests - every real response seen so far carries only block-entity
	// NBT), so verifying it needs a connected bot's own client-side
	// read, the same proven mechanism
	// testing/trial_omen_live_test.go's own GetBlockPropertiesAt check
	// already relies on - not a guess at RCON "execute if block"
	// selector syntax this repo has never exercised before.
	botSettings := settings
	botSettings.Connection.Name = "ChamberVerify"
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
	if err := teleporter.TeleportTo(ctx, layout.SpawnerPos[0], layout.SpawnerPos[1], layout.SpawnerPos[2]+1); err != nil {
		t.Fatalf("teleporting verification bot next to the spawner: %v", err)
	}

	var props map[string]string
	deadline := time.Now().Add(15 * time.Second)
	for {
		var loaded bool
		props, loaded = blockReader.GetBlockPropertiesAt(int(x), int(y), int(z))
		if loaded && len(props) > 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("GetBlockPropertiesAt never returned loaded properties for (%d,%d,%d) within budget (last: loaded=%v props=%v)", x, y, z, loaded, props)
		}
		time.Sleep(500 * time.Millisecond)
	}
	t.Logf("post-reset blockstate -> %v", props)
	if props["ominous"] != "false" || props["trial_spawner_state"] != "waiting_for_players" {
		t.Fatalf("resetRealTrialChamberBlocks did not restore ominous=false,trial_spawner_state=waiting_for_players at (%d,%d,%d): got %v", x, y, z, props)
	}

	dataResp, err := rcon.Exec(ctx, fmt.Sprintf("data get block %d %d %d", x, y, z))
	if err != nil {
		t.Fatalf("data get block after reset: %v", err)
	}
	t.Logf("post-reset block-entity NBT -> %q", dataResp)
	if got, ok := extractQuotedField(dataResp, "normal_config"); !ok || got != layout.NormalConfig {
		t.Fatalf("post-reset normal_config = %q, %v, want %q, true", got, ok, layout.NormalConfig)
	}

	vx, vy, vz := int64(layout.VaultPos[0]), int64(layout.VaultPos[1]), int64(layout.VaultPos[2])
	if err := resetRealTrialChamberVault(ctx, rcon, layout); err != nil {
		t.Fatalf("resetRealTrialChamberVault: %v", err)
	}
	if err := teleporter.TeleportTo(ctx, layout.VaultPos[0], layout.VaultPos[1], layout.VaultPos[2]+1); err != nil {
		t.Fatalf("teleporting verification bot next to the vault: %v", err)
	}

	var vaultProps map[string]string
	deadline = time.Now().Add(15 * time.Second)
	for {
		var loaded bool
		vaultProps, loaded = blockReader.GetBlockPropertiesAt(int(vx), int(vy), int(vz))
		if loaded && len(vaultProps) > 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("GetBlockPropertiesAt never returned loaded properties for vault (%d,%d,%d) within budget (last: loaded=%v props=%v)", vx, vy, vz, loaded, vaultProps)
		}
		time.Sleep(500 * time.Millisecond)
	}
	t.Logf("post-reset vault blockstate -> %v", vaultProps)
	if vaultProps["ominous"] != "false" || vaultProps["vault_state"] != "inactive" || vaultProps["facing"] != layout.VaultFacing {
		t.Fatalf("resetRealTrialChamberVault did not restore ominous=false,vault_state=inactive,facing=%s at (%d,%d,%d): got %v", layout.VaultFacing, vx, vy, vz, vaultProps)
	}

	vaultDataResp, err := rcon.Exec(ctx, fmt.Sprintf("data get block %d %d %d", vx, vy, vz))
	if err != nil {
		t.Fatalf("data get block (vault) after reset: %v", err)
	}
	t.Logf("post-reset vault block-entity NBT -> %q", vaultDataResp)
	if !strings.Contains(vaultDataResp, `id: "minecraft:vault"`) {
		t.Fatalf("post-reset vault NBT does not look like a vault: %q", vaultDataResp)
	}
}
