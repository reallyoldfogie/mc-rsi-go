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

// TestSeedTrialChamberStructuresLive is the live-server verification
// cmd/rsi-train/trial_chamber_seed_test.go's own fake-RCON tests can't
// provide: whether a real Minecraft server actually accepts the exact
// /setblock command text for the hand-authored trial_spawner/vault
// blocks in cmd/rsi-train/trial_chamber_seed.go (docs/plans/
// 28-trial-chamber-readiness.md gap 6, local to mc-rsi-trainer and
// untracked). Deliberately reimplements the same tiny setblock call
// cmd/rsi-train's own placeOneBlock uses, rather than importing that
// function directly - it lives in package main (cmd/rsi-train), which
// this package can't import. The block/property/NBT values below must
// stay in sync with trial_chamber_seed.go's own zombieTrialSpawnerBlock/
// plainVaultBlock by hand (both are hand-authored, independent of any
// decoded file, so there's nothing to keep in sync automatically) -
// see this test's own assertions for what's actually being checked.
func TestSeedTrialChamberStructuresLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see mcserver_live_test.go's own doc comment for why this package uses that gate without reading the file)")
	}

	port := freeTCPPort(t)
	settings := mcconfig.Settings{
		Connection: mcconfig.ConnectionSettings{
			Address: fmt.Sprintf("127.0.0.1:%d", port),
			Offline: true,
			// Pinned to the actual training server's own version
			// (confirmed 2026-12-07, see docs/plans/
			// 28-trial-chamber-readiness.md's "Resolved" section) rather
			// than EnsureServer's own defaultServerVersion (1.21.5) - a
			// vault/trial_spawner config field's exact name is exactly
			// the kind of thing that can differ release to release.
			Version: "1.21.11",
		},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	server, err := EnsureServer(ctx, &settings)
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = server.Close(context.Background())
	})

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, testenv.MinecraftVersion(server.Version))
	require.NoError(t, err)
	t.Cleanup(func() { _ = rcon.Close() })

	// Mirrors cmd/rsi-train's own forceLoadCloneTemplateArea: nothing
	// (no player) ever stands near either placement position below, so
	// without this each /setblock fails with "That position is not
	// loaded" - confirmed live 2026-12-11.
	forceloadResp, err := rcon.Exec(ctx, "forceload add -10 -10 40 10")
	require.NoError(t, err)
	t.Logf("forceload add -> %q", forceloadResp)

	spawnerCmd := `minecraft:trial_spawner[ominous=false,trial_spawner_state=waiting_for_players]` +
		`{"id":"minecraft:trial_spawner","normal_config":"minecraft:trial_chamber/melee/zombie/normal","ominous_config":"minecraft:trial_chamber/melee/zombie/ominous"}`
	resp, err := rcon.SetBlock(ctx, 0, -60, 0, spawnerCmd, "replace").Exec(ctx)
	require.NoError(t, err)
	t.Logf("setblock trial_spawner -> %q", resp)
	require.NotContains(t, resp, "not loaded")

	data, err := rcon.Exec(ctx, "data get block 0 -60 0")
	require.NoError(t, err)
	t.Logf("data get block (trial_spawner) -> %q", data)
	for _, want := range []string{
		`id: "minecraft:trial_spawner"`,
		"normal_config",
		"minecraft:trial_chamber/melee/zombie/normal",
	} {
		require.True(t, strings.Contains(data, want), "data get block response %q missing %q", data, want)
	}

	// loot_table is deliberately not checked in the vault readback below
	// even though the command sets it explicitly
	// ("minecraft:chests/trial_chambers/reward") - confirmed live
	// 2026-12-11 that the server's own /data get block dump omits it:
	// decompiled source (mc-data-gen's extractedSrc/1.21.11/net/
	// minecraft/block/vault/VaultConfig.java) shows loot_table is a
	// lenientOptionalFieldOf whose own DEFAULT is exactly
	// LootTables.TRIAL_CHAMBERS_REWARD_CHEST ("chests/trial_chambers/
	// reward") - the same value this block sets - so the record codec's
	// own lenient-optional encoder omits re-serializing a value that
	// already equals its default. The command is still accepted and
	// applied correctly; this is vanilla's own normal behavior, not a
	// sign anything was dropped.
	vaultCmd := `minecraft:vault[facing=north,ominous=false,vault_state=inactive]` +
		`{"id":"minecraft:vault","config":{"key_item":{"id":"minecraft:trial_key","count":1},"loot_table":"minecraft:chests/trial_chambers/reward"}}`
	resp, err = rcon.SetBlock(ctx, 20, -60, 0, vaultCmd, "replace").Exec(ctx)
	require.NoError(t, err)
	t.Logf("setblock vault -> %q", resp)
	require.NotContains(t, resp, "not loaded")

	data, err = rcon.Exec(ctx, "data get block 20 -60 0")
	require.NoError(t, err)
	t.Logf("data get block (vault) -> %q", data)
	for _, want := range []string{
		`id: "minecraft:vault"`,
		`key_item: {count: 1, id: "minecraft:trial_key"}`,
	} {
		require.True(t, strings.Contains(data, want), "data get block response %q missing %q", data, want)
	}
}
