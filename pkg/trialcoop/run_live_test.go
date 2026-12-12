package trialcoop

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	crlconfig "github.com/reallyoldfogie/cRL-go/pkg/config"
	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	_ "github.com/reallyoldfogie/mc-agent/handler_versions" // registers version-specific packet handlers - pkg/pvp/run_live_test.go does the same, for the same reason (this test lives outside cmd/rsi-train, which already does this in production).
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	"github.com/stretchr/testify/require"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/pvp"
	rsitesting "github.com/reallyoldfogie/mc-rsi-trainer/testing"
)

func writeJSONFile(t *testing.T, path string, v any) {
	t.Helper()
	data, err := json.MarshalIndent(v, "", "  ")
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, data, 0o644))
}

// TestRunCompletesOneCooperativeRoundAgainstLiveServerLive mirrors
// pkg/pvp's own TestRunCompletesOneMatchAgainstLiveServerLive: drives the
// real RunWithObservability entrypoint (not a re-implemented copy)
// through a short, bounded cooperative run with 2 managed bots sharing
// one chamber, against a real, auto-launched Minecraft server
// (rsitesting.EnsureServer) - proving the new mechanism this gap adds
// (ChamberArena's shared /clone+teleport reset, synchronized via
// pvp.MatchBarrier across two independent learners) works end to end.
//
// Scope, deliberately bounded (same "smoke, not a learning-quality claim"
// convention pvp's own live test states explicitly): this seeds the real
// trial_spawner/vault blocks (same hand-authored command text as
// testing/trial_chamber_seed_live_test.go/cmd/rsi-train/trial_chamber_seed.go's
// zombieTrialSpawnerBlock/plainVaultBlock - duplicated here for the same
// reason that test duplicates them, since both live in packages this one
// can't import) into a dedicated source region, and confirms the shared
// per-round clone actually copies them, correctly, to the chamber's own
// destination. It does NOT wait for vanilla's own trial-spawner activation
// (nearby-player detection -> wave release -> cooldown) or a vault
// unlock - within a short bounded run that would be slow and flaky,
// dependent on vanilla mob-spawning AI timing rather than this gap's own
// new code. Proving the full cooperative wave-clear/per-player-vault-payout
// path end to end would need a much longer, separately gated run.
func TestRunCompletesOneCooperativeRoundAgainstLiveServerLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping live pkg/trialcoop smoke test")
	}

	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: "127.0.0.1:34611",
		Offline: true,
		Name:    "TrialCoopSmokeBase",
		// Pinned to the actual training server's own version (confirmed
		// 2026-12-07, docs/plans/28-trial-chamber-readiness.md's
		// "Resolved" section) - a vault/trial_spawner config field's exact
		// name is exactly the kind of thing that can differ release to
		// release.
		Version: "1.21.11",
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	// Flat, decoration-free world - same reasoning as pvp's own live
	// test: ResetOrigin is config-declared here (not derived from a live
	// bot's spawn point, unlike pvp's own origin resolution), but the
	// chamber's own destination still needs predictable, flat ground for
	// the clone target and spawner/vault placement to land cleanly.
	server, err := rsitesting.EnsureServer(ctx, &settings, rsitesting.WithExtraEnv(map[string]string{
		"LEVEL_TYPE":         "FLAT",
		"GENERATOR_SETTINGS": rsitesting.GeneratorSettingsDeepStoneBand,
	}))
	require.NoError(t, err)
	defer func() { _ = server.Close(context.Background()) }()

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, testenv.MinecraftVersion(server.Version))
	require.NoError(t, err)
	defer func() { _ = rcon.Close() }()

	// Source template centroid (10,-60,0): the spawner/vault below sit at
	// (0,-60,0)/(20,-60,0), both within a radius-16 box centered there.
	// Destination is offset +2000 in X only, well clear of any solo
	// training working area this same server might otherwise host.
	const (
		sourceCenterX, sourceCenterY, sourceCenterZ = 10, -60, 0
		destCenterX, destCenterY, destCenterZ       = 2010, -60, 0
		xOffset                                     = destCenterX - sourceCenterX
	)

	_, err = rcon.Exec(ctx, fmt.Sprintf("forceload add %d %d %d %d", sourceCenterX-20, sourceCenterZ-20, sourceCenterX+20, sourceCenterZ+20))
	require.NoError(t, err)
	_, err = rcon.Exec(ctx, fmt.Sprintf("forceload add %d %d %d %d", destCenterX-20, destCenterZ-20, destCenterX+20, destCenterZ+20))
	require.NoError(t, err)

	// Hand-authored, same exact command text as
	// testing/trial_chamber_seed_live_test.go/cmd/rsi-train/trial_chamber_seed.go's
	// zombieTrialSpawnerBlock/plainVaultBlock - keep these three files in
	// sync by hand if either ever changes (all independently hand-authored,
	// nothing decoded from a file to keep them in sync automatically).
	spawnerCmd := `minecraft:trial_spawner[ominous=false,trial_spawner_state=waiting_for_players]` +
		`{"id":"minecraft:trial_spawner","normal_config":"minecraft:trial_chamber/melee/zombie/normal","ominous_config":"minecraft:trial_chamber/melee/zombie/ominous"}`
	resp, err := rcon.SetBlock(ctx, 0, -60, 0, spawnerCmd, "replace").Exec(ctx)
	require.NoError(t, err)
	require.NotContains(t, resp, "not loaded")

	vaultCmd := `minecraft:vault[facing=north,ominous=false,vault_state=inactive]` +
		`{"id":"minecraft:vault","config":{"key_item":{"id":"minecraft:trial_key","count":1},"loot_table":"minecraft:chests/trial_chambers/reward"}}`
	resp, err = rcon.SetBlock(ctx, 20, -60, 0, vaultCmd, "replace").Exec(ctx)
	require.NoError(t, err)
	require.NotContains(t, resp, "not loaded")

	dir := t.TempDir()
	mcConfigPath := filepath.Join(dir, "mc-agent-config.json")
	writeJSONFile(t, mcConfigPath, settings)

	// Deliberately tiny, same reasoning as pvp's own live smoke test: a
	// live bot's Step is a real network round trip, not a toy in-memory
	// environment.
	trainerConfigPath := filepath.Join(dir, "trainer-config.json")
	writeJSONFile(t, trainerConfigPath, crlconfig.Settings{
		RolloutSize: 2, EpisodeLen: 30, Gamma: 0.99, LearningRate: 0.05,
		GridSize: 1, HiddenSize: 8, Seed: 42, Workers: 1,
		ClipEpsilon: 0.2, EntropyCoef: 0.01, ValueCoef: 0.5, GAELambda: 0.95,
		PPOEpochs: 1, MinibatchSize: 2,
		// Required as of a newer cRL-go (min 1; pkg/pvp/run_live_test.go's
		// own identical settings literal predates this field and is
		// missing it too - an unrelated, pre-existing drift, not fixed
		// here since it's outside this gap's scope).
		UpdateReservedCPUs: 1,
	})

	checkpointRoot := filepath.Join(dir, "checkpoints")

	cfg := Config{
		RunID:          "trial-coop-smoke",
		CheckpointRoot: checkpointRoot,
		TrainerConfig:  trainerConfigPath,
		Training: pvp.TrainingConfig{
			Duration:           pvp.Duration(4 * time.Minute),
			CheckpointInterval: pvp.Duration(60 * time.Second),
		},
		Server: pvp.ServerConfig{World: pvp.WorldSource{Kind: pvp.WorldSourceExisting, MCAgentConfig: mcConfigPath}},
		Chamber: ChamberConfig{
			ID:                "chamber-1",
			CloneAreaFrom:     fmt.Sprintf("%d,%d,%d", sourceCenterX, sourceCenterY, sourceCenterZ),
			CloneAreaRadius:   16,
			CloneAreaHeight:   4,
			CloneAreaDepth:    3,
			DestinationCenter: fmt.Sprintf("%d,%d,%d", destCenterX, destCenterY, destCenterZ),
			// trial_spawner_clear, exercising CombatTargetMobType's
			// own seed-and-detect path (agent.SeedCombatMob then
			// FindNearestVisibleEntityOfType) - previously worked
			// around via unlock_vault because of a pre-existing
			// mc-agent gap on a fresh live connection
			// (docs/bugs/entity-type-registry-never-populated.md),
			// now confirmed resolved (that gap doc's own
			// RESOLVED note, 2026-12-11): LoadRegistriesFromFile
			// already loads minecraft:entity_type from the per-
			// version registries.json report, the one-off failure
			// was a corrupted local cache, not a missing mechanism.
			TaskKind:            TaskTrialSpawnerClear,
			TrialSpawnerMobType: "minecraft:zombie",
			SearchRadius:        16,
			Participants: []CoopParticipant{
				{ID: "bot1", HiddenLayers: 2, HiddenSize: 8},
				{ID: "bot2", HiddenLayers: 2, HiddenSize: 8},
			},
		},
	}

	start := time.Now()
	err = RunWithObservability(ctx, cfg, nil, nil)
	elapsed := time.Since(start)
	require.NoError(t, err)
	t.Logf("one bounded cooperative round (2 managed bots) completed in %s", elapsed)

	for _, participantID := range []string{"bot1", "bot2"} {
		policyPath := filepath.Join(checkpointRoot, participantID+".policy.json")
		info, err := os.Stat(policyPath)
		require.NoError(t, err, "expected a checkpoint for participant %q at %s", participantID, policyPath)
		require.Greater(t, info.Size(), int64(0), "checkpoint for %q should not be empty", participantID)
	}

	// Confirm the shared per-round /clone actually copied the real
	// trial_spawner/vault to the chamber's own destination, offset by
	// xOffset - the core new claim this gap adds beyond pvp's already-
	// proven generic barrier mechanism.
	data, err := rcon.Exec(ctx, fmt.Sprintf("data get block %d -60 0", 0+xOffset))
	require.NoError(t, err)
	t.Logf("data get block (destination trial_spawner) -> %q", data)
	require.True(t, strings.Contains(data, `id: "minecraft:trial_spawner"`), "destination spawner readback %q missing trial_spawner id", data)

	data, err = rcon.Exec(ctx, fmt.Sprintf("data get block %d -60 0", 20+xOffset))
	require.NoError(t, err)
	t.Logf("data get block (destination vault) -> %q", data)
	require.True(t, strings.Contains(data, `id: "minecraft:vault"`), "destination vault readback %q missing vault id", data)
}
