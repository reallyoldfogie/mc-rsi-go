package testing

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/actions"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/stretchr/testify/require"
)

// TestEntityTypeRegistryResolvesCombatTargetLive checks whether
// docs/bugs/entity-type-registry-never-populated.md (local to mc-rsi-trainer
// and untracked) is still real now that the gap 5 live test
// (trial_omen_live_test.go) found and fixed a dangling data_generator/reports
// symlink in this environment's 1.21.11 data cache: that bug doc's own root
// cause theory (minecraft:entity_type is never sent over the Configuration-
// phase network sync) is correct, but mob_effect turned out to have the
// identical theory and the identical real fix - agent.LoadRegistriesFromFile
// (agent/agent.go, already wired into Init) loads EVERY registry, including
// entity_type, from the same per-version registries.json report the
// configured cache was missing. If that generalizes, this bug doc describes
// a cache-health problem this session already fixed, not an open code gap.
func TestEntityTypeRegistryResolvesCombatTargetLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping")
	}

	port := freeTCPPort(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "EntityTypeSmoke",
		Version: "1.21.11",
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	server, err := EnsureServer(ctx, &settings, WithExtraEnv(map[string]string{
		"LEVEL_TYPE":         "FLAT",
		"GENERATOR_SETTINGS": GeneratorSettingsDeepStoneBand,
		"DIFFICULTY":         "easy",
	}))
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = server.Close(context.Background())
	})

	a, err := connectAgent(ctx, settings)
	require.NoError(t, err)
	t.Cleanup(func() { _ = a.Close(context.Background()) })

	// Direct repro of this bug doc's own symptom: agent.GetEntityTypeID,
	// what agent.FindNearestVisibleEntityOfType (and so
	// Config.CombatTargetMobType's whole seed-and-detect path) calls.
	typeReader, ok := a.(interface {
		GetEntityTypeID(entityName string) (int32, bool)
	})
	require.True(t, ok, "agent does not satisfy GetEntityTypeID")
	id, found := typeReader.GetEntityTypeID("minecraft:zombie")
	require.True(t, found, "minecraft:entity_type still did not resolve minecraft:zombie - bug doc's gap may still be real")
	t.Logf("minecraft:zombie resolved to entity type id %d", id)

	// Full repro, same shape as this bug doc's own failing Reset: a real
	// Config.CombatTargetMobType episode, which seeds a zombie via
	// agent.SeedCombatMob then must resolve that same entity type to find
	// it again via FindNearestVisibleEntityOfType.
	liveAgent, ok := a.(rlenv.LiveAgent)
	require.True(t, ok, "agent does not satisfy rlenv.LiveAgent")

	origin := [3]float64{0, 0, 0}
	env, err := rlenv.New(liveAgent, actions.NewRegistry(), rlenv.Config{
		ArrivalThreshold:    1.5,
		StepTimeout:         15 * time.Second,
		GoToTargetDisabled:  true,
		ResetOrigin:         &origin,
		CombatTargetMobType: "minecraft:zombie",
		CombatRadius:        8,
		Seeder:              rlenv.DefaultEpisodeSeeder,
	})
	require.NoError(t, err, "construct rlenv.Environment")

	_, err = env.Reset(ctx)
	require.NoError(t, err, "Reset with CombatTargetMobType set - this is the bug doc's exact failing call")
}
