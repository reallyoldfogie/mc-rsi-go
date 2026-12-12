package testing

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/reallyoldfogie/mc-agent/actions"
	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	"github.com/stretchr/testify/require"
)

// TestSeedTrialOmenFlipsSpawnerOminousLive is the live-server verification
// for docs/plans/28-trial-chamber-readiness.md (local to mc-rsi-trainer and
// untracked), gap 5 - the one piece its own "Resolved design" called
// genuinely new (detection and application both already existed unwired):
// does setting rlenv.Config.SeedTrialOmenSeconds actually, end to end,
// cause a real nearby minecraft:trial_spawner to flip its own ominous
// blockstate property to true? Everything upstream of that flip
// (SeedStatusEffect's RCON call, the effect syncing to the bot) is
// already unit-tested without a real server; what only a live server can
// prove is the vanilla-side reaction this whole gap exists for -
// TrialSpawnerData.java's findPlayerWithOmen/updatePlayers, source-
// confirmed, not vanilla documentation taken on faith.
//
// Deliberately doesn't set Config.CombatTargetMobType - that field's own
// seeding path hits a separate, pre-existing, unrelated mc-agent gap on a
// fresh connection (docs/bugs/entity-type-registry-never-populated.md);
// this test only needs the effect-seed and ominous-flip mechanism, which
// doesn't touch that path at all.
func TestSeedTrialOmenFlipsSpawnerOminousLive(t *testing.T) {
	if os.Getenv("MC_RSI_TRAINER_LIVE_CONFIG") == "" {
		t.Skip("MC_RSI_TRAINER_LIVE_CONFIG not set; skipping (see mcserver_live_test.go's own doc comment for why this package uses that gate without reading the file)")
	}

	port := freeTCPPort(t)
	settings := mcconfig.Default()
	settings.Connection = mcconfig.ConnectionSettings{
		Address: fmt.Sprintf("127.0.0.1:%d", port),
		Offline: true,
		Name:    "TrialOmenSmoke",
		Version: "1.21.11",
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	server, err := EnsureServer(ctx, &settings, WithExtraEnv(map[string]string{
		"LEVEL_TYPE":         "FLAT",
		"GENERATOR_SETTINGS": GeneratorSettingsDeepStoneBand,
		// EnsureServer's own default is DIFFICULTY=peaceful - fine for
		// every other live test here, but fatal for this one:
		// TrialSpawnerLogic.java's own canActivate() (source-confirmed)
		// hard-codes false on Difficulty.PEACEFUL, so updatePlayers (and
		// the whole trial-omen detection this test exists to prove)
		// would never run at all, with no error - the spawner would just
		// sit at waiting_for_players forever, exactly what a first run of
		// this test actually observed before this override was added.
		"DIFFICULTY": "easy",
	}))
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = server.Close(context.Background())
	})

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, testenv.MinecraftVersion(server.Version))
	require.NoError(t, err)
	t.Cleanup(func() { _ = rcon.Close() })

	// Y=0: GeneratorSettingsDeepStoneBand's own layer recipe (bedrock 1 +
	// stone 59 + dirt 3 + grass_block 1, starting at the world's own
	// y=-64 floor) puts its grass_block surface at y=-1 and open air from
	// y=0 up - unlike trial_chamber_seed_live_test.go's own y=-60 (safe
	// there only because that test never stands a bot nearby), a bot
	// actually standing near this spawner needs open air, not the solid
	// stone layer y=-60 sits inside - confirmed live 2026-12-11 (sustained
	// "sourceType=22" suffocation damage at y=-60 until Reset's own
	// SeedStatusEffect sync-wait timed out).
	const spawnerX, spawnerY, spawnerZ = 0, 0, 0
	forceloadResp, err := rcon.Exec(ctx, "forceload add -10 -10 10 10")
	require.NoError(t, err)
	t.Logf("forceload add -> %q", forceloadResp)

	spawnerCmd := `minecraft:trial_spawner` +
		`{"id":"minecraft:trial_spawner","normal_config":"minecraft:trial_chamber/melee/zombie/normal","ominous_config":"minecraft:trial_chamber/melee/zombie/ominous"}`
	resp, err := rcon.SetBlock(ctx, spawnerX, spawnerY, spawnerZ, spawnerCmd, "replace").Exec(ctx)
	require.NoError(t, err)
	t.Logf("setblock trial_spawner -> %q", resp)
	require.NotContains(t, resp, "not loaded")

	a, err := connectAgent(ctx, settings)
	require.NoError(t, err)
	t.Cleanup(func() { _ = a.Close(context.Background()) })

	liveAgent, ok := a.(rlenv.LiveAgent)
	require.True(t, ok, "agent does not satisfy rlenv.LiveAgent")

	// Both methods below are narrower capabilities than models.Agent
	// itself declares (models.MountedEntityPositionGetter/
	// models.WorldOperations respectively) - the real connected agent
	// satisfies both, same as every rlenv-internal caller of either.
	effectReader, ok := a.(interface {
		GetOwnActiveEffect(effectName string) (amplifier int32, found bool)
	})
	require.True(t, ok, "agent does not satisfy GetOwnActiveEffect")
	blockReader, ok := a.(interface {
		GetBlockPropertiesAt(ix, iy, iz int) (props map[string]string, loaded bool)
	})
	require.True(t, ok, "agent does not satisfy GetBlockPropertiesAt")

	// 3 blocks from the spawner: well inside both the default
	// required_player_range (14, TrialSpawnerLogic.java's own
	// requiredPlayerRange default, since the seeded block above sets no
	// override) and TeleportTo's own sync tolerance.
	origin := [3]float64{spawnerX, spawnerY, spawnerZ + 3}
	env, err := rlenv.New(liveAgent, actions.NewRegistry(), rlenv.Config{
		ArrivalThreshold:     1.5,
		StepTimeout:          15 * time.Second,
		GoToTargetDisabled:   true,
		ResetOrigin:          &origin,
		SeedTrialOmenSeconds: 120,
		Seeder:               rlenv.DefaultEpisodeSeeder,
	})
	require.NoError(t, err, "construct rlenv.Environment")

	_, err = env.Reset(ctx)
	require.NoError(t, err, "Reset")

	amplifier, found := effectReader.GetOwnActiveEffect("minecraft:trial_omen")
	require.True(t, found, "bot does not carry minecraft:trial_omen right after Reset")
	t.Logf("bot carries minecraft:trial_omen, amplifier=%d", amplifier)

	// The server's own TrialSpawnerData.updatePlayers only re-evaluates
	// roughly once per second per spawner ((pos+time)%20==0,
	// source-confirmed) - poll rather than check once.
	deadline := time.Now().Add(15 * time.Second)
	var lastProps map[string]string
	lastState := ""
	for {
		props, loaded := blockReader.GetBlockPropertiesAt(spawnerX, spawnerY, spawnerZ)
		if loaded {
			lastProps = props
			if props["trial_spawner_state"] != lastState {
				lastState = props["trial_spawner_state"]
				t.Logf("debug: trial_spawner_state -> %q (props=%v)", lastState, props)
			}
			if props["ominous"] == "true" {
				t.Logf("✓ trial spawner turned ominous: %v", props)
				return
			}
		}
		if !time.Now().Before(deadline) {
			if dataResp, dataErr := rcon.Exec(ctx, fmt.Sprintf("data get block %d %d %d", spawnerX, spawnerY, spawnerZ)); dataErr == nil {
				t.Logf("debug: server-side NBT at timeout: %s", dataResp)
			} else {
				t.Logf("debug: data get block failed: %v", dataErr)
			}
			t.Fatalf("trial spawner never turned ominous within 15s; last observed properties: %v (loaded=%v)", lastProps, loaded)
		}
		select {
		case <-ctx.Done():
			t.Fatalf("context done waiting for ominous flip: %v", ctx.Err())
		case <-time.After(500 * time.Millisecond):
		}
	}
}
