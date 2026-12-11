package trialcoop

import (
	"context"
	"fmt"

	"github.com/reallyoldfogie/mc-agent/actions"
	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-agent/models"
	"github.com/reallyoldfogie/mc-agent/rlenv"
	rofutils "github.com/reallyoldfogie/mc-bot-go/utils"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

// ConnectedParticipant is one cooperative bot's live connection - mirrors
// pvp.ConnectedParticipant's shape exactly.
type ConnectedParticipant struct {
	Participant CoopParticipant
	Username    string
	Agent       models.Agent
	Env         *rlenv.Environment
}

// Close shuts down the underlying agent connection.
func (c ConnectedParticipant) Close() error {
	return c.Agent.Close(context.Background())
}

// ConnectCoopParticipant connects one cooperative bot and builds its
// rlenv.Environment posing chamber.TaskKind - the exact rlenv.Config
// fields pkg/curriculum/rlenvadapter/adapter.go's trialSpawnerClearTask/
// unlockVaultTask already set for solo training (ToOverride), reused
// verbatim here rather than redesigned. Mirrors pvp.ConnectManagedParticipant's
// connection boilerplate (auth resolution, RCON dial, agent.New/Init/Start,
// granting op, the rlenv.LiveAgent assertion) unchanged; only the
// rlenv.Config built at the end differs.
//
// Unlike pvp.ConnectManagedParticipant, origin is never derived from a live
// bot's own position - every participant shares chamber.DestinationCenter,
// config-declared up front rather than established by whichever bot
// connects first. CloneAreaFrom is deliberately left unset on every
// participant's own Config: the per-round world reset is done once, by
// the shared ChamberArena (arena.go), not by each bot's own
// Environment.Reset.
func ConnectCoopParticipant(ctx context.Context, p CoopParticipant, settings mcconfig.Settings, chamber ChamberConfig, origin models.V3) (*ConnectedParticipant, error) {
	conn := settings.Connection

	auth, err := agent.ResolveAuth(conn.Offline, conn.Name, conn.UUID, conn.Token, settings.Auth)
	if err != nil {
		return nil, fmt.Errorf("trialcoop: resolving auth: %w", err)
	}

	version := conn.Version
	if version == "" {
		detectedVersion, _, err := rofutils.CheckServerVersion(conn.Address, 0)
		if err != nil {
			return nil, fmt.Errorf("trialcoop: auto-detecting version from %s: %w", conn.Address, err)
		}
		version = detectedVersion
	}

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, testenv.MinecraftVersion(version))
	if err != nil {
		return nil, fmt.Errorf("trialcoop: dialing RCON: %w", err)
	}

	cfg := models.AgentConfig{
		Name:                      auth.Name,
		Address:                   conn.Address,
		Version:                   version,
		Auth:                      auth,
		Authenticated:             !conn.Offline,
		MCDataGenPath:             conn.MCDataGenPath,
		MCProtocolGoPath:          conn.MCProtocolGoPath,
		StopFilePath:              ".agentStop-trialcoop-" + auth.Name,
		RCON:                      rcon,
		MemoryStoreBackend:        settings.Memory.Backend,
		MemoryStoreDir:            settings.Memory.Dir,
		MemoryScanRadius:          settings.Memory.ScanRadius,
		MemoryScanIntervalSeconds: settings.Memory.ScanIntervalSeconds,
	}

	a, err := agent.New(cfg)
	if err != nil {
		return nil, fmt.Errorf("trialcoop: creating agent: %w", err)
	}
	if err := a.Init(ctx); err != nil {
		_ = a.Close(context.Background())
		return nil, fmt.Errorf("trialcoop: init %s: %w", auth.Name, err)
	}
	if err := a.Start(ctx); err != nil {
		_ = a.Close(context.Background())
		return nil, fmt.Errorf("trialcoop: start %s: %w", auth.Name, err)
	}

	liveAgent, ok := a.(rlenv.LiveAgent)
	if !ok {
		_ = a.Close(context.Background())
		return nil, fmt.Errorf("trialcoop: agent %s does not satisfy rlenv.LiveAgent", auth.Name)
	}

	if _, err := rcon.Exec(ctx, fmt.Sprintf("op %s", auth.Name)); err != nil {
		_ = a.Close(context.Background())
		return nil, fmt.Errorf("trialcoop: granting operator status to %s: %w", auth.Name, err)
	}

	originCopy := [3]float64{origin.X, origin.Y, origin.Z}
	envCfg := rlenv.DefaultConfig()
	envCfg.GoToTargetDisabled = true
	envCfg.ResetOrigin = &originCopy
	switch chamber.TaskKind {
	case TaskTrialSpawnerClear:
		envCfg.CombatTargetMobType = chamber.TrialSpawnerMobType
		envCfg.TrialSpawnerSearchRadius = chamber.SearchRadius
	case TaskUnlockVault:
		envCfg.UnlockVaultSearchRadius = chamber.SearchRadius
	default:
		_ = a.Close(context.Background())
		return nil, fmt.Errorf("trialcoop: unknown task kind %q", chamber.TaskKind)
	}

	env, err := rlenv.New(liveAgent, actions.NewRegistry(), envCfg)
	if err != nil {
		_ = a.Close(context.Background())
		return nil, fmt.Errorf("trialcoop: building rlenv.Environment for %s: %w", auth.Name, err)
	}

	return &ConnectedParticipant{Participant: p, Agent: a, Env: env, Username: auth.Name}, nil
}
