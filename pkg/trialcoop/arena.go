package trialcoop

import (
	"context"
	"fmt"

	"github.com/reallyoldfogie/mc-agent/models"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

// ChamberArena is one cooperative chamber's resolved world state - the
// shared source/destination region and the RCON-target names of every
// participant. It implements pvp.MatchReset (its one-method interface -
// no change needed on pvp's side for this cross-package satisfaction).
type ChamberArena struct {
	RCON testenv.RCONHelper

	Source      models.V3 // parsed ChamberConfig.CloneAreaFrom
	Destination models.V3 // parsed ChamberConfig.DestinationCenter
	Radius      int
	Height      int
	Depth       int

	ParticipantNames []string
}

// liftClearMargin is how far above the clone box's own top (Destination.Y
// + Height) every participant is lifted before each round's /clone, so
// none of them are still standing inside the destination column being
// overwritten - see ResetMatch's own doc comment for why this matters.
const liftClearMargin = 5

// ResetMatch implements pvp.MatchReset: once per round, restores the
// chamber's pristine blockstate (trial_spawner_state/vault_state) via one
// RCON /clone from Source to Destination, then teleports every named
// participant there. Unlike pvp.MatchArena, there is no SeedMatchReset/
// weapon-equip call here - each bot's own rlenv.Environment.Reset(),
// called right after this returns (same sequencing pvp.MatchEnvironment.Reset
// already has), already does its own per-bot SeedCombatMob/SeedVaultKey
// give/equip via mc-agent's unmodified seed.go logic; duplicating it here
// would double-equip.
//
// Every participant is teleported straight up, clear of the clone box's
// own Y-range, before the /clone runs - found live, 2026-12-11: unlike a
// solo bot's own per-episode rlenv cloneArea (mc-agent's
// Environment.cloneArea, which lifts the bot clear for exactly this
// reason, by its own doc comment), every cooperative participant stays at
// the same shared Destination between rounds rather than moving away and
// back, so without this every round's /clone pastes fresh solid terrain
// straight through whichever bots are still standing in it - vanilla's
// own suffocation damage, confirmed live as repeated small "Agent
// damaged: sourceType=22" hits each round, not a crash but real, needless
// damage this gap's own new code was responsible for introducing.
//
// forceload add is issued for both Source and Destination every round,
// not just once at startup: idempotent (loading an already-loaded chunk is
// a no-op, same reasoning as cmd/rsi-train's own forceLoadCloneTemplateArea),
// and Destination in particular has no player standing in it to keep it
// loaded the ordinary way until the very first round's teleport below has
// happened.
func (a ChamberArena) ResetMatch(ctx context.Context) error {
	if err := a.forceload(ctx, a.Source); err != nil {
		return fmt.Errorf("force-load source: %w", err)
	}
	if err := a.forceload(ctx, a.Destination); err != nil {
		return fmt.Errorf("force-load destination: %w", err)
	}

	liftY := a.Destination.Y + float64(a.Height+liftClearMargin)
	for _, name := range a.ParticipantNames {
		if _, err := a.RCON.Teleport(ctx, name, a.Destination.X, liftY, a.Destination.Z).Exec(ctx); err != nil {
			return fmt.Errorf("lift %q clear before clone: %w", name, err)
		}
	}

	sx, sy, sz := int(a.Source.X), int(a.Source.Y), int(a.Source.Z)
	dx, dy, dz := int(a.Destination.X), int(a.Destination.Y), int(a.Destination.Z)
	cmd := fmt.Sprintf("clone %d %d %d %d %d %d %d %d %d replace normal",
		sx-a.Radius, sy-a.Depth, sz-a.Radius,
		sx+a.Radius, sy+a.Height, sz+a.Radius,
		dx-a.Radius, dy-a.Depth, dz-a.Radius)
	if _, err := a.RCON.Exec(ctx, cmd); err != nil {
		return fmt.Errorf("clone chamber template: %w", err)
	}

	for _, name := range a.ParticipantNames {
		if _, err := a.RCON.Teleport(ctx, name, a.Destination.X, a.Destination.Y, a.Destination.Z).Exec(ctx); err != nil {
			return fmt.Errorf("teleport %q: %w", name, err)
		}
	}
	return nil
}

func (a ChamberArena) forceload(ctx context.Context, center models.V3) error {
	x, z := int(center.X), int(center.Z)
	cmd := fmt.Sprintf("forceload add %d %d %d %d", x-a.Radius, z-a.Radius, x+a.Radius, z+a.Radius)
	_, err := a.RCON.Exec(ctx, cmd)
	return err
}
