package main

import (
	"context"
	"fmt"
	"log"
	"strings"
	"sync"
	"time"

	"github.com/reallyoldfogie/mc-agent/agent"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

// mobContainmentHostileTypes is the full universe of hostile mob entity
// types any currently-wired task kind can legitimately summon or spawn,
// normalized to "minecraft:<name>" (see normalizeMobType). Everything
// else of these types, anywhere on a server this sweep covers, gets
// killed on the next tick (mobContainmentSweep) - this is what lets
// -difficulty above peaceful (needed for Warden spawning at all, see
// docs/bugs/ancient-city-pool-discovery-fails-despite-retry.md,
// git-ignored) coexist with the many other RL tasks in the same
// curriculum that need zero ambient hostile mobs.
//
// Sources, confirmed against the 1.21.11 data (docs/plans/29-ancient-
// city-readiness.md's own gap 6 investigation, 2026-12-16):
//   - avoid_mob_types (configs/curriculum-full.json): ravager, evoker,
//     vex, warden.
//   - combat_target_mob_types / spear_charge_target_mob_types /
//     mace_smash_target_mob_types (same config): zombie, skeleton,
//     spider, husk - already a subset of the Trial Chamber set below,
//     listed here anyway so this stays the single place "is X a
//     contained hostile mob type" is answered, regardless of which task
//     kind drew it.
//   - the real Trial Chamber's own full vanilla mob pool (docs/plans/28,
//     cmd/rsi-train/trial_chamber_real.go's mobTypeFromSpawnerConfig),
//     confirmed via the 1.21.11 data generator's own
//     data/minecraft/trial_spawner/trial_chamber/ directory: melee
//     (zombie, husk, spider), small_melee (baby_zombie, cave_spider,
//     silverfish, slime), ranged/slow_ranged (poison_skeleton, skeleton,
//     stray), and a separate breeze category. baby_zombie and
//     poison_skeleton are NBT variants of zombie/skeleton (IsBaby tag /
//     a runtime potion effect), not distinct @e[type=] entity ids, so
//     they are not separate entries here.
//
// This is a union, not organized per task kind, because a sweep tick has
// no cheap way to know in advance which kinds are even active across
// every connected bot - mobContainmentZones (connectedEnvironment)
// computes legitimate zones per type instead, and sweepOneServer kills
// anything of a contained type outside every currently-legitimate zone
// of that same type, regardless of which task kind drew it.
var mobContainmentHostileTypes = []string{
	"minecraft:zombie",
	"minecraft:husk",
	"minecraft:spider",
	"minecraft:cave_spider",
	"minecraft:silverfish",
	"minecraft:slime",
	"minecraft:skeleton",
	"minecraft:stray",
	"minecraft:breeze",
	"minecraft:ravager",
	"minecraft:evoker",
	"minecraft:vex",
	"minecraft:warden",
}

// normalizeMobType mirrors isWardenAvoidMobType's own normalization
// (ancient_city_pool.go: trim a leading "minecraft:", case-insensitive)
// but re-prefixes the result, so every mobContainmentZone and every
// mobContainmentHostileTypes entry compares equal regardless of which
// casing/prefix convention the config or a discovered block entity
// happened to use.
func normalizeMobType(mobType string) string {
	trimmed := strings.ToLower(strings.TrimPrefix(strings.ToLower(mobType), "minecraft:"))
	if trimmed == "" {
		return ""
	}
	return "minecraft:" + trimmed
}

// mobContainmentZone is one (mobType, center, radius) tuple naming a
// region where a live instance of mobType belongs to one connected
// bot's current episode - see connectedEnvironment.mobContainmentZones
// and mobContainmentSweep's own doc comment for how these feed a
// periodic kill-sweep.
type mobContainmentZone struct {
	MobType string
	X, Y, Z float64
	Radius  float64
}

// mobContainmentBotRadius is the containment radius used around a bot's
// own current position for combat/spear_charge/mace_smash/avoid mob
// types - all summoned relative to the bot's own position
// (agent.SeedCombatMob/SeedSpearMob/SeedMaceMob/SeedAvoidMob,
// mc-agent/agent/rl_seed.go), never a fixed structure location.
// Deliberately generous - several times the largest configured
// interaction radius any of these tasks use today (e.g. combat_radius=
// 16 in configs/curriculum-full.json): an avoid episode's whole point is
// the bot putting distance between itself and the mob over up to
// avoid_survive_steps steps, so the live gap between them can grow well
// past any interaction radius while the mob is still legitimately this
// bot's own. A too-generous radius here just lets a few more incidental
// stray mobs survive a sweep tick; a too-tight one risks killing the
// very mob a task needs mid-episode, which is the worse failure mode.
const mobContainmentBotRadius = 128

// mobContainmentChamberRadius mirrors realTrialChamberCleanupRadius
// (trial_chamber_real.go) exactly - the same "generous enough to cover
// a real room (reported 19-29 blocks per side) without reaching into a
// neighboring one" reasoning applies identically here, since both are
// excluding/clearing around the exact same discovered trial_spawner
// position.
const mobContainmentChamberRadius = realTrialChamberCleanupRadius

// mobContainmentSweepInterval is how often mobContainmentSweep runs.
// Independent of any per-episode cadence (Reset/Step) - this is a
// standing background safety net, not tied to any one bot's own clock.
const mobContainmentSweepInterval = 10 * time.Second

// mobContainmentZoneSource is what connectedEnvironment exposes per bot
// for mobContainmentSweep to build its per-tick exclusion list from -
// see connectEnvironmentRange's own construction of this closure
// (main.go) for the full reasoning: combat/spear_charge/mace_smash/
// avoid zones are centered on the bot's own current live position (read
// fresh on every call, since the bot keeps moving during an episode),
// trial-chamber zones are centered on its currently-assigned chamber's
// own discovered spawner position (fixed for the chamber's lifetime).
// Returns nil whenever curriculum task selection is off or no mob-type
// override is set this episode - the same "wired but off" shape every
// other per-episode accessor on connectedEnvironment already follows.
type mobContainmentZoneSource func() []mobContainmentZone

// agentBox holds one bot's current live positionProvider (main.go; every
// models.Agent satisfies it) behind a mutex, so a mobContainmentZones
// closure (connectEnvironmentRange, main.go) can read whichever agent is
// actually live right now instead of the one agent value that existed
// when the closure itself was built. Needed because
// reconnectingEnvironment.attemptReconnectAndSwap (reconnecting_env.go)
// swaps in a fresh agent after an in-place reconnect without ever
// touching connected[] or rebuilding mobContainmentZones - see
// connectedEnvironment.mobContainmentAgentBox's own doc comment for the
// reconnect-time wiring that keeps this box current. Narrowed to
// positionProvider rather than the full models.Agent purely so tests here
// can use the same small fakePositionProvider main_test.go's own
// applyAutoResetOrigin tests already use, instead of a hand-rolled fake
// of the whole (large) models.Agent interface.
//
// Without this indirection the staleness doesn't fail safe: agent.Close()
// (mc-agent/agent/agent.go) never resets posX/Y/Z/posInitialized
// (mc-agent/agent/tracking.go), so GetPositionSimple on a closed,
// pre-reconnect agent keeps returning its frozen last-known position
// with initialized=true forever, not ok=false - a wrong zone anchored to
// where the bot used to be, not an absent one.
type agentBox struct {
	mu    sync.Mutex
	agent positionProvider
}

func newAgentBox(a positionProvider) *agentBox {
	return &agentBox{agent: a}
}

func (b *agentBox) get() positionProvider {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.agent
}

func (b *agentBox) set(a positionProvider) {
	b.mu.Lock()
	b.agent = a
	b.mu.Unlock()
}

// mobContainmentGroup is every connected bot sharing one Minecraft
// server/RCON endpoint - see mobContainmentRegistry.groups for why this
// grouping, rather than one group per bot, is what a sweep tick needs.
type mobContainmentGroup struct {
	RCONAddress  string
	RCONPassword string
	Version      testenv.MinecraftVersion
	Zones        []mobContainmentZoneSource
}

// mobContainmentRegistry holds the current view of connected bots that
// mobContainmentSweep's background goroutine reads every tick,
// independent of run's own round loop. A plain snapshot captured once at
// startup would go stale the moment -parallel-envs scales the fleet
// (reconcileEnvCount) - run's own round loop already rebuilds several
// other connected-derived closures right after every successful
// reconcileEnvCount call (e.g. cfg.OnBeforeEvaluation via
// evalTaskReseeders); update is this sweep's own counterpart to that,
// called from the exact same spots.
//
// A single bot reconnecting in place after an unexpected exit
// (reconnectingEnvironment, reconnecting_env.go) does NOT go through
// reconcileEnvCount, so it does NOT rebuild this registry's groups or
// that bot's own mobContainmentZoneSource closure. That's fine on its
// own: the closure was never position-sensitive by itself - it just
// reads through the per-bot agentBox connectedEnvironment carries
// (mobContainmentAgentBox), and attemptReconnectAndSwap's own reconnect
// callback updates that box in place on every reconnect (see main.go's
// two newReconnectingEnvironment call sites). So the existing, un-
// rebuilt entry keeps tracking the bot's real current position correctly
// across any number of in-place reconnects, with no registry update
// needed for that alone.
type mobContainmentRegistry struct {
	mu     sync.Mutex
	groups []mobContainmentGroup
}

// newMobContainmentRegistry builds the initial registry from connected -
// see update for the same grouping logic, reused on every later change.
func newMobContainmentRegistry(connected []connectedEnvironment) *mobContainmentRegistry {
	r := &mobContainmentRegistry{}
	r.update(connected)
	return r
}

// update recomputes the registry's groups from connected's current
// state, grouping by RCON address: -shared-server puts every bot on one
// address, so one sweep must see every bot's zones before killing
// anything on that one world; the ordinary one-server-per-bot mode gives
// each bot its own address, so each becomes its own group of one and a
// sweep against it only ever needs that bot's own zones.
func (r *mobContainmentRegistry) update(connected []connectedEnvironment) {
	byAddress := make(map[string]*mobContainmentGroup)
	var order []string
	for _, c := range connected {
		if c.mobContainmentZones == nil {
			continue
		}
		g, ok := byAddress[c.rconAddress]
		if !ok {
			g = &mobContainmentGroup{RCONAddress: c.rconAddress, RCONPassword: c.rconPassword, Version: c.version}
			byAddress[c.rconAddress] = g
			order = append(order, c.rconAddress)
		}
		g.Zones = append(g.Zones, c.mobContainmentZones)
	}
	groups := make([]mobContainmentGroup, 0, len(order))
	for _, addr := range order {
		groups = append(groups, *byAddress[addr])
	}

	r.mu.Lock()
	r.groups = groups
	r.mu.Unlock()
}

func (r *mobContainmentRegistry) snapshot() []mobContainmentGroup {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.groups
}

// mobContainmentSweep runs forever (until ctx is done), once every
// mobContainmentSweepInterval, killing every live instance of each
// mobContainmentHostileTypes entry that isn't inside one of that tick's
// currently-legitimate zones. Zones are gathered fresh from registry on
// every tick, not cached, since both the zones themselves (a bot's own
// moving position) and which bots are even connected can change between
// ticks.
func mobContainmentSweep(ctx context.Context, registry *mobContainmentRegistry) {
	ticker := time.NewTicker(mobContainmentSweepInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			for _, g := range registry.snapshot() {
				sweepOneServer(ctx, g)
			}
		}
	}
}

// sweepOneServer issues one RCON command per mobContainmentHostileTypes
// entry against g's server: kill every live instance of that type except
// ones inside a currently-legitimate zone of the same type. Dials a
// fresh RCON connection per tick (same pattern
// realTrialChamberPoolSeeder already uses for its own much-less-frequent
// per-episode RCON calls) rather than holding one open across ticks, so
// a server that's briefly unreachable just costs one skipped tick, not a
// connection this goroutine has to notice died and redial.
func sweepOneServer(ctx context.Context, g mobContainmentGroup) {
	var zones []mobContainmentZone
	for _, zoneSource := range g.Zones {
		zones = append(zones, zoneSource()...)
	}

	rcon, err := agent.DialRCON(ctx, g.RCONAddress, g.RCONPassword, g.Version)
	if err != nil {
		log.Printf("mobContainmentSweep: dialing RCON %s: %v (skipping this tick)", g.RCONAddress, err)
		return
	}
	defer func() { _ = rcon.Close() }()

	for _, mobType := range mobContainmentHostileTypes {
		if _, err := rcon.Exec(ctx, mobContainmentKillCommand(mobType, zones)); err != nil {
			log.Printf("mobContainmentSweep: killing stray %s on %s: %v", mobType, g.RCONAddress, err)
		}
	}
}

// mobContainmentKillCommand builds the one RCON command that kills every
// live instance of mobType except ones inside a zones entry of the same
// type: "execute as @e[type=<mobType>] unless entity @s[<box>] ... run
// kill @s", one "unless entity" clause per matching zone (vanilla's
// execute chains multiple subcommands as an implicit AND, so a mob only
// survives if every single zone excludes it). x=,y=,z=,dx=,dy=,dz= in a
// selector are absolute world coordinates, not relative to the
// executing entity, so no "at @s" is needed here - only "as @e[...]" to
// bind @s to each candidate in turn. Zero matching zones collapses to
// a bare "execute as @e[type=<mobType>] run kill @s", i.e. kill every
// live instance of that type, server-wide.
func mobContainmentKillCommand(mobType string, zones []mobContainmentZone) string {
	var cmd strings.Builder
	fmt.Fprintf(&cmd, "execute as @e[type=%s]", mobType)
	for _, zone := range zones {
		if zone.MobType != mobType {
			continue
		}
		fmt.Fprintf(&cmd, " unless entity @s[x=%g,y=%g,z=%g,dx=%g,dy=%g,dz=%g]",
			zone.X-zone.Radius, zone.Y-zone.Radius, zone.Z-zone.Radius,
			2*zone.Radius, 2*zone.Radius, 2*zone.Radius)
	}
	cmd.WriteString(" run kill @s")
	return cmd.String()
}
