package main

import (
	"sort"
	"testing"

	"github.com/reallyoldfogie/mc-agent/models"
)

func TestNormalizeMobType(t *testing.T) {
	cases := map[string]string{
		"minecraft:warden": "minecraft:warden",
		"Warden":           "minecraft:warden",
		"MINECRAFT:ZOMBIE": "minecraft:zombie",
		"":                 "",
	}
	for in, want := range cases {
		if got := normalizeMobType(in); got != want {
			t.Errorf("normalizeMobType(%q) = %q, want %q", in, got, want)
		}
	}
}

// TestMobContainmentKillCommand_NoZones confirms a mob type with no
// currently-legitimate zone collapses to a bare kill-everything command -
// the "difficulty just turned on, nothing has drawn this mob type yet"
// case every contained type starts in.
func TestMobContainmentKillCommand_NoZones(t *testing.T) {
	got := mobContainmentKillCommand("minecraft:zombie", nil)
	want := "execute as @e[type=minecraft:zombie] run kill @s"
	if got != want {
		t.Fatalf("mobContainmentKillCommand = %q, want %q", got, want)
	}
}

// TestMobContainmentKillCommand_ExcludesMatchingZonesOnly confirms only
// zones of the same mob type are chained in, each as its own "unless
// entity" box, and zones of other types are ignored entirely.
func TestMobContainmentKillCommand_ExcludesMatchingZonesOnly(t *testing.T) {
	zones := []mobContainmentZone{
		{MobType: "minecraft:warden", X: 100, Y: -50, Z: 200, Radius: 128},
		{MobType: "minecraft:zombie", X: 0, Y: 64, Z: 0, Radius: 24},
	}
	got := mobContainmentKillCommand("minecraft:warden", zones)
	want := "execute as @e[type=minecraft:warden]" +
		" unless entity @s[x=-28,y=-178,z=72,dx=256,dy=256,dz=256]" +
		" run kill @s"
	if got != want {
		t.Fatalf("mobContainmentKillCommand =\n%q\nwant\n%q", got, want)
	}
}

// TestMobContainmentKillCommand_MultipleZonesChain confirms two
// legitimate zones of the same type produce two chained "unless entity"
// clauses (vanilla's execute ANDs them: a mob only dies if it's outside
// every one of them).
func TestMobContainmentKillCommand_MultipleZonesChain(t *testing.T) {
	zones := []mobContainmentZone{
		{MobType: "minecraft:zombie", X: 0, Y: 64, Z: 0, Radius: 24},
		{MobType: "minecraft:zombie", X: 300, Y: 70, Z: 300, Radius: 128},
	}
	got := mobContainmentKillCommand("minecraft:zombie", zones)
	want := "execute as @e[type=minecraft:zombie]" +
		" unless entity @s[x=-24,y=40,z=-24,dx=48,dy=48,dz=48]" +
		" unless entity @s[x=172,y=-58,z=172,dx=256,dy=256,dz=256]" +
		" run kill @s"
	if got != want {
		t.Fatalf("mobContainmentKillCommand =\n%q\nwant\n%q", got, want)
	}
}

// TestMobContainmentRegistry_GroupsByRCONAddress confirms update groups
// connected bots sharing one RCON address into a single
// mobContainmentGroup (the -shared-server case, where one sweep tick
// must see every bot's zones before killing anything on that world) and
// keeps bots on distinct addresses in separate groups (the ordinary
// one-server-per-bot case).
func TestMobContainmentRegistry_GroupsByRCONAddress(t *testing.T) {
	zonesA1 := func() []mobContainmentZone {
		return []mobContainmentZone{{MobType: "minecraft:warden", X: 1, Radius: 1}}
	}
	zonesA2 := func() []mobContainmentZone {
		return []mobContainmentZone{{MobType: "minecraft:zombie", X: 2, Radius: 1}}
	}
	zonesB := func() []mobContainmentZone { return nil }
	connected := []connectedEnvironment{
		{rconAddress: "a:25575", rconPassword: "pw", mobContainmentZones: zonesA1},
		{rconAddress: "a:25575", rconPassword: "pw", mobContainmentZones: zonesA2},
		{rconAddress: "b:25575", rconPassword: "pw", mobContainmentZones: zonesB},
		{rconAddress: "c:25575", rconPassword: "pw", mobContainmentZones: nil}, // no curriculum/static override at all
	}

	r := newMobContainmentRegistry(connected)
	groups := r.snapshot()

	byAddr := make(map[string]mobContainmentGroup)
	for _, g := range groups {
		byAddr[g.RCONAddress] = g
	}
	if len(byAddr) != 2 {
		t.Fatalf("groups = %d distinct addresses, want 2 (nil-zone bot excluded)", len(byAddr))
	}
	ga, ok := byAddr["a:25575"]
	if !ok {
		t.Fatalf("missing group for a:25575")
	}
	if len(ga.Zones) != 2 {
		t.Fatalf("group a:25575 has %d zone sources, want 2 (both bots sharing that address)", len(ga.Zones))
	}
	var gotTypes []string
	for _, z := range ga.Zones {
		for _, zone := range z() {
			gotTypes = append(gotTypes, zone.MobType)
		}
	}
	sort.Strings(gotTypes)
	if len(gotTypes) != 2 || gotTypes[0] != "minecraft:warden" || gotTypes[1] != "minecraft:zombie" {
		t.Fatalf("group a:25575 zones = %v, want both minecraft:warden and minecraft:zombie", gotTypes)
	}
	if _, ok := byAddr["b:25575"]; !ok {
		t.Fatalf("missing group for b:25575")
	}
}

// TestAgentBoxSetSwapsWhatGetReturns confirms set actually changes what a
// later get sees - the core behavior mobContainmentZones relies on to
// track a bot across an in-place reconnect (see agentBox's own doc
// comment): the closure never re-closes over anything, it just calls
// get() fresh every sweep tick.
func TestAgentBoxSetSwapsWhatGetReturns(t *testing.T) {
	before := fakePositionProvider{pos: models.V3{X: 1, Y: 2, Z: 3}, initialized: true}
	after := fakePositionProvider{pos: models.V3{X: 10, Y: 20, Z: 30}, initialized: true}

	box := newAgentBox(before)
	if pos, ok := box.get().GetPositionSimple(); !ok || pos != before.pos {
		t.Fatalf("get() before set = (%v, %v), want (%v, true)", pos, ok, before.pos)
	}

	box.set(after)
	if pos, ok := box.get().GetPositionSimple(); !ok || pos != after.pos {
		t.Fatalf("get() after set = (%v, %v), want (%v, true) - set did not take effect", pos, ok, after.pos)
	}
}

// sweepOneServer itself dials its own RCON via agent.DialRCON, which
// needs a live server to exercise end to end - its only real logic
// beyond that dial is building one mobContainmentKillCommand per
// mobContainmentHostileTypes entry from the zones every Zones source
// returns, both already covered directly above
// (TestMobContainmentKillCommand_* and
// TestMobContainmentRegistry_GroupsByRCONAddress).
