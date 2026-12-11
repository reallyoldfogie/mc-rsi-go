package main

import (
	"context"
	"strings"
	"sync"
	"testing"

	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/curriculum"
)

// fakeChamberRCON is a minimal testenv.RCON backing a real
// testenv.RCONHelper via testenv.NewRCONHelper - the same approach
// pkg/pvp/arena_test.go's own fakeRCON already uses, so SetBlock's real
// command-formatting logic runs unmodified against scripted calls.
type fakeChamberRCON struct {
	mu   sync.Mutex
	cmds []string
}

func (f *fakeChamberRCON) Exec(ctx context.Context, cmd string) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.cmds = append(f.cmds, cmd)
	return "", nil
}

func (f *fakeChamberRCON) Close() error                        { return nil }
func (f *fakeChamberRCON) Reconnect(ctx context.Context) error { return nil }

func (f *fakeChamberRCON) commands() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.cmds...)
}

func newFakeChamberRCONHelper() (testenv.RCONHelper, *fakeChamberRCON) {
	f := &fakeChamberRCON{}
	return testenv.NewRCONHelper(f, testenv.MinecraftVersion("1.21.11")), f
}

// TestPlaceOneBlock_SpawnerPlacesRealTrialSpawnerWithConfig confirms the
// hand-authored zombieTrialSpawnerBlock (trial_chamber_seed.go) produces
// a /setblock command carrying the real block, its block-state
// properties, and its block-entity NBT - not just a bare block name.
func TestPlaceOneBlock_SpawnerPlacesRealTrialSpawnerWithConfig(t *testing.T) {
	rcon, fake := newFakeChamberRCONHelper()
	ctx := context.Background()

	pe, nbt := zombieTrialSpawnerBlock()
	if err := placeOneBlock(ctx, rcon, pe, nbt, [3]float64{101, 65, 201}); err != nil {
		t.Fatalf("placeOneBlock: %v", err)
	}

	cmds := fake.commands()
	if len(cmds) != 1 {
		t.Fatalf("got %d commands, want 1: %v", len(cmds), cmds)
	}
	cmd := cmds[0]
	if !strings.HasPrefix(cmd, "setblock 101 65 201 minecraft:trial_spawner[") {
		t.Errorf("spawner setblock command = %q, want it positioned at (101,65,201) with state brackets", cmd)
	}
	for _, want := range []string{
		`"id":"minecraft:trial_spawner"`,
		"normal_config",
		"minecraft:trial_chamber/melee/zombie/normal",
		" replace",
	} {
		if !strings.Contains(cmd, want) {
			t.Errorf("spawner setblock command = %q, missing %q", cmd, want)
		}
	}
}

// TestPlaceOneBlock_VaultPlacesRealVaultWithConfig mirrors the spawner
// test above for plainVaultBlock, confirming the real key_item/loot_table
// config comes through, matching rlenv's own vaultKeyItemName
// ("minecraft:trial_key", the plain vault's key - not the ominous
// vault's "minecraft:ominous_trial_key").
func TestPlaceOneBlock_VaultPlacesRealVaultWithConfig(t *testing.T) {
	rcon, fake := newFakeChamberRCONHelper()
	ctx := context.Background()

	pe, nbt := plainVaultBlock()
	if err := placeOneBlock(ctx, rcon, pe, nbt, [3]float64{0, 64, 0}); err != nil {
		t.Fatalf("placeOneBlock: %v", err)
	}

	cmds := fake.commands()
	if len(cmds) != 1 {
		t.Fatalf("got %d commands, want 1: %v", len(cmds), cmds)
	}
	cmd := cmds[0]
	for _, want := range []string{
		`"id":"minecraft:vault"`,
		`"loot_table":"minecraft:chests/trial_chambers/reward"`,
		`"id":"minecraft:trial_key"`,
	} {
		if !strings.Contains(cmd, want) {
			t.Errorf("vault setblock command = %q, missing %q", cmd, want)
		}
	}
	if strings.Contains(cmd, "ominous_trial_key") {
		t.Errorf("vault setblock command = %q, placed the ominous key by mistake", cmd)
	}
}

func TestSeedTrialChamberStructures_NilPoolNoOp(t *testing.T) {
	if err := seedTrialChamberStructures(context.Background(), "unreachable:0", "x", testenv.MinecraftVersion("1.21.11"), [3]float64{0, 64, 0}, nil); err != nil {
		t.Fatalf("seedTrialChamberStructures(nil pool) = %v, want nil (no-op, never dials RCON)", err)
	}
}

func TestSeedTrialChamberStructures_NeitherKindConfiguredNoOp(t *testing.T) {
	pool := &curriculum.Pool{}
	if err := seedTrialChamberStructures(context.Background(), "unreachable:0", "x", testenv.MinecraftVersion("1.21.11"), [3]float64{0, 64, 0}, pool); err != nil {
		t.Fatalf("seedTrialChamberStructures(neither kind configured) = %v, want nil", err)
	}
}

// TestSeedTrialChamberStructures_RejectsMultipleMobTypes confirms the
// guard against seeding more than one spawner mob type into the shared
// template fires as a config-validation error, before ever dialing RCON
// (the "unreachable" address below would otherwise surface a dial error
// instead, masking which failure actually happened).
func TestSeedTrialChamberStructures_RejectsMultipleMobTypes(t *testing.T) {
	pool := &curriculum.Pool{
		TrialSpawnerRadius:   16,
		TrialSpawnerMobTypes: []string{"minecraft:zombie", "minecraft:husk"},
	}
	err := seedTrialChamberStructures(context.Background(), "unreachable:0", "x", testenv.MinecraftVersion("1.21.11"), [3]float64{0, 64, 0}, pool)
	if err == nil {
		t.Fatal("seedTrialChamberStructures(2 mob types) = nil, want an error")
	}
	if !strings.Contains(err.Error(), "exactly 1 is supported") {
		t.Errorf("error = %q, want it to explain the single-mob-type requirement", err.Error())
	}
}

// TestSeedTrialChamberStructures_RejectsUnmappedMobType confirms an
// unmapped mob type fails the same way - a clear config error, not a
// dial attempt against an address that happens to be unreachable in this
// test.
func TestSeedTrialChamberStructures_RejectsUnmappedMobType(t *testing.T) {
	pool := &curriculum.Pool{
		TrialSpawnerRadius:   16,
		TrialSpawnerMobTypes: []string{"minecraft:warden"},
	}
	err := seedTrialChamberStructures(context.Background(), "unreachable:0", "x", testenv.MinecraftVersion("1.21.11"), [3]float64{0, 64, 0}, pool)
	if err == nil {
		t.Fatal("seedTrialChamberStructures(unmapped mob type) = nil, want an error")
	}
	if !strings.Contains(err.Error(), "no trial-spawner block builder") {
		t.Errorf("error = %q, want it to explain the missing block builder", err.Error())
	}
}

func TestNormalizedMobType(t *testing.T) {
	cases := map[string]string{
		"minecraft:zombie": "zombie",
		"Zombie":           "zombie",
		"  zombie  ":       "zombie",
		"ZOMBIE":           "zombie",
	}
	for in, want := range cases {
		if got := normalizedMobType(in); got != want {
			t.Errorf("normalizedMobType(%q) = %q, want %q", in, got, want)
		}
	}
}
