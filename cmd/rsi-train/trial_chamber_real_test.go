package main

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

func TestExtractQuotedField(t *testing.T) {
	resp := `{components: {}, normal_config: "minecraft:trial_chamber/melee/zombie/normal", x: 2000, y: -60, z: 0, id: "minecraft:trial_spawner", ominous_config: "minecraft:trial_chamber/melee/zombie/ominous"}`

	if got, ok := extractQuotedField(resp, "normal_config"); !ok || got != "minecraft:trial_chamber/melee/zombie/normal" {
		t.Fatalf("normal_config = %q, %v, want minecraft:trial_chamber/melee/zombie/normal, true", got, ok)
	}
	if got, ok := extractQuotedField(resp, "ominous_config"); !ok || got != "minecraft:trial_chamber/melee/zombie/ominous" {
		t.Fatalf("ominous_config = %q, %v, want minecraft:trial_chamber/melee/zombie/ominous, true", got, ok)
	}
	if got, ok := extractQuotedField(resp, "id"); !ok || got != "minecraft:trial_spawner" {
		t.Fatalf("id = %q, %v, want minecraft:trial_spawner, true", got, ok)
	}
	if _, ok := extractQuotedField(resp, "nope"); ok {
		t.Fatalf("extractQuotedField found a field that isn't in the response")
	}
}

func TestMobTypeFromSpawnerConfig(t *testing.T) {
	cases := []struct {
		normalConfig string
		want         string
		wantOK       bool
	}{
		{"minecraft:trial_chamber/melee/zombie/normal", "minecraft:zombie", true},
		{"minecraft:trial_chamber/small_melee/cave_spider/normal", "minecraft:cave_spider", true},
		{"minecraft:trial_chamber/ranged/skeleton/normal", "minecraft:skeleton", true},
		{"nonsense", "", false},
		{"", "", false},
	}
	for _, c := range cases {
		got, ok := mobTypeFromSpawnerConfig(c.normalConfig)
		if ok != c.wantOK || got != c.want {
			t.Errorf("mobTypeFromSpawnerConfig(%q) = %q, %v, want %q, %v", c.normalConfig, got, ok, c.want, c.wantOK)
		}
	}
}

func TestResetRealTrialChamberBlocks_IssuesSetblockAndKill(t *testing.T) {
	rcon, fake := newFakeChamberRCONHelper()
	ctx := context.Background()

	layout := &realTrialChamberLayout{
		SpawnerPos:    [3]float64{10, -30, 20},
		MobType:       "minecraft:husk",
		NormalConfig:  "minecraft:trial_chamber/melee/husk/normal",
		OminousConfig: "minecraft:trial_chamber/melee/husk/ominous",
	}
	if err := resetRealTrialChamberBlocks(ctx, rcon, layout); err != nil {
		t.Fatalf("resetRealTrialChamberBlocks: %v", err)
	}

	cmds := fake.commands()
	if len(cmds) != 2 {
		t.Fatalf("got %d commands, want 2 (setblock + kill): %v", len(cmds), cmds)
	}
	setblock := cmds[0]
	for _, want := range []string{
		"setblock 10 -30 20",
		"minecraft:trial_spawner[ominous=false,trial_spawner_state=waiting_for_players]",
		`normal_config:"minecraft:trial_chamber/melee/husk/normal"`,
		`ominous_config:"minecraft:trial_chamber/melee/husk/ominous"`,
		"replace",
	} {
		if !strings.Contains(setblock, want) {
			t.Errorf("setblock command %q missing %q", setblock, want)
		}
	}

	kill := cmds[1]
	for _, want := range []string{
		"execute positioned 10 -30 20 run kill",
		fmt.Sprintf("distance=..%d", realTrialChamberCleanupRadius),
		"type=!minecraft:player",
	} {
		if !strings.Contains(kill, want) {
			t.Errorf("kill command %q missing %q", kill, want)
		}
	}
}

// scriptedRCON is a testenv.RCON whose Exec looks up a pre-set response
// for an exact command string (empty string response, as if the probed
// cell were air, for anything not explicitly scripted) - used to drive
// discoverRealTrialChamber's grid scan deterministically without a live
// server.
type scriptedRCON struct {
	mu        sync.Mutex
	responses map[string]string
	calls     int
}

func (s *scriptedRCON) Exec(ctx context.Context, cmd string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.calls++
	return s.responses[cmd], nil
}
func (s *scriptedRCON) Close() error                        { return nil }
func (s *scriptedRCON) Reconnect(ctx context.Context) error { return nil }

// vaultFacingProbeCmd builds the exact "execute if block ..." command
// discoverVaultFacing issues for one candidate facing - scriptedRCON
// tests script this key directly rather than going through the real
// function, since that's the whole point of the fake.
func vaultFacingProbeCmd(x, y, z int, facing string) string {
	return fmt.Sprintf("execute if block %d %d %d minecraft:vault[facing=%s] run data get block %d %d %d", x, y, z, facing, x, y, z)
}

func TestDiscoverRealTrialChamber_FindsSpawnerAndVaultAmongScannedCells(t *testing.T) {
	spawnerResp := `{components: {}, normal_config: "minecraft:trial_chamber/ranged/stray/normal", x: 8, y: -24, z: 8, id: "minecraft:trial_spawner", ominous_config: "minecraft:trial_chamber/ranged/stray/ominous"}`
	vaultResp := `{components: {}, server_data: {state_updating_resumes_at: 303L}, x: 0, y: -24, z: 16, id: "minecraft:vault", config: {key_item: {count: 1, id: "minecraft:trial_key"}}, shared_data: {}}`
	fake := &scriptedRCON{responses: map[string]string{
		"data get block 8 -24 8":              spawnerResp,
		"data get block 0 -24 16":              vaultResp,
		vaultFacingProbeCmd(0, -24, 16, "east"): vaultResp,
	}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	layout, err := discoverRealTrialChamber(context.Background(), rcon, [3]float64{0, 0, 0}, 16, 8, -24, -24)
	if err != nil {
		t.Fatalf("discoverRealTrialChamber: %v", err)
	}
	if layout.SpawnerPos != [3]float64{8, -24, 8} {
		t.Errorf("SpawnerPos = %v, want (8,-24,8)", layout.SpawnerPos)
	}
	if layout.MobType != "minecraft:stray" {
		t.Errorf("MobType = %q, want minecraft:stray", layout.MobType)
	}
	if layout.NormalConfig != "minecraft:trial_chamber/ranged/stray/normal" {
		t.Errorf("NormalConfig = %q", layout.NormalConfig)
	}
	if layout.OminousConfig != "minecraft:trial_chamber/ranged/stray/ominous" {
		t.Errorf("OminousConfig = %q", layout.OminousConfig)
	}
	if layout.VaultPos != [3]float64{0, -24, 16} {
		t.Errorf("VaultPos = %v, want (0,-24,16)", layout.VaultPos)
	}
	if layout.VaultFacing != "east" {
		t.Errorf("VaultFacing = %q, want east (the only facing scripted to match)", layout.VaultFacing)
	}
	if layout.Center != [3]float64{0, 0, 0} {
		t.Errorf("Center = %v, want (0,0,0)", layout.Center)
	}
}

// TestDiscoverRealTrialChamber_FinePassFindsSpawnerMissedByCoarseGrid
// mirrors the live failure mode discoverRealTrialChamber's own two-pass
// design was built to fix (TestRealTrialChamberPlaceDiscoverResetLive,
// 2026-12-11: a coarse scan found a real decorated_pot and hopper
// nearby but no trial_spawner on any coarse grid point) - the coarse
// grid here hits a landmark (a decorated_pot, at a coarse step of 8) but
// never a direct trial_spawner hit; the spawner only shows up a few
// blocks off-grid, inside the landmark's own fine-pass radius. The vault
// is a direct coarse hit, same as the other test, so this test is
// focused on the fine-pass behavior alone.
func TestDiscoverRealTrialChamber_FinePassFindsSpawnerMissedByCoarseGrid(t *testing.T) {
	landmarkResp := `{components: {}, LootTable: "minecraft:pots/trial_chambers/corridor", x: 8, y: -24, z: 8, id: "minecraft:decorated_pot"}`
	spawnerResp := `{components: {}, normal_config: "minecraft:trial_chamber/melee/husk/normal", x: 11, y: -24, z: 9, id: "minecraft:trial_spawner", ominous_config: "minecraft:trial_chamber/melee/husk/ominous"}`
	vaultResp := `{components: {}, x: 0, y: -24, z: 16, id: "minecraft:vault", config: {key_item: {count: 1, id: "minecraft:trial_key"}}}`
	fake := &scriptedRCON{responses: map[string]string{
		"data get block 8 -24 8":               landmarkResp,
		"data get block 11 -24 9":               spawnerResp,
		"data get block 0 -24 16":               vaultResp,
		vaultFacingProbeCmd(0, -24, 16, "north"): vaultResp,
	}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	layout, err := discoverRealTrialChamber(context.Background(), rcon, [3]float64{0, 0, 0}, 16, 8, -24, -24)
	if err != nil {
		t.Fatalf("discoverRealTrialChamber: %v", err)
	}
	if layout.SpawnerPos != [3]float64{11, -24, 9} {
		t.Fatalf("SpawnerPos = %v, want (11,-24,9) - the fine pass around the landmark should have found it", layout.SpawnerPos)
	}
	if layout.MobType != "minecraft:husk" {
		t.Errorf("MobType = %q, want minecraft:husk", layout.MobType)
	}
	if layout.VaultPos != [3]float64{0, -24, 16} {
		t.Errorf("VaultPos = %v, want (0,-24,16)", layout.VaultPos)
	}
}

func TestDiscoverRealTrialChamber_NoneFoundReturnsError(t *testing.T) {
	fake := &scriptedRCON{responses: map[string]string{}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	_, err := discoverRealTrialChamber(context.Background(), rcon, [3]float64{0, 0, 0}, 8, 8, -8, -8)
	if err == nil {
		t.Fatalf("expected an error when no cell scripts a trial_spawner or vault response")
	}
}

func TestDiscoverRealTrialChamber_SpawnerFoundButNoVaultReturnsError(t *testing.T) {
	spawnerResp := `{components: {}, normal_config: "minecraft:trial_chamber/melee/zombie/normal", x: 0, y: -8, z: 0, id: "minecraft:trial_spawner", ominous_config: "minecraft:trial_chamber/melee/zombie/ominous"}`
	fake := &scriptedRCON{responses: map[string]string{
		"data get block 0 -8 0": spawnerResp,
	}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	_, err := discoverRealTrialChamber(context.Background(), rcon, [3]float64{0, 0, 0}, 8, 8, -8, -8)
	if err == nil {
		t.Fatalf("expected an error when a spawner is found but no vault ever is")
	}
}

func TestResetRealTrialChamberVault_IssuesSetblockAndKill(t *testing.T) {
	rcon, fake := newFakeChamberRCONHelper()
	ctx := context.Background()

	layout := &realTrialChamberLayout{
		VaultPos:    [3]float64{5, -40, 15},
		VaultFacing: "south",
	}
	if err := resetRealTrialChamberVault(ctx, rcon, layout); err != nil {
		t.Fatalf("resetRealTrialChamberVault: %v", err)
	}

	cmds := fake.commands()
	if len(cmds) != 2 {
		t.Fatalf("got %d commands, want 2 (setblock + kill): %v", len(cmds), cmds)
	}
	setblock := cmds[0]
	for _, want := range []string{
		"setblock 5 -40 15",
		"minecraft:vault[facing=south,ominous=false,vault_state=inactive]",
		`key_item:{id:"minecraft:trial_key",count:1}`,
		`loot_table:"minecraft:chests/trial_chambers/reward"`,
		"replace",
	} {
		if !strings.Contains(setblock, want) {
			t.Errorf("setblock command %q missing %q", setblock, want)
		}
	}

	kill := cmds[1]
	for _, want := range []string{
		"execute positioned 5 -40 15 run kill",
		fmt.Sprintf("distance=..%d", realTrialChamberCleanupRadius),
		"type=!minecraft:player",
	} {
		if !strings.Contains(kill, want) {
			t.Errorf("kill command %q missing %q", kill, want)
		}
	}
}
