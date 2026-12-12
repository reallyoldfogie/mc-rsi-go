package main

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/curriculum"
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
// discoverRealTrialChamberSpawner's grid scan deterministically without
// a live server.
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

func TestDiscoverRealTrialChamberSpawner_FindsSpawnerAmongScannedCells(t *testing.T) {
	spawnerResp := `{components: {}, normal_config: "minecraft:trial_chamber/ranged/stray/normal", x: 8, y: -24, z: 8, id: "minecraft:trial_spawner", ominous_config: "minecraft:trial_chamber/ranged/stray/ominous"}`
	fake := &scriptedRCON{responses: map[string]string{
		"data get block 8 -24 8": spawnerResp,
	}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	layout, err := discoverRealTrialChamberSpawner(context.Background(), rcon, [3]float64{0, 0, 0}, 16, 8, -24, -24)
	if err != nil {
		t.Fatalf("discoverRealTrialChamberSpawner: %v", err)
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
}

// TestDiscoverRealTrialChamberSpawner_FinePassFindsSpawnerMissedByCoarseGrid
// mirrors the live failure mode discoverRealTrialChamberSpawner's own
// two-pass design was built to fix (TestRealTrialChamberPlaceDiscoverResetLive,
// 2026-12-11: a coarse scan found a real decorated_pot and hopper
// nearby but no trial_spawner on any coarse grid point) - the coarse
// grid here hits a landmark (a decorated_pot, at a coarse step of 8) but
// never a direct trial_spawner hit; the spawner only shows up a few
// blocks off-grid, inside the landmark's own fine-pass radius.
func TestDiscoverRealTrialChamberSpawner_FinePassFindsSpawnerMissedByCoarseGrid(t *testing.T) {
	landmarkResp := `{components: {}, LootTable: "minecraft:pots/trial_chambers/corridor", x: 8, y: -24, z: 8, id: "minecraft:decorated_pot"}`
	spawnerResp := `{components: {}, normal_config: "minecraft:trial_chamber/melee/husk/normal", x: 11, y: -24, z: 9, id: "minecraft:trial_spawner", ominous_config: "minecraft:trial_chamber/melee/husk/ominous"}`
	fake := &scriptedRCON{responses: map[string]string{
		"data get block 8 -24 8":  landmarkResp,
		"data get block 11 -24 9": spawnerResp,
	}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	layout, err := discoverRealTrialChamberSpawner(context.Background(), rcon, [3]float64{0, 0, 0}, 16, 8, -24, -24)
	if err != nil {
		t.Fatalf("discoverRealTrialChamberSpawner: %v", err)
	}
	if layout.SpawnerPos != [3]float64{11, -24, 9} {
		t.Fatalf("SpawnerPos = %v, want (11,-24,9) - the fine pass around the landmark should have found it", layout.SpawnerPos)
	}
	if layout.MobType != "minecraft:husk" {
		t.Errorf("MobType = %q, want minecraft:husk", layout.MobType)
	}
}

func TestDiscoverRealTrialChamberSpawner_NoneFoundReturnsError(t *testing.T) {
	fake := &scriptedRCON{responses: map[string]string{}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	_, err := discoverRealTrialChamberSpawner(context.Background(), rcon, [3]float64{0, 0, 0}, 8, 8, -8, -8)
	if err == nil {
		t.Fatalf("expected an error when no cell scripts a trial_spawner response")
	}
}

func TestApplyRealTrialChamberMobType_OverridesPoolList(t *testing.T) {
	pool := &curriculum.Pool{TrialSpawnerMobTypes: []string{"minecraft:zombie"}}
	applyRealTrialChamberMobType(pool, "minecraft:husk")
	if len(pool.TrialSpawnerMobTypes) != 1 || pool.TrialSpawnerMobTypes[0] != "minecraft:husk" {
		t.Fatalf("TrialSpawnerMobTypes = %v, want [minecraft:husk]", pool.TrialSpawnerMobTypes)
	}

	// nil pool must be a no-op, not a panic - loadOrDiscoverRealTrialChamber's
	// own caller always has a non-nil curriculumPool in production (the
	// validateFlags/connectEnvironments path this feature lives behind
	// already requires one), but this guard is cheap insurance.
	applyRealTrialChamberMobType(nil, "minecraft:husk")
}
