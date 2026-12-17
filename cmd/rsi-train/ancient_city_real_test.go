package main

import (
	"context"
	"strings"
	"testing"

	"github.com/reallyoldfogie/mc-client-test-go/testenv"
)

func TestAncientCityResetOrigin(t *testing.T) {
	layout := &ancientCityLayout{AnchorPos: [3]float64{10, -30, 20}}
	if got := ancientCityResetOrigin(layout); got != [3]float64{10, -29, 20} {
		t.Errorf("ancientCityResetOrigin = %v, want {10,-29,20} (one block above AnchorPos)", got)
	}
}

func TestAncientCityBlockEntityKind(t *testing.T) {
	cases := []struct {
		resp string
		want string
	}{
		{notABlockEntityResponse, ""},
		{"", ""},
		{`{components: {}, x: 8, y: -24, z: 8, id: "minecraft:sculk_shrieker"}`, "sculk_shrieker"},
		{`{components: {}, x: 8, y: -24, z: 8, id: "minecraft:sculk_catalyst"}`, "other"},
		{`{components: {}, LootTable: "minecraft:chests/ancient_city/city_center", x: 0, y: -24, z: 0, id: "minecraft:chest"}`, "other"},
	}
	for _, c := range cases {
		if got := ancientCityBlockEntityKind(c.resp); got != c.want {
			t.Errorf("ancientCityBlockEntityKind(%q) = %q, want %q", c.resp, got, c.want)
		}
	}
}

func TestResetAncientCityBlocks_IssuesSetblockAndKill(t *testing.T) {
	rcon, fake := newFakeChamberRCONHelper()
	ctx := context.Background()

	layout := &ancientCityLayout{AnchorPos: [3]float64{10, -30, 20}, Waterlogged: true}
	if err := resetAncientCityBlocks(ctx, rcon, layout); err != nil {
		t.Fatalf("resetAncientCityBlocks: %v", err)
	}

	cmds := fake.commands()
	if len(cmds) != 2 {
		t.Fatalf("got %d commands, want 2 (setblock + kill): %v", len(cmds), cmds)
	}
	setblock := cmds[0]
	for _, want := range []string{
		"setblock 10 -30 20",
		"minecraft:sculk_shrieker[can_summon=true,shrieking=false,waterlogged=true]",
		"replace",
	} {
		if !strings.Contains(setblock, want) {
			t.Errorf("setblock command %q missing %q", setblock, want)
		}
	}

	kill := cmds[1]
	for _, want := range []string{
		"execute positioned 10 -30 20 run kill",
		"distance=..24",
		"type=!minecraft:player",
	} {
		if !strings.Contains(kill, want) {
			t.Errorf("kill command %q missing %q", kill, want)
		}
	}
}

func TestDiscoverAncientCity_FindsAnchorAmongScannedCells(t *testing.T) {
	anchorResp := `{components: {}, x: 8, y: -24, z: 8, id: "minecraft:sculk_shrieker"}`
	fake := &scriptedRCON{responses: map[string]string{
		"data get block 8 -24 8": anchorResp,
		"execute if block 8 -24 8 minecraft:sculk_shrieker[waterlogged=true] run data get block 8 -24 8": anchorResp,
	}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	layout, err := discoverAncientCity(context.Background(), rcon, [3]float64{0, 0, 0}, 16, 8, 1, -24, -24)
	if err != nil {
		t.Fatalf("discoverAncientCity: %v", err)
	}
	if layout.AnchorPos != [3]float64{8, -24, 8} {
		t.Errorf("AnchorPos = %v, want (8,-24,8)", layout.AnchorPos)
	}
	if !layout.Waterlogged {
		t.Errorf("Waterlogged = false, want true (the only probe scripted to match)")
	}
	if layout.Center != [3]float64{0, 0, 0} {
		t.Errorf("Center = %v, want (0,0,0)", layout.Center)
	}
}

// TestDiscoverAncientCity_FinePassFindsAnchorMissedByCoarseGrid mirrors
// TestDiscoverRealTrialChamber_FinePassFindsSpawnerMissedByCoarseGrid -
// the coarse grid hits a landmark (a chest) but never a direct
// sculk_shrieker hit; the shrieker only shows up a few blocks off-grid,
// inside the landmark's own fine-pass radius.
func TestDiscoverAncientCity_FinePassFindsAnchorMissedByCoarseGrid(t *testing.T) {
	landmarkResp := `{components: {}, LootTable: "minecraft:chests/ancient_city/city_center", x: 8, y: -24, z: 8, id: "minecraft:chest"}`
	anchorResp := `{components: {}, x: 11, y: -24, z: 9, id: "minecraft:sculk_shrieker"}`
	fake := &scriptedRCON{responses: map[string]string{
		"data get block 8 -24 8":  landmarkResp,
		"data get block 11 -24 9": anchorResp,
	}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	layout, err := discoverAncientCity(context.Background(), rcon, [3]float64{0, 0, 0}, 16, 8, 1, -24, -24)
	if err != nil {
		t.Fatalf("discoverAncientCity: %v", err)
	}
	if layout.AnchorPos != [3]float64{11, -24, 9} {
		t.Fatalf("AnchorPos = %v, want (11,-24,9) - the fine pass around the landmark should have found it", layout.AnchorPos)
	}
	if layout.Waterlogged {
		t.Errorf("Waterlogged = true, want false (no probe scripted to match, defensive fallback)")
	}
}

func TestDiscoverAncientCity_NoneFoundReturnsError(t *testing.T) {
	fake := &scriptedRCON{responses: map[string]string{}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	_, err := discoverAncientCity(context.Background(), rcon, [3]float64{0, 0, 0}, 8, 8, 1, -8, -8)
	if err == nil {
		t.Fatalf("expected an error when no cell scripts a sculk_shrieker response")
	}
}

func TestVerifyAncientCityLayout(t *testing.T) {
	anchorResp := `{components: {}, x: 8, y: -24, z: 8, id: "minecraft:sculk_shrieker"}`
	fake := &scriptedRCON{responses: map[string]string{
		"data get block 8 -24 8": anchorResp,
	}}
	rcon := testenv.NewRCONHelper(fake, testenv.MinecraftVersion("1.21.11"))

	stillGood := &ancientCityLayout{AnchorPos: [3]float64{8, -24, 8}}
	if !verifyAncientCityLayout(context.Background(), rcon, stillGood) {
		t.Errorf("verifyAncientCityLayout = false, want true (anchor still a real sculk_shrieker)")
	}

	stale := &ancientCityLayout{AnchorPos: [3]float64{99, -24, 99}}
	if verifyAncientCityLayout(context.Background(), rcon, stale) {
		t.Errorf("verifyAncientCityLayout = true, want false (no sculk_shrieker response scripted for that position)")
	}
}
