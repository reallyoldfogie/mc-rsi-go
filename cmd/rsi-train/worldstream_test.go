package main

import (
	"testing"

	"github.com/reallyoldfogie/mc-agent/models"
)

func TestIsAirBlockName(t *testing.T) {
	air := []string{"air", "minecraft:air", "cave_air", "minecraft:cave_air", "void_air", "minecraft:void_air"}
	for _, name := range air {
		if !isAirBlockName(name) {
			t.Errorf("isAirBlockName(%q) = false, want true", name)
		}
	}

	notAir := []string{"", "stone", "minecraft:dirt", "air_portal", "void_airship"}
	for _, name := range notAir {
		if isAirBlockName(name) {
			t.Errorf("isAirBlockName(%q) = true, want false", name)
		}
	}
}

// fakeRememberedBlocksAgent is a minimal rememberedBlocksAgent, not a
// full models.Agent (which appendRememberedBlocks never calls anything
// else on - see its own doc comment) - this is exactly why that
// function takes `any` rather than models.Agent.
type fakeRememberedBlocksAgent struct {
	blocks []models.VisibleBlockInfo
	err    error
}

func (f fakeRememberedBlocksAgent) RememberedBlocksNear(radius int) ([]models.VisibleBlockInfo, error) {
	return f.blocks, f.err
}

func TestAppendRememberedBlocksSkipsAnAgentWithoutTheCapability(t *testing.T) {
	live := []worldStreamBlock{{X: 1, Y: 2, Z: 3, Name: "minecraft:stone"}}
	got := appendRememberedBlocks(live, "not an agent at all", 16)
	if len(got) != 1 {
		t.Fatalf("appendRememberedBlocks with no rememberedBlocksAgent capability = %v, want the live list unchanged", got)
	}
}

func TestAppendRememberedBlocksSkipsOnError(t *testing.T) {
	live := []worldStreamBlock{{X: 1, Y: 2, Z: 3, Name: "minecraft:stone"}}
	agent := fakeRememberedBlocksAgent{err: assertAnError}
	got := appendRememberedBlocks(live, agent, 16)
	if len(got) != 1 {
		t.Fatalf("appendRememberedBlocks on a lookup error = %v, want the live list unchanged", got)
	}
}

func TestAppendRememberedBlocksAddsRememberedBlocksNotAlreadyLive(t *testing.T) {
	live := []worldStreamBlock{{X: 1, Y: 2, Z: 3, Name: "minecraft:stone"}}
	agent := fakeRememberedBlocksAgent{blocks: []models.VisibleBlockInfo{
		{X: 1, Y: 2, Z: 3, BlockName: "minecraft:dirt"}, // same position as a live block - live must win
		{X: 9, Y: 9, Z: 9, BlockName: "minecraft:iron_ore"},
		{X: 5, Y: 5, Z: 5, BlockName: "minecraft:air"}, // defensive filter - shouldn't occur, but must never render
	}}

	got := appendRememberedBlocks(live, agent, 16)

	if len(got) != 2 {
		t.Fatalf("appendRememberedBlocks = %+v, want the one live block plus exactly one new remembered block", got)
	}
	if got[0].Name != "minecraft:stone" || got[0].Remembered {
		t.Fatalf("appendRememberedBlocks must leave the original live block untouched, got %+v", got[0])
	}
	if got[1].X != 9 || got[1].Y != 9 || got[1].Z != 9 || got[1].Name != "minecraft:iron_ore" || !got[1].Remembered {
		t.Fatalf("appendRememberedBlocks's new entry = %+v, want the remembered iron_ore tagged Remembered:true", got[1])
	}
}

var assertAnError = fakeWorldstreamErr{}

type fakeWorldstreamErr struct{}

func (fakeWorldstreamErr) Error() string { return "fake world-memory lookup error" }
