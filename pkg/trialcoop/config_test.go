package trialcoop

import (
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/pvp"
	"testing"
)

func validConfig() Config {
	return Config{
		RunID:          "coop-smoke",
		CheckpointRoot: "./runs/coop-smoke",
		Training:       pvp.TrainingConfig{CheckpointInterval: pvp.Duration(1)},
		Server: pvp.ServerConfig{World: pvp.WorldSource{
			Kind:          pvp.WorldSourceExisting,
			MCAgentConfig: "./mc-agent-config.json",
		}},
		Chamber: ChamberConfig{
			ID:                  "chamber-1",
			CloneAreaFrom:       "100,64,100",
			CloneAreaRadius:     16,
			DestinationCenter:   "500,64,500",
			TaskKind:            TaskTrialSpawnerClear,
			TrialSpawnerMobType: "minecraft:zombie",
			SearchRadius:        16,
			Participants: []CoopParticipant{
				{ID: "bot1", HiddenLayers: 2, HiddenSize: 128},
				{ID: "bot2", HiddenLayers: 2, HiddenSize: 128},
			},
		},
	}
}

func TestConfig_ValidatesCleanly(t *testing.T) {
	if err := validConfig().Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

func TestConfig_RejectsEmptyRunID(t *testing.T) {
	cfg := validConfig()
	cfg.RunID = ""
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error for an empty run_id")
	}
}

func TestConfig_RejectsFewerThanTwoParticipants(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.Participants = cfg.Chamber.Participants[:1]
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error for fewer than 2 participants")
	}
}

func TestConfig_RejectsDuplicateParticipantIDs(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.Participants = append(cfg.Chamber.Participants, cfg.Chamber.Participants[0])
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error for duplicate participant IDs")
	}
}

func TestConfig_RejectsUnknownTaskKind(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.TaskKind = "not_a_real_kind"
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error for an unknown task_kind")
	}
}

func TestConfig_RejectsTrialSpawnerClearWithoutMobType(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.TrialSpawnerMobType = ""
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error when trial_spawner_clear has no trial_spawner_mob_type")
	}
}

func TestConfig_RejectsUnlockVaultWithMobType(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.TaskKind = TaskUnlockVault
	// TrialSpawnerMobType is still set from validConfig(); unlock_vault
	// must reject it rather than silently ignoring it.
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error when unlock_vault also sets trial_spawner_mob_type")
	}
}

func TestConfig_AcceptsUnlockVaultWithoutMobType(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.TaskKind = TaskUnlockVault
	cfg.Chamber.TrialSpawnerMobType = ""
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}

func TestConfig_RejectsBadCloneAreaFrom(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.CloneAreaFrom = "not-xyz"
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error for an unparseable clone_area_from")
	}
}

func TestConfig_RejectsBadDestinationCenter(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.DestinationCenter = "1,2"
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error for an unparseable destination_center")
	}
}

func TestConfig_RejectsZeroSearchRadius(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.SearchRadius = 0
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error for a zero search_radius")
	}
}

func TestConfig_RejectsNegativeTrainingDuration(t *testing.T) {
	cfg := validConfig()
	cfg.Training.Duration = pvp.Duration(-1)
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error for a negative training.duration")
	}
}

func TestConfig_RejectsRecurrentWithoutChunkLen(t *testing.T) {
	cfg := validConfig()
	cfg.Chamber.Participants[0].Recurrent = true
	if err := cfg.Validate(); err == nil {
		t.Fatal("want an error for recurrent without a positive recurrent_chunk_len")
	}
}

func TestParseXYZ_RoundTrips(t *testing.T) {
	v, err := ParseXYZ("1,2.5,-3")
	if err != nil {
		t.Fatalf("ParseXYZ: %v", err)
	}
	want := [3]float64{1, 2.5, -3}
	if v != want {
		t.Fatalf("ParseXYZ = %v, want %v", v, want)
	}
}

func TestParseXYZ_RejectsWrongPartCount(t *testing.T) {
	if _, err := ParseXYZ("1,2"); err == nil {
		t.Fatal("want an error for a 2-part string")
	}
}
