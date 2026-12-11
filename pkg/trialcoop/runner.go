package trialcoop

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	crlconfig "github.com/reallyoldfogie/cRL-go/pkg/config"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	"github.com/reallyoldfogie/mc-agent/models"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/liveview"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/parallelenv"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/pvp"
)

// Run connects every configured chamber participant to the shared server
// and trains all of them continuously, cooperatively, until ctx is done.
func Run(ctx context.Context, cfg Config) error {
	return RunWithObservability(ctx, cfg, nil, nil)
}

// RunWithObservability behaves like Run, additionally recording every
// participant's own epoch/checkpoint/stopped metrics (reusing pvp.Metrics
// directly - its "rsi_pvp_*" metric names are a cosmetic mismatch for a
// cooperative run, not a functional one; renaming/parameterizing that
// prefix is a pkg/pvp change, out of scope here) if metrics is non-nil,
// and registering every connection into view (pkg/liveview) under phase
// "training" if non-nil, mirroring pvp.RunWithObservability.
func RunWithObservability(ctx context.Context, cfg Config, metrics *pvp.Metrics, view *liveview.Registry) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	base, err := mcconfig.Load(cfg.Server.World.MCAgentConfig)
	if err != nil {
		return fmt.Errorf("trialcoop: loading mc-agent config: %w", err)
	}
	trainerSettings := crlconfig.Default()
	if cfg.TrainerConfig != "" {
		trainerSettings, err = crlconfig.Load(cfg.TrainerConfig)
		if err != nil {
			return fmt.Errorf("trialcoop: loading trainer config: %w", err)
		}
	}

	sourceXYZ, err := ParseXYZ(cfg.Chamber.CloneAreaFrom)
	if err != nil {
		return fmt.Errorf("trialcoop: chamber.clone_area_from: %w", err)
	}
	destXYZ, err := ParseXYZ(cfg.Chamber.DestinationCenter)
	if err != nil {
		return fmt.Errorf("trialcoop: chamber.destination_center: %w", err)
	}
	source := models.V3{X: sourceXYZ[0], Y: sourceXYZ[1], Z: sourceXYZ[2]}
	destination := models.V3{X: destXYZ[0], Y: destXYZ[1], Z: destXYZ[2]}

	height := cfg.Chamber.CloneAreaHeight
	if height <= 0 {
		height = 4
	}
	depth := cfg.Chamber.CloneAreaDepth
	if depth <= 0 {
		depth = 3
	}

	connected := make(map[string]*ConnectedParticipant, len(cfg.Chamber.Participants))
	closeAll := func() {
		for _, c := range connected {
			_ = c.Close()
		}
	}

	participantNames := make([]string, 0, len(cfg.Chamber.Participants))
	totalBots := len(cfg.Chamber.Participants)
	for i, p := range cfg.Chamber.Participants {
		settings := parallelenv.DeriveSharedServerSettings(base, i, totalBots)
		c, err := ConnectCoopParticipant(ctx, p, settings, cfg.Chamber, destination)
		if err != nil {
			closeAll()
			return fmt.Errorf("trialcoop: connecting participant %q: %w", p.ID, err)
		}
		connected[p.ID] = c
		participantNames = append(participantNames, c.Username)

		if view != nil {
			index := view.AddCompetition(c.Username, c.Agent, cfg.RunID, "", p.ID, "")
			view.UpdateEpisode(index, func(s *liveview.Snapshot) { s.Phase = "training" })
		}
	}
	defer closeAll()

	arena := ChamberArena{
		RCON:             c0RCON(connected, cfg.Chamber.Participants),
		Source:           source,
		Destination:      destination,
		Radius:           cfg.Chamber.CloneAreaRadius,
		Height:           height,
		Depth:            depth,
		ParticipantNames: participantNames,
	}
	barrier := pvp.NewMatchBarrier(len(cfg.Chamber.Participants), arena)

	checkpointDir := cfg.CheckpointRoot
	if err := os.MkdirAll(checkpointDir, 0o755); err != nil {
		return fmt.Errorf("trialcoop: creating checkpoint directory %s: %w", checkpointDir, err)
	}

	// The training deadline starts here, after every participant has
	// finished connecting - not from RunWithObservability's own entry,
	// which would otherwise erode real training time by however long
	// live bot connections happen to take, same reasoning as
	// pvp.Run's own trainCtx (and the same bug found live here when this
	// wiring was first missing entirely: a 4-minute Duration never took
	// effect, so the run only stopped when go test's own -timeout killed
	// it 10 minutes in, leaking the Docker container).
	trainCtx := ctx
	if time.Duration(cfg.Training.Duration) > 0 {
		var cancel context.CancelFunc
		trainCtx, cancel = context.WithTimeout(ctx, time.Duration(cfg.Training.Duration))
		defer cancel()
	}

	var wg sync.WaitGroup
	errs := make([]error, len(cfg.Chamber.Participants))
	for i, p := range cfg.Chamber.Participants {
		c := connected[p.ID]
		wrapped := pvp.NewMatchEnvironment(c.Env, barrier)
		checkpointPath := filepath.Join(checkpointDir, p.ID+".json")
		session, err := pvp.NewParticipantSession(p.ID, pvp.Participant{
			ID:                p.ID,
			Managed:           true,
			HiddenLayers:      p.HiddenLayers,
			HiddenSize:        p.HiddenSize,
			Recurrent:         p.Recurrent,
			RecurrentChunkLen: p.RecurrentChunkLen,
		}, checkpointPath, time.Duration(cfg.Training.CheckpointInterval), trainerSettings, wrapped)
		if err != nil {
			return fmt.Errorf("trialcoop: building session for %q: %w", p.ID, err)
		}
		if metrics != nil {
			session.Metrics = metrics.Participant(p.ID)
		}
		wg.Add(1)
		go func(i int, session *pvp.ParticipantSession) {
			defer wg.Done()
			errs[i] = session.Train(trainCtx)
		}(i, session)
	}
	wg.Wait()

	for i, err := range errs {
		if isUnexpectedStopError(err) {
			return fmt.Errorf("trialcoop: participant %q: %w", cfg.Chamber.Participants[i].ID, err)
		}
	}
	return nil
}

// c0RCON returns the first connected participant's own RCON handle - any
// one connected bot's agent can act as the chamber's RCON controller
// (generic RCON helpers, not self-referential), same reasoning as
// pvp.connectMatch's rt.rcon derivation.
func c0RCON(connected map[string]*ConnectedParticipant, participants []CoopParticipant) testenv.RCONHelper {
	for _, p := range participants {
		if c, ok := connected[p.ID]; ok {
			if rc := c.Agent.Config().RCON; rc != nil {
				return rc
			}
		}
	}
	return nil
}

// isUnexpectedStopError reports whether err is something other than a
// normal, expected stop (the caller's own context deadline/cancellation).
// Duplicated from pvp.isUnexpectedStopError (unexported there, so not
// importable) - see that function's own doc comment for why errors.Is,
// not ==, is required here.
func isUnexpectedStopError(err error) bool {
	return err != nil && !errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, context.Canceled)
}
