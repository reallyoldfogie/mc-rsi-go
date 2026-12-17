// Command rsi-train runs mc-rsi-trainer's leapfrog training loop
// (docs/plans/03-single-task-leapfrog-evaluation-loop.md,
// docs/plans/04-training-entrypoint-and-observability.md): connect one
// live mc-agent bot session, repeatedly run leapfrog rounds against it,
// and persist winning generations via pkg/lineage.
//
// Configuration is split across two independently-owned formats, not
// unified into one of this command's own: -mc-agent-config points at
// mc-agent's own config.Settings JSON (connection, RCON, the rlenv task
// itself, replay recording, ...) — reused as-is, matching how
// mc-agent's own cmd/rl-train already does this, rather than this repo
// inventing a parallel connection-config format. -trainer-config, if
// given, points at cRL-go's own config.Settings JSON (PPO
// hyperparameters) — also reused as-is; config.Default() applies if
// omitted.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	oldrand "math/rand"
	"math/rand/v2"
	"os"
	"os/signal"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/reallyoldfogie/cRL-go/pkg/actorcritic"
	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"
	crlconfig "github.com/reallyoldfogie/cRL-go/pkg/config"
	"github.com/reallyoldfogie/cRL-go/pkg/ppo"
	"github.com/reallyoldfogie/cRL-go/pkg/rl"

	"github.com/reallyoldfogie/mc-agent/actions"
	"github.com/reallyoldfogie/mc-agent/agent"
	mcconfig "github.com/reallyoldfogie/mc-agent/config"
	_ "github.com/reallyoldfogie/mc-agent/handler_versions" // registers version-specific packet handlers
	"github.com/reallyoldfogie/mc-agent/models"
	"github.com/reallyoldfogie/mc-agent/rlenv"
	"github.com/reallyoldfogie/mc-agent/utils"
	rofutils "github.com/reallyoldfogie/mc-bot-go/utils"
	"github.com/reallyoldfogie/mc-client-test-go/testenv"

	competitioncfg "github.com/reallyoldfogie/mc-rsi-trainer/pkg/competition"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/curriculum"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/curriculum/rlenvadapter"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/leapfrog"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/lineage"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/nethealth"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/parallelenv"
	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/sshtunnel"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		log.Print(err)
		if errors.Is(err, errNetworkDead) {
			os.Exit(exitNetworkDead)
		}
		os.Exit(1)
	}
}

// flags holds this command's own parsed CLI flags. Kept as an unexported
// struct (not passed around as loose *string/*int flag.Value pointers)
// so parseFlags's validation and run's actual use of the values stay
// clearly separated — matches mc-agent/cmd/rl-train's overall shape,
// minus that command's config.RegisterXFlags layering, which is
// mc-agent's own package and not reusable from here.
type flags struct {
	checkpointDir                         string
	packetLogs                            bool
	logFile                               string
	logMaxSizeMB                          int
	logMaxBackups                         int
	mcAgentConfigPath                     string
	trainerConfigPath                     string
	epochsPerGeneration                   int
	evalEpisodes                          int
	evalEpisodeLen                        int
	checkpointInterval                    int
	maxRounds                             int
	maxStepTimeouts                       int
	stuckTimeout                          int
	timePenalty                           float64
	evalGreedy                            bool
	normalizeObservation                  bool
	winZScore                             float64
	minWinMargin                          float64
	studentCandidates                     int
	seedCandidatesFromArchive             bool
	archiveExploreEveryRounds             int
	goMemLimit                            string
	clearAreaRadius                       int
	cloneAreaFrom                         string
	cloneAreaFromParsed                   [3]float64
	cloneAreaRadius                       int
	cloneAreaHeight                       int
	cloneAreaDepth                        int
	cloneAreaJitter                       int
	trialChamberRealPoolSize              int
	trialChamberRealPoolBase              string
	trialChamberRealPoolBaseParsed        [3]float64
	trialChamberRealPoolSpacing           int
	trialChamberRealCacheFile             string
	trialChamberRealSearchRadius          int
	trialChamberRealSearchStep            int
	trialChamberRealMinY                  int
	trialChamberRealMaxY                  int
	ancientCityPoolSize                   int
	ancientCityPoolBase                   string
	ancientCityPoolBaseParsed             [3]float64
	ancientCityPoolSpacing                int
	ancientCityCacheFile                  string
	ancientCitySearchRadius               int
	ancientCitySearchStep                 int
	ancientCitySearchYStep                int
	ancientCityMinY                       int
	ancientCityMaxY                       int
	memoryResetClearRadius                int
	memorySeedAccurateProb                float64
	memorySeedInaccurateProb              float64
	memorySeedInaccurateOffset            int
	seedTemplateOreCount                  int
	seedTemplateOreDensityPct             float64
	seedTemplateOreMinDepth               int
	seedTemplateOreMaxDepth               int
	seedTemplateOreVeinSizeMin            int
	seedTemplateOreVeinSizeMax            int
	seedTemplateOreVeinDiscardOnAirChance float64
	autoResetOrigin                       bool
	parallelEnvs                          int
	sharedServer                          bool
	sharedServerSeparationChunks          int
	curriculumConfigPath                  string
	metricsAddr                           string
	hiddenLayers                          int
	onnxExportEachGeneration              bool
	competitionConfigPath                 string
	sshTarget                             string
	sshRemoteServerPort                   int
	sshRemoteRCONPort                     int
	sshLocalServerPort                    int
	sshLocalRCONPort                      int
}

func parseFlags(args []string) (flags, error) {
	fs := flag.NewFlagSet("rsi-train", flag.ContinueOnError)
	f := flags{}
	// -run-config itself is read separately, below, via scanRunConfigFlag
	// - BEFORE fs.Parse(args) - so its effect (applyRunConfigFile calling
	// fs.Set per key) lands before the real parse and a command-line flag
	// can still override the same key. It's registered here as a no-op
	// target (runConfigPath is never read again) purely so fs.Parse(args)
	// itself doesn't reject -run-config as an unknown flag once it
	// reaches it for real. See docs/plans/22-run-config-file.md.
	var runConfigPath string
	fs.StringVar(&runConfigPath, runConfigFlagName, "", "optional path to a JSON file of {\"flag-name\": value} pairs (literal flag names, without the leading '-') applied as this command's own flag defaults before the real command-line arguments are parsed - a flag given on the command line always wins over the same key in this file. A key starting with \"_\" is ignored (a documentation-only comment, matching curriculum.json's own \"_comment\" convention - JSON itself has no comment syntax). The key \"run-config\" is rejected if it appears inside the file (no recursion). See docs/plans/22-run-config-file.md.")
	fs.StringVar(&f.checkpointDir, "checkpoint-dir", "", "directory to load the latest generation from (if any) and save new ones into (required)")
	fs.BoolVar(&f.packetLogs, "packet-logs", false, "write each bot's packet/agent log to <checkpoint-dir>/packet-logs (roughly 15 GB a day with 7 bots; off by default)")
	fs.StringVar(&f.logFile, "log-file", "", "path this process's own stdout/stderr should be redirected to and rotated (found live, 2026-11-14: a train.log fed by shell '>>' redirection with no rotation grew to 148GB). Checked once per round, never mid-round (so a round's output is never split across two files): if the file at this path has grown past -log-max-size-mb, it's renamed aside with a round number/timestamp suffix, gzip-compressed in the background, and a fresh file takes its place at this same path — mc-agent's own per-agent loggers write straight to os.Stdout (bypassing the standard `log`/`slog` packages entirely), so this redirects the OS-level file descriptors (syscall.Dup2), not just this command's own log.Printf output, otherwise most of what fills the disk would be missed. Empty (the default) disables rotation entirely and preserves existing behavior — whatever already has stdout/stderr (typically a shell '>>' redirect) keeps getting everything, unrotated, same as always.")
	fs.IntVar(&f.logMaxSizeMB, "log-max-size-mb", 1024, "rotate -log-file once it exceeds this size; ignored if -log-file is empty")
	fs.IntVar(&f.logMaxBackups, "log-max-backups", 20, "keep at most this many compressed rotated segments (oldest deleted first) alongside -log-file; ignored if -log-file is empty")
	fs.StringVar(&f.mcAgentConfigPath, "mc-agent-config", "", "path to mc-agent's own config.Settings JSON file — connection, RCON, the rlenv task, replay recording (required)")
	fs.StringVar(&f.trainerConfigPath, "trainer-config", "", "optional path to a cRL-go config.Settings JSON file (PPO hyperparameters); config.Default() applies if unset")
	fs.IntVar(&f.epochsPerGeneration, "epochs-per-generation", 50, "PPO epochs the Student trains for before facing evaluation against the Teacher")
	fs.IntVar(&f.evalEpisodes, "eval-episodes", 5, "episodes per side (Teacher, then Student) in each round's evaluation, on EACH environment: with -parallel-envs N the environments evaluate concurrently, so the sample per side is N times this at the wall-clock cost of one")
	fs.IntVar(&f.evalEpisodeLen, "eval-episode-len", 200, "max steps per evaluation episode")
	fs.IntVar(&f.checkpointInterval, "checkpoint-interval", 10, "save an interim (non-generation) checkpoint every N Student-training epochs; 0 disables")
	fs.IntVar(&f.maxRounds, "max-rounds", 0, "stop after this many leapfrog rounds; 0 means run until interrupted")
	fs.Float64Var(&f.winZScore, "win-z-score", 1.645, "a Student is promoted only if its mean evaluation advantage over the Teacher exceeds this many standard errors of the paired per-episode difference (1.645 = one-sided 95%). Guards against promoting a coin flip once tasks are saturated (11 of 20 rounds were 'won' with return flat); 0 restores the plain strictly-greater rule")
	fs.Float64Var(&f.minWinMargin, "min-win-margin", 0, "additionally require the Student's mean evaluation reward to beat the Teacher's by at least this much; 0 disables")
	fs.IntVar(&f.studentCandidates, "student-candidates", 1, "docs/plans/26 Phase 3: train this many Student candidates per round, each against its own slice of -parallel-envs, promoting whichever one both clears -win-z-score and has the largest mean advantage among those that do. 1 (the default) is exactly today's single-candidate behavior - no splitting, extra goroutines, or extra evaluation passes. Raising this trades parallel-envs-per-candidate for a wider search per round; must not exceed -parallel-envs. Candidates currently vary only by which envs/rollout they see, not by hyperparameters (leapfrog.Config.CandidateEntropyCoef exists for that but has no flag yet).")
	fs.BoolVar(&f.seedCandidatesFromArchive, "seed-candidates-from-archive", false, "docs/plans/26 Phase 4b: with -student-candidates > 1, seed candidate 1..N-1's starting clone from a sampled MAP-Elites archive cell instead of the main teacher (candidate 0 always still clones the main teacher). false (the default) clones every candidate from the main teacher, today's Phase 3 behavior. Ignored when -student-candidates <= 1 or the archive is still empty.")
	fs.IntVar(&f.archiveExploreEveryRounds, "archive-explore-every-rounds", 0, "docs/plans/26 Phase 4b: every Nth round, train one extra full round against a uniformly sampled MAP-Elites archive cell in addition to that round's main training. If that winner also beats the real main teacher under the same win-z-score gate (a cross-check, no extra training), it's promoted into the main teacher/student lineage exactly like a normal round's own win, and the displaced teacher is archived in turn so it isn't lost. Otherwise the result only refreshes the archive, never the main lineage (see exploreArchive's own doc comment). Roughly doubles that round's wall-clock cost. 0 (the default) disables this entirely - also a no-op until the archive has at least one cell.")
	fs.StringVar(&f.goMemLimit, "go-mem-limit", "", "sets the Go runtime's soft memory limit (runtime/debug.SetMemoryLimit), in GOMEMLIMIT syntax - an integer plus an optional unit (B, KiB, MiB, GiB, TiB; decimals are rejected, e.g. use 2560MiB not 2.5GiB). Found live 2026-11-19: this makes the GC reclaim memory before RSS climbs as high as it naturally would between collections, trading GC CPU time for a lower, steadier ceiling - worth it on a host with little headroom above what a run needs. The GOMEMLIMIT environment variable, if set, always wins over this flag (an operator's explicit override beats a checked-in run-flags.json value). Empty (the default) leaves the runtime's own default behavior untouched.")
	fs.IntVar(&f.maxStepTimeouts, "max-step-timeouts", 5, "end an episode once this many dispatched steps in a row hit the step timeout without their action resolving - bounds a wedged bot that would otherwise run its whole step budget while every other environment waits on it at the epoch barrier (found live: ~17 minutes); 0 disables. Ignored for an environment whose -mc-agent-config already sets its own")
	fs.IntVar(&f.stuckTimeout, "stuck-timeout", 0, "end an episode once this many consecutive steps have produced a bit-for-bit identical observation vector (rlenv.Config.StuckTimeout) - a second, generic safety net alongside -max-step-timeouts: that one only catches a dispatched action's own Completion resolving late or with an error, so a bot that keeps dispatching successfully-resolving actions which still never change anything it observes (position, health/food, mine/craft state) can slip past it indefinitely. 0 (the default) disables the check, matching rlenv.Config's own zero-value default - this flag exists because, like -max-step-timeouts before it, this safety net was never actually wired up to any CLI flag here despite being implemented in rlenv. Ignored for an environment whose -mc-agent-config already sets its own")
	fs.BoolVar(&f.normalizeObservation, "normalize-observation", false, "scale every observation feature to about [-1, 1] (rlenv.Config.NormalizeObservation). Raw blocks and degrees saturate the policy's first layer and, with a learning rate that isn't tiny, kill its ReLU units for good (found live). Changes what the policy sees, so it is part of the checkpoint's environment ID: a checkpoint trained one way is rejected by the other. Ignored for an environment whose -mc-agent-config already sets it")
	fs.BoolVar(&f.evalGreedy, "eval-greedy", false, "evaluate each side by its highest-probability action instead of sampling from its policy. Off by default: the trained policy is stochastic, and a greedy read of it can be a much worse policy (found live: goto 0.8 vs mine 0.19 at the target made greedy evaluation stand still for 200 steps at -40 while sampling mined within a few steps, so a fine Student looked collapsed round after round)")
	fs.Float64Var(&f.timePenalty, "time-penalty", 0, "reward subtracted every step (rlenv.Config.TimePenalty); 0 keeps rlenv's built-in 0.01, which is negligible next to the +10 success bonus - a policy that wastes ten steps loses 0.1, so nothing makes it efficient (found live: the Wait action took 38-70% of all steps and mine_far episodes averaged ~10.7 steps where ~3 suffice). Around 0.2 makes a wasted step cost about 2% of the bonus. Changes the reward scale, so returns before and after aren't comparable. Ignored for an environment whose -mc-agent-config already sets its own")
	fs.IntVar(&f.clearAreaRadius, "clear-area-radius", 0, "each Reset, fill with air the box this many blocks either side of the reset origin in X and Z, from the origin's own Y up 4 blocks - wipes seeded blocks and crafting tables that pile up into obstacles over a run. FLAT WORLDS ONLY (it would delete trees and hills); needs -auto-reset-origin and RCON; 0 (the default) disables. Keep (2r+1)^2*5 under 32768. Ignored if -clone-area-from is also set.")
	fs.StringVar(&f.cloneAreaFrom, "clone-area-from", "", "\"x,y,z\" of a pristine template region's own ground-top block (rlenv.Config.CloneAreaFrom) - each Reset clones this template (ground layers and the air above them) onto the reset origin's working area via RCON /clone, instead of -clear-area-radius's fill-air-above-a-computed-boundary: this also heals ground damage, and never derives the ground/air boundary from a live, possibly-imprecise bot position the way -clear-area-radius does (docs/plans/13). FLAT WORLDS ONLY, same as -clear-area-radius; needs -auto-reset-origin and RCON; empty (the default) disables. The template location must be one no working area (now or after a future -parallel-envs increase) will ever reach - e.g. for -shared-server, pkg/parallelenv.WorkingAreaOffset only ever moves along X, so anywhere on the Z axis is safe.")
	fs.IntVar(&f.cloneAreaRadius, "clone-area-radius", 0, "half-width/depth in blocks of both the template and every destination working area; 0 (the default) falls back to -clear-area-radius if that's set too, otherwise disables cloning even if -clone-area-from is set")
	fs.IntVar(&f.cloneAreaHeight, "clone-area-height", 0, "blocks above -clone-area-from's own Y to include (the air-clearing portion); 0 (the default) uses 4, same as -clear-area-radius's own default")
	fs.IntVar(&f.cloneAreaDepth, "clone-area-depth", 0, "blocks below -clone-area-from's own Y to include (the ground-healing portion -clear-area-radius never had); 0 (the default) uses 3")
	fs.IntVar(&f.cloneAreaJitter, "clone-area-jitter", defaultCloneAreaJitter, "picks a uniform-random offset in [-N,+N] blocks for both X and Z of -clone-area-from's own source position, drawn fresh every Reset (rlenv.Config.CloneAreaJitter) - varies *which window* of the template gets cloned, not just where the clone lands (-auto-reset-origin's own jitter already does that). Without this, every episode's seeded ore sits at the exact same position relative to the bot's own spawn, however much the destination itself jitters around the world - found live, 2026-11-07: a policy spectated mid-training mined the identical pattern in the identical relative spot every single episode, a strong sign of a memorized trajectory rather than genuine perception-driven search (docs/plans/21-buried-mining-success.md). Defaults on (unlike every other -clone-area-* flag, which default to off/unchanged) because a fixed template window is exactly the bug this exists to fix - pass 0 explicitly to disable it and keep today's single fixed source. -seed-template-ore-density-pct's own effective seeding radius grows to -clone-area-radius plus this value, and the ore count seeded at startup scales up with it automatically to hold density constant - see that flag's own doc comment.")
	fs.IntVar(&f.trialChamberRealPoolSize, "trial-chamber-real-pool-size", 0, "how many real, vanilla-generated minecraft:trial_chambers structures (docs/plans/28-trial-chamber-readiness.md gap 6) to place via RCON \"/place structure\" - the identical code path vanilla's own chunk generator uses, so this is real rooms/corridors/architecture and real trial_spawner/vault block entities, not trial_chamber_seed.go's hand-authored stand-in. Every trial_spawner_clear[_ominous]/unlock_vault episode draws a random, currently-unoccupied chamber from this pool (rlenv.TaskOverride.ResetOrigin, mc-agent v0.0.143+) rather than every bot sharing one fixed structure - sized to roughly 2x the bot count so a policy can't simply memorize one chamber's layout, with collision guards so two bots never draw the same occupied chamber in the same episode. Generated ONCE per trainer process (cached - see -trial-chamber-real-cache-file), not per episode: every Reset instead resets just the assigned chamber's own trial_spawner/vault blockstate+NBT in place and clears nearby leftover mobs/items, never re-clones or regenerates any geometry. Each chamber's own discovered mob type overrides the curriculum's sampled trial_spawner_mob_types pick for that one episode (logged on pool exhaustion only, not per-episode - too frequent to be useful there). 0 (the default) disables this entirely and leaves trial_chamber_seed.go's existing hand-placed-blocks path as-is. Requires -trial-chamber-real-pool-base. Safe to combine with -clone-area-from (mc-agent v0.0.145+, TaskOverride.SkipAreaReset): applyChamberAssignment sets that override on every actual chamber assignment, so a mixed curriculum's cloneArea/clearArea never runs for that one episode, leaving the real chamber's own geometry untouched - every other episode (mine_buried, chain_mine, ...) clones/clears exactly as before. Multi-bot coop (several bots deliberately sharing one chamber for one task) is not built here - pkg/trialcoop's barrier is the right tool for that, not reused by this pool.")
	fs.StringVar(&f.trialChamberRealPoolBase, "trial-chamber-real-pool-base", "", "\"x,y,z\" placement center for the first pool chamber; every later chamber is placed -trial-chamber-real-pool-spacing blocks further along +Z from this - same far-Z-placement convention configs/trial-coop-example.json already uses for a template region no bot's own working area (now or after a future -parallel-envs increase) will ever reach. Required when -trial-chamber-real-pool-size > 0.")
	fs.IntVar(&f.trialChamberRealPoolSpacing, "trial-chamber-real-pool-spacing", defaultTrialChamberRealPoolSpacing, "blocks between consecutive pool chambers' own placement centers along Z - must exceed 2x realTrialChamberMaxDistanceFromCenter (232) so no two generated chambers' own jigsaw pieces can ever overlap; the default adds a comfortable margin past that minimum")
	fs.StringVar(&f.trialChamberRealCacheFile, "trial-chamber-real-cache-file", "", "path to cache -trial-chamber-real-pool-*'s discovered trial_spawner/vault positions/config for the whole pool as one JSON array, so a trainer restart against the same persistent world skips both the ~256-chunk generation and the discovery scan for every chamber that still verifies live (each a one-time but real cost per chamber - see -trial-chamber-real-search-radius/-step). A cache entry is matched back to its own center, so changing -trial-chamber-real-pool-size/-base/-spacing just rediscovers whichever chambers no longer match rather than reusing stale entries at the wrong location. Empty (the default) rediscovers from scratch every startup - fine for a short test, costly for a long-running run restarted often.")
	fs.IntVar(&f.trialChamberRealSearchRadius, "trial-chamber-real-search-radius", defaultTrialChamberRealSearchRadius, "half-width/depth in blocks of the grid discoverRealTrialChamber scans around each pool chamber's own center looking for its real trial_spawner/vault \"/place structure\" generated - sized past data/minecraft/worldgen/structure/trial_chambers.json's own max_distance_from_center (116, extracted from the server jar) by default, so narrowing this risks missing a piece that landed near that bound")
	fs.IntVar(&f.trialChamberRealSearchStep, "trial-chamber-real-search-step", defaultTrialChamberRealSearchStep, "grid spacing in blocks for discoverRealTrialChamber's scan; smaller finds a spawner/vault more reliably (real rooms are reported 19-29 blocks per side, so either can still fall between coarse grid points) at the cost of (2*radius/step+1)^3 RCON round trips per chamber - a one-time, cacheable cost (-trial-chamber-real-cache-file), not a per-episode one")
	fs.IntVar(&f.trialChamberRealMinY, "trial-chamber-real-min-y", defaultTrialChamberRealMinY, "lowest Y discoverRealTrialChamber's scan checks - data/minecraft/worldgen/structure/trial_chambers.json's own start_height is a uniform -40..-20 absolute, widened a little by default for margin")
	fs.IntVar(&f.trialChamberRealMaxY, "trial-chamber-real-max-y", defaultTrialChamberRealMaxY, "highest Y discoverRealTrialChamber's scan checks - see -trial-chamber-real-min-y")
	fs.IntVar(&f.ancientCityPoolSize, "ancient-city-pool-size", 0, "how many real, vanilla-generated minecraft:ancient_city structures (docs/plans/29-ancient-city-readiness.md gap 6) to place via RCON \"/place structure\", mirroring -trial-chamber-real-pool-size's own mechanism exactly. Every \"avoid\"-kind episode whose curriculum-drawn mob type is the Warden (rlenv.TaskOverride.AvoidTargetMobType, matched case-insensitively with or without a \"minecraft:\" prefix) draws a random, currently-unoccupied chamber from this pool and points ResetOrigin (mc-agent v0.0.143+) at the tile directly above the chamber's own discovered minecraft:sculk_shrieker - chosen as the one ResetOrigin anchor because an Ancient City has no single spawner-like block entity the way a Trial Chamber does, and a shrieker doubles as the exact landmark docs/plans/29 gap 1's own sculk-warning-level mirror reacts to. This pool does NOT summon the Warden itself - rlenv.Config.AvoidTargetMobType already does that unconditionally via agent.SeedAvoidMob/clearAvoidMob, the same mechanism every other avoid mob type already relies on, regardless of this flag. Generated ONCE per trainer process (cached - see -ancient-city-cache-file), not per episode: every Reset instead resets just the assigned chamber's own sculk_shrieker blockstate in place and clears nearby leftover mobs/items. 0 (the default) disables this entirely. Requires -ancient-city-pool-base. Safe to combine with -clone-area-from/-trial-chamber-real-pool-size the same way those two are already safe together (TaskOverride.SkipAreaReset, mc-agent v0.0.145+): only an actual assignment sets it, and an avoid-warden episode and a trial-chamber/clone-area episode are drawn from mutually exclusive task kinds in the same curriculum.")
	fs.StringVar(&f.ancientCityPoolBase, "ancient-city-pool-base", "", "\"x,y,z\" placement center for the first ancient city pool chamber; every later chamber is placed -ancient-city-pool-spacing blocks further along +Z from this, same far-Z-placement convention as -trial-chamber-real-pool-base. Required when -ancient-city-pool-size > 0. Pick a region far enough from -trial-chamber-real-pool-base's own Z range that the two pools' placements can never overlap if both are in use.")
	fs.IntVar(&f.ancientCityPoolSpacing, "ancient-city-pool-spacing", defaultAncientCityPoolSpacing, "blocks between consecutive ancient city pool chambers' own placement centers along Z - must exceed 2x ancientCityMaxDistanceFromCenter (232) so no two generated chambers' own jigsaw pieces can ever overlap; the default adds a comfortable margin past that minimum, mirroring -trial-chamber-real-pool-spacing")
	fs.StringVar(&f.ancientCityCacheFile, "ancient-city-cache-file", "", "path to cache -ancient-city-pool-*'s discovered sculk_shrieker anchor positions for the whole pool as one JSON array, mirroring -trial-chamber-real-cache-file exactly. Empty (the default) rediscovers from scratch every startup.")
	fs.IntVar(&f.ancientCitySearchRadius, "ancient-city-search-radius", defaultAncientCitySearchRadius, "half-width/depth in blocks of the grid discoverAncientCity scans around each pool chamber's own center looking for its real sculk_shrieker \"/place structure\" generated - sized past data/minecraft/worldgen/structure/ancient_city.json's own max_distance_from_center (116, extracted from the server jar) by default, mirroring -trial-chamber-real-search-radius")
	fs.IntVar(&f.ancientCitySearchStep, "ancient-city-search-step", defaultAncientCitySearchStep, "X/Z grid spacing in blocks for discoverAncientCity's coarse scan; mirrors -trial-chamber-real-search-step's own tradeoff (reliability vs. roughly (2*radius/step+1)^2 * y-layers RCON round trips per chamber, a one-time cacheable cost)")
	fs.IntVar(&f.ancientCitySearchYStep, "ancient-city-search-y-step", defaultAncientCitySearchYStep, "Y grid spacing in blocks for discoverAncientCity's coarse scan, deliberately separate from (and much finer than) -ancient-city-search-step's X/Z spacing - see defaultAncientCitySearchYStep's own doc comment: a single-block landmark is only caught if its position lands on the grid on all three axes at once, so this axis being coarse too multiplies in a 1/step factor that costs nothing to remove (this axis is only linear in the scan's total cost, unlike X/Z which are each quadratic)")
	fs.IntVar(&f.ancientCityMinY, "ancient-city-min-y", defaultAncientCityMinY, "lowest Y discoverAncientCity's scan checks - data/minecraft/worldgen/structure/ancient_city.json's own start_height is a single fixed absolute -27, widened a lot by default for margin since jigsaw expansion from that start piece can reach well above or below it, mirroring -trial-chamber-real-min-y's own already-live-proven range")
	fs.IntVar(&f.ancientCityMaxY, "ancient-city-max-y", defaultAncientCityMaxY, "highest Y discoverAncientCity's scan checks - see -ancient-city-min-y")
	fs.IntVar(&f.memoryResetClearRadius, "memory-reset-clear-radius", 0, "makes each Reset invalidate every world-memory sighting within this many blocks of the episode's working-area center (rlenv.Config.MemoryResetClearRadius) - for a -clone-area-jitter deployment, where the persistent world-memory store (never reset per episode) otherwise keeps sightings describing ore from a previous episode's completely different cloned window. 0 (the default) disables it. Found necessary live, 2026-11-24: widening -clone-area-radius/-seed-template-ore-count made cross-episode memory staleness suddenly matter (docs/thoughts/ - mine_buried success collapsed 92.8%->2.0%, agents observed standing still spamming 'I don't remember seeing...'), where it previously hadn't under the narrower reshuffle.")
	fs.Float64Var(&f.memorySeedAccurateProb, "memory-seed-accurate-prob", 0, "probability (rlenv.Config.MemorySeedAccurateProb) that each Reset deliberately seeds a real, freshly-verified MineTargetBlock sighting into memory before the episode starts, rather than waiting for genuine perception - see -memory-seed-inaccurate-prob for the other two legs of this three-way split. Exists because clearing stale memories alone doesn't teach a policy to use memory at all if it's never once had a genuinely useful hit to act on. 0 (the default) disables seeding entirely.")
	fs.Float64Var(&f.memorySeedInaccurateProb, "memory-seed-inaccurate-prob", 0, "probability (rlenv.Config.MemorySeedInaccurateProb) that each Reset seeds a deliberately *wrong* MineTargetBlock sighting (offset from a real one by -memory-seed-inaccurate-offset blocks) - so the policy also learns not to trust every memory blindly. The remaining probability (1 minus this and -memory-seed-accurate-prob) seeds nothing, same as today. 0 (the default) disables this leg.")
	fs.IntVar(&f.memorySeedInaccurateOffset, "memory-seed-inaccurate-offset", 0, "blocks the -memory-seed-inaccurate-prob case's seeded sighting is moved from the real position it was based on (rlenv.Config.MemorySeedInaccurateOffset). 0 (the default) falls back to 8.")
	fs.Float64Var(&f.seedTemplateOreDensityPct, "seed-template-ore-density-pct", 0, "overrides the ore density -seed-template-ore-count/-clone-area-radius's own ratio otherwise implies (instances per (2*radius+1)^2 cells, as a percentage) when the seeding radius is widened for -clone-area-jitter. 0 (the default) derives the density straight from -seed-template-ore-count/-clone-area-radius instead of a hardcoded figure, so it stays correct automatically if either of those ever changes: today's deployed 8 instances across -clone-area-radius 32's 65x65 footprint is already ~0.19%, so leaving this at 0 and raising -clone-area-jitter scales the actual seeded count up to hold that same ~0.19% density across the larger area, rather than leaving the count fixed and thinning density out.")
	fs.IntVar(&f.seedTemplateOreCount, "seed-template-ore-count", defaultSeedTemplateOreCount, "how many instances of each mine_buried/chain_mine target ore block (curriculum Pool.MineBuriedTargetBlocks + Pool.ChainMineTargetBlocks, deduplicated) to place inside the -clone-area-from template once at trainer startup, before any environment's first Reset clones from it - generalizes runs/buried-block-mining-2026-10-14/gen_template.py (which produced a one-block-type, hand-copy-into-RCON command list, and for at least one run was generated but never actually run) into a repeatable, idempotent startup step: positions are deterministic per block name, so repeat startups re-seed the same spots rather than accumulating stray ore. 0 disables (e.g. a template already seeded by some other means). Ignored unless -clone-area-from is also set and a curriculum config supplies at least one of those two block lists.")
	fs.IntVar(&f.seedTemplateOreMinDepth, "seed-template-ore-min-depth", defaultSeedTemplateOreMinDepth, "shallowest depth, in blocks below -clone-area-from's own Y, -seed-template-ore-count's placements are drawn from - keep above 0 so ore still requires real digging, not an instantly-visible surface block")
	fs.IntVar(&f.seedTemplateOreMaxDepth, "seed-template-ore-max-depth", defaultSeedTemplateOreMaxDepth, "deepest depth, in blocks below -clone-area-from's own Y, -seed-template-ore-count's placements are drawn from; a band wider than -seed-template-ore-min-depth spreads ore across several Y layers instead of one fixed plane a policy could otherwise learn to target by Y alone")
	fs.IntVar(&f.seedTemplateOreVeinSizeMin, "seed-template-ore-vein-size-min", 0, "smallest vein size (number of blob-shape points, ported from vanilla's OreFeature algorithm - see docs/plans/21-buried-mining-success.md Phase 6c) to stamp per ore instance instead of a single block; 0 (with -seed-template-ore-vein-size-max also 0) preserves today's single-/setblock-per-instance behavior exactly. Vanilla itself uses size 17 for coal; this template's working volume is much smaller, so a much smaller size (e.g. 4-9) is the realistic range here. Each instance's position is still chosen exactly as before (oreTemplatePositions) - this only changes what gets stamped at each chosen position.")
	fs.IntVar(&f.seedTemplateOreVeinSizeMax, "seed-template-ore-vein-size-max", 0, "largest vein size, paired with -seed-template-ore-vein-size-min; each instance draws its own size uniformly from this range. 0 disables vein mode entirely (single-block instances, as before), regardless of -seed-template-ore-vein-size-min.")
	fs.Float64Var(&f.seedTemplateOreVeinDiscardOnAirChance, "seed-template-ore-vein-discard-on-air-chance", 0, "probability (0-1) a vein's candidate block is discarded if it would be exposed to air - mirrors OreFeatureConfig.discardOnAirChance (vanilla uses 0.0 for near-surface coal, 0.5 for the common underground variant, so veins don't generate as unnaturally hollowed-out blobs inside existing caves). 0 (the default) disables the check: every candidate cell is placed unconditionally, same as every other block this file seeds. Only consulted when vein mode is enabled (-seed-template-ore-vein-size-max > 0).")
	fs.BoolVar(&f.autoResetOrigin, "auto-reset-origin", false, "if RCON is configured and -mc-agent-config didn't already set env.use_reset_origin, teleport back to the bot's actual spawn position every episode (via a captured Config.ResetOrigin) plus a small default Config.Jitter, instead of letting the goto task's target drift from wherever the previous episode ended — see run's own doc comment for why this exists. Opt-in: false preserves every existing config's behavior unchanged.")
	fs.IntVar(&f.parallelEnvs, "parallel-envs", 1, "number of concurrent live Minecraft environments to train against (see docs/plans/08-parallel-environments-and-scaling.md); each needs its own already-running server — addresses/RCON/bot usernames beyond the first are derived from -mc-agent-config via pkg/parallelenv.DeriveSettings. 1 (the default) preserves single-environment behavior exactly.")
	fs.BoolVar(&f.sharedServer, "shared-server", false, "run all -parallel-envs bots against ONE already-running server instead of one server each, each confined to its own working area (see -shared-server-separation-chunks). Requires RCON to be configured. The operator is responsible for launching that server with a reduced VIEW_DISTANCE/SIMULATION_DISTANCE (e.g. 4-6) small enough not to overlap adjacent bots' working areas.")
	fs.IntVar(&f.sharedServerSeparationChunks, "shared-server-separation-chunks", 16, "chunks between adjacent bots' working areas when -shared-server is set; ignored otherwise")
	fs.StringVar(&f.curriculumConfigPath, "curriculum-config", "", "optional path to a pkg/curriculum pool JSON file (target_offsets/mine_target_blocks/mine_search_radius/craft_target_items) — if set, each environment's Config.TaskSelector picks a fresh task+goal every episode (pkg/curriculum/rlenvadapter.Select) instead of -mc-agent-config's single static env.target_offset/mine/craft settings for the whole run. Unset preserves that static-Config behavior exactly.")
	fs.StringVar(&f.metricsAddr, "metrics-addr", ":9400", "address to serve Prometheus metrics on (see monitoring/README.md); empty disables the metrics server entirely")
	fs.IntVar(&f.hiddenLayers, "hidden-layers", 2, "number of hidden layers in a freshly-created generation-0 policy network (docs/plans/20-configurable-depth-step-memory-and-dynamic-architecture.md Part A); only used when -checkpoint-dir has no existing generation to resume — an existing checkpoint's own depth always wins, whatever this flag says, including one produced by cmd/deepen-checkpoint with a depth other than 2. 2 is the default this repo has always used.")
	fs.BoolVar(&f.onnxExportEachGeneration, "onnx-export-each-generation", false, "alongside every generation this run saves via lineage.Save (a round win, or the periodic defensive re-save), also export it as model.onnx+manifest.json (pkg/onnxmanifest's format, same as cmd/onnx-export) under <checkpoint-dir>/onnx/generation-<N>/ — see docs/plans/23-ONNX-support.md. An export failure is logged but never stops training; the native checkpoint remains the only thing a run actually depends on to resume. false (the default) preserves existing behavior unchanged. Does not cover architecture-competition mode (-competition-config) or the one-time generation-0/warm-start bootstrap save — only the ongoing per-round saves.")
	fs.StringVar(&f.competitionConfigPath, "competition-config", "", "run configuration-driven architecture competition mode from this JSON file; when set, -checkpoint-dir and -mc-agent-config are taken from the competition config")
	fs.StringVar(&f.sshTarget, "ssh-target", "", "open an SSH-managed tunnel to user@host (or ssh://user@host), forwarding the remote Minecraft and RCON ports for this run")
	fs.IntVar(&f.sshRemoteServerPort, "ssh-remote-server-port", sshtunnel.DefaultMinecraftPort, "remote Minecraft port reached through -ssh-target")
	fs.IntVar(&f.sshRemoteRCONPort, "ssh-remote-rcon-port", sshtunnel.DefaultRCONPort, "remote RCON port reached through -ssh-target")
	fs.IntVar(&f.sshLocalServerPort, "ssh-local-server-port", 0, "local Minecraft tunnel port; 0 chooses a free port")
	fs.IntVar(&f.sshLocalRCONPort, "ssh-local-rcon-port", 0, "local RCON tunnel port; 0 chooses a free port")
	runConfigFile, err := scanRunConfigFlag(args)
	if err != nil {
		return flags{}, fmt.Errorf("rsi-train: %w", err)
	}
	if runConfigFile != "" {
		if err := applyRunConfigFile(fs, runConfigFile); err != nil {
			return flags{}, fmt.Errorf("rsi-train: -%s: %w", runConfigFlagName, err)
		}
	}
	if err := fs.Parse(args); err != nil {
		return flags{}, err
	}
	if f.competitionConfigPath == "" && f.checkpointDir == "" {
		return flags{}, fmt.Errorf("rsi-train: -checkpoint-dir is required")
	}
	if f.competitionConfigPath == "" && f.mcAgentConfigPath == "" {
		return flags{}, fmt.Errorf("rsi-train: -mc-agent-config is required")
	}
	if f.competitionConfigPath != "" && f.sshTarget != "" {
		return flags{}, fmt.Errorf("rsi-train: configure the competition SSH tunnel in the competition JSON, not -ssh-target")
	}
	if f.epochsPerGeneration <= 0 {
		return flags{}, fmt.Errorf("rsi-train: -epochs-per-generation must be positive, got %d", f.epochsPerGeneration)
	}
	if f.evalEpisodes <= 0 {
		return flags{}, fmt.Errorf("rsi-train: -eval-episodes must be positive, got %d", f.evalEpisodes)
	}
	if f.evalEpisodeLen <= 0 {
		return flags{}, fmt.Errorf("rsi-train: -eval-episode-len must be positive, got %d", f.evalEpisodeLen)
	}
	if f.checkpointInterval < 0 {
		return flags{}, fmt.Errorf("rsi-train: -checkpoint-interval must not be negative, got %d", f.checkpointInterval)
	}
	if f.maxRounds < 0 {
		return flags{}, fmt.Errorf("rsi-train: -max-rounds must not be negative, got %d", f.maxRounds)
	}
	if f.winZScore < 0 {
		return flags{}, fmt.Errorf("rsi-train: -win-z-score must not be negative, got %v", f.winZScore)
	}
	if f.timePenalty < 0 {
		return flags{}, fmt.Errorf("rsi-train: -time-penalty must not be negative, got %v", f.timePenalty)
	}
	if f.minWinMargin < 0 {
		return flags{}, fmt.Errorf("rsi-train: -min-win-margin must not be negative, got %v", f.minWinMargin)
	}
	if f.maxStepTimeouts < 0 {
		return flags{}, fmt.Errorf("rsi-train: -max-step-timeouts must not be negative, got %d", f.maxStepTimeouts)
	}
	if f.stuckTimeout < 0 {
		return flags{}, fmt.Errorf("rsi-train: -stuck-timeout must not be negative, got %d", f.stuckTimeout)
	}
	if f.clearAreaRadius < 0 || (2*f.clearAreaRadius+1)*(2*f.clearAreaRadius+1)*(clearAreaHeightBlocks+1) > 32768 {
		return flags{}, fmt.Errorf("rsi-train: -clear-area-radius must be between 0 and %d (vanilla's fill command caps at 32768 blocks), got %d", maxClearAreaRadius, f.clearAreaRadius)
	}
	if f.cloneAreaFrom != "" {
		parsed, err := parseXYZ(f.cloneAreaFrom)
		if err != nil {
			return flags{}, fmt.Errorf("rsi-train: -clone-area-from: %w", err)
		}
		f.cloneAreaFromParsed = parsed
		r := f.cloneAreaRadius
		if r <= 0 {
			r = f.clearAreaRadius
		}
		height := f.cloneAreaHeight
		if height <= 0 {
			height = clearAreaHeightBlocks
		}
		depth := f.cloneAreaDepth
		if depth <= 0 {
			depth = defaultCloneAreaDepthBlocks
		}
		// Only a single Z row ((2r+1) x (height+depth+1)) needs to fit
		// under vanilla's 32,768-block /clone limit, not the whole box:
		// mc-agent's own cloneArea (rlenv v0.0.52+) splits a box that
		// exceeds the limit into multiple /clone calls along Z, same cap,
		// same mechanism -clear-area-radius's single /fill call still
		// needs the whole box to fit (see that flag's own check above) -
		// found live, 2026-10-29, widening -clone-area-radius to 32 so it
		// covers mine_buried's own, larger search radius: the full
		// radius-32/height-4/depth-8 box is 54,925 blocks, over the limit
		// in one call, but a single Z row of it is only 845.
		if r < 0 || (2*r+1)*(height+depth+1) > 32768 {
			return flags{}, fmt.Errorf("rsi-train: -clone-area-radius/-clone-area-height/-clone-area-depth combination is too large even one Z row at a time (vanilla's clone command caps at 32768 blocks, and mc-agent's own Z-band splitting needs at least one row to fit): radius %d, height %d, depth %d", r, height, depth)
		}
		if f.cloneAreaJitter < 0 {
			return flags{}, fmt.Errorf("rsi-train: -clone-area-jitter must be >= 0, got %d", f.cloneAreaJitter)
		}
	}
	if f.trialChamberRealPoolSize > 0 {
		if f.trialChamberRealPoolBase == "" {
			return flags{}, fmt.Errorf("rsi-train: -trial-chamber-real-pool-base is required when -trial-chamber-real-pool-size > 0")
		}
		parsed, err := parseXYZ(f.trialChamberRealPoolBase)
		if err != nil {
			return flags{}, fmt.Errorf("rsi-train: -trial-chamber-real-pool-base: %w", err)
		}
		f.trialChamberRealPoolBaseParsed = parsed
		if minSpacing := 2 * realTrialChamberMaxDistanceFromCenter; f.trialChamberRealPoolSpacing < minSpacing {
			return flags{}, fmt.Errorf("rsi-train: -trial-chamber-real-pool-spacing must be >= %d (2x realTrialChamberMaxDistanceFromCenter, so no two chambers' own pieces can overlap), got %d", minSpacing, f.trialChamberRealPoolSpacing)
		}
		if f.trialChamberRealSearchRadius <= 0 {
			return flags{}, fmt.Errorf("rsi-train: -trial-chamber-real-search-radius must be > 0, got %d", f.trialChamberRealSearchRadius)
		}
		if f.trialChamberRealSearchStep <= 0 {
			return flags{}, fmt.Errorf("rsi-train: -trial-chamber-real-search-step must be > 0, got %d", f.trialChamberRealSearchStep)
		}
		if f.trialChamberRealMinY > f.trialChamberRealMaxY {
			return flags{}, fmt.Errorf("rsi-train: -trial-chamber-real-min-y (%d) must be <= -trial-chamber-real-max-y (%d)", f.trialChamberRealMinY, f.trialChamberRealMaxY)
		}
	}
	if f.ancientCityPoolSize > 0 {
		if f.ancientCityPoolBase == "" {
			return flags{}, fmt.Errorf("rsi-train: -ancient-city-pool-base is required when -ancient-city-pool-size > 0")
		}
		parsed, err := parseXYZ(f.ancientCityPoolBase)
		if err != nil {
			return flags{}, fmt.Errorf("rsi-train: -ancient-city-pool-base: %w", err)
		}
		f.ancientCityPoolBaseParsed = parsed
		if minSpacing := 2 * ancientCityMaxDistanceFromCenter; f.ancientCityPoolSpacing < minSpacing {
			return flags{}, fmt.Errorf("rsi-train: -ancient-city-pool-spacing must be >= %d (2x ancientCityMaxDistanceFromCenter, so no two chambers' own pieces can overlap), got %d", minSpacing, f.ancientCityPoolSpacing)
		}
		if f.ancientCitySearchRadius <= 0 {
			return flags{}, fmt.Errorf("rsi-train: -ancient-city-search-radius must be > 0, got %d", f.ancientCitySearchRadius)
		}
		if f.ancientCitySearchStep <= 0 {
			return flags{}, fmt.Errorf("rsi-train: -ancient-city-search-step must be > 0, got %d", f.ancientCitySearchStep)
		}
		if f.ancientCitySearchYStep <= 0 {
			return flags{}, fmt.Errorf("rsi-train: -ancient-city-search-y-step must be > 0, got %d", f.ancientCitySearchYStep)
		}
		if f.ancientCityMinY > f.ancientCityMaxY {
			return flags{}, fmt.Errorf("rsi-train: -ancient-city-min-y (%d) must be <= -ancient-city-max-y (%d)", f.ancientCityMinY, f.ancientCityMaxY)
		}
	}
	// clone-area-depth must cover seed-template-ore-max-depth or ore
	// placed in the template is outside the cloned volume and every
	// working-area Reset silently drops it (docs/plans/21 Phase 0).
	if f.cloneAreaFrom != "" && f.seedTemplateOreCount > 0 {
		depth := f.cloneAreaDepth
		if depth <= 0 {
			depth = defaultCloneAreaDepthBlocks
		}
		if f.seedTemplateOreMaxDepth > depth {
			return flags{}, fmt.Errorf("rsi-train: -clone-area-depth (%d) must be >= -seed-template-ore-max-depth (%d) so seeded ore is inside the clone volume", depth, f.seedTemplateOreMaxDepth)
		}
	}
	if f.parallelEnvs <= 0 {
		return flags{}, fmt.Errorf("rsi-train: -parallel-envs must be positive, got %d", f.parallelEnvs)
	}
	if f.studentCandidates <= 0 {
		return flags{}, fmt.Errorf("rsi-train: -student-candidates must be positive, got %d", f.studentCandidates)
	}
	if f.studentCandidates > f.parallelEnvs {
		return flags{}, fmt.Errorf("rsi-train: -student-candidates (%d) must not exceed -parallel-envs (%d) - each candidate needs at least one env to train against", f.studentCandidates, f.parallelEnvs)
	}
	if f.archiveExploreEveryRounds < 0 {
		return flags{}, fmt.Errorf("rsi-train: -archive-explore-every-rounds must not be negative, got %d", f.archiveExploreEveryRounds)
	}
	if f.goMemLimit != "" {
		if _, err := parseGoMemLimit(f.goMemLimit); err != nil {
			return flags{}, fmt.Errorf("rsi-train: -go-mem-limit: %w", err)
		}
	}
	if f.sharedServer && f.sharedServerSeparationChunks <= 0 {
		return flags{}, fmt.Errorf("rsi-train: -shared-server-separation-chunks must be positive, got %d", f.sharedServerSeparationChunks)
	}
	if f.hiddenLayers <= 0 {
		return flags{}, fmt.Errorf("rsi-train: -hidden-layers must be positive, got %d", f.hiddenLayers)
	}
	if f.sshTarget != "" {
		if f.sshRemoteServerPort <= 0 || f.sshRemoteRCONPort <= 0 || f.sshLocalServerPort < 0 || f.sshLocalRCONPort < 0 {
			return flags{}, fmt.Errorf("rsi-train: SSH tunnel ports must be positive remotely and non-negative locally")
		}
		if f.sshLocalServerPort != 0 && f.sshLocalServerPort == f.sshLocalRCONPort {
			return flags{}, fmt.Errorf("rsi-train: SSH local Minecraft and RCON ports must differ")
		}
	}
	return f, nil
}

func run(args []string) error {
	f, err := parseFlags(args)
	if err != nil {
		return err
	}
	// Record the complete trainer-owned CLI configuration at startup. This
	// deliberately logs paths and values, not the contents of mc-agent's
	// config (which may contain an RCON password).
	log.Printf("command-line flags: %+v", f)
	if err := applyGoMemLimit(f.goMemLimit); err != nil {
		return err
	}
	if f.competitionConfigPath != "" {
		return runCompetition(f)
	}

	trainerSettings := crlconfig.Default()
	if f.trainerConfigPath != "" {
		trainerSettings, err = crlconfig.Load(f.trainerConfigPath)
		if err != nil {
			return fmt.Errorf("loading trainer config: %w", err)
		}
	}
	log.Printf("trainer settings: learning_rate=%v entropy_coef=%v max_grad_norm=%v hidden_size=%d", trainerSettings.LearningRate, trainerSettings.EntropyCoef, trainerSettings.MaxGradNorm, trainerSettings.HiddenSize)

	mcSettings, err := mcconfig.Load(f.mcAgentConfigPath)
	if err != nil {
		return fmt.Errorf("loading mc-agent config: %w", err)
	}

	var curriculumPool *curriculum.Pool
	if f.curriculumConfigPath != "" {
		pool, err := loadCurriculumPool(f.curriculumConfigPath)
		if err != nil {
			return err
		}
		if err := rlenvadapter.ValidatePool(pool); err != nil {
			return fmt.Errorf("building curriculum generator from %s: %w", f.curriculumConfigPath, err)
		}
		if err := rlenvadapter.ValidateMixedThreatMobTypes(pool); err != nil {
			return fmt.Errorf("building curriculum generator from %s: %w", f.curriculumConfigPath, err)
		}
		if err := validateBuriedOreSeeding(f, &pool); err != nil {
			return err
		}
		curriculumPool = &pool
	}

	exporter := newCheckpointExporter(f.checkpointDir, f.onnxExportEachGeneration)
	envCountReq := newEnvCountRequest()
	restartReq := newRestartRequest()
	envConfirmer := newParallelEnvsConfirmer(f.checkpointDir)
	// Always constructed, even with -metrics-addr="" (nothing to serve it),
	// so instrumentedEnvironment never needs a nil check when recording
	// into it — see that type's own doc comment.
	agents := newAgentRegistry()
	if f.metricsAddr != "" {
		startMetricsServer(f.metricsAddr, exporter, envCountReq, restartReq, agents)
	}

	// Hand-rolled equivalent of signal.NotifyContext, logging *why* ctx was
	// cancelled - an OS signal (which one) or an explicit stop() call (full
	// stack, since several internal paths - health.go's dead-network check,
	// restart.go's restart endpoint, reconnecting_env.go's exit-tracker
	// escalation and reconnect exhaustion - call the same stop()). Added
	// 2026-12-01 chasing docs/bugs/unexplained-sigterm-crash-loop.md, where
	// the run exits via this ctx with none of those four logging their own
	// distinctive message first.
	ctx, cancel := context.WithCancel(context.Background())
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	var stopOnce sync.Once
	// stop and the goroutine below race to fire stopOnce first; whichever
	// wins determines which log line - and thus which cause - is recorded.
	stop := func() {
		stopOnce.Do(func() {
			log.Printf("run: stop() called explicitly, caller stack:\n%s", debug.Stack())
			signal.Stop(sigCh)
			cancel()
		})
	}
	go func() {
		select {
		case sig := <-sigCh:
			stopOnce.Do(func() {
				log.Printf("run: stopping - received OS signal %v", sig)
				signal.Stop(sigCh)
				cancel()
			})
		case <-ctx.Done():
			signal.Stop(sigCh)
		}
	}()
	defer stop()
	var tunnel *sshtunnel.Tunnel
	if f.sshTarget != "" {
		tunnel, err = sshtunnel.Start(ctx, sshtunnel.Config{
			Target: f.sshTarget, RemoteServerPort: f.sshRemoteServerPort,
			RemoteRCONPort: f.sshRemoteRCONPort, LocalServerPort: f.sshLocalServerPort,
			LocalRCONPort: f.sshLocalRCONPort,
		})
		if err != nil {
			return err
		}
		defer tunnel.Close()
		mcSettings.Connection.Address = tunnel.MinecraftAddress()
		mcSettings.RCON.Address = tunnel.RCONAddress()
		log.Printf("SSH tunnel active: Minecraft=%s RCON=%s", mcSettings.Connection.Address, mcSettings.RCON.Address)
	}
	// Safe to start before any bot is registered — pollOnce on zero bots
	// is a no-op (see agentRegistry.runPoller's own doc comment) — and
	// stops with the same ctx everything else in run() stops with.
	go agents.runPoller(ctx)

	// A live scale (POST /config/parallel-envs) only ever overrides this
	// startup count once it's survived parallelEnvsStabilityWindow without
	// the process exiting — see parallelEnvsConfirmer's own doc comment.
	// Anything else (never scaled, or the last scale crashed before
	// proving itself) falls straight through to -parallel-envs's own flag
	// value, unchanged from before this existed.
	initialParallelEnvs := f.parallelEnvs
	if persisted, ok := loadPersistedParallelEnvs(f.checkpointDir); ok {
		log.Printf("using persisted parallel-envs count %d (overriding -parallel-envs=%d)", persisted, f.parallelEnvs)
		initialParallelEnvs = persisted
	}
	if f.sshTarget != "" && initialParallelEnvs > 1 && !f.sharedServer {
		return fmt.Errorf("rsi-train: one SSH tunnel can support multiple environments only with -shared-server")
	}

	connected, sharedOriginBase, err := connectEnvironments(ctx, mcSettings, initialParallelEnvs, f.autoResetOrigin, f.sharedServer, f.sharedServerSeparationChunks, curriculumPool, f.packetLogDir(), f.episodeLimits(), f.templateSeedConfig(curriculumPool))
	if err != nil {
		return err
	}
	defer func() {
		for _, c := range connected {
			closeConnectedAgent(c.agent)
		}
	}()
	// A live bot session can end on its own (e.g. the .agentStop file,
	// a dropped connection, a vanilla anti-cheat kick) independent of
	// this process's own signal handling. Each connectedEnvironment
	// below is wrapped in a reconnectingEnvironment, which reconnects
	// just that one agent in place instead of stopping the whole run -
	// see its own doc comment for why, and exitTracker's for when a
	// batch of near-simultaneous exits escalates to a full restart
	// anyway rather than racing N individual reconnects that are all
	// likely doomed for the same underlying reason.
	exitTracker := newAgentExitTracker(len(connected), trainingExitTrackerWindow)

	// mobContainmentSweep (mob_containment.go) runs for this whole
	// process's lifetime, independent of both the non-recurrent and
	// recurrent round loops below (and of -parallel-envs scaling, since
	// mobContainmentRegistry.update is called again after every
	// reconcileEnvCount) - see that file's own doc comments for the full
	// design: it is what lets -difficulty above peaceful (needed for
	// Warden spawning at all) coexist with every other RL task that
	// needs zero ambient hostile mobs.
	mobContainment := newMobContainmentRegistry(connected)
	go mobContainmentSweep(ctx, mobContainment)

	envs := make([]rl.Environment, len(connected))
	episodeTask := "curriculum"
	if curriculumPool == nil {
		episodeTask = taskName(mcSettings.Env)
	}
	for i, c := range connected {
		agents.add(c.username, c.agent)
		index := i
		box := c.mobContainmentAgentBox
		inst := &instrumentedEnvironment{env: c.env, health: healthProviderForAgent(c.agent), task: episodeTask, taskForEpisode: c.taskForEpisode, goalForEpisode: c.goalForEpisode, targetOffsetForEpisode: c.targetOffsetForEpisode, registry: agents, index: i}
		envs[i] = newReconnectingEnvironment(ctx, inst, c.agent, c.username, c.reconnect, func(agent models.Agent) {
			agents.replaceAgent(index, agent)
			// Keeps mobContainmentZones (connectEnvironmentRange) current
			// across this in-place reconnect - see agentBox's own doc
			// comment (mob_containment.go). box is nil only when this
			// bot's mobContainmentZones is itself nil.
			if box != nil {
				box.set(agent)
			}
		}, stop, exitTracker, c.stopWatch)
	}
	if state, ok := loadPersistedTrainingState(f.checkpointDir + "/interim"); ok && len(state.Environments) > 0 {
		if err := restoreEnvironmentStates(envs, state.Environments); err != nil {
			log.Printf("recovery: environment state unavailable, continuing with safe reset: %v", err)
		}
	}
	metricParallelEnvs.Set(float64(len(connected)))

	// Self-versioning by construction, matching mc-agent's own
	// cmd/rl-train convention exactly: any observation-shape change (e.g.
	// docs/plans/06's goal-conditioning block, 14 -> 17) changes this
	// string automatically, so actorcritic.Load's existing EnvironmentID
	// check rejects a stale checkpoint with no separate version field or
	// flag needed here. Every environment shares the same rlenv.Config
	// (parallelenv.DeriveSettings only changes connection/RCON/username,
	// never Env), so envs[0]'s shape speaks for all of them.
	environmentID := fmt.Sprintf("mc-agent-rlenv:actions=%d:obs=%d", envs[0].ActionSpace(), envs[0].ObservationSize())
	if f.normalizeObservation {
		// Same shape, different meaning: a policy trained on raw features
		// would run on scaled ones without complaint, so the ID has to differ.
		environmentID += ":norm=1"
	}

	// RecurrentChunkLen > 0 is the sole trigger for recurrent (LSTM
	// step-memory) training - see config.Settings.RecurrentChunkLen's own
	// doc comment and runRecurrentRounds's. Every environment-connection
	// and metrics/exporter/envCountReq setup above this point is shared
	// unchanged by both paths; everything below it (teacher
	// loading/warm-starting, the round loop itself, checkpointing) is
	// *actorcritic.Params-specific, so it forks here rather than being
	// made generic in place - runRecurrentRounds mirrors it for
	// *actorcritic.RecurrentParams instead.
	if trainerSettings.RecurrentChunkLen > 0 {
		return runRecurrentRounds(ctx, stop, f, trainerSettings, connected, envs, environmentID, restartReq,
			envCountReq, envConfirmer, mcSettings, sharedOriginBase, curriculumPool, episodeTask, agents, exporter, exitTracker, mobContainment)
	}

	teacherParams, rec, err := loadOrInitTeacher(f.checkpointDir, environmentID, envs[0].ObservationSize(), trainerSettings.HiddenSize, envs[0].ActionSpace(), f.hiddenLayers)
	if err != nil {
		return err
	}
	exporter.setTeacher(teacherParams, rec)
	log.Printf("starting from generation %d (provenance=%s)", rec.Generation, rec.Provenance)
	startHealth := nethealth.Measure(teacherParams.Policy)
	recordNetworkHealth(startHealth)
	log.Printf("policy network health: %s active, logit std %.3f", nethealth.FormatLayerActive(startHealth.LayerActive), startHealth.LogitStd)
	if startHealth.Dead() {
		return fmt.Errorf("generation %d: %w; start from a fresh network instead (move the checkpoint directory aside)", rec.Generation, errNetworkDead)
	}
	metricGeneration.Set(float64(rec.Generation))
	metricEvalWinZThreshold.Set(f.winZScore)
	metricRewardTimePenalty.Set(effectiveTimePenalty(f.timePenalty))
	metricCurrentRound.Set(0)
	metricCurrentEpoch.Set(-1)
	setEpochRolloutSizeTarget(float64(trainerSettings.RolloutSize) * float64(max(1, f.studentCandidates)))
	metricEpochsPerGeneration.Set(float64(f.epochsPerGeneration))
	resetEpochTiming()
	progress := rec.Metadata
	metricBestReturnAllTime.Set(float64(progress.BestReturn))
	latestParams := teacherParams
	// madeEpochProgress becomes true the first time OnEpoch actually
	// fires. Guards the final-checkpoint save below against overwriting
	// a *better* existing checkpoint with a no-op: if this process
	// resumed from an interim checkpoint (loadResumableStudent below)
	// and then got interrupted again before completing even one more
	// epoch, latestParams never advances past its initial value
	// (teacherParams — the pristine generation, not even the resumed
	// checkpoint's own weights, since ResumeStudent/ResumeStudentStartEpoch
	// only take effect inside leapfrog.Round's own trainStudent, not
	// here), so saving it as "final" would destroy the genuinely
	// further-along checkpoint this process just resumed from. Found
	// live: exactly this sequence (resume, interrupt within the first
	// minute, save) overwrote a real epoch-17 checkpoint with the
	// original teacher's own weights mislabeled with the resumed
	// checkpoint's progress counters.
	madeEpochProgress := false

	// networkDead is set by OnEpoch once the student has looked dead for
	// deadEpochsBeforeAbort epochs in a row; the run then stops and returns
	// errNetworkDead. deadEpochs counts the current streak.
	networkDead := false
	deadEpochs := 0

	// lastEpochEnd feeds metricEpochDurationSeconds: reset to the round's
	// own start time at the top of the round loop below, then to time.Now()
	// after every OnEpoch firing, so each epoch's observed duration is the
	// wall-clock time since the previous epoch ended (or since the round
	// started, for that round's first epoch).
	var lastEpochEnd time.Time

	// roundDurationTotal/epochDurationTotal/epochsCount back the "Average
	// round duration"/"Average epoch duration" dashboard panels' restart
	// survival - declared here (rather than down with the rest of
	// lifetimeMetricsState's own loading) so OnEpoch's closure, built
	// just below, can close over them directly.
	var roundDurationTotal, epochDurationTotal float64
	epochsCount := 0
	var rngSource *rand.PCG
	var latestOptimizerState *actorcritic.AdamState

	interimDir := filepath.Join(f.checkpointDir, "interim")
	cfg := leapfrog.Config[*ppo.ActorCriticParams]{
		Trainer:              trainerSettings,
		EpochsPerGeneration:  f.epochsPerGeneration,
		EvalEpisodes:         f.evalEpisodes,
		EvalEpisodeLen:       f.evalEpisodeLen,
		WinZScore:            float32(f.winZScore),
		MinWinMargin:         float32(f.minWinMargin),
		StudentCandidates:    f.studentCandidates,
		EvalGreedy:           f.evalGreedy,
		ResumeOptimizerState: nil,
		OnOptimizerRestoreFailed: func(err error) {
			log.Printf("  resuming optimizer state: %v; continuing with a fresh optimizer (resumed weights are unaffected)", err)
		},
		OnBeforeEvaluation: markEvaluationInProgress(pairedEvalTaskReseeder(evalTaskReseeders(connected))),
		OnEpoch: func(stats ppo.EpochStats, params *ppo.ActorCriticParams) {
			madeEpochProgress = true
			// Snapshot, not the live pointer: params keeps mutating in
			// place as training continues past this epoch (see
			// leapfrog.Config.OnOptimizerRestoreFailed's doc comment), and
			// latestParams is what a shutdown's final save writes out -
			// without this it could silently save further, uncheckpointed
			// training beyond what progress/the optimizer state agree on.
			latestParams = &ppo.ActorCriticParams{Policy: params.Policy.Snapshot(), Value: params.Value.Snapshot()}
			exporter.setStudent(params, environmentID, progress, rec.Generation)
			progress.Epoch = stats.Epoch
			progress.TotalUpdates += stats.UpdateCount
			if stats.AverageReturn > progress.BestReturn {
				progress.BestReturn = stats.AverageReturn
			}
			metricBestReturnAllTime.Set(float64(progress.BestReturn))
			log.Printf("  epoch %d: average return %.3f, samples %d", stats.Epoch, stats.AverageReturn, stats.SampleCount)
			health := nethealth.Measure(params.Policy)
			recordNetworkHealth(health)
			if health.Dead() {
				deadEpochs++
				log.Printf("  WARNING: policy network looks dead (%s active, logit std %.4f), %d of %d epochs before aborting", nethealth.FormatLayerActive(health.LayerActive), health.LogitStd, deadEpochs, deadEpochsBeforeAbort)
				if deadEpochs >= deadEpochsBeforeAbort && !networkDead {
					networkDead = true
					stop()
				}
			} else {
				deadEpochs = 0
			}
			metricCurrentEpoch.Set(float64(stats.Epoch))
			metricEpochAvgReturn.Set(float64(stats.AverageReturn))
			recordEpochDiagnostics(stats)
			metricEpochsTotal.Inc()
			metricEpochSamplesTotal.Add(float64(stats.SampleCount))
			metricGradientUpdatesTotal.Add(float64(stats.UpdateCount))
			thisEpochDuration := time.Since(lastEpochEnd).Seconds()
			metricEpochDurationSeconds.Observe(thisEpochDuration)
			// recordEpochTimingSplit must read epochCollectionDoneAt (this
			// just-finished epoch's own value) before resetEpochTiming
			// zeroes it for the next epoch - found live 2026-11-24
			// chasing why rsi_epoch_update_duration_seconds only ever
			// observed 0: these two calls were in the opposite order,
			// so the split always saw doneAt.IsZero() and fell back to
			// crediting the whole epoch to collection, every epoch.
			recordEpochTimingSplit(lastEpochEnd, thisEpochDuration)
			resetEpochTiming()
			epochDurationTotal += thisEpochDuration
			epochsCount++
			metricEpochDurationSecondsLifetimeTotal.Set(epochDurationTotal)
			if err := saveLifetimeMetricsState(interimDir, lifetimeMetricsState{
				RoundDurationSeconds: roundDurationTotal,
				EpochDurationSeconds: epochDurationTotal,
				Epochs:               epochsCount,
				TaskEpisodes:         snapshotTaskEpisodeCounts(),
				ChainTruncationStage: snapshotChainTruncationStageCounts(),
				TaskOutcomes:         snapshotTaskOutcomeCounts(),
			}); err != nil {
				log.Printf("  epoch %d: persisting lifetime-metrics state for dashboard restart-survival: %v", stats.Epoch, err)
			}
			lastEpochEnd = time.Now()
			if restartReq.take() {
				log.Printf("  restart requested; stopping after epoch %d", stats.Epoch)
				stop()
			}
			if f.checkpointInterval > 0 && (stats.Epoch+1)%f.checkpointInterval == 0 {
				if err := saveInterimCheckpoint(interimDir, params, environmentID, stats.Epoch, progress, rec.Generation); err != nil {
					log.Printf("  saving interim checkpoint: %v", err)
				}
				// Defensive: lineage.Save otherwise only ever runs at startup
				// (if nothing exists yet) and on a round win, so a checkpoint
				// directory wiped by mistake mid-round has no generation file
				// to resume from until the round happens to be won - any
				// restart before then (this trainer exits, and gets restarted,
				// whenever any one bot's connection drops) silently falls back
				// to a fresh random generation 0. Re-persisting the generation
				// this round is actually training against - unchanged, just
				// teacherParams again - on the same cadence as the interim
				// checkpoint recreates it well within one round, not only at
				// the next win. Found live: an accidental `rm` of the whole
				// checkpoint dir, mid-round, with the next restart's fate
				// resting entirely on the round finishing first.
				if err := savePlainGeneration(f.checkpointDir, teacherParams, rec, f.onnxExportEachGeneration); err != nil {
					log.Printf("  re-saving generation %d checkpoint: %v", rec.Generation, err)
				}
			}
		},
	}
	cfg.OnOptimizerState = func(stats ppo.EpochStats, params *ppo.ActorCriticParams, optimizer actorcritic.AdamState) {
		optimizerCopy := optimizer
		latestOptimizerState = &optimizerCopy
		if f.checkpointInterval <= 0 || (stats.Epoch+1)%f.checkpointInterval != 0 || rngSource == nil {
			return
		}
		rngState, err := rngSource.MarshalBinary()
		if err != nil {
			log.Printf("  saving RNG state: %v", err)
			return
		}
		if err := savePersistedTrainingState(interimDir, persistedTrainingState{SchemaVersion: 1, ParentGeneration: rec.Generation, Epoch: stats.Epoch, Optimizer: &optimizer, RNG: rngState, Environments: captureEnvironmentStates(envs)}); err != nil {
			log.Printf("  saving continuation state: %v", err)
		}
	}

	if resumedParams, resumedEpoch, resumedMetadata := loadResumableStudent(interimDir, environmentID, rec.Generation); resumedParams != nil {
		cfg.ResumeStudent = resumedParams
		cfg.ResumeStudentStartEpoch = resumedEpoch + 1
		progress = resumedMetadata
		// progress was already set from rec.Metadata (the last *promoted*
		// generation's record) above, and metricBestReturnAllTime set from
		// that stale value - a round that's lost one or more times since its
		// own promotion keeps improving via the interim checkpoint without
		// ever updating rec.Metadata on disk (only a win does that), so
		// without this the gauge visibly regresses to the older, lower
		// number on every restart until training organically exceeds it
		// again. Found live 2026-10-03: restarted for a config-only change,
		// unrelated metric read 38.218 right after, though this same log
		// line's own best return (41.992) was already correct.
		metricBestReturnAllTime.Set(float64(progress.BestReturn))
		log.Printf("resuming round 1's student training from interim checkpoint: epoch %d, generation %d, best return %.3f, total updates %d",
			resumedEpoch, rec.Generation, resumedMetadata.BestReturn, resumedMetadata.TotalUpdates)
		if state, ok := loadPersistedTrainingState(interimDir); ok && state.ParentGeneration == rec.Generation && state.Epoch == resumedEpoch && state.Optimizer != nil {
			cfg.ResumeOptimizerState = state.Optimizer
		}
	}

	// Restores the "Teacher vs. Student reward per round" / "Student
	// advantage vs. promotion threshold" dashboard panels' gauges, which
	// otherwise sit at a misleading 0 from process start until whenever the
	// in-progress round next completes - possibly hours, since training
	// resumes mid-round rather than restarting it. See roundeval.go's own
	// doc comment.
	if state, ok := loadRoundEvalState(interimDir); ok {
		recordRoundEvaluation(leapfrog.Result[*ppo.ActorCriticParams]{
			TeacherReward: state.TeacherReward,
			StudentReward: state.StudentReward,
			EvalEpisodes:  state.EvalEpisodes,
			TeacherStd:    state.TeacherStd,
			StudentStd:    state.StudentStd,
			MeanDiff:      state.MeanDiff,
			DiffStdErr:    state.DiffStdErr,
		})
	}

	// Restores rsi_current_round and rsi_rounds_total the same way just
	// above restores the reward panels - see roundCounterState's own doc
	// comment for why neither metric survives a restart on its own.
	startRound := 1
	wonCount, lostCount := 0, 0
	if state, ok := loadRoundCounterState(interimDir); ok {
		startRound = state.Round + 1
		wonCount, lostCount = state.Won, state.Lost
		metricRoundsTotal.WithLabelValues("won").Add(float64(wonCount))
		metricRoundsTotal.WithLabelValues("lost").Add(float64(lostCount))
	}

	// Restores "Average round duration"/"Average epoch duration"/"Task
	// mix"/"Task mix balance" the same way the two blocks just above
	// restore their own panels - see lifetimeMetricsState's own doc
	// comment for why rsi_round_duration_seconds/rsi_epoch_duration_seconds
	// need their own parallel Gauges rather than being seeded directly.
	if state, ok := loadLifetimeMetricsState(interimDir); ok {
		roundDurationTotal = state.RoundDurationSeconds
		epochDurationTotal = state.EpochDurationSeconds
		epochsCount = state.Epochs
		metricRoundDurationSecondsLifetimeTotal.Set(roundDurationTotal)
		metricEpochDurationSecondsLifetimeTotal.Set(epochDurationTotal)
		metricEpochsTotal.Add(float64(epochsCount))
		seedTaskEpisodeCounts(state.TaskEpisodes)
		seedChainTruncationStageCounts(state.ChainTruncationStage)
		seedTaskOutcomeCounts(state.TaskOutcomes)
	}

	// evalCheckpointsDir persists each evaluation episode as it
	// completes within the current round's not-yet-finished Teacher or
	// Student evaluation phase - see runRecurrentRounds' identical
	// setup and eval_checkpoints.go for the full story (found live
	// 2026-11-19: evaluation had no resume at all, unlike training).
	evalCheckpointsDir := filepath.Join(f.checkpointDir, "eval-checkpoints")
	pruneStaleEvalCheckpoints(evalCheckpointsDir, startRound)
	cfg.ResumeTeacherScores = loadEvalEpisodes(evalCheckpointsDir, startRound, leapfrog.EvalTeacher, len(envs), f.evalEpisodes)
	cfg.ResumeStudentScores = loadEvalEpisodes(evalCheckpointsDir, startRound, leapfrog.EvalStudent, len(envs), f.evalEpisodes)
	currentRound := startRound
	cfg.OnEvalEpisode = func(side leapfrog.EvalSide, envIndex, episodeIndex int, result leapfrog.EpisodeResult) {
		if err := saveEvalEpisode(evalCheckpointsDir, currentRound, side, envIndex, episodeIndex, result); err != nil {
			log.Printf("  round %d: persisting evaluation episode (env %d, episode %d): %v", currentRound, envIndex, episodeIndex, err)
		}
	}

	rngSource = rand.NewPCG(uint64(time.Now().UnixNano()), 0)
	if state, ok := loadPersistedTrainingState(interimDir); ok && len(state.RNG) > 0 {
		if err := rngSource.UnmarshalBinary(state.RNG); err != nil {
			log.Printf("recovery: ignoring invalid RNG state: %v", err)
		}
	}
	rng := rand.New(rngSource)

	// docs/plans/26 Phase 1 (Prioritized Level Replay): baseTaskWeights is
	// the operator's own curriculum.json floor, captured once so every
	// round's adjustment is computed from it directly rather than
	// compounding round over round (see plrChainWeights' own doc
	// comment). lastOutcomeSnapshot/lastOutcomeDelta track just enough
	// state to isolate each round's own outcome mix from the lifetime
	// totals taskOutcomeCounts actually accumulates.
	// docs/plans/26 Phase 2: lastStageSnapshot/lastStageDelta are
	// adjustChainSearchRadius's own per-round delta, the same technique
	// as lastOutcomeSnapshot/lastOutcomeDelta but over
	// chainTruncationStageCounts instead of taskOutcomeCounts -
	// taskOutcomeDelta's diff logic is generic enough to reuse as-is.
	var baseTaskWeights map[string]float64
	var lastOutcomeSnapshot, lastOutcomeDelta map[string]map[string]int
	var lastStageSnapshot, lastStageDelta map[string]map[string]int
	if curriculumPool != nil {
		baseTaskWeights = copyTaskWeights(curriculumPool.TaskWeights)
		lastOutcomeSnapshot = snapshotTaskOutcomeCounts()
		lastStageSnapshot = snapshotChainTruncationStageCounts()
	}

	rotLog := newRotatingProcessLog(f.logFile, f.logMaxSizeMB, f.logMaxBackups)
	for round := startRound; f.maxRounds == 0 || round <= f.maxRounds; round++ {
		if err := ctx.Err(); err != nil {
			log.Printf("stopping before round %d: %v", round, err)
			break
		}

		if curriculumPool != nil {
			curriculumPool.TaskWeights = plrChainWeights(baseTaskWeights, lastOutcomeDelta)
			setCurriculumTaskWeightMetrics(curriculumPool.TaskWeights)
			curriculumPool.ChainSearchRadius = adjustChainSearchRadius(curriculumPool.ChainSearchRadius, lastStageDelta["chain_mine"])
			metricCurriculumChainSearchRadius.Set(float64(curriculumPool.ChainSearchRadius))
		}

		if n, ok := envCountReq.take(); ok {
			// Only ever applied here, between rounds: nothing about
			// live-adjusting connected/envs is safe to do while
			// leapfrog.Round is actively driving rollout collection
			// against them.
			newConnected, newEnvs, rcErr := reconcileEnvCount(ctx, stop, connected, envs, n,
				mcSettings, f.autoResetOrigin, f.sharedServer, f.sharedServerSeparationChunks,
				curriculumPool, f.packetLogDir(),
				f.episodeLimits(),
				episodeTask, agents, &sharedOriginBase, exitTracker)
			if rcErr != nil {
				log.Printf("round %d: scaling to %d parallel envs failed, continuing with %d: %v", round, n, len(connected), rcErr)
			} else {
				connected, envs = newConnected, newEnvs
				mobContainment.update(connected)
				// Every environment's reseedEvalTasks feeds
				// cfg.OnBeforeEvaluation, built once from whatever
				// connected looked like at the time - a newly added
				// environment's reseeder isn't in that closure until this
				// rebuilds it, so without this, new environments' Teacher
				// and Student evaluation episodes wouldn't be paired to
				// the same task sequence (see pairedEvalTaskReseeder's own
				// doc comment for why that pairing matters).
				cfg.OnBeforeEvaluation = markEvaluationInProgress(pairedEvalTaskReseeder(evalTaskReseeders(connected)))
				metricParallelEnvs.Set(float64(len(connected)))
				envConfirmer.scheduleConfirm(len(connected))
				log.Printf("round %d: scaled to %d parallel envs", round, len(connected))
			}
		}

		metricCurrentRound.Set(float64(round))
		metricCurrentEpoch.Set(-1)
		resetEpochTiming()
		currentRound = round

		if f.seedCandidatesFromArchive {
			cfg.CandidateSeeds = buildCandidateSeeds(f.checkpointDir, environmentID, teacherParams, f.studentCandidates, lineage.PlainCodec, rng)
		}
		start := roundStart(interimDir, round)
		lastEpochEnd = time.Now()
		result, err := leapfrog.Round(ctx, envs, teacherParams, cfg, leapfrog.PlainSeams, rng)
		// leapfrog.Round has no "evaluation ended" hook to clear this from
		// inside (only OnBeforeEvaluation, which sets it) - Round returning,
		// successfully or not, is the one point every path converges on.
		setEvaluationInProgress(false)
		// cfg.ResumeStudent only ever applies to the very first round a
		// resumed process runs — every later round's Student is always a
		// fresh clone of *that* round's own teacherParams (which only
		// this loop, not leapfrog.Round, updates), so it must not carry
		// over. cfg is passed by value into Round, so clearing it here
		// (the caller's own copy) is required — Round has no way to do
		// this itself.
		cfg.ResumeStudent = nil
		cfg.ResumeStudentStartEpoch = 0
		cfg.ResumeOptimizerState = nil
		cfg.ResumeTeacherScores = nil
		cfg.ResumeStudentScores = nil
		if curriculumPool != nil {
			newSnapshot := snapshotTaskOutcomeCounts()
			lastOutcomeDelta = taskOutcomeDelta(lastOutcomeSnapshot, newSnapshot)
			lastOutcomeSnapshot = newSnapshot
			newStageSnapshot := snapshotChainTruncationStageCounts()
			lastStageDelta = taskOutcomeDelta(lastStageSnapshot, newStageSnapshot)
			lastStageSnapshot = newStageSnapshot
		}
		if err != nil {
			if ctx.Err() != nil {
				log.Printf("round %d interrupted: %v", round, err)
				break
			}
			return fmt.Errorf("round %d: %w", round, err)
		}
		elapsed := time.Since(start).Round(time.Second)
		metricRoundDurationSeconds.Observe(elapsed.Seconds())
		roundDurationTotal += elapsed.Seconds()
		metricRoundDurationSecondsLifetimeTotal.Set(roundDurationTotal)
		recordRoundEvaluation(result)
		// The round completed (training and both evaluation phases) -
		// its own eval-checkpoint cache is now fully subsumed by this
		// win/loss decision, so clear it before the next round's own
		// cache starts accumulating under a new round number.
		clearEvalCheckpoints(evalCheckpointsDir, round)
		if err := saveRoundEvalState(interimDir, result); err != nil {
			log.Printf("round %d: persisting round-eval state for dashboard restart-survival: %v", round, err)
		}
		if err := saveLifetimeMetricsState(interimDir, lifetimeMetricsState{
			RoundDurationSeconds: roundDurationTotal,
			EpochDurationSeconds: epochDurationTotal,
			Epochs:               epochsCount,
			TaskEpisodes:         snapshotTaskEpisodeCounts(),
			ChainTruncationStage: snapshotChainTruncationStageCounts(),
			TaskOutcomes:         snapshotTaskOutcomeCounts(),
		}); err != nil {
			log.Printf("round %d: persisting lifetime-metrics state for dashboard restart-survival: %v", round, err)
		}

		if result.StudentWon {
			rec = lineage.Record{
				Generation:           rec.Generation + 1,
				ParentGeneration:     rec.Generation,
				Provenance:           lineage.ProvenanceLeapfrog,
				SeededFromGeneration: -1,
				CreatedAt:            time.Now(),
				EnvironmentID:        environmentID,
				Metadata:             progress,
			}
			if err := savePlainGeneration(f.checkpointDir, result.StudentParams, rec, f.onnxExportEachGeneration); err != nil {
				return fmt.Errorf("round %d: saving generation %d: %w", round, rec.Generation, err)
			}
			teacherParams = result.StudentParams
			latestParams = teacherParams
			exporter.setTeacher(teacherParams, rec)
			metricRoundsTotal.WithLabelValues("won").Inc()
			metricGeneration.Set(float64(rec.Generation))
			wonCount++
		} else {
			metricRoundsTotal.WithLabelValues("lost").Inc()
			lostCount++
		}
		if err := saveRoundCounterState(interimDir, roundCounterState{Round: round, Won: wonCount, Lost: lostCount}); err != nil {
			log.Printf("round %d: persisting round-counter state for dashboard restart-survival: %v", round, err)
		}

		// The round is over, so its recovery checkpoints describe a student
		// that is now either the new teacher (saved above) or discarded. Left
		// in place, a restart early in the next round would resume - or
		// re-save as "final" - that finished student under the same parent
		// generation (a lost round keeps it), wrongly starting the next round
		// from it, already past its epoch budget. Done here, before the
		// archive calls below, deliberately: those aren't this round's own
		// outcome, and a panic or error inside them (found live 2026-11-19 -
		// archiveStudentIfBetter crashed on a nil params) must not be able to
		// skip this cleanup and orphan a stale checkpoint for the next round
		// to wrongly inherit.
		clearInterimCheckpoints(interimDir)
		madeEpochProgress = false

		log.Printf("round %d (%s): teacher=%.3f student=%.3f studentWon=%v generation=%d (n=%d/side, std teacher=%.2f student=%.2f, paired diff=%+.3f ± %.3f)",
			round, elapsed, result.TeacherReward, result.StudentReward, result.StudentWon, rec.Generation,
			result.EvalEpisodes, result.TeacherStd, result.StudentStd, result.MeanDiff, result.DiffStdErr)
		rotLog.maybeRotate(round, roundLogSummary(round, elapsed, result.TeacherReward, result.StudentReward, result.StudentWon,
			rec.Generation, result.EvalEpisodes, result.TeacherStd, result.StudentStd, result.MeanDiff, result.DiffStdErr, wonCount, lostCount))

		// docs/plans/26 Phase 4/4b (MAP-Elites archive): see
		// runRecurrentRounds's own identical block for the full reasoning
		// (why wonCount/lostCount/metricRoundsTotal/saveRoundCounterState
		// are deliberately untouched by a cross-check promotion, and why
		// the displaced teacher gets archived too).
		archiveStudentIfBetter(f.checkpointDir, result.StudentParams, snapshotTaskOutcomeCounts(), environmentID, rec.Generation, result.StudentReward, lineage.PlainCodec)
		if f.archiveExploreEveryRounds > 0 && round%f.archiveExploreEveryRounds == 0 {
			if promoted, newTeacher, promotedReward, displacedReward := exploreArchive(ctx, envs, cfg, leapfrog.PlainSeams, rng, f.checkpointDir, environmentID, lineage.PlainCodec, rec.Generation, teacherParams); promoted {
				displacedTeacher := teacherParams
				displacedGeneration := rec.Generation
				rec = lineage.Record{
					Generation:           rec.Generation + 1,
					ParentGeneration:     rec.Generation,
					Provenance:           lineage.ProvenanceLeapfrog,
					SeededFromGeneration: -1,
					CreatedAt:            time.Now(),
					EnvironmentID:        environmentID,
					Metadata:             checkpoint.Metadata{BestReturn: promotedReward},
				}
				if err := savePlainGeneration(f.checkpointDir, newTeacher, rec, f.onnxExportEachGeneration); err != nil {
					return fmt.Errorf("round %d: saving generation %d (archive cross-check promotion): %w", round, rec.Generation, err)
				}
				teacherParams = newTeacher
				latestParams = teacherParams
				exporter.setTeacher(teacherParams, rec)
				metricGeneration.Set(float64(rec.Generation))
				metricArchiveCrossCheckPromotionsTotal.Inc()
				log.Printf("round %d: archive cross-check promoted generation %d (reward %.3f, displacing generation %d which scored %.3f)",
					round, rec.Generation, promotedReward, displacedGeneration, displacedReward)
				archiveStudentIfBetter(f.checkpointDir, displacedTeacher, snapshotTaskOutcomeCounts(), environmentID, displacedGeneration, displacedReward, lineage.PlainCodec)
			}
		}

		// See runRecurrentRounds's own identical block for the full
		// reasoning: proactively retire and reconnect every bot's
		// connection now that the round is fully done, to reclaim
		// per-connection memory that accumulates over a long-lived
		// session, skipped when a restart is already pending since that
		// resets everything a cycle would and more.
		if !restartReq.requested() {
			for i, env := range envs {
				re, ok := env.(*reconnectingEnvironment)
				if !ok {
					continue
				}
				if ctx.Err() != nil {
					break
				}
				if err := re.cycleConnection(ctx); err != nil {
					log.Printf("round %d: proactive connection cycle failed for one bot, continuing: %v", round, err)
				}
				if i < len(envs)-1 {
					timer := time.NewTimer(roundBoundaryCycleStagger)
					select {
					case <-ctx.Done():
						timer.Stop()
					case <-timer.C:
					}
				}
			}
		}
	}
	if networkDead {
		// A dead student must not be resumed or saved as the latest progress.
		clearInterimCheckpoints(interimDir)
		return errNetworkDead
	}
	if !madeEpochProgress {
		log.Printf("no epoch completed this process's lifetime; leaving any existing recovery checkpoint in %s untouched", interimDir)
	} else if err := saveFinalCheckpoint(interimDir, latestParams, environmentID, progress, rec.Generation); err != nil {
		return fmt.Errorf("saving final recovery checkpoint: %w", err)
	} else {
		log.Printf("saved final recovery checkpoint: %s", filepath.Join(interimDir, "final.json"))
		if latestOptimizerState != nil && rngSource != nil {
			if rngState, err := rngSource.MarshalBinary(); err == nil {
				_ = savePersistedTrainingState(interimDir, persistedTrainingState{SchemaVersion: 1, ParentGeneration: rec.Generation, Epoch: progress.Epoch, Optimizer: latestOptimizerState, RNG: rngState, Environments: captureEnvironmentStates(envs)})
			}
		}
	}

	return nil
}

// defaultAutoJitter is applied by applyAutoResetOrigin when the operator
// didn't already configure a Config.Jitter of their own — small on
// purpose (a modest horizontal nudge, no vertical component so terrain
// height is left entirely to rlenv's own ground-snap/reachability check
// rather than double-perturbing it), just enough that consecutive
// episodes don't replay the exact same (origin, target) pair once
// ResetOrigin pins the origin itself — see rlenv.Config.Jitter's own doc
// comment for why that matters (a live-confirmed REINFORCE
// gradient-collapse bug, not a hypothetical concern).
var defaultAutoJitter = [3]float64{2, 0, 2}

// positionProvider is the minimal capability applyAutoResetOrigin needs —
// see its own doc comment for why this is narrower than models.Agent.
type positionProvider interface {
	GetPositionSimple() (pos models.V3, initialized bool)
}

// spawnQualityChecker is the optional capability applyAutoResetOrigin
// uses, if the connected agent has it, to reject an obviously bad
// captured spawn rather than blindly pinning every episode's
// Config.ResetOrigin to it for the rest of the run — see
// isGoodSpawnPosition's own doc comment for what "bad" means here.
// Optional and type-asserted (not folded into positionProvider) so a
// caller that only implements positionProvider — this file's own earlier
// unit tests included — keeps working unchanged; skipping the quality
// check when unavailable degrades gracefully, the same way
// applyAutoResetOrigin already degrades when position itself isn't known
// yet. The real connected agent (models.Agent, via WorldOperations)
// already satisfies this structurally.
type spawnQualityChecker interface {
	GetWorld() models.World
	BlockShapeManager() models.BlockShapeManager
}

// isGoodSpawnPosition reports whether pos is a reasonable place to reset
// to repeatedly: standable (models.IsWalkablePosition — solid ground,
// passable feet/head, the same check rlenv's own walkability gate uses),
// not submerged in water, and not boxed in (hasWalkableWayOut — see its
// own doc comment). Standability alone doesn't catch the submerged case:
// water counts as "passable" (mc-agent's
// models.BlockShapeManager treats it that way — a bot can occupy a water
// cell), so a bot standing on solid ground under a couple of blocks of
// water reads as perfectly walkable by that check alone, while actually
// being slow, current-affected, and generally a poor place to spend every
// single episode of an entire training run. Confirmed live: an
// auto-captured spawn once landed in what its own logs strongly
// suggested was a water/fish-heavy area (docs/plans/08-parallel-environments-and-scaling.md's
// own "Status"), and -auto-reset-origin pinning every episode's origin
// there for the rest of the run meant the whole run never got a chance to
// find a better spot — exactly what this check exists to catch before
// committing to it, not after.
func isGoodSpawnPosition(world models.World, shapeMgr models.BlockShapeManager, pos models.V3) bool {
	if !models.IsWalkablePosition(world, shapeMgr, pos) {
		return false
	}
	feetID, _ := world.GetBlockAt(pos.X, pos.Y, pos.Z)
	headID, _ := world.GetBlockAt(pos.X, pos.Y+1, pos.Z)
	if shapeMgr.IsWater(feetID) || shapeMgr.IsWater(headID) {
		return false
	}
	return hasWalkableWayOut(world, shapeMgr, pos)
}

// clearAreaHeightBlocks is how far above the reset origin's Y -clear-area-radius
// clears (rlenv.Config.ClearAreaHeight's default), and maxClearAreaRadius the
// largest radius keeping the fill box under vanilla's 32,768-block limit.
const (
	clearAreaHeightBlocks = 4
	maxClearAreaRadius    = 39 // (2*39+1)^2 * 5 = 31,205; radius 40 would be 32,805, over the limit
	// defaultCloneAreaDepthBlocks is -clone-area-depth's default (this
	// run's own soil depth - stop short of bedrock, which never needs
	// healing since it never changes), mirroring rlenv's own
	// defaultCloneAreaDepth so -clone-area-radius's size validation
	// matches what rlenv.Config actually ends up using.
	defaultCloneAreaDepthBlocks = 3
)

// parseXYZ parses "x,y,z" (as -clone-area-from takes it) into a [3]float64,
// rejecting anything that isn't exactly three comma-separated numbers.
func parseXYZ(s string) ([3]float64, error) {
	parts := strings.Split(s, ",")
	if len(parts) != 3 {
		return [3]float64{}, fmt.Errorf("want \"x,y,z\", got %q", s)
	}
	var v [3]float64
	for i, p := range parts {
		f, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil {
			return [3]float64{}, fmt.Errorf("want \"x,y,z\", got %q: %w", s, err)
		}
		v[i] = f
	}
	return v, nil
}

// episodeLimits are the per-episode safety nets applied to every
// environment; see the -max-step-timeouts, -stuck-timeout and
// -clear-area-radius flags.
type episodeLimits struct {
	maxStepTimeouts int
	stuckTimeout    int
	clearAreaRadius int
	timePenalty     float32

	normalizeObservation bool

	cloneAreaFrom              *[3]float64
	cloneAreaRadius            int
	cloneAreaHeight            int
	cloneAreaDepth             int
	cloneAreaJitter            int
	realTrialChamberPool       *trialChamberPool
	ancientCityPool            *ancientCityPool
	memoryResetClearRadius     int
	memorySeedAccurateProb     float64
	memorySeedInaccurateProb   float64
	memorySeedInaccurateOffset int
}

// episodeLimits builds the episodeLimits every connected environment shares
// from f, the one place -clone-area-from's already-validated
// cloneAreaFromParsed becomes the *[3]float64 episodeLimits/rlenv.Config
// actually want (nil when -clone-area-from was never set, rather than a
// pointer to a meaningless zero value).
func (f flags) episodeLimits() episodeLimits {
	limits := episodeLimits{
		maxStepTimeouts:      f.maxStepTimeouts,
		stuckTimeout:         f.stuckTimeout,
		clearAreaRadius:      f.clearAreaRadius,
		timePenalty:          float32(f.timePenalty),
		normalizeObservation: f.normalizeObservation,
		cloneAreaRadius:      f.cloneAreaRadius,
		cloneAreaHeight:      f.cloneAreaHeight,
		cloneAreaDepth:       f.cloneAreaDepth,
		cloneAreaJitter:      f.cloneAreaJitter,

		memoryResetClearRadius:     f.memoryResetClearRadius,
		memorySeedAccurateProb:     f.memorySeedAccurateProb,
		memorySeedInaccurateProb:   f.memorySeedInaccurateProb,
		memorySeedInaccurateOffset: f.memorySeedInaccurateOffset,
	}
	if f.cloneAreaFrom != "" {
		from := f.cloneAreaFromParsed
		limits.cloneAreaFrom = &from
	}
	return limits
}

// applyEpisodeLimits sets cfg's episode safety nets from limits, leaving any
// value the operator already set in -mc-agent-config alone.
func applyEpisodeLimits(cfg *rlenv.Config, limits episodeLimits) {
	if limits.normalizeObservation {
		cfg.NormalizeObservation = true
	}
	if cfg.TimePenalty == 0 {
		cfg.TimePenalty = limits.timePenalty
	}
	if cfg.MaxConsecutiveStepTimeouts == 0 {
		cfg.MaxConsecutiveStepTimeouts = limits.maxStepTimeouts
	}
	if cfg.StuckTimeout == 0 {
		cfg.StuckTimeout = limits.stuckTimeout
	}
	if cfg.ClearAreaRadius == 0 && limits.clearAreaRadius > 0 {
		cfg.ClearAreaRadius = limits.clearAreaRadius
		cfg.ClearAreaHeight = clearAreaHeightBlocks
	}
	if cfg.CloneAreaFrom == nil && limits.cloneAreaFrom != nil {
		cfg.CloneAreaFrom = limits.cloneAreaFrom
		cfg.CloneAreaRadius = limits.cloneAreaRadius
		cfg.CloneAreaHeight = limits.cloneAreaHeight
		cfg.CloneAreaDepth = limits.cloneAreaDepth
		cfg.CloneAreaJitter = limits.cloneAreaJitter
	}
	if cfg.MemoryResetClearRadius == 0 {
		cfg.MemoryResetClearRadius = limits.memoryResetClearRadius
	}
	if cfg.MemorySeedAccurateProb == 0 {
		cfg.MemorySeedAccurateProb = limits.memorySeedAccurateProb
	}
	if cfg.MemorySeedInaccurateProb == 0 {
		cfg.MemorySeedInaccurateProb = limits.memorySeedInaccurateProb
	}
	if cfg.MemorySeedInaccurateOffset == 0 {
		cfg.MemorySeedInaccurateOffset = limits.memorySeedInaccurateOffset
	}
}

// maxSpawnLift bounds liftOutOfGround's upward search.
const maxSpawnLift = 8

// liftOutOfGround finds the first good spawn position directly above pos
// (same column, up to maxSpawnLift blocks) for a bot whose captured
// position is inside solid blocks - e.g. y=-63 in a superflat world whose
// surface is at y=-60. Found live: a bot's last-saved position from the
// previous run was buried like this, applyAutoResetOrigin correctly
// refused it, but applySharedServerWorkingArea then fell back to that same
// buried position, so every reset teleported the bot into the ground where
// it suffocated and died; each death respawned it thousands of blocks from
// its target, scoring a huge negative distance reward that wrecked the
// first epoch after every restart. Vertical only, on purpose: a spawn
// rejected for being submerged or boxed in must stay rejected, not be
// quietly moved next door.
func liftOutOfGround(world models.World, shapeMgr models.BlockShapeManager, pos models.V3) (models.V3, bool) {
	base := math.Floor(pos.Y)
	for dy := 1; dy <= maxSpawnLift; dy++ {
		candidate := models.V3{X: pos.X, Y: base + float64(dy), Z: pos.Z}
		if isGoodSpawnPosition(world, shapeMgr, candidate) {
			return candidate, true
		}
	}
	return models.V3{}, false
}

// spawnPathOutCheckRadius/spawnPathOutYTolerance/spawnPathOutMinOpenDirections
// bound hasWalkableWayOut's cheap, real-pathfinder-free heuristic against a
// spawn that's technically standable (and dry — isGoodSpawnPosition's own
// two earlier checks) but effectively boxed in: a narrow ledge, a
// one-block-wide pillar, the inside corner of an overhang. Found live: an
// -auto-reset-origin-captured spawn passed both of those checks yet still
// left its bot generating "Stuck recovery: no path found from current
// position" (mc-agent's agent.go, its physics executor's own recovery
// callback) roughly 1,700x the established baseline rate across one run,
// because -auto-reset-origin then pinned every single episode's origin to
// that one spot for the rest of the run — isGoodSpawnPosition existed
// specifically to screen out a bad one-time capture like this before
// committing an entire run to reusing it, but only checked the spawn point
// itself, never whether there was actually anywhere to go from it.
//
// spawnPathOutCheckRadius (3 blocks) and spawnPathOutMinOpenDirections (at
// least 2 of the 4 cardinal directions) are deliberately modest: this is a
// screen against a spawn point that's obviously enclosed, not a real
// reachability proof — rlenv's own per-episode walkability/reachability
// gate (Config.TargetOffset's own doc comment) already does the real work
// once an actual task target is known; this only runs once, at connect
// time, before any target exists. spawnPathOutYTolerance (1 block) lets
// each direction's search treat a single step up or down as still "open",
// since real terrain isn't flat and IsWalkablePosition itself has no such
// tolerance (interact_position.go checks pos.Y exactly).
const (
	spawnPathOutCheckRadius       = 3
	spawnPathOutYTolerance        = 1
	spawnPathOutMinOpenDirections = 2
)

// hasWalkableWayOut reports whether at least spawnPathOutMinOpenDirections
// of the 4 cardinal directions from pos have a walkable cell within
// spawnPathOutCheckRadius blocks — see that constant's own doc comment for
// why and how modest this check is.
func hasWalkableWayOut(world models.World, shapeMgr models.BlockShapeManager, pos models.V3) bool {
	directions := [4][2]float64{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}
	openDirections := 0
	for _, d := range directions {
		for step := 1.0; step <= spawnPathOutCheckRadius; step++ {
			open := false
			for dy := -spawnPathOutYTolerance; dy <= spawnPathOutYTolerance; dy++ {
				candidate := models.V3{X: pos.X + d[0]*step, Y: pos.Y + float64(dy), Z: pos.Z + d[1]*step}
				if models.IsWalkablePosition(world, shapeMgr, candidate) {
					open = true
					break
				}
			}
			if open {
				openDirections++
				break
			}
		}
	}
	return openDirections >= spawnPathOutMinOpenDirections
}

// applyAutoResetOrigin implements -auto-reset-origin: if cfg doesn't
// already have a ResetOrigin configured (an operator's own
// env.use_reset_origin/env.reset_origin in -mc-agent-config always wins,
// unchanged) and RCON is actually available (rconAddress != "" — without
// it, rlenv.Config.ResetOrigin can never work: Environment.Reset requires
// the agent to satisfy rlenv.ResetAgent, whose TeleportTo dials out over
// RCON), captures a's actual current position (a real, live-verified
// spawn point — not a coordinate guessed blind to whatever the current
// random world seed generated) and uses it as ResetOrigin, plus
// defaultAutoJitter if cfg.Jitter wasn't already set either.
//
// Exists because of a compounding failure mode confirmed live
// (docs/plans/08-parallel-environments-and-scaling.md's own "Status"):
// without ResetOrigin, Config.TargetOffset's own doc comment's "wherever
// Reset found the bot" workaround means the origin drifts to wherever the
// previous episode ended — so once an episode gets stuck near a
// standable-but-poorly-connected spot, every subsequent Reset recomputes
// almost the same target from almost the same stuck position, with
// nothing to break the streak. A real teleport back to a known-good spawn
// every episode removes that compounding effect entirely, independent of
// how good rlenv's own walkability/reachability checks are.
//
// A silent no-op (cfg left unchanged) if a's position isn't known yet
// (GetPositionSimple's ok is false) — startup degrades gracefully rather
// than blocking on it.
//
// Takes the narrow positionProvider rather than the full models.Agent
// (which the real connected agent already satisfies structurally, so the
// call site passes it unchanged) purely so this stays testable with a
// one-method fake, matching loadOrInitTeacher's own "keep it testable
// without a live bot session" precedent below.
func applyAutoResetOrigin(cfg *rlenv.Config, a positionProvider, rconAddress string) {
	if cfg.ResetOrigin != nil || rconAddress == "" {
		return
	}
	pos, ok := a.GetPositionSimple()
	if !ok {
		log.Printf("-auto-reset-origin: bot position not known yet; leaving Config.ResetOrigin unset")
		return
	}
	if checker, ok := a.(spawnQualityChecker); ok {
		world, shapeMgr := checker.GetWorld(), checker.BlockShapeManager()
		if world != nil && shapeMgr != nil && !isGoodSpawnPosition(world, shapeMgr, pos) {
			lifted, ok := liftOutOfGround(world, shapeMgr, pos)
			if !ok {
				log.Printf("-auto-reset-origin: spawn position (%.1f,%.1f,%.1f) looks unsuitable (unwalkable or submerged); leaving Config.ResetOrigin unset", pos.X, pos.Y, pos.Z)
				return
			}
			log.Printf("-auto-reset-origin: spawn position (%.1f,%.1f,%.1f) is buried in the ground; using (%.1f,%.1f,%.1f) instead", pos.X, pos.Y, pos.Z, lifted.X, lifted.Y, lifted.Z)
			pos = lifted
		}
	}
	origin := [3]float64{pos.X, pos.Y, pos.Z}
	cfg.ResetOrigin = &origin
	log.Printf("-auto-reset-origin: using spawn position (%.1f,%.1f,%.1f) as Config.ResetOrigin", pos.X, pos.Y, pos.Z)
	if cfg.Jitter == ([3]float64{}) {
		cfg.Jitter = defaultAutoJitter
		cfg.JitterSeed = time.Now().UnixNano()
	}
}

// applySharedServerWorkingArea implements -shared-server's per-bot
// working-area separation (docs/plans/08-parallel-environments-and-scaling.md):
// gives bot index its own working area, separationChunks chunks from
// sharedBase, along X (see pkg/parallelenv.WorkingAreaOffset). Always sets
// cfg.ResetOrigin (overwriting one that's already there): every bot MUST
// get its own distinct working area for -shared-server mode to mean
// anything — reusing a single shared reference point unmodified for every
// bot would be a spawn collision, not a graceful degradation.
//
// Takes sharedBase directly rather than deriving one from this bot's own
// position or ResetOrigin, which is what it used to do (via cfg.ResetOrigin
// if already set, else this bot's own live position) - found live
// 2026-10-12/13 to compound without bound:
// ResetOrigin causes a real teleport there every episode, so it persists
// physically in-game across a restart. Re-deriving the base from a bot's
// own ResetOrigin (or live position, which by then equals it) on a LATER
// restart picks up a value that already includes THIS bot's own prior
// offset - adding the offset again doubles it, and doing that on every
// restart compounds by index*separationChunks*16 forever. Ten bots 14
// days into this run had drifted 38 to 97,000+ blocks apart - nowhere
// near the intended "share a compact, nearby region" design
// -shared-server-separation-chunks exists for.
//
// Callers (connectEnvironmentRange) establish sharedBase exactly once per
// process lifetime, from whichever bot's own position/ResetOrigin was
// captured first, and reuse that same value for every bot's own working
// area (including index 0, trivially, since WorkingAreaOffset(0, ...) is
// zero) - never re-deriving it from a bot's own (now offset-including)
// ResetOrigin again, so nothing here has anything left to compound.
func applySharedServerWorkingArea(cfg *rlenv.Config, sharedBase [3]float64, index, separationChunks int) {
	offset := parallelenv.WorkingAreaOffset(index, separationChunks)
	origin := [3]float64{sharedBase[0] + offset[0], sharedBase[1] + offset[1], sharedBase[2] + offset[2]}
	cfg.ResetOrigin = &origin
	log.Printf("shared-server: bot %d working area at (%.1f,%.1f,%.1f)", index, origin[0], origin[1], origin[2])
}

// applyRCONSpawnpoint sets botName's vanilla respawn point (/spawnpoint,
// a bed-equivalent without needing an actual bed) to cfg.ResetOrigin -
// added 2026-12-03 after tracing a mine_buried bot's own repeated
// "goal unreachable" failures to death+respawn: a suffocation death
// (cloneArea pasting over an occupied bot - see cloneArea's own doc
// comment) respawns the bot at the world's default spawn point, far from
// any working area, and world.Manager.Reset's own blanket cache wipe on
// respawn means the bot rebuilds its world knowledge from scratch out
// there before the next episode's reset-origin teleport fixes its
// position again - the gap in between is exactly where a stuck,
// never-reachable pathfinding target was observed live for 23 minutes
// (environment.go's cloneArea comment). Pointing the actual in-game
// respawn point at this bot's own ResetOrigin means a death never sends
// it anywhere else in the first place, regardless of how long that gap
// lasts.
//
// A no-op if cfg.ResetOrigin is nil (nothing to point at yet) or
// rconAddress is "" (RCON not configured) - deliberately silent/non-
// fatal otherwise too: this is a resilience improvement on top of normal
// per-episode teleportation, not something startup should ever block or
// fail on.
func applyRCONSpawnpoint(ctx context.Context, cfg *rlenv.Config, botName, rconAddress, rconPassword string, version testenv.MinecraftVersion) {
	if cfg.ResetOrigin == nil || rconAddress == "" {
		return
	}
	origin := *cfg.ResetOrigin
	rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
	if err != nil {
		log.Printf("spawnpoint: dialing RCON for %s: %v", botName, err)
		return
	}
	if rcon == nil {
		return
	}
	defer func() { _ = rcon.Close() }()
	cmd := fmt.Sprintf("spawnpoint %s %d %d %d", botName, int(math.Floor(origin[0])), int(math.Floor(origin[1])), int(math.Floor(origin[2])))
	if _, err := rcon.Exec(ctx, cmd); err != nil {
		log.Printf("spawnpoint: setting %s's respawn point to (%d,%d,%d): %v", botName, int(math.Floor(origin[0])), int(math.Floor(origin[1])), int(math.Floor(origin[2])), err)
		return
	}
	log.Printf("spawnpoint: %s's respawn point set to (%d,%d,%d)", botName, int(math.Floor(origin[0])), int(math.Floor(origin[1])), int(math.Floor(origin[2])))
}

// sharedServerGamerules is applied once, automatically, whenever
// -shared-server is set — reduces ambient chunk/entity churn from
// mechanics this training setup doesn't care about (wandering traders,
// fire spread, weather, random ticks), confirmed live via this
// project's own shared-server feasibility spike
// (testing/spike_shared_server_test.go). Fixed for v1, not
// configurable — a human isn't present to tune these on every real
// deployment, so a sensible baked-in default beats requiring a manual
// RCON step every run.
//
// doMobSpawning added after a live multi-hour run: passive-mob entity
// counts climbed into the dozens per bot's working area within minutes
// (nothing here previously stopped animal spawning specifically —
// doPatrolSpawning/doTraderSpawning/doInsomnia don't cover it), enough
// extra simulated entities to make bounded reachability searches
// (rlenv's own reachable(), 3s budget) occasionally time out under load
// rather than converge — a real contributor to a live-observed
// no-walkable-reachable-cell failure, not just a hypothetical concern.
var sharedServerGamerules = map[string]string{
	"doFireTick":       "false",
	"doTraderSpawning": "false",
	"doPatrolSpawning": "false",
	"doInsomnia":       "false",
	"doWeatherCycle":   "false",
	"doMobSpawning":    "false",
	"randomTickSpeed":  "0",
}

// applySharedServerGamerules dials its own RCON connection (separate
// from any of the N bots' own — this runs once, before any bot
// connects) and applies every rule in sharedServerGamerules.
func applySharedServerGamerules(ctx context.Context, rconAddress, rconPassword string, version testenv.MinecraftVersion) error {
	rcon, err := agent.DialRCON(ctx, rconAddress, rconPassword, version)
	if err != nil {
		return fmt.Errorf("dialing RCON for shared-server gamerules: %w", err)
	}
	defer func() { _ = rcon.Close() }()

	for rule, value := range sharedServerGamerules {
		if _, err := rcon.SetGamerule(ctx, rule, value).Exec(ctx); err != nil {
			return fmt.Errorf("setting gamerule %s=%s: %w", rule, value, err)
		}
	}
	return nil
}

// evalTaskReseeders collects every connected environment's reseedEvalTasks
// (nil entries - curriculum task selection off - are skipped).
func evalTaskReseeders(connected []connectedEnvironment) []func(seed1, seed2 uint64) {
	var reseeds []func(seed1, seed2 uint64)
	for _, c := range connected {
		if c.reseedEvalTasks != nil {
			reseeds = append(reseeds, c.reseedEvalTasks)
		}
	}
	return reseeds
}

// pairedEvalTaskReseeder returns a leapfrog.Config.OnBeforeEvaluation
// callback that pins Teacher's and Student's evaluation episodes to the
// identical sequence of curriculum-sampled tasks each round, on every
// environment: on EvalTeacher it draws a fresh seed pair per environment
// from its own internal rng and reseeds each environment with its pair; on
// EvalStudent it reseeds again with those same pairs, so each environment's
// env.Reset calls draw from an identical rng stream starting from the same
// state for both sides (environments get different pairs from each other,
// so together they cover different tasks). Without this, Round's win
// condition conflates "which random tasks each side happened to draw" with
// actual skill difference. No reseeders (curriculum task selection off)
// makes this return nil, so cfg.OnBeforeEvaluation stays nil and Round
// behaves exactly as it did before this existed.
func pairedEvalTaskReseeder(reseeds []func(seed1, seed2 uint64)) func(leapfrog.EvalSide) {
	if len(reseeds) == 0 {
		return nil
	}
	seedRNG := rand.New(rand.NewPCG(uint64(time.Now().UnixNano()), 0xE5A1))
	seeds := make([][2]uint64, len(reseeds))
	return func(side leapfrog.EvalSide) {
		if side == leapfrog.EvalTeacher {
			for i := range seeds {
				seeds[i] = [2]uint64{seedRNG.Uint64(), seedRNG.Uint64()}
			}
		}
		for i, reseed := range reseeds {
			reseed(seeds[i][0], seeds[i][1])
		}
	}
}

// loadOrInitTeacher resumes the latest saved generation from
// checkpointDir (lineage.Latest/Load), or, if none exists yet,
// initializes a fresh, randomly-weighted generation 0 and immediately
// persists it — so a second process start before any leapfrog round has
// ever won reloads that same fixed generation 0 rather than fabricating
// a new random one every time (which would silently discard whatever a
// previous run's not-yet-winning Student training had been working
// against). observationSize/actionSpace shape the fresh network when
// initializing; deliberately plain ints rather than an *rlenv.Environment
// parameter, since that's all this function actually needs from one —
// keeps it testable without a live bot session. numHiddenLayers (see
// -hidden-layers) likewise only applies when initializing fresh: an
// existing checkpoint's own depth always wins, whatever this says.
func loadOrInitTeacher(checkpointDir, environmentID string, observationSize, hiddenSize, actionSpace, numHiddenLayers int) (*ppo.ActorCriticParams, lineage.Record, error) {
	if latest, err := lineage.Latest(checkpointDir); err == nil {
		params, rec, err := lineage.Load(checkpointDir, latest.Generation, environmentID, lineage.PlainCodec)
		if err != nil {
			return nil, lineage.Record{}, fmt.Errorf("loading latest generation %d: %w", latest.Generation, err)
		}
		return params, rec, nil
	}

	// Two independent NewParams draws off the same continuing rng,
	// mirroring cRL-go's own newTrainer fresh-init branch exactly (see
	// its own doc comment) - Policy and Value are disjoint networks as
	// of cRL-go v0.18.0 (see ppo.ActorCriticParams), not a shared trunk.
	rng := rand.New(rand.NewPCG(uint64(time.Now().UnixNano()), 1))
	params := &ppo.ActorCriticParams{
		Policy: actorcritic.NewParams(rng, observationSize, hiddenSize, actionSpace, numHiddenLayers),
		Value:  actorcritic.NewParams(rng, observationSize, hiddenSize, actionSpace, numHiddenLayers),
	}
	rec := lineage.Record{
		Generation:           0,
		ParentGeneration:     -1,
		Provenance:           lineage.ProvenanceLeapfrog,
		SeededFromGeneration: -1,
		CreatedAt:            time.Now(),
		EnvironmentID:        environmentID,
	}
	if err := lineage.Save(checkpointDir, params, rec, lineage.PlainCodec); err != nil {
		return nil, lineage.Record{}, fmt.Errorf("saving fresh generation 0: %w", err)
	}
	return params, rec, nil
}

// loadOrInitTeacherRecurrent mirrors loadOrInitTeacher's own contract
// (see its doc comment) for a recurrent-configured run
// (config.Settings.RecurrentChunkLen > 0 - see runRecurrentRounds), with
// one added branch: an existing latest generation that is *not* already
// recurrent (lineage.Record.Recurrent false) is warm-started
// (actorcritic.WarmStartRecurrentParams) into a fresh recurrent
// generation instead of being resumed or re-initialized from scratch -
// see lineage.ProvenanceWarmStarted's own doc comment for why this is a
// warm start, not an exact conversion. The warm-started generation is
// saved as the source generation's number plus one, never overwriting
// the source generation in place - the same "never touch the source"
// convention cmd/widen-checkpoint/cmd/deepen-checkpoint use, just
// triggered automatically here (the sole trigger is
// config.Settings.RecurrentChunkLen > 0 - there is no separate opt-in
// flag for this) rather than via a separate manual tool. The warm-started
// generation starts with fresh progress counters (checkpoint.Metadata{}),
// matching that same widened/deepened convention: a fresh LSTM changes
// the network's behavior enough that counting epochs/updates/best-return
// from before the warm start would be misleading.
func loadOrInitTeacherRecurrent(checkpointDir, environmentID string, observationSize, hiddenSize, actionSpace, numHiddenLayers int) (*actorcritic.RecurrentParams, lineage.Record, error) {
	if latest, err := lineage.Latest(checkpointDir); err == nil {
		if latest.Recurrent {
			params, rec, err := lineage.Load(checkpointDir, latest.Generation, environmentID, lineage.RecurrentCodec)
			if err != nil {
				return nil, lineage.Record{}, fmt.Errorf("loading latest generation %d: %w", latest.Generation, err)
			}
			return params, rec, nil
		}

		plain, plainRec, err := lineage.Load(checkpointDir, latest.Generation, environmentID, lineage.PlainCodec)
		if err != nil {
			return nil, lineage.Record{}, fmt.Errorf("loading latest (non-recurrent) generation %d to warm-start: %w", latest.Generation, err)
		}
		rng := rand.New(rand.NewPCG(uint64(time.Now().UnixNano()), 1))
		// plain.Policy only: the recurrent network's own policy branch is
		// what needs warm-starting to keep producing similar actions: its
		// value branch is a separate network either way (recurrent or
		// not), so it starts fresh here exactly as it would for any other
		// freshly-initialized recurrent generation.
		warmStarted := actorcritic.WarmStartRecurrentParams(plain.Policy, rng)
		rec := lineage.Record{
			Generation:           plainRec.Generation + 1,
			ParentGeneration:     plainRec.Generation,
			Provenance:           lineage.ProvenanceWarmStarted,
			SeededFromGeneration: -1,
			CreatedAt:            time.Now(),
			EnvironmentID:        environmentID,
			Metadata:             checkpoint.Metadata{},
			Recurrent:            true,
		}
		if err := lineage.Save(checkpointDir, warmStarted, rec, lineage.RecurrentCodec); err != nil {
			return nil, lineage.Record{}, fmt.Errorf("saving warm-started generation %d: %w", rec.Generation, err)
		}
		log.Printf("warm-started generation %d (recurrent) from non-recurrent generation %d", rec.Generation, plainRec.Generation)
		return warmStarted, rec, nil
	}

	rng := rand.New(rand.NewPCG(uint64(time.Now().UnixNano()), 1))
	params := actorcritic.NewRecurrentParams(rng, observationSize, hiddenSize, actionSpace, numHiddenLayers)
	rec := lineage.Record{
		Generation:           0,
		ParentGeneration:     -1,
		Provenance:           lineage.ProvenanceLeapfrog,
		SeededFromGeneration: -1,
		CreatedAt:            time.Now(),
		EnvironmentID:        environmentID,
		Recurrent:            true,
	}
	if err := lineage.Save(checkpointDir, params, rec, lineage.RecurrentCodec); err != nil {
		return nil, lineage.Record{}, fmt.Errorf("saving fresh generation 0: %w", err)
	}
	return params, rec, nil
}

// runRecurrentRounds is run()'s own round loop (see that function's doc
// comment, and leapfrog.Round), mirrored for a RecurrentChunkLen > 0
// trainer config: trains and evaluates *actorcritic.RecurrentParams via
// leapfrog.RecurrentSeams instead of *actorcritic.Params via
// leapfrog.PlainSeams. Entered automatically from run() once connected,
// envs and environmentID are already built — see run()'s own branch
// point for why everything up to there is shared unchanged by both
// paths.
//
// The recurrent loop mirrors the plain loop's lifecycle: it supports
// between-round environment scaling, epoch-boundary interim/final
// checkpoints, optional optimizer/RNG/environment continuation state,
// paired evaluation reseeding, recovery cleanup, and model-aware export.
// The model JSON remains additive and uses cRL-go's recurrent codec; the
// continuation sidecar is optional so older weights-only saves remain valid.
func runRecurrentRounds(ctx context.Context, stop context.CancelFunc, f flags, trainerSettings crlconfig.Settings, connected []connectedEnvironment, envs []rl.Environment, environmentID string, restartReq *restartRequest, envCountReq *envCountRequest, envConfirmer *parallelEnvsConfirmer, mcSettings mcconfig.Settings, sharedOriginBase [3]float64, curriculumPool *curriculum.Pool, episodeTask string, agents *agentRegistry, exporter *checkpointExporter, exitTracker *agentExitTracker, mobContainment *mobContainmentRegistry) error {
	log.Printf("recurrent mode: running with %d environments; scaling is applied between rounds", len(envs))

	teacherParams, rec, err := loadOrInitTeacherRecurrent(f.checkpointDir, environmentID, envs[0].ObservationSize(), trainerSettings.HiddenSize, envs[0].ActionSpace(), f.hiddenLayers)
	if err != nil {
		return err
	}
	log.Printf("starting from generation %d (provenance=%s, recurrent)", rec.Generation, rec.Provenance)
	exporter.setRecurrentTeacher(teacherParams, rec)
	startHealth := nethealth.Measure(teacherParams.Trunk)
	recordNetworkHealth(startHealth)
	log.Printf("policy network health: %s active, logit std %.3f", nethealth.FormatLayerActive(startHealth.LayerActive), startHealth.LogitStd)
	if startHealth.Dead() {
		return fmt.Errorf("generation %d: %w; start from a fresh network instead (move the checkpoint directory aside)", rec.Generation, errNetworkDead)
	}
	metricGeneration.Set(float64(rec.Generation))
	metricEvalWinZThreshold.Set(f.winZScore)
	metricRewardTimePenalty.Set(effectiveTimePenalty(f.timePenalty))
	metricCurrentRound.Set(0)
	metricCurrentEpoch.Set(-1)
	setEpochRolloutSizeTarget(float64(trainerSettings.RolloutSize) * float64(max(1, f.studentCandidates)))
	metricEpochsPerGeneration.Set(float64(f.epochsPerGeneration))
	resetEpochTiming()
	progress := rec.Metadata
	metricBestReturnAllTime.Set(float64(progress.BestReturn))
	interimDir := filepath.Join(f.checkpointDir, "interim")
	var latestParams *actorcritic.RecurrentParams
	madeEpochProgress := false
	var latestOptimizerState *actorcritic.AdamState
	// bgWriter runs each epoch's own interim-checkpoint save in the
	// background instead of blocking the next epoch's rollout collection
	// for the full duration of the disk write - see its own doc comment.
	// The deferred Wait must run before this function's own final,
	// synchronous save below (not after it returns), so every return path
	// out of this function blocks on any in-flight background write
	// first - otherwise that final save and a still-running background
	// one could write the same checkpoint file with no ordering guarantee
	// between them.
	var bgWriter backgroundCheckpointWriter
	defer bgWriter.Wait()

	var resumeParams *actorcritic.RecurrentParams
	var resumeEpoch int
	if p, epoch, metadata := loadResumableRecurrentStudent(interimDir, environmentID, rec.Generation); p != nil {
		resumeParams, resumeEpoch = p, epoch
		progress = metadata
		log.Printf("resuming recurrent student from interim checkpoint: epoch %d, generation %d, best return %.3f, total updates %d", epoch, rec.Generation, metadata.BestReturn, metadata.TotalUpdates)
	}

	// epochRolloutsDir persists each trajectory as it's collected within
	// the current, not-yet-finished epoch - a crash mid-epoch (the
	// common case for a long-running live-bot session: 64 trajectories
	// against a real Minecraft server takes real wall-clock time) would
	// otherwise lose every one already collected, not just whichever was
	// in flight. See epoch_rollouts.go for the save/load/cleanup
	// mechanics and docs/plans/21-buried-mining-success.md's resumption
	// discussion, 2026-11-02, for why this exists.
	epochRolloutsDir := filepath.Join(f.checkpointDir, "epoch-rollouts")
	startEpoch := 0
	if resumeParams != nil {
		startEpoch = resumeEpoch + 1
	}
	pruneStaleEpochRollouts(epochRolloutsDir, rec.Generation, startEpoch)
	resumeRollouts := loadEpochRollouts(epochRolloutsDir, rec.Generation, startEpoch, trainerSettings.RolloutSize)

	networkDead := false
	deadEpochs := 0

	// See run()'s own lastEpochEnd for what this feeds and why.
	var lastEpochEnd time.Time
	var roundDurationTotal, epochDurationTotal float64
	epochsCount := 0

	cfg := leapfrog.Config[*actorcritic.RecurrentParams]{
		Trainer:                 trainerSettings,
		EpochsPerGeneration:     f.epochsPerGeneration,
		EvalEpisodes:            f.evalEpisodes,
		EvalEpisodeLen:          f.evalEpisodeLen,
		WinZScore:               float32(f.winZScore),
		MinWinMargin:            float32(f.minWinMargin),
		StudentCandidates:       f.studentCandidates,
		EvalGreedy:              f.evalGreedy,
		ResumeStudent:           resumeParams,
		ResumeStudentStartEpoch: startEpoch,
		ResumeRollouts:          resumeRollouts,
		OnOptimizerRestoreFailed: func(err error) {
			log.Printf("  resuming optimizer state: %v; continuing with a fresh optimizer (resumed weights are unaffected)", err)
		},
		OnRolloutCollected: func(epoch, index int, rollout *ppo.RecurrentRollout) {
			if err := saveEpochRollout(epochRolloutsDir, rec.Generation, epoch, index, rollout); err != nil {
				log.Printf("  epoch %d: persisting rollout %d for crash recovery: %v", epoch, index, err)
			}
		},
		OnUpdateProgress:   func(epoch, completed, total int) { updatePhaseBossBarProgress(completed, total) },
		OnBeforeEvaluation: markEvaluationInProgress(pairedEvalTaskReseeder(evalTaskReseeders(connected))),
		OnEpoch: func(stats ppo.EpochStats, params *actorcritic.RecurrentParams) {
			madeEpochProgress = true
			// Snapshot, not the live pointer: params keeps mutating in
			// place as training continues past this epoch (see
			// leapfrog.Config.OnOptimizerRestoreFailed's doc comment), and
			// latestParams is what a shutdown's final save writes out -
			// without this it could silently save further, uncheckpointed
			// training beyond what progress/the optimizer state agree on.
			latestParams = params.Snapshot()
			// This epoch is done; its own partial-rollout cache (if any
			// trajectory ever got persisted for it) is now fully
			// subsumed by this epoch's own interim checkpoint below.
			clearEpochRollouts(epochRolloutsDir, rec.Generation, stats.Epoch)
			exporter.setRecurrentStudent(params, environmentID, progress, rec.Generation)
			progress.Epoch = stats.Epoch
			progress.TotalUpdates += stats.UpdateCount
			if stats.AverageReturn > progress.BestReturn {
				progress.BestReturn = stats.AverageReturn
			}
			metricBestReturnAllTime.Set(float64(progress.BestReturn))
			log.Printf("  epoch %d: average return %.3f, samples %d", stats.Epoch, stats.AverageReturn, stats.SampleCount)
			health := nethealth.Measure(params.Trunk)
			recordNetworkHealth(health)
			if health.Dead() {
				deadEpochs++
				log.Printf("  WARNING: policy network looks dead (%s active, logit std %.4f), %d of %d epochs before aborting", nethealth.FormatLayerActive(health.LayerActive), health.LogitStd, deadEpochs, deadEpochsBeforeAbort)
				if deadEpochs >= deadEpochsBeforeAbort && !networkDead {
					networkDead = true
					stop()
				}
			} else {
				deadEpochs = 0
			}
			metricCurrentEpoch.Set(float64(stats.Epoch))
			metricEpochAvgReturn.Set(float64(stats.AverageReturn))
			recordEpochDiagnostics(stats)
			metricEpochsTotal.Inc()
			metricEpochSamplesTotal.Add(float64(stats.SampleCount))
			metricGradientUpdatesTotal.Add(float64(stats.UpdateCount))
			thisEpochDuration := time.Since(lastEpochEnd).Seconds()
			metricEpochDurationSeconds.Observe(thisEpochDuration)
			// recordEpochTimingSplit must read epochCollectionDoneAt (this
			// just-finished epoch's own value) before resetEpochTiming
			// zeroes it for the next epoch - found live 2026-11-24
			// chasing why rsi_epoch_update_duration_seconds only ever
			// observed 0: these two calls were in the opposite order,
			// so the split always saw doneAt.IsZero() and fell back to
			// crediting the whole epoch to collection, every epoch.
			recordEpochTimingSplit(lastEpochEnd, thisEpochDuration)
			resetEpochTiming()
			epochDurationTotal += thisEpochDuration
			epochsCount++
			metricEpochDurationSecondsLifetimeTotal.Set(epochDurationTotal)
			if err := saveLifetimeMetricsState(interimDir, lifetimeMetricsState{
				RoundDurationSeconds: roundDurationTotal,
				EpochDurationSeconds: epochDurationTotal,
				Epochs:               epochsCount,
				TaskEpisodes:         snapshotTaskEpisodeCounts(),
				ChainTruncationStage: snapshotChainTruncationStageCounts(),
				TaskOutcomes:         snapshotTaskOutcomeCounts(),
			}); err != nil {
				log.Printf("  epoch %d: persisting recurrent lifetime-metrics state: %v", stats.Epoch, err)
			}
			lastEpochEnd = time.Now()
			if restartReq.take() {
				log.Printf("  restart requested; stopping after epoch %d", stats.Epoch)
				stop()
			}
		},
	}

	if resumeParams != nil {
		if state, ok := loadPersistedTrainingState(interimDir); ok && state.ParentGeneration == rec.Generation && state.Epoch == resumeEpoch && state.Optimizer != nil {
			cfg.ResumeOptimizerState = state.Optimizer
		}
	}
	rngSource := rand.NewPCG(uint64(time.Now().UnixNano()), 0)
	if state, ok := loadPersistedTrainingState(interimDir); ok && len(state.RNG) > 0 {
		if err := rngSource.UnmarshalBinary(state.RNG); err != nil {
			log.Printf("recurrent recovery: ignoring invalid RNG state: %v", err)
		}
	}
	rng := rand.New(rngSource)
	// Restore restart-visible round/evaluation/lifetime panels. These files
	// are optional, preserving compatibility with older recurrent runs.
	if state, ok := loadRoundEvalState(interimDir); ok {
		recordRoundEvaluation(leapfrog.Result[*actorcritic.RecurrentParams]{
			TeacherReward: state.TeacherReward,
			StudentReward: state.StudentReward,
			EvalEpisodes:  state.EvalEpisodes,
			TeacherStd:    state.TeacherStd,
			StudentStd:    state.StudentStd,
			MeanDiff:      state.MeanDiff,
			DiffStdErr:    state.DiffStdErr,
		})
	}
	startRound := 1
	wonCount, lostCount := 0, 0
	if state, ok := loadRoundCounterState(interimDir); ok {
		startRound = state.Round + 1
		wonCount, lostCount = state.Won, state.Lost
		metricRoundsTotal.WithLabelValues("won").Add(float64(wonCount))
		metricRoundsTotal.WithLabelValues("lost").Add(float64(lostCount))
	}
	if state, ok := loadLifetimeMetricsState(interimDir); ok {
		roundDurationTotal = state.RoundDurationSeconds
		epochDurationTotal = state.EpochDurationSeconds
		epochsCount = state.Epochs
		metricRoundDurationSecondsLifetimeTotal.Set(roundDurationTotal)
		metricEpochDurationSecondsLifetimeTotal.Set(epochDurationTotal)
		metricEpochsTotal.Add(float64(epochsCount))
		seedTaskEpisodeCounts(state.TaskEpisodes)
		seedChainTruncationStageCounts(state.ChainTruncationStage)
		seedTaskOutcomeCounts(state.TaskOutcomes)
	}

	// evalCheckpointsDir persists each evaluation episode as it
	// completes within the current round's not-yet-finished Teacher or
	// Student evaluation phase - the evaluation-phase counterpart to
	// epochRolloutsDir above. Found live 2026-11-19: evaluation has no
	// resume at all otherwise, so a round that keeps getting
	// interrupted mid-evaluation (a crash, a restart request) can never
	// make it past that phase even once training itself is long done -
	// see eval_checkpoints.go for the save/load/cleanup mechanics.
	evalCheckpointsDir := filepath.Join(f.checkpointDir, "eval-checkpoints")
	pruneStaleEvalCheckpoints(evalCheckpointsDir, startRound)
	cfg.ResumeTeacherScores = loadEvalEpisodes(evalCheckpointsDir, startRound, leapfrog.EvalTeacher, len(envs), f.evalEpisodes)
	cfg.ResumeStudentScores = loadEvalEpisodes(evalCheckpointsDir, startRound, leapfrog.EvalStudent, len(envs), f.evalEpisodes)
	// currentRound, not startRound, is what OnEvalEpisode's closure must
	// read: it's built once, outside the round loop below, but every
	// round after the first needs its own episodes saved under its own
	// round number, not the first round's. The loop keeps this in sync
	// (see "currentRound = round" there), the same way cfg.OnOptimizerState
	// above stays correct across rounds by closing over rec, not a
	// snapshot of rec.Generation.
	currentRound := startRound
	cfg.OnEvalEpisode = func(side leapfrog.EvalSide, envIndex, episodeIndex int, result leapfrog.EpisodeResult) {
		if err := saveEvalEpisode(evalCheckpointsDir, currentRound, side, envIndex, episodeIndex, result); err != nil {
			log.Printf("  round %d: persisting evaluation episode (env %d, episode %d): %v", currentRound, envIndex, episodeIndex, err)
		}
	}

	cfg.OnOptimizerState = func(stats ppo.EpochStats, params *actorcritic.RecurrentParams, optimizer actorcritic.AdamState) {
		optimizerCopy := optimizer
		latestOptimizerState = &optimizerCopy
		if f.checkpointInterval <= 0 || (stats.Epoch+1)%f.checkpointInterval != 0 {
			return
		}
		rngState, err := rngSource.MarshalBinary()
		if err != nil {
			log.Printf("  saving recurrent RNG state: %v", err)
			return
		}
		// Snapshotted here, synchronously, before handing off to
		// bgWriter - params itself is the trainer's own live pointer
		// (RecurrentTrainer.Params returns it directly, not a copy),
		// and the very next epoch mutates it in place the moment this
		// callback returns. optimizerCopy and rngState are already
		// independent copies (Adam.State's and MarshalBinary's own
		// contracts), and captureEnvironmentStates' per-call result
		// isn't shared with anything that mutates it later either - only
		// params needs this extra step. See backgroundCheckpointWriter's
		// own doc comment for why the write itself still happens off
		// this callback's own critical path despite this snapshot.
		bgWriter.Submit(recurrentCheckpointJob{
			interimDir:       interimDir,
			params:           params.Snapshot(),
			environmentID:    environmentID,
			epoch:            stats.Epoch,
			progress:         progress,
			parentGeneration: rec.Generation,
			optimizer:        optimizerCopy,
			rngState:         rngState,
			envStates:        captureEnvironmentStates(envs),
		})
	}

	// docs/plans/26 Phase 1 (Prioritized Level Replay): see run()'s own
	// identical setup for baseTaskWeights/lastOutcomeSnapshot/
	// lastOutcomeDelta's purpose.
	// docs/plans/26 Phase 2: lastStageSnapshot/lastStageDelta are
	// adjustChainSearchRadius's own per-round delta, the same technique
	// as lastOutcomeSnapshot/lastOutcomeDelta but over
	// chainTruncationStageCounts instead of taskOutcomeCounts -
	// taskOutcomeDelta's diff logic is generic enough to reuse as-is.
	var baseTaskWeights map[string]float64
	var lastOutcomeSnapshot, lastOutcomeDelta map[string]map[string]int
	var lastStageSnapshot, lastStageDelta map[string]map[string]int
	if curriculumPool != nil {
		baseTaskWeights = copyTaskWeights(curriculumPool.TaskWeights)
		lastOutcomeSnapshot = snapshotTaskOutcomeCounts()
		lastStageSnapshot = snapshotChainTruncationStageCounts()
	}

	rotLog := newRotatingProcessLog(f.logFile, f.logMaxSizeMB, f.logMaxBackups)
	for round := startRound; f.maxRounds == 0 || round <= f.maxRounds; round++ {
		if err := ctx.Err(); err != nil {
			log.Printf("stopping before round %d: %v", round, err)
			break
		}

		if curriculumPool != nil {
			curriculumPool.TaskWeights = plrChainWeights(baseTaskWeights, lastOutcomeDelta)
			setCurriculumTaskWeightMetrics(curriculumPool.TaskWeights)
			curriculumPool.ChainSearchRadius = adjustChainSearchRadius(curriculumPool.ChainSearchRadius, lastStageDelta["chain_mine"])
			metricCurriculumChainSearchRadius.Set(float64(curriculumPool.ChainSearchRadius))
		}

		if n, ok := envCountReq.take(); ok {
			newConnected, newEnvs, rcErr := reconcileEnvCount(ctx, stop, connected, envs, n,
				mcSettings, f.autoResetOrigin, f.sharedServer, f.sharedServerSeparationChunks,
				curriculumPool, f.packetLogDir(), f.episodeLimits(), episodeTask, agents, &sharedOriginBase, exitTracker)
			if rcErr != nil {
				log.Printf("recurrent round %d: scaling to %d parallel envs failed, continuing with %d: %v", round, n, len(connected), rcErr)
			} else {
				connected, envs = newConnected, newEnvs
				mobContainment.update(connected)
				cfg.OnBeforeEvaluation = markEvaluationInProgress(pairedEvalTaskReseeder(evalTaskReseeders(connected)))
				metricParallelEnvs.Set(float64(len(connected)))
				envConfirmer.scheduleConfirm(len(connected))
				log.Printf("recurrent round %d: scaled to %d parallel envs", round, len(connected))
			}
		}

		metricCurrentRound.Set(float64(round))
		metricCurrentEpoch.Set(-1)
		resetEpochTiming()
		currentRound = round

		if f.seedCandidatesFromArchive {
			cfg.CandidateSeeds = buildCandidateSeeds(f.checkpointDir, environmentID, teacherParams, f.studentCandidates, lineage.RecurrentCodec, rng)
		}
		start := roundStart(interimDir, round)
		lastEpochEnd = time.Now()
		result, err := leapfrog.Round(ctx, envs, teacherParams, cfg, leapfrog.RecurrentSeams, rng)
		setEvaluationInProgress(false)
		cfg.ResumeStudent = nil
		cfg.ResumeOptimizerState = nil
		cfg.ResumeStudentStartEpoch = 0
		cfg.ResumeTeacherScores = nil
		cfg.ResumeStudentScores = nil
		if curriculumPool != nil {
			newSnapshot := snapshotTaskOutcomeCounts()
			lastOutcomeDelta = taskOutcomeDelta(lastOutcomeSnapshot, newSnapshot)
			lastOutcomeSnapshot = newSnapshot
			newStageSnapshot := snapshotChainTruncationStageCounts()
			lastStageDelta = taskOutcomeDelta(lastStageSnapshot, newStageSnapshot)
			lastStageSnapshot = newStageSnapshot
		}
		if err != nil {
			if ctx.Err() != nil {
				log.Printf("round %d interrupted: %v", round, err)
				break
			}
			return fmt.Errorf("round %d: %w", round, err)
		}
		elapsed := time.Since(start).Round(time.Second)
		metricRoundDurationSeconds.Observe(elapsed.Seconds())
		roundDurationTotal += elapsed.Seconds()
		metricRoundDurationSecondsLifetimeTotal.Set(roundDurationTotal)
		recordRoundEvaluation(result)
		// The round completed (training and both evaluation phases) -
		// its own eval-checkpoint cache is now fully subsumed by this
		// win/loss decision, so clear it before the next round's own
		// cache starts accumulating under a new round number.
		clearEvalCheckpoints(evalCheckpointsDir, round)
		if err := saveRoundEvalState(interimDir, result); err != nil {
			log.Printf("recurrent round %d: persisting round-eval state: %v", round, err)
		}
		if err := saveLifetimeMetricsState(interimDir, lifetimeMetricsState{
			RoundDurationSeconds: roundDurationTotal,
			EpochDurationSeconds: epochDurationTotal,
			Epochs:               epochsCount,
			TaskEpisodes:         snapshotTaskEpisodeCounts(),
			ChainTruncationStage: snapshotChainTruncationStageCounts(),
			TaskOutcomes:         snapshotTaskOutcomeCounts(),
		}); err != nil {
			log.Printf("recurrent round %d: persisting lifetime-metrics state: %v", round, err)
		}

		if result.StudentWon {
			rec = lineage.Record{
				Generation:           rec.Generation + 1,
				ParentGeneration:     rec.Generation,
				Provenance:           lineage.ProvenanceLeapfrog,
				SeededFromGeneration: -1,
				CreatedAt:            time.Now(),
				EnvironmentID:        environmentID,
				Metadata:             progress,
				Recurrent:            true,
			}
			if err := saveRecurrentGeneration(f.checkpointDir, result.StudentParams, rec, f.onnxExportEachGeneration); err != nil {
				return fmt.Errorf("round %d: saving generation %d: %w", round, rec.Generation, err)
			}
			teacherParams = result.StudentParams
			latestParams = teacherParams
			exporter.setRecurrentTeacher(teacherParams, rec)
			metricRoundsTotal.WithLabelValues("won").Inc()
			metricGeneration.Set(float64(rec.Generation))
			wonCount++
		} else {
			metricRoundsTotal.WithLabelValues("lost").Inc()
			lostCount++
		}
		if err := saveRoundCounterState(interimDir, roundCounterState{Round: round, Won: wonCount, Lost: lostCount}); err != nil {
			log.Printf("recurrent round %d: persisting round-counter state: %v", round, err)
		}

		// The round is over, so its recovery checkpoints describe a student
		// that is now either the new teacher (saved above) or discarded. Left
		// in place, a restart early in the next round would resume - or
		// re-save as "final" - that finished student under the same parent
		// generation (a lost round keeps it), wrongly starting the next round
		// from it, already past its epoch budget. Done here, before the
		// archive calls below, deliberately: those aren't this round's own
		// outcome, and a panic or error inside them (found live 2026-11-19 -
		// archiveStudentIfBetter crashed on a nil params) must not be able to
		// skip this cleanup and orphan a stale checkpoint for the next round
		// to wrongly inherit.
		clearInterimCheckpoints(interimDir)
		madeEpochProgress = false

		log.Printf("round %d (%s): teacher=%.3f student=%.3f studentWon=%v generation=%d (n=%d/side, std teacher=%.2f student=%.2f, paired diff=%+.3f ± %.3f)",
			round, elapsed, result.TeacherReward, result.StudentReward, result.StudentWon, rec.Generation,
			result.EvalEpisodes, result.TeacherStd, result.StudentStd, result.MeanDiff, result.DiffStdErr)
		rotLog.maybeRotate(round, roundLogSummary(round, elapsed, result.TeacherReward, result.StudentReward, result.StudentWon,
			rec.Generation, result.EvalEpisodes, result.TeacherStd, result.StudentStd, result.MeanDiff, result.DiffStdErr, wonCount, lostCount))
		// docs/plans/26 Phase 4/4b (MAP-Elites archive): archiveStudentIfBetter
		// is a strictly additive observation, independent of curriculumPool
		// (see its own doc comment for why a wrong promotion there is
		// low-stakes). exploreArchive runs after this round's own win/loss
		// decision above, so its cross-check always compares against the
		// freshest known-good teacherParams - if it reports a promotion,
		// that's a legitimately-earned win against the CURRENT teacher
		// under the same z-gate Round itself uses, so it's handled exactly
		// like a normal round's own win (generation/teacherParams/exporter/
		// metricGeneration), except wonCount/lostCount/metricRoundsTotal/
		// saveRoundCounterState are deliberately left untouched - those
		// track *this round's own* training outcome specifically, and an
		// extra promotion from a side activity must not make
		// wonCount+lostCount exceed the actual number of rounds run. The
		// displaced teacher is archived too (per docs/plans/26 Phase 4b's
		// own requirement) so it isn't lost - it keeps its own chance to
		// win its way back later via the same cross-check.
		archiveStudentIfBetter(f.checkpointDir, result.StudentParams, snapshotTaskOutcomeCounts(), environmentID, rec.Generation, result.StudentReward, lineage.RecurrentCodec)
		if f.archiveExploreEveryRounds > 0 && round%f.archiveExploreEveryRounds == 0 {
			if promoted, newTeacher, promotedReward, displacedReward := exploreArchive(ctx, envs, cfg, leapfrog.RecurrentSeams, rng, f.checkpointDir, environmentID, lineage.RecurrentCodec, rec.Generation, teacherParams); promoted {
				displacedTeacher := teacherParams
				displacedGeneration := rec.Generation
				rec = lineage.Record{
					Generation:           rec.Generation + 1,
					ParentGeneration:     rec.Generation,
					Provenance:           lineage.ProvenanceLeapfrog,
					SeededFromGeneration: -1,
					CreatedAt:            time.Now(),
					EnvironmentID:        environmentID,
					Metadata:             checkpoint.Metadata{BestReturn: promotedReward},
					Recurrent:            true,
				}
				if err := saveRecurrentGeneration(f.checkpointDir, newTeacher, rec, f.onnxExportEachGeneration); err != nil {
					return fmt.Errorf("round %d: saving generation %d (archive cross-check promotion): %w", round, rec.Generation, err)
				}
				teacherParams = newTeacher
				latestParams = teacherParams
				exporter.setRecurrentTeacher(teacherParams, rec)
				metricGeneration.Set(float64(rec.Generation))
				metricArchiveCrossCheckPromotionsTotal.Inc()
				log.Printf("round %d: archive cross-check promoted generation %d (reward %.3f, displacing generation %d which scored %.3f)",
					round, rec.Generation, promotedReward, displacedGeneration, displacedReward)
				archiveStudentIfBetter(f.checkpointDir, displacedTeacher, snapshotTaskOutcomeCounts(), environmentID, displacedGeneration, displacedReward, lineage.RecurrentCodec)
			}
		}

		// Proactively retire and reconnect every bot's connection now that
		// the round is fully done - see reconnectingEnvironment.cycleConnection's
		// own doc comment for why (reclaiming per-connection memory that
		// accumulates over a long-lived session) and why it's safe (a full
		// relogin re-derives world state from the server, nothing is
		// selectively "forgotten"). Skipped when a restart is already
		// pending: the next OnEpoch firing is about to tear this whole
		// process down anyway (restartReq.take(), elsewhere), which resets
		// everything a cycle would and more - cycling every bot right
		// before that would just be wasted reconnect churn. requested()
		// deliberately doesn't consume the flag; only take() may do that,
		// or the pending restart itself would never fire.
		if !restartReq.requested() {
			for i, env := range envs {
				re, ok := env.(*reconnectingEnvironment)
				if !ok {
					continue
				}
				if ctx.Err() != nil {
					break
				}
				if err := re.cycleConnection(ctx); err != nil {
					log.Printf("round %d: proactive connection cycle failed for one bot, continuing: %v", round, err)
				}
				if i < len(envs)-1 {
					timer := time.NewTimer(roundBoundaryCycleStagger)
					select {
					case <-ctx.Done():
						timer.Stop()
					case <-timer.C:
					}
				}
			}
		}
	}
	// Drained here, explicitly and synchronously, before either return
	// below: no more Submits happen once the round loop above has exited,
	// so this is the one point that can safely guarantee the final save
	// following it never races a still-in-flight background one. The
	// deferred Wait (see bgWriter's own declaration) is a no-op by the
	// time this function actually returns, since this call already
	// drained everything - it only matters for an early return elsewhere
	// in this function, before the round loop ever exits normally.
	bgWriter.Wait()
	if networkDead {
		return errNetworkDead
	}
	if !madeEpochProgress {
		log.Printf("no recurrent epoch completed this process's lifetime; leaving existing recovery checkpoint in %s untouched", interimDir)
	} else if err := saveFinalRecurrentCheckpoint(interimDir, latestParams, environmentID, progress, rec.Generation); err != nil {
		return fmt.Errorf("saving final recurrent recovery checkpoint: %w", err)
	} else {
		log.Printf("saved final recurrent recovery checkpoint: %s", filepath.Join(interimDir, "final-recurrent.json"))
		if latestOptimizerState != nil {
			if rngState, err := rngSource.MarshalBinary(); err == nil {
				_ = savePersistedTrainingState(interimDir, persistedTrainingState{SchemaVersion: 1, ParentGeneration: rec.Generation, Epoch: progress.Epoch, Optimizer: latestOptimizerState, RNG: rngState, Environments: captureEnvironmentStates(envs)})
			}
		}
	}
	return nil
}

// saveInterimCheckpoint saves params to dir as a plain cRL-go checkpoint
// (pkg/checkpoint.Save/actorcritic.SaveFile), not a lineage.Save call —
// per docs/plans/04's own "Checkpoint interval" section, an interim
// checkpoint mid-Student-training isn't a lineage generation (it never
// beat the Teacher; it's not Student's final result for this round
// either), so it doesn't belong in pkg/lineage's generation sequence.
// This is a recovery aid, not yet wired into an automatic resume path:
// if this process is killed mid-round, restarting resumes from the last
// saved *generation* (loadOrInitTeacher), not from this interim epoch —
// see docs/plans/04's own note that a full mid-round resume capability is
// a further refinement, not required here.
// saveInterimCheckpoint saves params' Policy and Value branches as two
// sibling files (interim-policy-epoch-<N>.json / interim-value-epoch-
// <N>.json) - see lineage.PlainCodec's own doc comment for why
// ActorCriticParams needs two files where a single combined
// *actorcritic.Params needed one, as of cRL-go v0.18.0.
func saveInterimCheckpoint(dir string, params *ppo.ActorCriticParams, environmentID string, epoch int, metadata checkpoint.Metadata, parentGeneration int) error {
	if err := saveResumeState(dir, parentGeneration); err != nil {
		return fmt.Errorf("saving resume state: %w", err)
	}
	if err := checkpoint.Save(dir, "interim-policy", epoch, func(path string) error {
		return saveParamsAtomically(path, params.Policy, environmentID, metadata)
	}); err != nil {
		return err
	}
	return checkpoint.Save(dir, "interim-value", epoch, func(path string) error {
		return saveParamsAtomically(path, params.Value, environmentID, metadata)
	})
}

func saveInterimRecurrentCheckpoint(dir string, params *actorcritic.RecurrentParams, environmentID string, epoch int, metadata checkpoint.Metadata, parentGeneration int) error {
	if err := saveResumeState(dir, parentGeneration); err != nil {
		return fmt.Errorf("saving resume state: %w", err)
	}
	return checkpoint.Save(dir, "interim-recurrent", epoch, func(path string) error {
		return params.SaveFile(path, environmentID, metadata)
	})
}

func saveFinalRecurrentCheckpoint(dir string, params *actorcritic.RecurrentParams, environmentID string, metadata checkpoint.Metadata, parentGeneration int) error {
	if params == nil {
		return fmt.Errorf("recurrent params are nil")
	}
	if err := saveResumeState(dir, parentGeneration); err != nil {
		return fmt.Errorf("saving resume state: %w", err)
	}
	return saveParamsAtomicallyRecurrent(filepath.Join(dir, "final-recurrent.json"), params, environmentID, metadata)
}

func saveParamsAtomicallyRecurrent(path string, params *actorcritic.RecurrentParams, environmentID string, metadata checkpoint.Metadata) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if err := params.Save(tmp, environmentID, metadata); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpPath, path)
}

// saveFinalCheckpoint saves params' Policy and Value branches as two
// sibling files (final.policy.json / final.value.json) - see
// saveInterimCheckpoint's own doc comment for why.
func saveFinalCheckpoint(dir string, params *ppo.ActorCriticParams, environmentID string, metadata checkpoint.Metadata, parentGeneration int) error {
	if params == nil {
		return fmt.Errorf("params are nil")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	if err := saveResumeState(dir, parentGeneration); err != nil {
		return fmt.Errorf("saving resume state: %w", err)
	}
	if err := saveParamsAtomically(filepath.Join(dir, "final.policy.json"), params.Policy, environmentID, metadata); err != nil {
		return err
	}
	return saveParamsAtomically(filepath.Join(dir, "final.value.json"), params.Value, environmentID, metadata)
}

// clearInterimCheckpoints removes a finished round's recovery files
// (interim-epoch-*.json, final.json and the resume-state sidecar) from dir.
// Best effort: a failure only means a stale checkpoint survives, which the
// caller logs but can't do more about.
func clearInterimCheckpoints(dir string) {
	var paths []string
	for _, pattern := range []string{"interim-policy-epoch-*.json", "interim-value-epoch-*.json", "interim-recurrent-epoch-*.json"} {
		if matches, err := filepath.Glob(filepath.Join(dir, pattern)); err == nil {
			paths = append(paths, matches...)
		}
	}
	paths = append(paths, filepath.Join(dir, "final.policy.json"), filepath.Join(dir, "final.value.json"), filepath.Join(dir, "final-recurrent.json"), filepath.Join(dir, resumeStateFileName), filepath.Join(dir, "training-state.json"))
	for _, path := range paths {
		if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
			log.Printf("clearing finished round's recovery checkpoint %s: %v", path, err)
		}
	}
}

// resumeStateFileName holds a small sidecar JSON — not one of cRL-go's
// own checkpoint.Metadata-tagged files — recording which teacher
// generation the interim-epoch-*.json/final.json checkpoints
// alongside it in the same directory were trained against. Owned
// entirely by this command (no cRL-go/mc-agent change needed): a
// resumable interim checkpoint is only meaningful together with the
// exact teacher it was cloned from, and loadResumableStudent uses this
// to refuse resuming a checkpoint left over from a since-superseded
// round (e.g. a stale interim save from a round whose Student went on
// to win and become a new generation in a later process — resuming
// that Student's mid-round weights as if they were still training
// against the old teacher would be training toward a already-obsolete
// comparison).
const resumeStateFileName = "resume-state.json"

type resumeState struct {
	ParentGeneration int `json:"parent_generation"`
}

func saveResumeState(dir string, parentGeneration int) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	data, err := json.Marshal(resumeState{ParentGeneration: parentGeneration})
	if err != nil {
		return err
	}
	path := filepath.Join(dir, resumeStateFileName)
	tmp, err := os.CreateTemp(dir, resumeStateFileName+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpPath, path)
}

func loadResumeState(dir string) (resumeState, error) {
	data, err := os.ReadFile(filepath.Join(dir, resumeStateFileName))
	if err != nil {
		return resumeState{}, err
	}
	var state resumeState
	if err := json.Unmarshal(data, &state); err != nil {
		return resumeState{}, err
	}
	return state, nil
}

// loadResumableStudent looks for a resumable interim/final checkpoint
// in interimDir left over from an earlier, interrupted attempt at the
// same round this process is about to start — i.e. one whose recorded
// resumeState.ParentGeneration matches parentGeneration (see that
// type's own doc comment for why this check is required, not
// optional). Returns (nil, -1, checkpoint.Metadata{}) — a silent
// "nothing usable to resume, start this round fresh from a clone of
// the teacher" — for every case that isn't a confirmed match: no
// resume-state sidecar yet (a brand new checkpoint directory, or one
// from before this feature existed), a parent-generation mismatch, no
// interim/final checkpoint files at all, or an environmentID mismatch
// (a changed observation/action shape).
//
// Picks whichever of saveInterimCheckpoint's periodic
// interim-epoch-*.json files or saveFinalCheckpoint's fixed-name
// final.json has the newest file modification time — deliberately NOT
// the highest recorded Metadata.Epoch (checkpoint.Resume/Latest's own
// convention, and this function's own first version): epoch numbers
// reset to 0 on every fresh (non-resumed) round, so across many
// restarts of a process that's spent a long time on one still-unwon
// generation (this run's own history: generation 7 for over a day
// across ten+ separate launches), a *much older* attempt's
// higher-epoch leftover file can still be sitting in the same
// directory, satisfy the exact same parent-generation check, and look
// numerically "more advanced" than the file that actually matters -
// the most recently saved one. Found live: this resumed a real
// training run from a 24-hour-old, pre-every-tonight's-fix
// interim-epoch-000000049.json (parent generation 7, same as every
// other launch that day) instead of the previous night's much more
// relevant, much lower-numbered final.json. File mtime has no such
// ambiguity - it's always "when was this actually written," regardless
// of what epoch number happens to be embedded in the filename or
// Metadata.
// loadResumableStudent's on-disk format matches saveInterimCheckpoint/
// saveFinalCheckpoint: policy and value are two sibling files, scanned
// for by the policy file's name (final.policy.json or
// interim-policy-epoch-*.json) - the value sibling's name is derived
// from whichever policy name wins via strings.Replace("policy",
// "value", 1), which is exact and unambiguous for both: the substring
// "policy" appears exactly once in either name, at the same place
// "value" appears in its own sibling (see saveInterimCheckpoint/
// saveFinalCheckpoint's own naming).
func loadResumableStudent(interimDir, environmentID string, parentGeneration int) (*ppo.ActorCriticParams, int, checkpoint.Metadata) {
	state, err := loadResumeState(interimDir)
	if err != nil || state.ParentGeneration != parentGeneration {
		return nil, -1, checkpoint.Metadata{}
	}

	entries, err := os.ReadDir(interimDir)
	if err != nil {
		return nil, -1, checkpoint.Metadata{}
	}

	var newestName string
	var newestModTime time.Time
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || (name != "final.policy.json" && !strings.HasPrefix(name, "interim-policy-epoch-")) {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		if newestName == "" || info.ModTime().After(newestModTime) {
			newestName, newestModTime = name, info.ModTime()
		}
	}
	if newestName == "" {
		return nil, -1, checkpoint.Metadata{}
	}

	// LoadFileExpanding, not LoadFile: an interim/final checkpoint saved
	// for a smaller mc-agent observation/action shape is zero-padded up
	// to the current one instead of refusing to resume (see
	// lineage.PlainCodec's own doc comment on the same choice for
	// generation checkpoints - this path is the interim-checkpoint
	// sibling of that one, not covered by pkg/lineage at all).
	policy, metadata, err := actorcritic.LoadFileExpanding(filepath.Join(interimDir, newestName), environmentID)
	if err != nil {
		return nil, -1, checkpoint.Metadata{}
	}
	value, _, err := actorcritic.LoadFileExpanding(filepath.Join(interimDir, strings.Replace(newestName, "policy", "value", 1)), environmentID)
	if err != nil {
		return nil, -1, checkpoint.Metadata{}
	}
	params := &ppo.ActorCriticParams{Policy: policy, Value: value}
	return params, metadata.Epoch, metadata
}

func loadResumableRecurrentStudent(interimDir, environmentID string, parentGeneration int) (*actorcritic.RecurrentParams, int, checkpoint.Metadata) {
	state, err := loadResumeState(interimDir)
	if err != nil || state.ParentGeneration != parentGeneration {
		return nil, -1, checkpoint.Metadata{}
	}
	entries, err := os.ReadDir(interimDir)
	if err != nil {
		return nil, -1, checkpoint.Metadata{}
	}
	var newestName string
	var newestModTime time.Time
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || (!strings.HasPrefix(name, "interim-recurrent-epoch-") && name != "final-recurrent.json") {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		if newestName == "" || info.ModTime().After(newestModTime) {
			newestName, newestModTime = name, info.ModTime()
		}
	}
	if newestName == "" {
		return nil, -1, checkpoint.Metadata{}
	}
	// RecurrentLoadFileExpanding, not RecurrentLoadFile - see the plain
	// loadResumableStudent's own comment above for why.
	params, metadata, err := actorcritic.RecurrentLoadFileExpanding(filepath.Join(interimDir, newestName), environmentID)
	if err != nil {
		return nil, -1, checkpoint.Metadata{}
	}
	return params, metadata.Epoch, metadata
}

func saveParamsAtomically(path string, params *actorcritic.Params, environmentID string, metadata checkpoint.Metadata) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	defer os.Remove(tmpPath)
	if err := actorcritic.SaveFile(tmpPath, params, environmentID, metadata); err != nil {
		return err
	}
	return os.Rename(tmpPath, path)
}

func taskName(settings mcconfig.EnvSettings) string {
	switch {
	case settings.MineTargetBlock != "":
		return "mine"
	case settings.CraftTargetItem != "":
		return "craft"
	default:
		return "goto"
	}
}

// goalForSettings is rlenvadapter.Task.GoalDescription's counterpart for
// a run with no curriculum (-curriculum-config unset): the same episode
// goal every episode, straight from -mc-agent-config's static env.*
// settings, which (unlike a curriculum.Pool-driven run) has no far/chain
// variants to begin with — just mine, craft, or goto — so there is no
// switch here worth consolidating further.
func goalForSettings(settings mcconfig.EnvSettings) string {
	switch {
	case settings.MineTargetBlock != "":
		return "mine " + strings.TrimPrefix(settings.MineTargetBlock, "minecraft:")
	case settings.CraftTargetItem != "":
		return "craft " + strings.TrimPrefix(settings.CraftTargetItem, "minecraft:")
	default:
		return fmt.Sprintf("goto (%+.0f, %+.0f, %+.0f) from spawn", settings.TargetOffset[0], settings.TargetOffset[1], settings.TargetOffset[2])
	}
}

// targetOffsetForSettings is instrumentedEnvironment.targetOffsetForEpisode's
// counterpart for a static (no-curriculum) run: only the goto case has a
// predetermined location to report (see targetOffsetForEpisode's own doc
// comment on ok's meaning) — mine/craft here, like their curriculum-driven
// equivalents, search from wherever the bot already is.
func targetOffsetForSettings(settings mcconfig.EnvSettings) (offset [3]float64, ok bool) {
	switch {
	case settings.MineTargetBlock != "", settings.CraftTargetItem != "":
		return [3]float64{}, false
	default:
		return settings.TargetOffset, true
	}
}

// craftEconomyItems are the items behind every craft_target_item/
// chain_goal_item this run's curriculum can pose (see curriculum.json):
// minecraft:oak_log -> oak_planks -> stick/crafting_table/chest/bowl, with
// coal feeding torch. Logged as a group (not just the episode's own single
// target) because a bot's craft economy is shared across every
// craft-involving episode it draws, in curriculum-selection order, not
// scoped per task - a "stick" episode's leftover surplus is exactly what a
// later unrelated "chain_table" episode on the same bot depends on finding
// already in inventory, and a shortfall shows up as 0 across the board,
// not just on whichever item happened to be asked for.
var craftEconomyItems = []string{
	"minecraft:oak_log",
	"minecraft:oak_planks",
	"minecraft:stick",
	"minecraft:coal",
	"minecraft:crafting_table",
}

// logCraftEconomyInventory makes the "does this bot actually have what it
// needs" question answerable from train.log directly, instead of having to
// infer it after the fact from actions_total/episode_length_steps patterns
// (see the 2026-10-06 generation-1 round-1 collapse: craft-dependent tasks
// truncated at ~100% for ~20 epochs with zero step errors, and the only way
// to confirm "ran out of held ingredients, not an infra failure" was to
// reconstruct it indirectly from rsi_actions_total's wait/craft split and
// rsi_step_errors_total staying at zero - there was no direct record of
// what the bot was actually holding at the time).
//
// Called once per episode, only when the drawn task actually needs craft
// materials (plain craft/craft_far, or any chain stage - chain_gather's own
// "mine a tree" step feeds every later stage's inventory, so it counts
// too), right after TaskSelector draws it and before Reset acts on it.
// liveAgent.InventoryCount/Craftable read already-tracked client-side
// state synchronously - no RCON round-trip, safe to call from here.
func logCraftEconomyInventory(envName string, liveAgent rlenv.LiveAgent, selectedTask string, override rlenv.TaskOverride) {
	if override.CraftTargetItem == "" && override.ChainStage == 0 {
		return
	}
	counts := make([]string, len(craftEconomyItems))
	for i, item := range craftEconomyItems {
		counts[i] = fmt.Sprintf("%s=%d", item, liveAgent.InventoryCount(item))
	}
	readyNote := ""
	if override.CraftTargetItem != "" {
		readyNote = fmt.Sprintf(" craftReady(%s)=%v", override.CraftTargetItem, liveAgent.Craftable(override.CraftTargetItem))
	}
	log.Printf("[%s] episode task=%s craft economy: %s%s", envName, selectedTask, strings.Join(counts, " "), readyNote)
}

// craftIngredientSeeder is rlenv.Config.Seeder's implementation for
// curriculum-driven runs — without it (the state this run was in through
// 2026-10-06, see logCraftEconomyInventory's own doc comment), nothing
// ever gives a bot the ingredients a plain craft/craft_far episode's
// target item needs, or a chain episode's tree/table: every one of those
// task types is left depending entirely on whatever the bot happens to
// already be holding from earlier, unrelated episodes, with no
// guaranteed source. That's not merely "sometimes fails" — it's
// structurally unlearnable the moment the bot's held materials run out,
// however briefly, until it happens to pick more up.
//
// Setting Config.Seeder to this also activates environment.go's own
// seedFarTargets/seedChain path for every "go there, then X" and chain
// episode (gated on Config.Seeder != nil, not on this function doing
// anything itself for those - see Reset's own seeding block): a
// craft_far/mine_far/chain_* episode arrives here with
// cfg.CraftTargetItem/MineTargetBlock already blanked out by Reset
// (seedAtGoal's own convention, so this function doesn't double-seed
// beside the bot AND at the goal), so this only ever actually acts for a
// plain (non-far, non-chain) craft task.
//
// ClearInventory first, rather than giving on top of whatever's already
// held: agent.SeedCraftIngredients' own doc comment documents a real
// incident (testing/rl_train_test.go) where an uncleared give-every-
// episode policy filled all 36 inventory slots with accumulated surplus
// after ~200-230 successful craft episodes, after which every further
// craft failed its own inventory-increase confirmation indefinitely -
// clearing first keeps every plain craft episode self-contained instead
// of accumulating state across hundreds of them.
func craftIngredientSeeder(ctx context.Context, seedAgent rlenv.SeedAgent, cfg rlenv.Config) error {
	// Plain mine tasks also arrive here with their target configured. Delegate
	// only the mine portion to the standard seeder; craft seeding remains below
	// so its clear-before-seed policy is not duplicated. DefaultEpisodeSeeder
	// still honors MineTargetBuried, so buried targets do not get a visible
	// replacement beside the bot.
	if cfg.MineTargetBlock != "" {
		mineCfg := rlenv.Config{
			MineTargetBlock:              cfg.MineTargetBlock,
			MineSearchRadius:             cfg.MineSearchRadius,
			MineRequiredTool:             cfg.MineRequiredTool,
			MineRequiredToolEnchantments: cfg.MineRequiredToolEnchantments,
			MineTargetBuried:             cfg.MineTargetBuried,
		}
		if err := rlenv.DefaultEpisodeSeeder(ctx, seedAgent, mineCfg); err != nil {
			return err
		}
	}
	if cfg.CraftTargetItem == "" {
		return nil
	}
	if clearer, ok := seedAgent.(interface {
		ClearInventory(ctx context.Context) error
	}); ok {
		if err := clearer.ClearInventory(ctx); err != nil {
			return fmt.Errorf("clearing inventory before seeding craft ingredients: %w", err)
		}
	}
	return seedAgent.SeedCraftIngredients(ctx, cfg.CraftTargetItem)
}

// connectAgent establishes one live bot session from settings — auth
// resolution, version auto-detect, RCON dial, replay-recording wiring,
// agent.New/Init/Start — mirroring mc-agent's own cmd/rl-train/main.go
// connectAgent (not reusable directly: unexported, in mc-agent's own
// `main` package). Trimmed of packet-log-file rotation and skin
// fetching, neither of which this training entrypoint needs to function,
// to avoid pulling their extra dependencies (lumberjack, an HTTP skin
// cache) into this repo for a debugging convenience — add them back here
// if a real training run turns out to need packet-level debugging. If
// mc-agent's own connectAgent shape changes meaningfully, re-sync this
// copy against it.
// connectedEnvironment pairs one live rl.Environment with the
// models.Agent backing it, so run's shutdown path can Close every agent
// it opened regardless of how many -parallel-envs were requested.
type connectedEnvironment struct {
	agent models.Agent
	// username is this bot's connection name (settings.Connection.Name),
	// kept alongside agent purely for agentRegistry's dashboard identity —
	// nothing about training itself needs it off of settings.
	username string
	env      rl.Environment
	// rconAddress/rconPassword/version identify this bot's own server,
	// kept alongside agent purely for mobContainmentSweep
	// (mob_containment.go) to group connected bots by server and dial
	// RCON against the right one - nothing about ordinary training
	// itself needs these off of settings.
	rconAddress  string
	rconPassword string
	version      testenv.MinecraftVersion
	// mobContainmentZones is this bot's own source of legitimate-mob
	// zones for mobContainmentSweep - see that type's own doc comment.
	// nil when curriculum task selection is off and this episode's
	// static Config never sets a mob-type override either.
	mobContainmentZones mobContainmentZoneSource
	// mobContainmentAgentBox is the agentBox mobContainmentZones reads
	// this bot's live position through (mob_containment.go), rather than
	// closing over a models.Agent value directly. Both
	// newReconnectingEnvironment call sites (run, reconcileEnvCount) call
	// box.set on every successful in-place reconnect, alongside the
	// existing agents.replaceAgent dashboard update - so this box, and
	// therefore mobContainmentZones, always reflects whichever agent is
	// actually live right now, reconnects included. nil exactly when
	// mobContainmentZones is nil.
	mobContainmentAgentBox *agentBox
	taskForEpisode         func() string
	// goalForEpisode is taskForEpisode's own counterpart for the
	// dashboard's Goal stat — see instrumentedEnvironment.goalForEpisode's
	// own doc comment.
	goalForEpisode func() string
	// targetOffsetForEpisode is taskForEpisode's own counterpart for the
	// dashboard's Target marker — see
	// instrumentedEnvironment.targetOffsetForEpisode's own doc comment.
	targetOffsetForEpisode func() (offset [3]float64, ok bool)
	// reseedEvalTasks, when curriculum task selection is active, reseeds
	// this environment's curriculum task rng in place (via
	// *rand.PCG.Seed, not swapping in a new source — the TaskSelector
	// closure captured a fixed *rand.Rand pointer, so reseeding the PCG
	// it wraps is what actually changes what the *next* Reset draws).
	// nil when curriculum task selection is off. Only connected[0]'s is
	// ever used, matching leapfrog.Round's own "evaluation only ever
	// touches envs[0]" — see run's leapfrog.Config.OnBeforeEvaluation
	// wiring for why this exists: pinning Teacher's and Student's eval
	// episodes to the identical task sequence each round.
	reseedEvalTasks func(seed1, seed2 uint64)
	// setEvaluationPlan switches this environment's TaskSelector to consume
	// one immutable competition plan in order. nil when curriculum selection is
	// disabled; normal rsi-train behavior remains RNG-driven.
	setEvaluationPlan func(*competitioncfg.EvaluationPlan)
	// stopWatch is closed right before this environment's agent is closed
	// intentionally (reconcileEnvCount's scale-down path), telling its
	// watchForUnexpectedExit goroutine this wasn't an unexpected exit, so
	// it must return without stopping the whole run. Always non-nil.
	stopWatch chan struct{}
	// reconnect rebuilds this environment's bot and RL wrapper after a
	// recoverable connection loss. Used by both competition
	// (liveCompetitionSession.reconnectIfNeeded) and normal training
	// (reconnectingEnvironment, cmd/rsi-train/reconnecting_env.go) - each
	// wraps a different unit of recovery (a whole per-competitor session
	// vs. just this one env's Step/Reset), but both reconnect in place
	// rather than stopping anything over one bot's dead connection.
	reconnect func(context.Context) (connectedEnvironment, error)
	// updateDashboardAgent swaps the live agent behind the stable dashboard
	// identity after reconnecting.
	updateDashboardAgent func(models.Agent)
}

// packetLogDir is the directory the per-bot packet logs go in, or "" when
// -packet-logs is off. They were once always written and reached tens of GB
// per run, so they are opt-in.
func (f flags) packetLogDir() string {
	if !f.packetLogs {
		return ""
	}
	return f.checkpointDir
}

// connectEnvironments builds n live bot sessions and their
// rlenv.Environments from one base mc-agent config (see
// docs/plans/08-parallel-environments-and-scaling.md). n == 1 with
// sharedServer == false behaves exactly like the single-environment
// path this command had before -parallel-envs existed:
// parallelenv.DeriveSettings and connectAgent's own instanceSuffix are
// both no-ops in that case.
//
// n > 1 without sharedServer derives n distinct connection
// addresses/RCON/bot usernames via parallelenv.DeriveSettings (one
// server per bot). n > 1 with sharedServer instead derives only
// distinct bot usernames via parallelenv.DeriveSharedServerSettings —
// every bot connects to the exact same already-running server — and
// gives each bot its own working area via applySharedServerWorkingArea,
// after first applying sharedServerGamerules once (RCON is mandatory in
// that mode). Either mode also gets a distinct StopFilePath/ReplayOutput
// suffix per instance via connectAgent, avoiding mc-agent's documented
// same-process default-path collision without any mc-agent change (see
// connectAgent's own doc comment).
//
// On a mid-loop failure, every already-connected agent is closed before
// the error is returned, so a partial connect never leaks live bot
// sessions.
func connectEnvironments(ctx context.Context, base mcconfig.Settings, n int, autoResetOrigin, sharedServer bool, separationChunks int, curriculumPool *curriculum.Pool, trainingDataDir string, limits episodeLimits, seedConfig templateSeedConfig) ([]connectedEnvironment, [3]float64, error) {
	if sharedServer {
		if base.RCON.Address == "" {
			return nil, [3]float64{}, fmt.Errorf("rsi-train: -shared-server requires RCON to be configured in -mc-agent-config")
		}
	}
	// Pre-bot RCON setup needs the same version as the bot connections.
	// Resolve it once here when configuration did not provide it.
	version := testenv.MinecraftVersion(base.Connection.Version)
	if (sharedServer || seedConfig.cloneAreaFrom != nil || len(seedConfig.trialChamberRealCenters) > 0 || len(seedConfig.ancientCityCenters) > 0) && version == "" {
		detectedVersion, _, err := rofutils.CheckServerVersion(base.Connection.Address, 0)
		if err != nil {
			return nil, [3]float64{}, fmt.Errorf("resolve version for RCON setup: %w", err)
		}
		version = testenv.MinecraftVersion(detectedVersion)
	}
	if sharedServer {
		base.Connection.Version = string(version)
		if err := applySharedServerGamerules(ctx, base.RCON.Address, base.RCON.Password, version); err != nil {
			return nil, [3]float64{}, fmt.Errorf("applying shared-server gamerules: %w", err)
		}
		// Cosmetic spectating aid (see taskScoreboardRCON's own doc
		// comment) - never worth failing training startup over, so a
		// dial or setup failure is logged and left at nil rather than
		// returned as an error here.
		if rcon, err := agent.DialRCON(ctx, base.RCON.Address, base.RCON.Password, version); err != nil {
			log.Printf("task-scoreboard: dialing RCON: %v (per-player task labels disabled this run)", err)
		} else if err := setUpTaskScoreboard(ctx, rcon); err != nil {
			log.Printf("task-scoreboard: setup failed: %v (per-player task labels disabled this run)", err)
			_ = rcon.Close()
		} else if err := setUpPhaseBossBar(ctx, rcon); err != nil {
			log.Printf("phase-bossbar: setup failed: %v (epoch-update/evaluation banner disabled this run)", err)
			taskScoreboardRCON = rcon // task labels still work even though the bossbar didn't set up
		} else {
			taskScoreboardRCON = rcon
		}
	}
	// Runs once, before any bot connects or clones from the template -
	// same placement rationale as applySharedServerGamerules above, but
	// gated on -clone-area-from being set rather than -shared-server
	// (single-environment -clone-area-from runs need this too; see
	// templateSeedConfig's own doc comment for why it's not folded into
	// episodeLimits). base.RCON is used even outside -shared-server: with
	// multiple non-shared environments (separate servers each),
	// base.RCON only reaches the first one's server - a known gap, not
	// yet a real one since every run using -clone-area-from so far also
	// uses -shared-server.
	if seedConfig.cloneAreaFrom != nil {
		// -clone-area-from itself already requires RCON (its own /clone
		// every Reset issues needs it) - no separate check here, DialRCON
		// below fails clearly on its own if that requirement was somehow
		// missed.
		//
		// Force-loaded before seeding, not after: seedTemplateOres' own
		// per-block /setblock calls need the same chunks loaded too, and
		// relying on whatever transient load those calls might themselves
		// trigger - rather than this explicit, permanent one - is exactly
		// the unreliable behavior that left every later /clone finding
		// "That position is not loaded" (see forceLoadCloneTemplateArea's
		// own doc comment).
		if err := forceLoadCloneTemplateArea(ctx, base.RCON.Address, base.RCON.Password, version, *seedConfig.cloneAreaFrom, seedConfig.cloneAreaRadius); err != nil {
			return nil, [3]float64{}, fmt.Errorf("force-loading clone-area-from template: %w", err)
		}
		if err := seedTemplateOres(ctx, base.RCON.Address, base.RCON.Password, version, *seedConfig.cloneAreaFrom, seedConfig.cloneAreaRadius, seedConfig.oreBlocks, seedConfig.oreCount, seedConfig.oreMinDepth, seedConfig.oreMaxDepth, seedConfig.veinSizeMin, seedConfig.veinSizeMax, seedConfig.veinDiscardOnAirChance); err != nil {
			return nil, [3]float64{}, fmt.Errorf("seeding clone-area-from template ore: %w", err)
		}
		if err := seedTrialChamberStructures(ctx, base.RCON.Address, base.RCON.Password, version, *seedConfig.cloneAreaFrom, curriculumPool); err != nil {
			return nil, [3]float64{}, fmt.Errorf("seeding clone-area-from template trial-chamber structures: %w", err)
		}
	}
	// -trial-chamber-real-pool-size can now run alongside the
	// -clone-area-from block above (mc-agent v0.0.145+,
	// TaskOverride.SkipAreaReset - see applyChamberAssignment's own doc
	// comment): a chamber-using episode skips cloneArea/clearArea
	// entirely via that override, so the two blocks seed two genuinely
	// different things (the clone template vs. the real chamber pool)
	// without ever stepping on each other. Same "once, before any bot
	// connects" placement rationale as the block above. Attached to
	// limits (not a new connectEnvironmentRange parameter) since every
	// later connectEnvironmentRange call this process makes (reconnect-
	// on-failure, -parallel-envs growth) already reuses this same limits
	// value. Unlike the old single-chamber path, the curriculum's own
	// trial_spawner_mob_types is left alone here - each pool chamber's
	// own discovered MobType is applied per-episode instead (see
	// applyChamberAssignment), since different chambers can have
	// different mob types.
	if len(seedConfig.trialChamberRealCenters) > 0 {
		layouts, err := loadOrDiscoverRealTrialChamberPool(ctx, base.RCON.Address, base.RCON.Password, version, seedConfig.trialChamberRealCenters, seedConfig.trialChamberRealCacheFile, seedConfig.trialChamberRealSearchRadius, seedConfig.trialChamberRealSearchStep, seedConfig.trialChamberRealMinY, seedConfig.trialChamberRealMaxY)
		if err != nil {
			return nil, [3]float64{}, fmt.Errorf("placing/discovering real trial chamber pool: %w", err)
		}
		limits.realTrialChamberPool = newTrialChamberPool(layouts)
	}
	// Same "once, before any bot connects" placement rationale as the
	// trial-chamber-pool block above - see ancient_city_real.go's own
	// top-of-file doc comment for why this pool's chambers are keyed by
	// mob type ("avoid" + Warden) rather than by task kind the way the
	// trial chamber pool is.
	if len(seedConfig.ancientCityCenters) > 0 {
		layouts, err := loadOrDiscoverAncientCityPool(ctx, base.RCON.Address, base.RCON.Password, version, seedConfig.ancientCityCenters, seedConfig.ancientCityCacheFile, seedConfig.ancientCitySearchRadius, seedConfig.ancientCitySearchStep, seedConfig.ancientCitySearchYStep, seedConfig.ancientCityMinY, seedConfig.ancientCityMaxY)
		if err != nil {
			return nil, [3]float64{}, fmt.Errorf("placing/discovering ancient city pool: %w", err)
		}
		limits.ancientCityPool = newAncientCityPool(layouts)
	}
	return connectEnvironmentRange(ctx, base, 0, n, n, autoResetOrigin, sharedServer, separationChunks, curriculumPool, trainingDataDir, limits, nil)
}

// connectEnvironmentRange connects environments at indices [start, n) out
// of n total, reusing connectEnvironments' own per-bot setup (minus the
// shared-server gamerules call, which only ever needs applying once and
// is this function's caller's job). Every one of a bot's derived
// settings — working-area offset (parallelenv.WorkingAreaOffset, a
// function of its own index only), username suffix, RCON port offset —
// depends only on its own index, never on n, so this is safe to call
// again later with a larger n to add more bots alongside ones an earlier,
// smaller-n call already connected and is actively using. See
// reconcileEnvCount, the live POST /config/parallel-envs path this
// exists for.
//
// sharedOriginBase is applySharedServerWorkingArea's own shared reference
// point (see its doc comment for why this must never be re-derived from a
// bot's own position/ResetOrigin after the very first time) - nil on the
// initial call (connectEnvironments' only caller), which then establishes
// it from the first bot connected here (index start) and returns it so a
// later call adding more bots (reconcileEnvCount, growing an already-
// running set) can pass the SAME value back in rather than letting a new
// bot's own index-start position become a second, inconsistent base.
func connectEnvironmentRange(ctx context.Context, base mcconfig.Settings, start, n, total int, autoResetOrigin, sharedServer bool, separationChunks int, curriculumPool *curriculum.Pool, trainingDataDir string, limits episodeLimits, sharedOriginBase *[3]float64) ([]connectedEnvironment, [3]float64, error) {
	connected := make([]connectedEnvironment, 0, n-start)
	closeAll := func() {
		for _, c := range connected {
			closeConnectedAgent(c.agent)
		}
	}

	var resolvedBase [3]float64
	if sharedOriginBase != nil {
		resolvedBase = *sharedOriginBase
	}

	for i := start; i < n; i++ {
		var settings mcconfig.Settings
		if sharedServer {
			settings = parallelenv.DeriveSharedServerSettings(base, i, total)
		} else {
			settings = parallelenv.DeriveSettings(base, i, total)
		}
		suffix := ""
		if n > 1 {
			suffix = fmt.Sprintf("-env%d", i)
		}

		a, err := connectAgent(ctx, settings, suffix, trainingDataDir)
		if err != nil {
			closeAll()
			return nil, resolvedBase, fmt.Errorf("connecting environment %d/%d: %w", i, n, err)
		}
		if err := opAgent(ctx, a, settings.Connection.Name); err != nil {
			closeConnectedAgent(a)
			closeAll()
			return nil, resolvedBase, fmt.Errorf("granting operator status to environment %d/%d: %w", i, n, err)
		}

		liveAgent, ok := a.(rlenv.LiveAgent)
		if !ok {
			closeConnectedAgent(a)
			closeAll()
			return nil, resolvedBase, fmt.Errorf("environment %d/%d: agent does not satisfy rlenv.LiveAgent (missing InventoryCount/Craftable/BlockNameAt/HealthProvider?)", i, n)
		}

		envCfg := settings.Env.ToRlenvConfig()
		applyEpisodeLimits(&envCfg, limits)
		if autoResetOrigin {
			applyAutoResetOrigin(&envCfg, a, settings.RCON.Address)
		}
		if sharedServer {
			if sharedOriginBase == nil && i == start {
				// First bot processed in this call establishes the shared
				// base for every bot connected here, and (via this
				// function's own return value) every bot a later
				// reconcileEnvCount call adds too - see
				// applySharedServerWorkingArea's own doc comment for why
				// this must happen exactly once per process lifetime.
				if envCfg.ResetOrigin == nil {
					closeConnectedAgent(a)
					closeAll()
					return nil, resolvedBase, fmt.Errorf("environment %d/%d: -shared-server needs a reference position - set -auto-reset-origin, or configure ResetOrigin explicitly", i, n)
				}
				resolvedBase = *envCfg.ResetOrigin
			}
			applySharedServerWorkingArea(&envCfg, resolvedBase, i, separationChunks)
		}
		applyRCONSpawnpoint(ctx, &envCfg, settings.Connection.Name, settings.RCON.Address, settings.RCON.Password, testenv.MinecraftVersion(settings.Connection.Version))
		if curriculumPool != nil {
			// See craftIngredientSeeder's own doc comment: this is also what
			// turns on mc-agent's own seedFarTargets/seedChain path for
			// every craft_far/mine_far/chain_* episode (gated on
			// Config.Seeder != nil there, not on this function doing
			// anything itself for those).
			envCfg.Seeder = craftIngredientSeeder
			// heldChamberIdx/activeChamberLayout are this bot's own
			// real-trial-chamber-pool state across episodes (nil pool =
			// feature disabled, every applyChamberAssignment call below
			// then a no-op): heldChamberIdx tracks which pool index this
			// bot currently occupies so applyChamberAssignment can
			// release it before the next episode's own draw, and
			// activeChamberLayout is what the pool-aware Seeder reads to
			// decide whether (and which chamber) to reset in place this
			// episode - same mutex-guarded-accessor pattern as
			// taskForEpisode/goalForEpisode below. Unlike the old single-
			// fixed-chamber path, envCfg.ResetOrigin is NOT set here:
			// TaskOverride.ResetOrigin (mc-agent v0.0.143+) carries it
			// per-episode instead, set inside TaskSelector below only for
			// the task kinds that actually draw a chamber.
			heldChamberIdx := -1
			var activeChamberMu sync.Mutex
			var activeChamberLayout *realTrialChamberLayout
			if limits.realTrialChamberPool != nil {
				envCfg.Seeder = realTrialChamberPoolSeeder(settings.RCON.Address, settings.RCON.Password, testenv.MinecraftVersion(settings.Connection.Version), func() *realTrialChamberLayout {
					activeChamberMu.Lock()
					defer activeChamberMu.Unlock()
					return activeChamberLayout
				}, craftIngredientSeeder)
			}
			// heldAncientCityIdx/activeAncientCityLayout mirror
			// heldChamberIdx/activeChamberLayout exactly, one layer down
			// (docs/plans/29-ancient-city-readiness.md gap 6) - wraps
			// whatever envCfg.Seeder already is at this point (plain
			// craftIngredientSeeder, or the trial-chamber-pool-wrapped
			// version just above) as its own fallback, so both pools can
			// be active in the same run without stepping on each other:
			// a bot's episode draws at most one of them per Reset
			// (applyChamberAssignment/applyAncientCityAssignment gate on
			// mutually exclusive task-kind/mob-type conditions).
			heldAncientCityIdx := -1
			var activeAncientCityMu sync.Mutex
			var activeAncientCityLayout *ancientCityLayout
			if limits.ancientCityPool != nil {
				envCfg.Seeder = ancientCityPoolSeeder(settings.RCON.Address, settings.RCON.Password, testenv.MinecraftVersion(settings.Connection.Version), func() *ancientCityLayout {
					activeAncientCityMu.Lock()
					defer activeAncientCityMu.Unlock()
					return activeAncientCityLayout
				}, envCfg.Seeder)
			}
			var taskMu sync.RWMutex
			var evaluationPlanMu sync.Mutex
			var evaluationPlan *competitioncfg.EvaluationPlan
			var evaluationIndex int
			selectedTask := taskName(settings.Env)
			selectedGoal := goalForSettings(settings.Env)
			selectedTargetOffset, selectedHasTarget := targetOffsetForSettings(settings.Env)
			// selectedCombatMobType/selectedAvoidMobType/
			// selectedSpearMobType/selectedMaceMobType are
			// taskMu-guarded, same as selectedTask above - this
			// episode's resolved TaskOverride.CombatTargetMobType/
			// AvoidTargetMobType/SpearChargeTargetMobType/
			// MaceSmashTargetMobType, read by mobContainmentZones below
			// for mobContainmentSweep (mob_containment.go). Initialized
			// from envCfg's own static values so there's a sane answer
			// before TaskSelector ever runs once, same as selectedTask's
			// own taskName(settings.Env) initializer.
			selectedCombatMobType := envCfg.CombatTargetMobType
			selectedAvoidMobType := envCfg.AvoidTargetMobType
			selectedSpearMobType := envCfg.SpearChargeTargetMobType
			selectedMaceMobType := envCfg.MaceSmashTargetMobType
			// Each environment gets its own rng, not a shared one: N
			// environments' Reset calls run concurrently (see
			// leapfrog.Round's rollout collection), and math/rand/v2's
			// Rand is not safe for concurrent use. curriculumPool itself is
			// read-only plain data, so sharing it across every env's own
			// rlenvadapter.Select call is safe — only the rng each closure
			// supplies needs to be distinct.
			// time.Now().UnixNano()+i mirrors applyAutoResetOrigin's own
			// defaultAutoJitter seeding for the same reason: nanosecond
			// resolution across this loop's own real, if brief, elapsed
			// time already all-but-guarantees distinct seeds, and +i
			// removes any remaining doubt.
			seed := uint64(time.Now().UnixNano()) + uint64(i)
			taskPCG := rand.NewPCG(seed, uint64(i))
			taskRNG := rand.New(taskPCG)
			// Selected here directly (rather than through
			// rlenvadapter.TaskSelector) so the Task's own Name/
			// GoalDescription — not a re-derivation from override's raw
			// field combination — is what names this episode's task and
			// goal; see rlenvadapter.TaskSelector's own doc comment for why.
			envCfg.TaskSelector = func(_ int, _ *oldrand.Rand) rlenv.TaskOverride {
				evaluationPlanMu.Lock()
				if evaluationPlan != nil {
					if evaluationIndex >= len(evaluationPlan.Scenarios) {
						evaluationPlanMu.Unlock()
						return rlenv.TaskOverride{}
					}
					scenario := evaluationPlan.Scenarios[evaluationIndex]
					evaluationIndex++
					evaluationPlanMu.Unlock()
					override := scenario.Override
					chamberLayout := applyChamberAssignment(&override, scenario.Task, limits.realTrialChamberPool, taskRNG, &heldChamberIdx)
					activeChamberMu.Lock()
					activeChamberLayout = chamberLayout
					activeChamberMu.Unlock()
					ancientLayout := applyAncientCityAssignment(&override, scenario.Task, limits.ancientCityPool, taskRNG, &heldAncientCityIdx)
					activeAncientCityMu.Lock()
					activeAncientCityLayout = ancientLayout
					activeAncientCityMu.Unlock()
					taskMu.Lock()
					selectedTask = scenario.Task
					selectedGoal = scenario.Goal
					selectedTargetOffset = override.TargetOffset
					selectedHasTarget = !override.GoToTargetDisabled
					selectedCombatMobType = override.CombatTargetMobType
					selectedAvoidMobType = override.AvoidTargetMobType
					selectedSpearMobType = override.SpearChargeTargetMobType
					selectedMaceMobType = override.MaceSmashTargetMobType
					taskMu.Unlock()
					recordTaskSelection(selectedTask)
					logCraftEconomyInventory(settings.Connection.Name, liveAgent, selectedTask, override)
					return override
				}
				evaluationPlanMu.Unlock()

				task := rlenvadapter.Select(*curriculumPool, taskRNG)
				override := task.ToOverride()
				// Cross-cutting capabilities (ActionSleep / ActionUsePortal /
				// ActionLightPortal) are injected here the same way
				// rlenvadapter.TaskSelector does — this closure calls Select
				// directly so it can also read Name/GoalDescription, so it
				// must mirror that injection itself rather than leave sleep/
				// portal radii stranded on the pool.
				override.SleepSearchRadius = curriculumPool.SleepSearchRadius
				override.PortalSearchRadius = curriculumPool.PortalSearchRadius
				override.LightPortalSearchRadius = curriculumPool.LightPortalSearchRadius
				rlenvadapter.ApplyMixedEpisode(&override, *curriculumPool, taskRNG)
				chamberLayout := applyChamberAssignment(&override, task.Name(), limits.realTrialChamberPool, taskRNG, &heldChamberIdx)
				activeChamberMu.Lock()
				activeChamberLayout = chamberLayout
				activeChamberMu.Unlock()
				ancientLayout := applyAncientCityAssignment(&override, task.Name(), limits.ancientCityPool, taskRNG, &heldAncientCityIdx)
				activeAncientCityMu.Lock()
				activeAncientCityLayout = ancientLayout
				activeAncientCityMu.Unlock()
				taskMu.Lock()
				selectedTask = task.Name()
				selectedGoal = task.GoalDescription()
				selectedTargetOffset = override.TargetOffset
				selectedHasTarget = !override.GoToTargetDisabled
				selectedCombatMobType = override.CombatTargetMobType
				selectedAvoidMobType = override.AvoidTargetMobType
				selectedSpearMobType = override.SpearChargeTargetMobType
				selectedMaceMobType = override.MaceSmashTargetMobType
				taskMu.Unlock()
				recordTaskSelection(selectedTask)
				logCraftEconomyInventory(settings.Connection.Name, liveAgent, selectedTask, override)
				return override
			}
			// rlenv calls TaskSelector during the wrapped environment's Reset;
			// the metrics wrapper reads this after Reset returns. The mutex also
			// keeps this safe if a caller ever overlaps operations on one env.
			taskForEpisode := func() string {
				taskMu.RLock()
				defer taskMu.RUnlock()
				return selectedTask
			}
			goalForEpisode := func() string {
				taskMu.RLock()
				defer taskMu.RUnlock()
				return selectedGoal
			}
			targetOffsetForEpisode := func() (offset [3]float64, ok bool) {
				taskMu.RLock()
				defer taskMu.RUnlock()
				return selectedTargetOffset, selectedHasTarget
			}
			// mobContainmentAgentBox is read by mobContainmentZones below
			// instead of closing over a directly, so a later in-place
			// reconnect (attemptReconnectAndSwap calling box.set via the
			// newReconnectingEnvironment callback below) keeps this
			// closure pointed at whichever agent is actually live right
			// now - see agentBox's own doc comment (mob_containment.go).
			mobContainmentAgentBox := newAgentBox(a)
			// mobContainmentZones feeds mobContainmentSweep
			// (mob_containment.go): combat/spear_charge/mace_smash/avoid
			// zones are centered on this bot's own current live
			// position (agent.SeedCombatMob/SeedSpearMob/SeedMaceMob/
			// SeedAvoidMob all summon relative to the bot, never a fixed
			// structure location - see mobContainmentBotRadius's own doc
			// comment), read fresh via mobContainmentAgentBox.get().
			// GetPositionSimple() on every call since the bot keeps
			// moving during an episode (and may be a freshly reconnected
			// agent, not the one this closure was built with);
			// trial-chamber zones are centered on activeChamberLayout's
			// own discovered, fixed SpawnerPos instead. activeAncientCity
			// Layout needs no zone of its own here: applyAncientCityAssignment
			// only ever repositions ResetOrigin (where the bot spawns),
			// never where SeedAvoidMob's Warden actually spawns, so the
			// bot-position zone above already covers it.
			mobContainmentZones := func() []mobContainmentZone {
				taskMu.RLock()
				combatType, avoidType := selectedCombatMobType, selectedAvoidMobType
				spearType, maceType := selectedSpearMobType, selectedMaceMobType
				taskMu.RUnlock()

				var zones []mobContainmentZone
				if pos, ok := mobContainmentAgentBox.get().GetPositionSimple(); ok {
					for _, mobType := range [...]string{combatType, avoidType, spearType, maceType} {
						if mobType != "" {
							zones = append(zones, mobContainmentZone{MobType: normalizeMobType(mobType), X: pos.X, Y: pos.Y, Z: pos.Z, Radius: mobContainmentBotRadius})
						}
					}
				}

				activeChamberMu.Lock()
				chamber := activeChamberLayout
				activeChamberMu.Unlock()
				if chamber != nil && chamber.MobType != "" {
					zones = append(zones, mobContainmentZone{MobType: normalizeMobType(chamber.MobType), X: chamber.SpawnerPos[0], Y: chamber.SpawnerPos[1], Z: chamber.SpawnerPos[2], Radius: mobContainmentChamberRadius})
				}
				return zones
			}
			env, err := rlenv.New(liveAgent, actions.NewRegistry(), envCfg)
			if err != nil {
				closeConnectedAgent(a)
				closeAll()
				return nil, resolvedBase, fmt.Errorf("constructing environment %d/%d: %w", i, n, err)
			}
			connected = append(connected, connectedEnvironment{
				agent:                  a,
				rconAddress:            settings.RCON.Address,
				rconPassword:           settings.RCON.Password,
				version:                testenv.MinecraftVersion(settings.Connection.Version),
				username:               settings.Connection.Name,
				env:                    env,
				taskForEpisode:         taskForEpisode,
				goalForEpisode:         goalForEpisode,
				targetOffsetForEpisode: targetOffsetForEpisode,
				mobContainmentZones:    mobContainmentZones,
				mobContainmentAgentBox: mobContainmentAgentBox,
				reseedEvalTasks:        taskPCG.Seed,
				setEvaluationPlan: func(plan *competitioncfg.EvaluationPlan) {
					evaluationPlanMu.Lock()
					evaluationPlan = plan
					evaluationIndex = 0
					evaluationPlanMu.Unlock()
				},
				stopWatch: make(chan struct{}),
			})
			connected[len(connected)-1].reconnect = func(reconnectCtx context.Context) (connectedEnvironment, error) {
				fresh, _, err := connectEnvironmentRange(reconnectCtx, base, i, i+1, total, autoResetOrigin, sharedServer, separationChunks, curriculumPool, trainingDataDir, limits, &resolvedBase)
				if err != nil {
					return connectedEnvironment{}, err
				}
				return fresh[0], nil
			}
			continue
		}
		env, err := rlenv.New(liveAgent, actions.NewRegistry(), envCfg)
		if err != nil {
			closeConnectedAgent(a)
			closeAll()
			return nil, resolvedBase, fmt.Errorf("constructing environment %d/%d: %w", i, n, err)
		}

		// No curriculum, no TaskSelector: envCfg's mob-type overrides are
		// fixed for this bot's entire lifetime (never reassigned per
		// episode the way the curriculum branch's selected* vars are),
		// so this closure only needs to re-read the bot's own live
		// position each call, same reasoning as the curriculum branch's
		// own mobContainmentZones (see its doc comment above).
		combatType, avoidType := envCfg.CombatTargetMobType, envCfg.AvoidTargetMobType
		spearType, maceType := envCfg.SpearChargeTargetMobType, envCfg.MaceSmashTargetMobType
		// mobContainmentAgentBox: see the curriculum branch's own doc
		// comment above for why this indirection (rather than closing
		// over a directly) is needed.
		mobContainmentAgentBox := newAgentBox(a)
		mobContainmentZones := func() []mobContainmentZone {
			pos, ok := mobContainmentAgentBox.get().GetPositionSimple()
			if !ok {
				return nil
			}
			var zones []mobContainmentZone
			for _, mobType := range [...]string{combatType, avoidType, spearType, maceType} {
				if mobType != "" {
					zones = append(zones, mobContainmentZone{MobType: normalizeMobType(mobType), X: pos.X, Y: pos.Y, Z: pos.Z, Radius: mobContainmentBotRadius})
				}
			}
			return zones
		}
		connected = append(connected, connectedEnvironment{
			agent:                  a,
			rconAddress:            settings.RCON.Address,
			rconPassword:           settings.RCON.Password,
			version:                testenv.MinecraftVersion(settings.Connection.Version),
			username:               settings.Connection.Name,
			env:                    env,
			taskForEpisode:         func() string { return taskName(settings.Env) },
			goalForEpisode:         func() string { return goalForSettings(settings.Env) },
			targetOffsetForEpisode: func() ([3]float64, bool) { return targetOffsetForSettings(settings.Env) },
			mobContainmentZones:    mobContainmentZones,
			mobContainmentAgentBox: mobContainmentAgentBox,
			stopWatch:              make(chan struct{}),
		})
		connected[len(connected)-1].reconnect = func(reconnectCtx context.Context) (connectedEnvironment, error) {
			fresh, _, err := connectEnvironmentRange(reconnectCtx, base, i, i+1, total, autoResetOrigin, sharedServer, separationChunks, curriculumPool, trainingDataDir, limits, &resolvedBase)
			if err != nil {
				return connectedEnvironment{}, err
			}
			return fresh[0], nil
		}
	}
	return connected, resolvedBase, nil
}

// reconcileEnvCount adjusts connected/envs to have exactly n entries,
// connecting n-len(connected) additional bot sessions (via
// connectEnvironmentRange) or closing the len(connected)-n highest-
// indexed ones, and returns the updated slices. Called only between
// rounds, in run's own round loop — never while leapfrog.Round is
// actively driving rollout collection against the current env set, since
// nothing about this is safe to do concurrently with that. A no-op,
// returning connected/envs unchanged, when n already equals
// len(connected).
//
// Closing an excess environment closes its stopWatch first (see that
// field's own doc comment) - training itself no longer watches it (see
// watchForUnexpectedExit's own doc comment), but closing it here still
// keeps connectedEnvironment's own lifecycle invariant intact for
// anything else that might select on it, competition's own use included.
func reconcileEnvCount(ctx context.Context, stop context.CancelFunc, connected []connectedEnvironment, envs []rl.Environment, n int, base mcconfig.Settings, autoResetOrigin, sharedServer bool, separationChunks int, curriculumPool *curriculum.Pool, trainingDataDir string, limits episodeLimits, episodeTask string, agents *agentRegistry, sharedOriginBase *[3]float64, exitTracker *agentExitTracker) ([]connectedEnvironment, []rl.Environment, error) {
	current := len(connected)
	if n == current {
		return connected, envs, nil
	}
	if n < 1 {
		return connected, envs, fmt.Errorf("parallel envs must be at least 1, got %d", n)
	}

	if n < current {
		for i := n; i < current; i++ {
			close(connected[i].stopWatch)
			closeConnectedAgent(connected[i].agent)
		}
		agents.truncate(n)
		exitTracker.setTotal(n)
		return connected[:n], envs[:n], nil
	}

	added, _, err := connectEnvironmentRange(ctx, base, current, n, n, autoResetOrigin, sharedServer, separationChunks, curriculumPool, trainingDataDir, limits, sharedOriginBase)
	if err != nil {
		return connected, envs, fmt.Errorf("connecting %d additional environment(s): %w", n-current, err)
	}
	for _, c := range added {
		index := len(connected)
		box := c.mobContainmentAgentBox
		agents.add(c.username, c.agent)
		connected = append(connected, c)
		inst := &instrumentedEnvironment{env: c.env, health: healthProviderForAgent(c.agent), task: episodeTask, taskForEpisode: c.taskForEpisode, goalForEpisode: c.goalForEpisode, targetOffsetForEpisode: c.targetOffsetForEpisode, registry: agents, index: index}
		envs = append(envs, newReconnectingEnvironment(ctx, inst, c.agent, c.username, c.reconnect, func(agent models.Agent) {
			agents.replaceAgent(index, agent)
			// See the matching callback in run's own connection loop
			// above for why: keeps mobContainmentZones current across
			// this bot's in-place reconnects.
			if box != nil {
				box.set(agent)
			}
		}, stop, exitTracker, c.stopWatch))
	}
	exitTracker.setTotal(len(connected))
	return connected, envs, nil
}

// watchForUnexpectedExit starts the background watcher that notices c's
// live bot session ending on its own (e.g. the .agentStop file, a
// dropped connection) - competition-only: training has its own
// equivalent watchdog instead (reconnectingEnvironment.watchLiveness,
// see its own doc comment), rather than this function, because
// training's recovery unit is one env's Step/Reset call, not an entire
// per-competitor Train() call the way onExit below assumes. (Training
// used to rely solely on reconnectingEnvironment's synchronous
// in-Step/Reset detection, on the belief that a separate watcher
// goroutine was unnecessary - disproven by
// docs/bugs/disconnect-recovery-nested-retries-slow.md's 2026-11-30/
// 12-01 recurrence, which is what watchLiveness now exists to fix.)
// Exits quietly, without calling onExit, if c.stopWatch is closed first,
// which marks the exit as intentional (see reconcileEnvCount's
// scale-down path, the only place that happens).
func watchForUnexpectedExit(ctx context.Context, c connectedEnvironment, onExit ...func()) {
	done := c.agent.Done()
	if done == nil {
		return
	}
	go func() {
		select {
		case <-ctx.Done():
		case <-c.stopWatch:
		case <-done:
			log.Printf("training agent exited unexpectedly: username=%s context_err=%v", c.username, ctx.Err())
			if len(onExit) > 0 && onExit[0] != nil {
				onExit[0]()
			}
		}
	}()
}

// closeConnectedAgent closes both the live agent and the optional raw packet
// log writer installed by connectAgent. The latter is deliberately owned by
// the trainer so packet logs are flushed before the run exits.
func closeConnectedAgent(a models.Agent) {
	if a == nil {
		return
	}
	if err := a.Close(context.Background()); err != nil {
		log.Printf("close error: %v", err)
	}
	if closer, ok := a.GetPacketLogWriter().(io.Closer); ok {
		if err := closer.Close(); err != nil {
			log.Printf("packet log close error: %v", err)
		}
	}
}

// opAgent grants operator status before the environment can perform episode
// seeding through the player's own command connection. RCON Exec returns the
// server's response separately from transport errors; log that response for
// diagnostics while treating only transport failures as fatal.
func opAgent(ctx context.Context, a models.Agent, name string) error {
	rcon := a.Config().RCON
	if rcon == nil {
		return fmt.Errorf("RCON is not configured for %s", name)
	}
	response, err := rcon.Exec(ctx, fmt.Sprintf("op %s", name))
	if err != nil {
		return fmt.Errorf("op %s via RCON: %w", name, err)
	}
	log.Printf("RCON operator grant response for %s: %s", name, response)
	return nil
}

// connectAgent connects one live bot session from settings. instanceSuffix
// is appended to this session's StopFilePath (default ".agentStop") and,
// if the operator explicitly pinned a fixed ReplayOutput path in
// settings (reused as config across every -parallel-envs instance —
// see connectEnvironments), to that path too, before its extension —
// both otherwise-shared defaults that would collide across multiple
// agent instances in this same process (see
// docs/plans/08-parallel-environments-and-scaling.md's own research
// into mc-agent's concurrency surface). instanceSuffix == "" (used by
// every existing single-environment caller, i.e. -parallel-envs=1)
// leaves both paths byte-for-byte unchanged from before this parameter
// existed.
func connectAgent(ctx context.Context, settings mcconfig.Settings, instanceSuffix, trainingDataDir string) (models.Agent, error) {
	conn := settings.Connection

	auth, err := agent.ResolveAuth(conn.Offline, conn.Name, conn.UUID, conn.Token, settings.Auth)
	if err != nil {
		return nil, err
	}
	if conn.Offline {
		log.Printf("offline mode: name=%s uuid=%s", auth.Name, auth.UUID)
	} else {
		log.Printf("authenticated as %s (%s)", auth.Name, auth.UUID)
	}

	version := conn.Version
	if version == "" {
		detectedVersion, _, err := rofutils.CheckServerVersion(conn.Address, 0)
		if err != nil {
			return nil, fmt.Errorf("auto-detect version from %s: %w", conn.Address, err)
		}
		version = detectedVersion
	}

	rcon, err := agent.DialRCON(ctx, settings.RCON.Address, settings.RCON.Password, testenv.MinecraftVersion(version))
	if err != nil {
		return nil, err
	}
	if rcon != nil {
		log.Printf("connected to RCON at %s", settings.RCON.Address)
	}

	var packetLog io.WriteCloser
	keepPacketLog := false
	defer func() {
		if !keepPacketLog && packetLog != nil {
			_ = packetLog.Close()
		}
	}()
	if trainingDataDir != "" {
		packetDir := filepath.Join(trainingDataDir, "packet-logs")
		if err := os.MkdirAll(packetDir, 0o755); err != nil {
			return nil, fmt.Errorf("create packet log directory: %w", err)
		}
		packetPath := filepath.Join(packetDir, "agent_"+settings.Connection.Name+"_"+time.Now().Format("20060102_150405.000")+".jsonl")
		file, err := os.OpenFile(packetPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o640)
		if err != nil {
			return nil, fmt.Errorf("create packet log %s: %w", packetPath, err)
		}
		packetLog = file
		log.Printf("packet logging enabled for %s: %s", settings.Connection.Name, packetPath)
	}

	logLevel, err := utils.ParseLevel(settings.Logging.Level)
	if err != nil {
		return nil, err
	}

	replay := settings.Replay
	if replay.Enable && replay.Output == "" {
		cacheDir, err := utils.FindOrCreateCacheDir()
		if err != nil {
			return nil, fmt.Errorf("find cache directory for replay output: %w", err)
		}
		replay.Output = filepath.Join(cacheDir, "replays", version, auth.Name+"_"+time.Now().Format("20060102_150405")+".mcpr")
	} else if replay.Enable && instanceSuffix != "" {
		// The operator explicitly pinned a fixed Output path, reused as
		// config across every -parallel-envs instance (see
		// connectEnvironments) — insert instanceSuffix before the
		// extension so N instances never write the same file. The
		// auto-derived branch above already includes auth.Name (which
		// DeriveUsername already makes distinct per instance), so it
		// needs no extra suffixing here.
		ext := filepath.Ext(replay.Output)
		replay.Output = strings.TrimSuffix(replay.Output, ext) + instanceSuffix + ext
	}
	if replay.Enable {
		log.Printf("replay recording enabled: %s", replay.Output)
	}

	cfg := models.AgentConfig{
		Name:                      auth.Name,
		Address:                   conn.Address,
		Version:                   version,
		Auth:                      auth,
		Authenticated:             !conn.Offline,
		MCDataGenPath:             conn.MCDataGenPath,
		MCProtocolGoPath:          conn.MCProtocolGoPath,
		StopFilePath:              ".agentStop" + instanceSuffix,
		LogLevel:                  logLevel,
		LogWriter:                 packetLog,
		RCON:                      rcon,
		EnableReplay:              replay.Enable,
		ReplayOutput:              replay.Output,
		ReplayGenerator:           replay.Generator,
		MemoryStoreBackend:        settings.Memory.Backend,
		MemoryStoreDir:            settings.Memory.Dir,
		MemoryScanRadius:          settings.Memory.ScanRadius,
		MemoryScanIntervalSeconds: settings.Memory.ScanIntervalSeconds,
	}

	a, err := agent.New(cfg)
	if err != nil {
		return nil, fmt.Errorf("creating agent: %w", err)
	}
	if err := a.Init(ctx); err != nil {
		_ = a.Close(context.Background())
		return nil, fmt.Errorf("init: %w", err)
	}
	if err := a.Start(ctx); err != nil {
		_ = a.Close(context.Background())
		return nil, fmt.Errorf("start: %w", err)
	}
	keepPacketLog = true
	return a, nil
}
