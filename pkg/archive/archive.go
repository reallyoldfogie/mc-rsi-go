// Package archive implements docs/plans/26 Phase 4's MAP-Elites
// quality-diversity archive: instead of a single Teacher lineage,
// maintain a small grid of elite checkpoints indexed by a cheap
// behavior descriptor, so a "miner" specialization and a "fighter"
// specialization (once those task families have real variance - today's
// curriculum only varies meaningfully on one axis, see cmd/rsi-train's
// own archiveCellID) can both be kept instead of competing to the death
// over one scalar reward.
//
// Reuses pkg/lineage's own Codec and atomic-write pattern
// (lineage.Codec, lineage.PlainCodec, lineage.RecurrentCodec) rather
// than redefining it, but keys files by a cell ID string instead of a
// generation number, under the checkpoint directory's own "archive"
// subdirectory, so the two schemes can never collide or be confused for
// one another on disk.
package archive

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/reallyoldfogie/cRL-go/pkg/checkpoint"

	"github.com/reallyoldfogie/mc-rsi-trainer/pkg/lineage"
)

// Cell is one archive slot's own lineage-style record, mirroring
// lineage.Record but keyed by a behavior-descriptor ID (see Descriptor)
// instead of a generation number. A cell's current occupant is whichever
// checkpoint a caller has decided beats it most recently - this package
// itself has no opinion on the promotion rule (see Save's own doc
// comment).
type Cell struct {
	ID            string              `json:"id"`
	Generation    int                 `json:"generation"`
	CreatedAt     time.Time           `json:"created_at"`
	EnvironmentID string              `json:"environment_id"`
	Metadata      checkpoint.Metadata `json:"metadata"`
}

// Descriptor bins each named axis value in axes into one of bins
// equal-width buckets over [0, 1] (behavior-descriptor axes here are
// always rates, naturally in that range - a caller passing anything
// outside it gets clamped into the first/last bucket rather than an
// out-of-range index) and returns a stable cell ID combining every
// axis's bucket index. Stable because axes' iteration order is
// nondeterministic but its keys are sorted here before building the ID,
// so the same {name: value} set always produces the same ID regardless
// of map iteration order.
func Descriptor(axes map[string]float64, bins int) string {
	if bins < 1 {
		bins = 1
	}
	names := make([]string, 0, len(axes))
	for name := range axes {
		names = append(names, name)
	}
	sort.Strings(names)

	parts := make([]string, 0, len(names))
	for _, name := range names {
		v := axes[name]
		switch {
		case v < 0:
			v = 0
		case v > 1:
			v = 1
		}
		bucket := int(v * float64(bins))
		if bucket >= bins {
			bucket = bins - 1
		}
		parts = append(parts, fmt.Sprintf("%s=%d", name, bucket))
	}
	return strings.Join(parts, ",")
}

func cellDir(dir string) string {
	return filepath.Join(dir, "archive")
}

func cellRecordPath(dir, id string) string {
	return filepath.Join(cellDir(dir), fmt.Sprintf("cell-%s.json", id))
}

func cellParamsPath(dir, id, suffix string) string {
	return filepath.Join(cellDir(dir), fmt.Sprintf("cell-%s%s-params.json", id, suffix))
}

// Save persists params as a cRL-go checkpoint (via codec) and cell as
// its accompanying record, both under dir/archive, named after cell.ID -
// overwriting whatever that cell already held. Save has no promotion
// rule of its own (unlike leapfrog.Round's z-gate): a caller decides
// whether this checkpoint beats the cell's current occupant (Load it
// first) before ever calling Save, the same way cmd/rsi-train's own
// archiveCellID/archiveStudent decide before calling this.
//
// Crash safety mirrors lineage.Save exactly, for the same reason: the
// params file is written first, unconditionally, then the record
// atomically, so a crash between the two can only ever leave a harmless
// orphaned params file, never a record whose params file is missing.
func Save[P any](dir string, params P, cell Cell, codec lineage.Codec[P]) error {
	if cell.ID == "" {
		return fmt.Errorf("archive: cell has no ID")
	}
	if err := os.MkdirAll(cellDir(dir), 0o755); err != nil {
		return err
	}
	if err := saveParamsAtomically(cellParamsPath(dir, cell.ID, codec.Suffix), params, cell.EnvironmentID, cell.Metadata, codec); err != nil {
		return fmt.Errorf("archive: saving cell %q: %w", cell.ID, err)
	}
	if err := writeRecordAtomically(cellRecordPath(dir, cell.ID), cell); err != nil {
		return fmt.Errorf("archive: saving cell %q record: %w", cell.ID, err)
	}
	return nil
}

func saveParamsAtomically[P any](path string, params P, environmentID string, metadata checkpoint.Metadata, codec lineage.Codec[P]) error {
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
	if err := codec.Save(tmpPath, params, environmentID, metadata); err != nil {
		return err
	}
	return os.Rename(tmpPath, path)
}

func writeRecordAtomically(path string, cell Cell) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if err := json.NewEncoder(tmp).Encode(cell); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpPath, path)
}

// LoadRecord reads back a cell's record only (not its params - see Load
// for both), or ok=false if that cell has never been saved under dir.
// A caller deciding whether to overwrite a cell only needs this, not the
// full checkpoint, so Save's own promotion-rule callers can stay cheap.
func LoadRecord(dir, id string) (Cell, bool, error) {
	data, err := os.ReadFile(cellRecordPath(dir, id))
	if err != nil {
		if os.IsNotExist(err) {
			return Cell{}, false, nil
		}
		return Cell{}, false, err
	}
	var cell Cell
	if err := json.Unmarshal(data, &cell); err != nil {
		return Cell{}, false, fmt.Errorf("archive: parsing cell %q record: %w", id, err)
	}
	return cell, true, nil
}

// List returns every cell record currently saved under dir/archive, in
// directory order (not sorted, not stable across runs) - for a caller
// that wants to sample one, e.g. docs/plans/26 Phase 4b's own
// exploreArchive. An archive directory that doesn't exist yet (no cell
// has ever been saved) is not an error: it returns a nil slice.
func List(dir string) ([]Cell, error) {
	entries, err := os.ReadDir(cellDir(dir))
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var cells []Cell
	for _, entry := range entries {
		name := entry.Name()
		// Record files are exactly "cell-<id>.json"; a params file is
		// "cell-<id>-params.json" or "cell-<id><suffix>-params.json"
		// (codec.Suffix, e.g. "-recurrent") and a temp file from an
		// in-progress Save is "cell-<id>.json.tmp-<random>" - neither
		// ends in exactly ".json", and a params file additionally always
		// contains "-params", so both are excluded by this pair of checks
		// without needing to parse the ID back out of the name.
		if entry.IsDir() || !strings.HasPrefix(name, "cell-") || !strings.HasSuffix(name, ".json") || strings.Contains(name, "-params") {
			continue
		}
		id := strings.TrimSuffix(strings.TrimPrefix(name, "cell-"), ".json")
		cell, ok, err := LoadRecord(dir, id)
		if err != nil {
			return nil, err
		}
		if ok {
			cells = append(cells, cell)
		}
	}
	return cells, nil
}

// Load reads back a cell's checkpoint and record, or ok=false if that
// cell has never been saved under dir.
func Load[P any](dir, id, environmentID string, codec lineage.Codec[P]) (P, Cell, bool, error) {
	var zero P
	cell, ok, err := LoadRecord(dir, id)
	if err != nil || !ok {
		return zero, Cell{}, ok, err
	}
	params, _, err := codec.Load(cellParamsPath(dir, id, codec.Suffix), environmentID)
	if err != nil {
		return zero, Cell{}, false, fmt.Errorf("archive: loading cell %q params: %w", id, err)
	}
	return params, cell, true, nil
}
