package main

import (
	"compress/gzip"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"
)

// rotatingProcessLog redirects this process's own stdout and stderr file
// descriptors — not just this command's own log.Printf output — so every
// line any part of the process emits lands in whichever file is currently
// the rotation target. mc-agent's own per-agent loggers write straight to
// os.Stdout (newAgentLogger in its agent/logging.go), bypassing the
// standard `log`/`slog` packages entirely, so redirecting at the file
// descriptor level (syscall.Dup2) is what's needed to actually catch that
// output; redirecting only the `log` package's writer would miss most of
// what fills the disk.
//
// Exists because train.log grew to 148GB unmanaged (found live,
// 2026-11-14): scripts/supervise-rsi-train.sh's shell `>>` redirection
// captures output fine but never rotates or compresses it.
type rotatingProcessLog struct {
	path       string // the live file's fixed path, e.g. ".../train.log"
	maxBytes   int64
	maxBackups int
}

func newRotatingProcessLog(path string, maxSizeMB, maxBackups int) *rotatingProcessLog {
	return &rotatingProcessLog{path: path, maxBytes: int64(maxSizeMB) * 1024 * 1024, maxBackups: maxBackups}
}

// maybeRotate rotates r.path if it has grown past maxBytes. Called once per
// round, right after that round's outcome is decided (never on a timer or
// a byte-counted writer) — so a round's own output is never split across
// two files, at the cost of a segment occasionally running past maxBytes
// if a single round logs more than that.
//
// The current file is renamed aside with a round number/timestamp suffix,
// a fresh file takes its place at r.path, and this process's stdout/stderr
// are redirected onto it. summary is written into the fresh file
// immediately, so the new segment opens with context instead of a blank
// slate. The renamed-aside file is then gzip-compressed in the background
// and old backups beyond maxBackups are pruned; neither blocks the caller.
func (r *rotatingProcessLog) maybeRotate(round int, summary string) {
	if r == nil || r.path == "" || r.maxBytes <= 0 {
		return
	}
	info, err := os.Stat(r.path)
	if err != nil || info.Size() < r.maxBytes {
		return
	}

	dir := filepath.Dir(r.path)
	base := strings.TrimSuffix(filepath.Base(r.path), filepath.Ext(r.path))
	rotated := filepath.Join(dir, fmt.Sprintf("%s-round-%05d-%s.log", base, round, time.Now().Format("20060102-150405")))

	if err := os.Rename(r.path, rotated); err != nil {
		log.Printf("log rotation: rename %s -> %s: %v", r.path, rotated, err)
		return
	}

	fresh, err := os.OpenFile(r.path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0644)
	if err != nil {
		log.Printf("log rotation: open fresh %s: %v (output lost until next successful rotation or restart)", r.path, err)
		_ = os.Rename(rotated, r.path) // best effort: don't lose the old content either
		return
	}
	defer fresh.Close()

	if err := syscall.Dup2(int(fresh.Fd()), int(os.Stdout.Fd())); err != nil {
		log.Printf("log rotation: redirect stdout onto fresh %s: %v", r.path, err)
		return
	}
	if err := syscall.Dup2(int(fresh.Fd()), int(os.Stderr.Fd())); err != nil {
		log.Printf("log rotation: redirect stderr onto fresh %s: %v", r.path, err)
		return
	}

	fmt.Fprintln(os.Stdout, summary)
	log.Printf("log rotation: rolled over to a fresh %s (previous segment saved as %s)", r.path, rotated)

	go compressAndPrune(rotated, dir, base, r.maxBackups)
}

func compressAndPrune(rotatedPath, dir, base string, maxBackups int) {
	if err := gzipAndRemove(rotatedPath); err != nil {
		log.Printf("log rotation: compressing %s: %v", rotatedPath, err)
	}
	pruneOldBackups(dir, base, maxBackups)
}

func gzipAndRemove(path string) error {
	src, err := os.Open(path)
	if err != nil {
		return err
	}
	defer src.Close()

	dstPath := path + ".gz"
	dst, err := os.Create(dstPath)
	if err != nil {
		return err
	}
	gw := gzip.NewWriter(dst)
	if _, err := io.Copy(gw, src); err != nil {
		gw.Close()
		dst.Close()
		_ = os.Remove(dstPath)
		return err
	}
	if err := gw.Close(); err != nil {
		dst.Close()
		return err
	}
	if err := dst.Close(); err != nil {
		return err
	}
	return os.Remove(path)
}

// pruneOldBackups deletes the oldest "<base>-round-*.log.gz" files beyond
// maxBackups. Lexicographic filename order already matches chronological
// order: the round number is zero-padded and the timestamp suffix
// (YYYYMMDD-HHMMSS) sorts correctly as a string.
func pruneOldBackups(dir, base string, maxBackups int) {
	if maxBackups <= 0 {
		return
	}
	matches, err := filepath.Glob(filepath.Join(dir, base+"-round-*.log.gz"))
	if err != nil || len(matches) <= maxBackups {
		return
	}
	sort.Strings(matches)
	for _, old := range matches[:len(matches)-maxBackups] {
		if err := os.Remove(old); err != nil {
			log.Printf("log rotation: pruning old backup %s: %v", old, err)
		}
	}
}

// roundLogSummary builds the header written into a fresh log segment right
// after rotation, so the new file opens with enough context (generation,
// win/loss record, the just-finished round's own result) to pick up from
// rather than starting blank. Takes scalar fields rather than
// leapfrog.Result[P] directly so one function serves both the plain and
// recurrent round loops without needing to be generic over P.
func roundLogSummary(round int, elapsed time.Duration, teacherReward, studentReward float32, studentWon bool, generation, evalEpisodes int, teacherStd, studentStd, meanDiff, diffStdErr float32, wonCount, lostCount int) string {
	return fmt.Sprintf(
		"=== log rollover after round %d (%s): teacher=%.3f student=%.3f studentWon=%v generation=%d (n=%d/side, std teacher=%.2f student=%.2f, paired diff=%+.3f ± %.3f) — record %d won / %d lost ===",
		round, elapsed, teacherReward, studentReward, studentWon, generation, evalEpisodes, teacherStd, studentStd, meanDiff, diffStdErr, wonCount, lostCount)
}
