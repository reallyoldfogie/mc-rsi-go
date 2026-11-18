package main

import "errors"

// errNetworkDead is returned when the policy network has stopped responding
// to its input. It is fatal on purpose: a run in that state keeps consuming
// hours and looks alive (found live: every second-layer ReLU unit was dead
// from generation 2, the policy was a constant of four biases, and 20 rounds
// of "training" were noise before anyone looked). main exits with
// exitNetworkDead so the supervisor doesn't restart into it.
//
// The actual dead-network measurement (pkg/nethealth.Measure/Health.Dead)
// moved to its own package 2026-11-14 since it turned out to have no
// dependency on live training state at all - see that package's own doc
// comment. This file keeps only what's specific to this command's response
// once nethealth reports dead: which error to return and how to exit.
var errNetworkDead = errors.New("policy network is dead: no hidden unit responds to any input, so the policy is a constant")

// exitNetworkDead is the process exit status for errNetworkDead;
// scripts/supervise-rsi-train.sh treats it as "do not restart".
const exitNetworkDead = 3

// deadEpochsBeforeAbort is how many consecutive epochs must look dead before
// the run aborts, so one odd reading can't end a run.
const deadEpochsBeforeAbort = 3
