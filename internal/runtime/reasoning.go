package runtime

import "strings"

// Reasoning effort: how much a reasoning model thinks before it answers
// (GenerationParams.ReasoningEffort; proto design note
// 2026-11-29-reasoning-effort). The empty string is the model's default.
const (
	ReasoningNone   = "none"
	ReasoningLow    = "low"
	ReasoningMedium = "medium"
	ReasoningHigh   = "high"
)

// NormalizeReasoningEffort maps what a client may send to the values the
// runtime takes: "" (unset), none, low, medium, high. OpenAI's "minimal"
// is "none": as little reasoning as the model can do, which is off where
// the template has a switch and its lowest level where it has not. ok is
// false for anything else.
func NormalizeReasoningEffort(s string) (effort string, ok bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "":
		return "", true
	case ReasoningNone, "minimal":
		return ReasoningNone, true
	case ReasoningLow:
		return ReasoningLow, true
	case ReasoningMedium:
		return ReasoningMedium, true
	case ReasoningHigh:
		return ReasoningHigh, true
	}
	return "", false
}
