package runtime

import (
	"strings"
	"unicode"
)

// Segmenting text for speech (proto design note 2026-11-30-media-output,
// "Runtimes"). A speech runtime that neither streams its audio nor stops
// when its caller leaves is given a long text as a series of short
// requests, and the audio is joined: that is what makes progress and
// cancellation work. The split is part of the result (a different split
// is different audio), so there is exactly one rule, it depends on the
// text alone, and every node applies it the same way.
//
// The rule, in code points:
//
//  1. A text of at most SpeechSegmentChars is one segment.
//  2. Otherwise the text is cut, from the front, at the LAST sentence end
//     within the next SpeechSegmentChars, so segments are as long as they
//     can be and whole sentences stay together.
//  3. A sentence end is a line break, or one of . ! ? … (with any closing
//     quotes or brackets after it) followed by white space or the end of
//     the text, unless the next word starts with a lower-case letter
//     ("approx. five", `"Stop!" he said`). A full stop is not a sentence
//     end after an abbreviation (Dr., e.g., a.m., U.S., a single
//     initial); a full stop inside a number (3.5, $42.50) has no white
//     space after it and never qualifies.
//  4. A sentence longer than SpeechSegmentChars is cut at its last clause
//     break in the window (, ; : followed by white space), when that
//     leaves at least half a window; failing that, at the last white
//     space that is not inside an abbreviation or a spaced number.
//  5. A segment is never cut inside a word. A stretch with no white space
//     at all for a whole window stays whole, however long.
//
// Segments are the text between the cuts with the white space around
// them removed; nothing else about the text is changed.

// SpeechSegmentChars is the most code points a segment has (rule 5
// aside). A few hundred characters is two or three seconds of work on
// current hardware: short enough for progress and cancellation to mean
// something, long enough that the pauses of a paragraph are the model's
// own rather than the joins'.
const SpeechSegmentChars = 300

// speechAbbreviations are words after which a full stop does not end a
// sentence. Lower case, without the stop. An abbreviation at the true end
// of a sentence then merely keeps two sentences in one segment, which
// costs nothing; a cut after "Dr." would change how it is read.
var speechAbbreviations = map[string]bool{
	"mr": true, "mrs": true, "ms": true, "dr": true, "prof": true, "sr": true, "jr": true,
	"st": true, "mt": true, "vs": true, "etc": true, "no": true, "nos": true, "fig": true,
	"inc": true, "ltd": true, "co": true, "corp": true, "gen": true, "col": true, "lt": true,
	"sgt": true, "capt": true, "rev": true, "hon": true, "approx": true, "dept": true,
	"est": true, "vol": true, "ed": true, "pp": true, "ca": true, "cf": true,
	"jan": true, "feb": true, "mar": true, "apr": true, "jun": true, "jul": true,
	"aug": true, "sep": true, "sept": true, "oct": true, "nov": true, "dec": true,
	"mon": true, "tue": true, "tues": true, "wed": true, "thu": true, "thurs": true,
	"fri": true, "sat": true, "sun": true,
}

func isSentenceMark(r rune) bool { return r == '.' || r == '!' || r == '?' || r == '…' }

func isCloser(r rune) bool { return strings.ContainsRune(`"')]}”’»`, r) }

// abbreviationBefore reports whether the full stop at text[dot] closes an
// abbreviation: a known one, a single letter (an initial), or a word that
// has a stop inside it already (a.m, e.g, U.S).
func abbreviationBefore(text []rune, dot int) bool {
	start := dot
	for start > 0 && (unicode.IsLetter(text[start-1]) || text[start-1] == '.') {
		start--
	}
	word := strings.TrimLeft(string(text[start:dot]), ".")
	if word == "" {
		return false
	}
	if strings.ContainsRune(word, '.') {
		return true
	}
	letters := []rune(word)
	return len(letters) == 1 || speechAbbreviations[strings.ToLower(word)]
}

// sentenceEnds marks, for every index b, whether the text may be cut
// between text[b-1] and text[b] because a sentence ends there (rule 3).
func sentenceEnds(text []rune) []bool {
	ends := make([]bool, len(text)+1)
	for i := 0; i < len(text); i++ {
		r := text[i]
		if r == '\n' {
			ends[i] = true // the text before the break is a sentence
			continue
		}
		if !isSentenceMark(r) {
			continue
		}
		// The whole run of marks and closers: "?!", "...", `."`.
		last := i
		for last+1 < len(text) && (isSentenceMark(text[last+1]) || isCloser(text[last+1])) {
			last++
		}
		after := last + 1
		if after < len(text) && !unicode.IsSpace(text[after]) {
			i = last // 3.5, example.com, a.m.: no white space, no end
			continue
		}
		next := after
		for next < len(text) && unicode.IsSpace(text[next]) {
			next++
		}
		// Not when the sentence visibly goes on in lower case ("approx.
		// five", `"Stop!" he said`), and, for a lone full stop, not
		// after an abbreviation.
		if next < len(text) && unicode.IsLower(text[next]) {
			i = last
			continue
		}
		if r == '.' && last == i && abbreviationBefore(text, i) {
			continue
		}
		ends[after] = true
		i = last
	}
	return ends
}

// SplitSpeech cuts text into the segments a speech runtime is given one
// by one. See the rule at the top of this file. A text that is all white
// space has no segments.
func SplitSpeech(text string) []string {
	runes := []rune(text)
	ends := sentenceEnds(runes)
	var out []string
	emit := func(from, to int) {
		if seg := strings.TrimSpace(string(runes[from:to])); seg != "" {
			out = append(out, seg)
		}
	}
	start := 0
	for {
		for start < len(runes) && unicode.IsSpace(runes[start]) {
			start++
		}
		if len(runes)-start <= SpeechSegmentChars {
			emit(start, len(runes))
			return out
		}
		limit := start + SpeechSegmentChars
		cut := lastTrue(ends, start, limit)
		if cut < 0 {
			cut = clauseCut(runes, start, limit)
		}
		if cut < 0 {
			cut = spaceCut(runes, start, limit)
		}
		if cut < 0 {
			// No white space in the whole window: one unbroken word.
			// It is not cut; the segment runs to the next white space.
			cut = limit
			for cut < len(runes) && !unicode.IsSpace(runes[cut]) {
				cut++
			}
		}
		emit(start, cut)
		start = cut
	}
}

// lastTrue is the largest b in (start, limit] with marks[b], or -1.
func lastTrue(marks []bool, start, limit int) int {
	for b := limit; b > start; b-- {
		if marks[b] {
			return b
		}
	}
	return -1
}

// clauseCut is the last clause break in the window that leaves at least
// half a window before it (rule 4), or -1.
func clauseCut(text []rune, start, limit int) int {
	for b := limit; b > start+SpeechSegmentChars/2; b-- {
		if b < len(text) && unicode.IsSpace(text[b]) && strings.ContainsRune(",;:", text[b-1]) {
			return b
		}
	}
	return -1
}

// spaceCut is the last white space in the window where a cut does not
// part an abbreviation from its word ("Dr. | Smith") or a number written
// with spaces ("1 | 000"), or -1.
func spaceCut(text []rune, start, limit int) int {
	for b := limit; b > start; b-- {
		if b >= len(text) || !unicode.IsSpace(text[b]) {
			continue
		}
		prev := text[b-1]
		if unicode.IsSpace(prev) || prev == '.' {
			continue
		}
		next := b
		for next < len(text) && unicode.IsSpace(text[next]) {
			next++
		}
		if next < len(text) && unicode.IsDigit(prev) && unicode.IsDigit(text[next]) {
			continue
		}
		return b
	}
	return -1
}
