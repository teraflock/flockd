package runtime

import (
	"math/rand"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"
)

// sentence builds a sentence of exactly n code points: words and a full
// stop, starting with a capital.
func sentence(tag string, n int) string {
	s := strings.ToUpper(tag[:1]) + tag[1:]
	for utf8.RuneCountInString(s) < n-1 {
		s += " word"
	}
	return string([]rune(s)[:n-1]) + "."
}

func TestSplitSpeechShortTextIsOneSegment(t *testing.T) {
	for _, text := range []string{
		"The quick brown fox jumps over the lazy dog.",
		"  padded with space \n",
		"Dr. Smith paid $42.50 for 3.5 kg of coffee at 9:30 a.m., which is roughly 15% more than last year. He was pleased.",
		strings.Repeat("é", SpeechSegmentChars), // code points, not bytes
	} {
		got := SplitSpeech(text)
		if len(got) != 1 || got[0] != strings.TrimSpace(text) {
			t.Errorf("SplitSpeech(%q) = %q, want the text itself", text, got)
		}
	}
	for _, blank := range []string{"", "   ", "\n\t \n"} {
		if got := SplitSpeech(blank); len(got) != 0 {
			t.Errorf("SplitSpeech(%q) = %q, want nothing to speak", blank, got)
		}
	}
}

// Whole sentences stay together, and a segment is as long as it can be:
// the cut is at the last sentence end within the limit.
func TestSplitSpeechCutsAtTheLastSentenceEnd(t *testing.T) {
	a, b, c, d := sentence("alpha", 120), sentence("bravo", 120), sentence("charlie", 120), sentence("delta", 80)
	got := SplitSpeech(a + " " + b + " " + c + "\n\n" + d)
	want := []string{a + " " + b, c + "\n\n" + d}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("got %d segments:\n%q\nwant\n%q", len(got), got, want)
	}
	// A line break is a sentence end even without punctuation.
	title := "A heading without a full stop " + strings.Repeat("x", 100)
	body := sentence("body", 250)
	if got := SplitSpeech(title + "\n" + body); len(got) != 2 || got[0] != title || got[1] != body {
		t.Errorf("heading and body: %q", got)
	}
}

// What must never be cut apart, because the cut would change how it is
// read: an abbreviation and its word, a decimal, an initial, a time. Each
// case puts the tempting full stop where a careless splitter would cut.
func TestSplitSpeechDoesNotCutAbbreviationsOrNumbers(t *testing.T) {
	pad := func(n int) string { return sentence("padding", n) }
	for name, tc := range map[string]struct {
		text   string
		whole  string // must survive inside one segment
		pieces int
	}{
		"a title":         {pad(280) + " We asked Dr. Smith about it. " + pad(200), "Dr. Smith", 2},
		"a decimal":       {pad(270) + " The dose is 3.5 milligrams a day. " + pad(200), "3.5 milligrams", 2},
		"money":           {pad(270) + " It cost $42.50 in all. " + pad(200), "$42.50 in", 2},
		"a time":          {pad(270) + " We met at 9:30 a.m. on Tuesday. " + pad(200), "a.m. on", 2},
		"latin":           {pad(265) + " Bring fruit, e.g. apples or pears. " + pad(200), "e.g. apples", 2},
		"initials":        {pad(270) + " Written by J. K. Rowling in 1997. " + pad(200), "J. K. Rowling", 2},
		"a country":       {pad(270) + " The U.S. Army said so. " + pad(200), "U.S. Army", 2},
		"a number name":   {pad(275) + " See No. 5 on the list. " + pad(200), "No. 5", 2},
		"thousands":       {pad(275) + " About 1,250 people came. " + pad(200), "1,250 people", 2},
		"a web address":   {pad(260) + " Visit https://teraflock.com/docs today. " + pad(200), "https://teraflock.com/docs", 2},
		"quoted speech":   {pad(275) + ` "Stop!" he said loudly. ` + pad(200), `"Stop!" he said`, 2},
		"lower case next": {pad(275) + " It is approx. five metres. " + pad(200), "approx. five", 2},
		"an ellipsis":     {pad(280) + " Well... maybe not today. " + pad(200), "Well... maybe", 2},
	} {
		got := SplitSpeech(tc.text)
		found := false
		for _, seg := range got {
			found = found || strings.Contains(seg, tc.whole)
		}
		if !found || len(got) != tc.pieces {
			t.Errorf("%s: %q was cut apart (or %d segments instead of %d):\n%q", name, tc.whole, len(got), tc.pieces, got)
		}
	}
}

// A sentence longer than a segment is cut at a clause break; without
// one, at white space; and a stretch with no white space is left whole.
func TestSplitSpeechLongSentences(t *testing.T) {
	clause := strings.Repeat("word ", 40) + "and then, " + strings.Repeat("more ", 45) + "until the end."
	got := SplitSpeech(clause)
	if len(got) != 2 || !strings.HasSuffix(got[0], "and then,") || !strings.HasPrefix(got[1], "more") {
		t.Errorf("a long sentence with a comma: %q", got)
	}

	noPunct := strings.TrimSpace(strings.Repeat("lorem ipsum dolor sit amet ", 60)) // 1,619 characters
	for n, seg := range SplitSpeech(noPunct) {
		if utf8.RuneCountInString(seg) > SpeechSegmentChars {
			t.Errorf("segment %d of unpunctuated text has %d characters", n, utf8.RuneCountInString(seg))
		}
	}
	// The last-resort cut still keeps "Dr. | Smith" and "1 | 000" together.
	tricky := strings.Repeat("a", 290) + " Dr. Smith " + strings.Repeat("b", 290) + " 1 000 " + strings.Repeat("c", 280)
	joined := strings.Join(SplitSpeech(tricky), "|")
	if strings.Contains(joined, "Dr.|Smith") || strings.Contains(joined, "1|000") {
		t.Errorf("a white-space cut parted an abbreviation or a number: %s", joined)
	}

	// 2,000 characters without a space are one word: never cut.
	word := "X" + strings.Repeat("x", 1999)
	if got := SplitSpeech("Before it. " + word + " After it."); len(got) != 3 || got[1] != word {
		t.Errorf("an unbroken word was cut: %d segments", len(got))
	}
}

// For any text: nothing but white space is lost or changed, no segment
// is cut inside a word, no segment is empty, every segment that could be
// short is, and the same text always gives the same segments.
func TestSplitSpeechInvariants(t *testing.T) {
	rng := rand.New(rand.NewSource(7)) //nolint:gosec // a fixed seed: the same texts every run
	words := []string{"the", "Dr.", "3.5", "a.m.", "e.g.", "U.S.", "node", "coordinator,", "runs;", "Tokyo.", "Why?", "No!", "$42.50", "1,250", "—", "ledger:", "über", "naïve", "(yes)", `"quoted."`, "x\ny", "end.\n\n", strings.Repeat("z", 40)}
	for round := 0; round < 300; round++ {
		var b strings.Builder
		for n := rng.Intn(400); n >= 0; n-- {
			b.WriteString(words[rng.Intn(len(words))])
			b.WriteString([]string{" ", " ", "  ", "\n"}[rng.Intn(4)])
		}
		text := b.String()
		got := SplitSpeech(text)
		if again := SplitSpeech(text); strings.Join(again, "\x00") != strings.Join(got, "\x00") {
			t.Fatalf("round %d: two splits of one text differ", round)
		}
		if strings.Join(strings.Fields(strings.Join(got, " ")), " ") != strings.Join(strings.Fields(text), " ") {
			t.Fatalf("round %d: the segments are not the text:\n%q\n%q", round, text, got)
		}
		for n, seg := range got {
			size := utf8.RuneCountInString(seg)
			if seg == "" || seg != strings.TrimSpace(seg) {
				t.Fatalf("round %d: segment %d is empty or padded: %q", round, n, seg)
			}
			if size > SpeechSegmentChars && strings.IndexFunc(seg, unicode.IsSpace) >= 0 && utf8.RuneCountInString(strings.Fields(seg)[0]) <= SpeechSegmentChars {
				t.Fatalf("round %d: segment %d has %d characters and could have been cut: %q", round, n, size, seg)
			}
		}
	}
}
