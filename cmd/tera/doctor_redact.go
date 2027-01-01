package main

// What a support bundle must never carry: keys, tokens, claim codes and
// passwords. Every file of the bundle goes through one redactor, and the
// files that hold secrets are never added at all (doctor_bundle.go).

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"unicode/utf16"

	"github.com/teraflock/flockd/internal/enroll"
	"github.com/teraflock/flockd/internal/localapi/client"
)

const redacted = "[removed]"

// secretName is the end of a setting's or field's name that holds one.
const secretName = `(?:[\w.-]*[_.-])?(?:token|secret|passwords?|passwd|api[_-]?key|private[_-]?key|claim[_-]?code|claim[_-]?verifier|code[_-]?verifier|authorization)`

var (
	rePrivateKey = regexp.MustCompile(`(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\z)`)
	reAuthScheme = regexp.MustCompile(`(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{6,}`)
	rePrefixed   = regexp.MustCompile(`\b(?:flock_|sk-)[A-Za-z0-9_-]{8,}`)
	reFlag       = regexp.MustCompile(`(?i)(--?(?:claim-code|token)(?:=|\s+|</string>\s*<string>))[^\s<>"']+`)
	// name = value, name: value, "name": "value", name='value'
	reNamed    = regexp.MustCompile(`(?i)\b(` + secretName + `["']?\s*[:=]\s*)("(?:[^"\\\n]|\\.)*"|'[^'\n]*'|[^\s,;"'&}<>]+)`)
	rePerToken = regexp.MustCompile(`(?i)per_token["']?\s*[:=]\s*$`)
	// scheme://user:password@host
	reUserinfo = regexp.MustCompile(`([A-Za-z][A-Za-z0-9+.-]*://)[^/\s@"'<>]+@`)
	// Parameters of a link that grant something: presigned downloads,
	// invites and sign-in links.
	reQuery = regexp.MustCompile(`(?i)([?&#](?:x-amz-signature|x-amz-credential|x-amz-security-token|signature|sig|token|invite|code|state|key|code_challenge)=)[^&\s"'<>]+`)
)

// redactURLs removes user names, passwords and granting parameters from
// the links in s.
func redactURLs(s string) string {
	s = reUserinfo.ReplaceAllString(s, "${1}"+redacted+"@")
	return reQuery.ReplaceAllString(s, "${1}"+redacted)
}

// redactor cleans the text of every file in a bundle.
type redactor struct {
	// secrets are this install's own, removed wherever they appear and
	// however they are spelled around.
	secrets []string
	home    *regexp.Regexp
}

// newRedactor reads this install's token and pending claim code, so that
// they can be removed by value. The node key is never opened: it is never
// added to a bundle, and any private key in PEM form is removed.
func newRedactor(dataDir, home, goos string, more ...string) *redactor {
	r := &redactor{}
	for _, p := range []string{
		filepath.Join(dataDir, client.TokenFile), enroll.ClaimCodePath(dataDir), enroll.ClaimVerifierPath(dataDir),
	} {
		if raw, err := os.ReadFile(p); err == nil {
			more = append(more, string(raw))
		}
	}
	for _, s := range more {
		if s = strings.TrimSpace(s); len(s) >= 6 {
			r.secrets = append(r.secrets, s)
		}
	}
	// Longest first: one may contain another.
	sort.Slice(r.secrets, func(i, j int) bool { return len(r.secrets[i]) > len(r.secrets[j]) })
	r.home = homePattern(home, goos)
	return r
}

// homePattern matches the home directory, which carries the user's name,
// as it is spelled in plain text and in JSON or TOML strings.
func homePattern(home, goos string) *regexp.Regexp {
	home = strings.TrimRight(home, `/\`)
	if len(home) < 4 {
		return nil
	}
	sep := `/`
	expr := regexp.QuoteMeta(home)
	if goos == "windows" {
		sep = `[/\\]+`
		var parts []string
		for _, p := range strings.FieldsFunc(home, func(r rune) bool { return r == '/' || r == '\\' }) {
			parts = append(parts, regexp.QuoteMeta(p))
		}
		expr = `(?i)` + strings.Join(parts, sep)
	}
	return regexp.MustCompile(expr + `(` + sep + `|[^\w.-]|$)`)
}

// clean removes secrets from a file's text. It also decodes UTF-16 (the
// Windows task definition), which no pattern would match.
func (r *redactor) clean(raw []byte) []byte {
	s := string(decodeUTF16(raw))
	for _, v := range r.secrets {
		s = strings.ReplaceAll(s, v, redacted)
	}
	s = rePrivateKey.ReplaceAllString(s, redacted)
	s = reAuthScheme.ReplaceAllString(s, "${1} "+redacted)
	s = reNamed.ReplaceAllStringFunc(s, func(m string) string {
		g := reNamed.FindStringSubmatch(m)
		if rePerToken.MatchString(g[1]) {
			return m // a measurement ("kv_kb_per_token=36"), not a token
		}
		if v := g[2]; v[0] == '"' || v[0] == '\'' {
			return g[1] + v[:1] + redacted + v[:1]
		}
		return g[1] + redacted
	})
	s = reFlag.ReplaceAllString(s, "${1}"+redacted)
	s = rePrefixed.ReplaceAllString(s, redacted)
	s = redactURLs(s)
	if r.home != nil {
		s = r.home.ReplaceAllString(s, "~${1}")
	}
	return []byte(s)
}

// decodeUTF16 turns text with a UTF-16 byte order mark into UTF-8 and
// returns anything else unchanged.
func decodeUTF16(raw []byte) []byte {
	var order binary.ByteOrder
	switch {
	case bytes.HasPrefix(raw, []byte{0xFF, 0xFE}):
		order = binary.LittleEndian
	case bytes.HasPrefix(raw, []byte{0xFE, 0xFF}):
		order = binary.BigEndian
	default:
		return raw
	}
	raw = raw[2:]
	units := make([]uint16, len(raw)/2)
	for i := range units {
		units[i] = order.Uint16(raw[2*i:])
	}
	return []byte(string(utf16.Decode(units)))
}
