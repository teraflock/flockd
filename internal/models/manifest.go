// Package models manages the local model cache: catalog manifests
// (teraflock/models format), resumable GGUF downloads with SHA256
// verification, and LRU eviction under the operator's disk budget.
package models

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	typesv1 "github.com/teraflock/proto/gen/go/flock/types/v1"
	"gopkg.in/yaml.v3"

	rt "github.com/teraflock/flockd/internal/runtime"
)

// Catalog is the manifest format of the teraflock/models repo
// (catalog/*.yaml). JSON is accepted too.
type Catalog struct {
	Models []CatalogModel `yaml:"models" json:"models"`
	// MediaModels is where the published catalog keeps its speech and
	// image entries, in the same shape: a daemon that predates media
	// output reads `models` alone and would list one found there as a
	// chat model. ParseCatalog moves them into Models; nothing else reads
	// this field.
	MediaModels []CatalogModel `yaml:"media_models,omitempty" json:"media_models,omitempty"`
}

// CatalogModel is one curated model entry.
type CatalogModel struct {
	ID string `yaml:"id" json:"id"`
	// DisplayName is the human-readable name (incl. quant) UIs show —
	// ids are ambiguous now that model lines carry point versions
	// (qwen3-8b vs qwen3.8-27b). Empty in pre-field catalogs.
	DisplayName   string  `yaml:"display_name" json:"display_name"`
	Family        string  `yaml:"family" json:"family"`
	ParamsB       float64 `yaml:"params_b" json:"params_b"`
	Quant         string  `yaml:"quant" json:"quant"`
	SHA256        string  `yaml:"sha256" json:"sha256"`
	MinVRAMMB     uint64  `yaml:"min_vram_mb" json:"min_vram_mb"`
	MinRAMMB      uint64  `yaml:"min_ram_mb" json:"min_ram_mb"`
	License       string  `yaml:"license" json:"license"`
	ArtifactURL   string  `yaml:"artifact_url" json:"artifact_url"`
	SizeBytes     uint64  `yaml:"size_bytes" json:"size_bytes"`
	PayoutClass   string  `yaml:"payout_class" json:"payout_class"`
	ContextLength uint32  `yaml:"context_length" json:"context_length"`
	Embeddings    bool    `yaml:"embeddings" json:"embeddings"`
	// OnDemandBytes is the part of SizeBytes the runtime reads from disk
	// as it needs it and never holds whole in memory: a row-lookup table
	// such as Qwen4's per-layer token embedding (11.5 GB of a 32.9 GB
	// download). The memory estimate charges a fraction of it
	// (memory.ResidentBytes). 0, and absent from catalogs that predate
	// the field: the whole file counts.
	OnDemandBytes uint64 `yaml:"on_demand_bytes" json:"on_demand_bytes,omitempty"`
	// Decision marks a typed decision model (served for /v1/systemone,
	// never for chat). Mutually exclusive with Embeddings; absent (false)
	// in catalogs that predate the field.
	Decision bool `yaml:"decision" json:"decision"`
	// Parts lists the shards of a sharded GGUF in series order
	// (<name>-00001-of-0000N.gguf ...), each with its own hash. Empty for a
	// single-file model. When set, ArtifactURL is empty, SizeBytes is the
	// total across parts and SHA256 is the composite id (CompositeSHA256),
	// never a file hash.
	Parts []CatalogPart `yaml:"parts" json:"parts,omitempty"`
	// Mmproj is the optional vision projector sidecar (mmproj-*.gguf)
	// llama-server takes via --mmproj; verified and stored like a part,
	// not counted in SizeBytes.
	Mmproj *CatalogPart `yaml:"mmproj" json:"mmproj,omitempty"`

	// Kind is what the model is served for: "chat" (the default),
	// "embedding", "decision", "speech" or "image" (proto design note
	// 2026-11-30-media-output). Empty in catalogs that predate the field:
	// the Embeddings / Decision booleans then say (ServedKind).
	Kind string `yaml:"kind" json:"kind,omitempty"`
	// Runtime is the runtime family that serves the model; "" is llamacpp.
	Runtime string `yaml:"runtime" json:"runtime,omitempty"`
	// Speech and Image say what a media model offers: what a request may
	// ask of it, and what the local API validates against. Required for
	// the kind of the same name, absent otherwise.
	Speech *CatalogSpeech `yaml:"speech" json:"speech,omitempty"`
	Image  *CatalogImage  `yaml:"image" json:"image,omitempty"`
	// Files are the further files the model needs, by role (the voices of
	// a speech model; the VAE and text encoders of an image model).
	// Verified and stored like the main artifact, beside it under their
	// upstream names; not counted in SizeBytes, as Mmproj is not.
	Files []CatalogFile `yaml:"files" json:"files,omitempty"`
}

// CatalogSpeech is the `speech` block of a speech model.
type CatalogSpeech struct {
	Voices     []string `yaml:"voices" json:"voices"`
	Formats    []string `yaml:"formats" json:"formats"` // what the runtime encodes for this model
	SampleRate int      `yaml:"sample_rate" json:"sample_rate"`
}

// CatalogImage is the `image` block of an image model. Steps and Guidance
// are fixed per model: the price assumes them, so a request cannot set
// them.
type CatalogImage struct {
	Sizes       []string `yaml:"sizes" json:"sizes"` // "<width>x<height>"
	DefaultSize string   `yaml:"default_size" json:"default_size"`
	Steps       int      `yaml:"steps" json:"steps"`
	Guidance    float64  `yaml:"guidance" json:"guidance"`
	// DistilledGuidance is optional: guidance-distilled models (FLUX) only.
	DistilledGuidance float64  `yaml:"distilled_guidance" json:"distilled_guidance,omitempty"`
	Formats           []string `yaml:"formats" json:"formats"`
}

// CatalogFile is one further pinned file of a model, with the role the
// runtime uses it for. Same names as the proto ArtifactFile.
type CatalogFile struct {
	Role      string `yaml:"role" json:"role"`
	URL       string `yaml:"url" json:"url"`
	SHA256    string `yaml:"sha256" json:"sha256"`
	SizeBytes uint64 `yaml:"size_bytes" json:"size_bytes"`
}

// The kinds a catalog entry can have (CatalogModel.Kind).
const (
	KindChat      = "chat"
	KindEmbedding = "embedding"
	KindDecision  = "decision"
	KindSpeech    = "speech"
	KindImage     = "image"
)

// DefaultRuntime is the runtime family of an entry that names none.
const DefaultRuntime = "llamacpp"

// ServedKind is what the model is served for: Kind when the catalog
// states it, else what the Embeddings / Decision booleans say. A kind
// this daemon does not know is returned as written (Usable refuses it).
func (m CatalogModel) ServedKind() string {
	if k := strings.ToLower(strings.TrimSpace(m.Kind)); k != "" {
		return k
	}
	switch {
	case m.Decision:
		return KindDecision
	case m.Embeddings:
		return KindEmbedding
	default:
		return KindChat
	}
}

// Media reports whether the entry is a speech or image model.
func (m CatalogModel) Media() bool {
	k := m.ServedKind()
	return k == KindSpeech || k == KindImage
}

// RuntimeFamily is the runtime family that serves the model.
func (m CatalogModel) RuntimeFamily() string {
	if m.Runtime == "" {
		return DefaultRuntime
	}
	return m.Runtime
}

// ErrUnusableEntry marks a catalog entry this daemon cannot serve as
// written: a kind it does not know (a catalog newer than the daemon), or
// a media model whose description is incomplete. The entry stays in the
// catalog, so one bad or too-new entry never costs a node the rest; it
// is refused when something tries to place or load it.
var ErrUnusableEntry = errors.New("models: catalog entry cannot be served by this daemon")

// Usable reports whether the daemon can serve the entry as the catalog
// describes it; the error wraps ErrUnusableEntry and says what is wrong.
func (m CatalogModel) Usable() error {
	bad := func(format string, a ...any) error {
		return fmt.Errorf("%w: %s: %s", ErrUnusableEntry, m.ID, fmt.Sprintf(format, a...))
	}
	kind := m.ServedKind()
	// The flags are only held to a kind the catalog states: an entry from
	// before the field is whatever its flags say, as it always was.
	stated := strings.TrimSpace(m.Kind) != ""
	switch kind {
	case KindChat:
		if stated && (m.Embeddings || m.Decision) {
			return bad("kind is chat but the entry is flagged embeddings or decision")
		}
	case KindEmbedding:
		if stated && (!m.Embeddings || m.Decision) {
			return bad("kind is embedding but the embeddings / decision flags disagree")
		}
	case KindDecision:
		if stated && (!m.Decision || m.Embeddings) {
			return bad("kind is decision but the embeddings / decision flags disagree")
		}
	case KindSpeech, KindImage:
		if m.Embeddings || m.Decision {
			return bad("a %s model sets neither embeddings nor decision", kind)
		}
	default:
		return bad("model kind %q is not known to this daemon (a newer catalog?)", m.Kind)
	}
	if (m.Speech != nil) != (kind == KindSpeech) {
		return bad("the speech block goes with kind speech, and only with it")
	}
	if (m.Image != nil) != (kind == KindImage) {
		return bad("the image block goes with kind image, and only with it")
	}
	if s := m.Speech; s != nil {
		if len(s.Voices) == 0 || len(s.Formats) == 0 || s.SampleRate <= 0 {
			return bad("speech needs voices, formats and a sample_rate")
		}
		for _, f := range s.Formats {
			if !slices.Contains(SpeechFormats, f) {
				return bad("speech format %q is not one of %s", f, strings.Join(SpeechFormats, ", "))
			}
		}
	}
	if im := m.Image; im != nil {
		if len(im.Sizes) == 0 || len(im.Formats) == 0 || im.Steps <= 0 {
			return bad("image needs sizes, formats and steps")
		}
		for _, size := range im.Sizes {
			if _, _, ok := rt.ParseSize(size); !ok {
				return bad("image size %q is not <width>x<height>", size)
			}
		}
		if !slices.Contains(im.Sizes, im.DefaultSize) {
			return bad("image default_size %q is not one of its sizes", im.DefaultSize)
		}
		for _, f := range im.Formats {
			if !slices.Contains(ImageFormats, f) {
				return bad("image format %q is not one of %s", f, strings.Join(ImageFormats, ", "))
			}
		}
	}
	roles := map[string]bool{}
	for _, f := range m.Files {
		if f.Role == "" || f.URL == "" || f.SHA256 == "" {
			return bad("every file needs a role, a url and a sha256")
		}
		if roles[f.Role] {
			return bad("two files with role %q", f.Role)
		}
		roles[f.Role] = true
	}
	return nil
}

// SpeechFormats and ImageFormats are the formats the public API knows.
var (
	SpeechFormats = []string{"wav", "pcm", "mp3", "opus", "flac"}
	ImageFormats  = []string{"png", "jpeg"}
)

// SpeechModel is the entry's speech description for the runtime; nil for
// any other kind.
func (m CatalogModel) SpeechModel() *rt.SpeechModel {
	if m.Speech == nil || m.ServedKind() != KindSpeech {
		return nil
	}
	return &rt.SpeechModel{Voices: slices.Clone(m.Speech.Voices), Formats: slices.Clone(m.Speech.Formats), SampleRate: m.Speech.SampleRate}
}

// ImageModel is the entry's image description for the runtime; nil for
// any other kind.
func (m CatalogModel) ImageModel() *rt.ImageModel {
	if m.Image == nil || m.ServedKind() != KindImage {
		return nil
	}
	return &rt.ImageModel{Sizes: slices.Clone(m.Image.Sizes), DefaultSize: m.Image.DefaultSize,
		Steps: m.Image.Steps, Guidance: m.Image.Guidance, DistilledGuidance: m.Image.DistilledGuidance,
		Formats: slices.Clone(m.Image.Formats)}
}

// protoKind is the wire spelling of the entry's kind; UNSPECIFIED for one
// this daemon does not know.
func (m CatalogModel) protoKind() typesv1.ModelKind {
	switch m.ServedKind() {
	case KindChat:
		return typesv1.ModelKind_MODEL_KIND_CHAT
	case KindEmbedding:
		return typesv1.ModelKind_MODEL_KIND_EMBEDDING
	case KindDecision:
		return typesv1.ModelKind_MODEL_KIND_DECISION
	case KindSpeech:
		return typesv1.ModelKind_MODEL_KIND_SPEECH
	case KindImage:
		return typesv1.ModelKind_MODEL_KIND_IMAGE
	}
	return typesv1.ModelKind_MODEL_KIND_UNSPECIFIED
}

// CatalogPart is one pinned file of a multi-file artifact: a GGUF shard or
// the mmproj sidecar. Same three names as the proto ArtifactPart and the
// catalog YAML so nothing is renamed between them.
type CatalogPart struct {
	URL       string `yaml:"url" json:"url"`
	SHA256    string `yaml:"sha256" json:"sha256"`
	SizeBytes uint64 `yaml:"size_bytes" json:"size_bytes"`
}

func (p CatalogPart) proto() *typesv1.ArtifactPart {
	return &typesv1.ArtifactPart{Url: p.URL, Sha256: p.SHA256, SizeBytes: p.SizeBytes}
}

// Spec converts a catalog entry to the proto ModelSpec.
func (m CatalogModel) Spec() *typesv1.ModelSpec {
	spec := &typesv1.ModelSpec{
		Id:            m.ID,
		Family:        m.Family,
		ParamsB:       m.ParamsB,
		Quant:         m.Quant,
		Sha256:        m.SHA256,
		MinVramMb:     m.MinVRAMMB,
		MinRamMb:      m.MinRAMMB,
		License:       m.License,
		ArtifactUrl:   m.ArtifactURL,
		SizeBytes:     m.SizeBytes,
		PayoutClass:   m.PayoutClass,
		ContextLength: m.ContextLength,
		Embeddings:    m.Embeddings,
		Decision:      m.Decision,
		Kind:          m.protoKind(),
		Runtime:       m.Runtime,
	}
	for _, f := range m.Files {
		spec.Files = append(spec.Files, &typesv1.ArtifactFile{Role: f.Role, Url: f.URL, Sha256: f.SHA256, SizeBytes: f.SizeBytes})
	}
	for _, p := range m.Parts {
		spec.Parts = append(spec.Parts, p.proto())
	}
	if m.Mmproj != nil {
		spec.Mmproj = m.Mmproj.proto()
	}
	return spec
}

// ParseCatalog decodes YAML or JSON manifest bytes.
func ParseCatalog(raw []byte) (*Catalog, error) {
	var c Catalog
	trimmed := strings.TrimSpace(string(raw))
	if strings.HasPrefix(trimmed, "{") {
		if err := json.Unmarshal(raw, &c); err != nil {
			return nil, fmt.Errorf("models: parse json catalog: %w", err)
		}
	} else if err := yaml.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("models: parse yaml catalog: %w", err)
	}
	// One list from here on. An entry under media_models that names no
	// kind is dropped (appended, it would pass for a chat model, which is
	// the one thing that key exists to prevent), and so is one whose id
	// `models` already has.
	seen := map[string]bool{}
	for _, m := range c.Models {
		seen[m.ID] = true
	}
	for _, m := range c.MediaModels {
		if m.Kind == "" || seen[m.ID] {
			continue
		}
		seen[m.ID] = true
		c.Models = append(c.Models, m)
	}
	c.MediaModels = nil
	for _, m := range c.Models {
		if m.ID == "" || m.SHA256 == "" {
			return nil, fmt.Errorf("models: catalog entry missing id or sha256: %+v", m)
		}
	}
	return &c, nil
}

// LoadCatalog reads a catalog from a local path or URL (one must be set;
// path wins).
func LoadCatalog(ctx context.Context, path, url string, client *http.Client) (*Catalog, error) {
	c, _, err := FetchCatalog(ctx, path, url, client, CatalogStamp{})
	return c, err
}

// CatalogStamp is the HTTP validators of a fetched catalog (ETag and
// Last-Modified). Handing the last stamp back to FetchCatalog makes the
// request conditional, so a periodic refresh of an unchanged catalog costs
// a 304 instead of the whole document.
type CatalogStamp struct {
	ETag         string
	LastModified string
}

// ErrCatalogNotModified is returned by FetchCatalog when the server says
// the catalog still matches the stamp it was given.
var ErrCatalogNotModified = errors.New("models: catalog not modified")

// FetchCatalog is LoadCatalog with conditional requests. prev is the stamp
// of the copy the caller already holds (zero = unconditional); when the
// server answers 304 the error is ErrCatalogNotModified and the caller
// keeps its copy. A local path is always re-read.
func FetchCatalog(ctx context.Context, path, url string, client *http.Client, prev CatalogStamp) (*Catalog, CatalogStamp, error) {
	if path != "" {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, CatalogStamp{}, fmt.Errorf("models: read catalog %s: %w", path, err)
		}
		c, err := ParseCatalog(raw)
		return c, CatalogStamp{}, err
	}
	if url == "" {
		return nil, CatalogStamp{}, fmt.Errorf("models: no catalog configured (set models.manifest_path or models.manifest_url)")
	}
	if client == nil {
		client = &http.Client{Timeout: time.Minute}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, CatalogStamp{}, fmt.Errorf("models: catalog request: %w", err)
	}
	if prev.ETag != "" {
		req.Header.Set("If-None-Match", prev.ETag)
	}
	if prev.LastModified != "" {
		req.Header.Set("If-Modified-Since", prev.LastModified)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, CatalogStamp{}, fmt.Errorf("models: fetch catalog: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotModified && prev != (CatalogStamp{}) {
		return nil, prev, ErrCatalogNotModified
	}
	if resp.StatusCode != http.StatusOK {
		return nil, CatalogStamp{}, fmt.Errorf("models: fetch catalog: status %s", resp.Status)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return nil, CatalogStamp{}, fmt.Errorf("models: read catalog body: %w", err)
	}
	c, err := ParseCatalog(raw)
	if err != nil {
		return nil, CatalogStamp{}, err
	}
	return c, CatalogStamp{ETag: resp.Header.Get("ETag"), LastModified: resp.Header.Get("Last-Modified")}, nil
}

// ManifestID is the catalog manifest a flat entry was emitted from: flat
// ids are `<manifest id>-<quant lowercased>` (models repo, tools/validate
// EmitFlat), and the manifest id is what the public `flock/<id>` alias
// names. "" when the id does not have that shape (an operator's own
// model).
func (m CatalogModel) ManifestID() string {
	return ManifestIDOf(m.ID, m.Quant)
}

// ManifestIDOf is ManifestID for an id and quant held separately.
func ManifestIDOf(id, quant string) string {
	if quant == "" {
		return ""
	}
	base, ok := strings.CutSuffix(id, "-"+strings.ToLower(quant))
	if !ok || base == "" {
		return ""
	}
	return base
}

// Quants returns the entries emitted from one manifest, in catalog order:
// the first is the manifest's first quant, which is what the mesh
// gateway's `flock/<manifest id>` alias serves.
func (c *Catalog) Quants(manifestID string) []CatalogModel {
	if manifestID == "" {
		return nil
	}
	var out []CatalogModel
	for _, m := range c.Models {
		if m.ManifestID() == manifestID {
			out = append(out, m)
		}
	}
	return out
}

// Find returns the entry with the given id.
func (c *Catalog) Find(id string) (CatalogModel, bool) {
	for _, m := range c.Models {
		if m.ID == id {
			return m, true
		}
	}
	return CatalogModel{}, false
}
