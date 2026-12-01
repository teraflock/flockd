package runtime

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"
)

// ErrNoRuntimeFamily is returned for a model whose runtime family this
// node does not have: no adapter is registered under that name (the
// family is not configured here, or this daemon predates it). Test with
// errors.Is.
var ErrNoRuntimeFamily = errors.New("runtime: runtime family not available on this node")

// Registry is the runtime families a node runs, by name. It is itself a
// Runtime: a model is loaded by the adapter of its family
// (ModelSpec.RuntimeFamily), so everything that loads models keeps
// talking to one Runtime however many families there are.
type Registry struct {
	mu       sync.RWMutex
	families map[string]Runtime
}

// NewRegistry returns an empty registry.
func NewRegistry() *Registry { return &Registry{families: map[string]Runtime{}} }

// Register makes r the adapter of family. A later Register for the same
// family replaces it.
func (g *Registry) Register(family string, r Runtime) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.families[family] = r
}

// Family returns the adapter of a family.
func (g *Registry) Family(family string) (Runtime, bool) {
	g.mu.RLock()
	defer g.mu.RUnlock()
	r, ok := g.families[family]
	return r, ok
}

// Families lists the registered family names, sorted.
func (g *Registry) Families() []string {
	g.mu.RLock()
	defer g.mu.RUnlock()
	out := make([]string, 0, len(g.families))
	for name := range g.families {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

func (g *Registry) adapter(m ModelSpec) (Runtime, error) {
	family := m.RuntimeFamily()
	r, ok := g.Family(family)
	if !ok {
		return nil, fmt.Errorf("%w: %s needs runtime %q, this node runs %s",
			ErrNoRuntimeFamily, m.ID, family, strings.Join(g.Families(), ", "))
	}
	return r, nil
}

// Load implements Runtime.
func (g *Registry) Load(ctx context.Context, m ModelSpec, res ResourceBudget) (Instance, error) {
	r, err := g.adapter(m)
	if err != nil {
		return nil, err
	}
	return r.Load(ctx, m, res)
}

// SupportsModel implements ModelSupporter: a model of a family this node
// does not have is refused before anything is downloaded for it, and one
// of a family it has is put to that family's own check, when it has one.
func (g *Registry) SupportsModel(ctx context.Context, m ModelSpec) error {
	r, err := g.adapter(m)
	if err != nil {
		return err
	}
	if sup, ok := r.(ModelSupporter); ok {
		return sup.SupportsModel(ctx, m)
	}
	return nil
}

// PrepareRuntime implements RuntimePreparer for the family of m, when
// that family has something to prepare. A family this node does not have
// is not an error here: Load says so.
func (g *Registry) PrepareRuntime(ctx context.Context, m ModelSpec) error {
	r, err := g.adapter(m)
	if err != nil {
		return nil
	}
	if p, ok := r.(RuntimePreparer); ok {
		return p.PrepareRuntime(ctx, m)
	}
	return nil
}

// FamilyMock is the family the in-process mock runtime reports: it is
// not llama.cpp and must never be advertised as if it were.
const FamilyMock = "mock"

// FamilyIdentified is implemented by an Instance that knows which runtime
// family serves it. One that does not is a llama.cpp instance (or the
// mock), as every instance was before there was more than one family.
type FamilyIdentified interface {
	RuntimeFamily() string
}

// FamilyOf is the runtime family of a loaded instance.
func FamilyOf(inst Instance) string {
	if f, ok := inst.(FamilyIdentified); ok {
		if name := f.RuntimeFamily(); name != "" {
			return name
		}
	}
	return FamilyLlamaCpp
}
