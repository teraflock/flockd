package quietexec

import (
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// directExec lists the files that build for Windows and may still call
// os/exec themselves, each with the reason it is safe.
var directExec = map[string]string{
	"internal/quietexec/quietexec.go":          "the wrapper itself",
	"internal/runtime/supervise/supervisor.go": "llama-server and the media runtimes: childSysProcAttr sets CREATE_NO_WINDOW and a process group",
	"internal/browser/browser.go":              "rundll32 is a windowed program, not a console one: no console is created for it",
}

// A helper started with plain os/exec from the console-less daemon opens
// a console window on the operator's screen (see the package comment).
// This fails when a file that is part of the Windows build starts a
// process without going through CommandContext.
func TestWindowsBuildStartsHelpersQuietly(t *testing.T) {
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	ctxt := build.Default
	ctxt.GOOS, ctxt.GOARCH, ctxt.CgoEnabled = "windows", "amd64", false

	checked := 0
	seen := map[string]bool{}
	for _, top := range []string{"cmd", "internal"} {
		err := filepath.WalkDir(filepath.Join(root, top), func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			name := d.Name()
			if d.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
				return nil
			}
			if ok, err := ctxt.MatchFile(filepath.Dir(path), name); err != nil || !ok {
				return err
			}
			rel, _ := filepath.Rel(root, path)
			rel = filepath.ToSlash(rel)
			checked++
			calls := execCalls(t, path)
			if len(calls) == 0 {
				return nil
			}
			seen[rel] = true
			if _, allowed := directExec[rel]; allowed {
				return nil
			}
			for _, c := range calls {
				t.Errorf("%s:%d: %s starts a process with os/exec; on Windows that opens a console window from the daemon. Use quietexec.CommandContext", rel, c.line, c.fn)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if checked < 50 {
		t.Fatalf("only %d files checked: the walk is not seeing the module", checked)
	}
	for rel := range directExec {
		if !seen[rel] {
			t.Errorf("%s is listed as calling os/exec directly but no longer does: remove it from directExec", rel)
		}
	}
}

type execCall struct {
	fn   string
	line int
}

// execCalls finds exec.Command / exec.CommandContext calls in one file,
// under whatever name the file imports os/exec.
func execCalls(t *testing.T, path string) []execCall {
	t.Helper()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, path, nil, parser.SkipObjectResolution)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	local := ""
	for _, imp := range f.Imports {
		if p, _ := strconv.Unquote(imp.Path.Value); p == "os/exec" {
			local = "exec"
			if imp.Name != nil {
				local = imp.Name.Name
			}
		}
	}
	if local == "" {
		return nil
	}
	var out []execCall
	ast.Inspect(f, func(n ast.Node) bool {
		sel, ok := n.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		if id, ok := sel.X.(*ast.Ident); ok && id.Name == local && (sel.Sel.Name == "Command" || sel.Sel.Name == "CommandContext") {
			out = append(out, execCall{fn: local + "." + sel.Sel.Name, line: fset.Position(sel.Pos()).Line})
		}
		return true
	})
	return out
}

// PowerShell is not started by anything that ships. A hidden PowerShell
// child of an unsigned program is what antivirus behaviour models are
// trained on (Defender removed the desktop app on a Windows machine on
// 2026-11-28), it starts slowly, and it is switched off or restricted on
// managed machines. The two things it was used for have direct
// replacements: internal/svc reads the task state from schtasks and
// internal/hardware lists display adapters through the device installer.
func TestNothingStartsPowerShell(t *testing.T) {
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	for _, top := range []string{"cmd", "internal"} {
		err := filepath.WalkDir(filepath.Join(root, top), func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			name := d.Name()
			if d.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
				return nil
			}
			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, path, nil, parser.SkipObjectResolution)
			if err != nil {
				return err
			}
			rel, _ := filepath.Rel(root, path)
			ast.Inspect(f, func(n ast.Node) bool {
				lit, ok := n.(*ast.BasicLit)
				if !ok || lit.Kind != token.STRING {
					return true
				}
				text := strings.ToLower(lit.Value)
				if strings.Contains(text, "powershell") || strings.Contains(text, "pwsh") {
					t.Errorf("%s:%d: a string names PowerShell (%s); nothing that ships may start it", filepath.ToSlash(rel), fset.Position(lit.Pos()).Line, lit.Value)
				}
				return true
			})
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}
