package syntax

// File is the parsed Eos source module.
type File struct {
	ModuleName  string
	Source      []byte
	Decls       []Decl
	Diagnostics []Diagnostic
}

// Decl is a top-level declaration.
type Decl interface {
	declNode()
	DeclSpan() Span
}

// ParamDecl declares an externally bound model parameter.
type ParamDecl struct {
	Name        string
	Index       *IndexBinding // nil for a single parameter
	Type        TypeRef
	Binding     string
	Trainable   bool
	STE         bool
	Frozen      bool
	LoRARank    int
	LoRAAlpha   float64
	HasLoRA     bool
	QuantScheme string
	Span        Span
}

func (d *ParamDecl) declNode()      {}
func (d *ParamDecl) DeclSpan() Span { return d.Span }

// ConstDecl declares a compile-time constant. A plain or negated number sets
// Value; any other expression sets Expr and leaves Value empty.
type ConstDecl struct {
	Name    string
	Type    TypeRef
	HasType bool
	Value   string
	Expr    Expr
	Span    Span
}

func (d *ConstDecl) declNode()      {}
func (d *ConstDecl) DeclSpan() Span { return d.Span }

// CallableKind identifies a top-level callable declaration.
type CallableKind string

const (
	CallableKernel   CallableKind = "kernel"
	CallablePipeline CallableKind = "pipeline"
)

// CallableDecl is a kernel or pipeline declaration.
type CallableDecl struct {
	Kind    CallableKind
	Name    string
	Params  []Field
	Result  TypeRef
	Results []Field
	Body    []Stmt
	Span    Span
}

func (d *CallableDecl) declNode()      {}
func (d *CallableDecl) DeclSpan() Span { return d.Span }

// ConfigDecl declares values that are read from a checkpoint's JSON config.
type ConfigDecl struct {
	Name   string
	Fields []ConfigField
	Span   Span
}

func (d *ConfigDecl) declNode()      {}
func (d *ConfigDecl) DeclSpan() Span { return d.Span }

// ConfigField is one config value: its name, type, JSON key and default.
type ConfigField struct {
	Name    string
	Type    TypeRef      // empty when Pattern is set
	Pattern *PatternType // set for a pattern type
	Key     string       // JSON key; dots separate nested objects
	// Default is a literal: NumberExpr (with any "-" in Text), StringExpr,
	// BoolExpr or a ListExpr of literals. It is nil when the key is required.
	Default Expr
	Span    Span
}

// PatternType is the type of a config string with one letter per element.
type PatternType struct {
	Letters []PatternLetter
	Span    Span
}

// PatternLetter names one letter; Letter is the text found in the config and
// equals Name unless the source gives it.
type PatternLetter struct {
	Name   string
	Letter string
	Span   Span
}

// BlockDecl declares a reusable typed function over tensors and state.
type BlockDecl struct {
	Name   string
	Params []Field
	Result TypeRef
	Body   []Stmt
	Span   Span
}

func (d *BlockDecl) declNode()      {}
func (d *BlockDecl) DeclSpan() Span { return d.Span }

// StateMode says how a state changes from one token to the next.
type StateMode string

const (
	StateAppend StateMode = "append" // grows by one row per token
	StateCell   StateMode = "cell"   // overwritten
)

// StateDecl declares per-sequence state and its storage type.
type StateDecl struct {
	Name  string
	Index *IndexBinding // nil for a single state
	Mode  StateMode
	Type  TypeRef // Type.Name is the storage type, such as f16
	Span  Span
}

func (d *StateDecl) declNode()      {}
func (d *StateDecl) DeclSpan() Span { return d.Span }

// IndexBinding expands a parameter or state once per value: "[i in a..b if c]".
type IndexBinding struct {
	Var    string
	Range  Range
	Filter Expr // nil keeps every index
	Span   Span
}

// Range is the half-open interval "start..end".
type Range struct {
	Start Expr
	End   Expr
	Span  Span
}

// Field is a named parameter or result binding.
type Field struct {
	Name string
	Type TypeRef
	Span Span
}

// TypeRef is a parsed type reference.
type TypeRef struct {
	Name  string
	Shape []DimExpr
	Span  Span
}

// DimExpr is one dimension of a shape. Text is the source text. Expr is nil
// for a bare name or integer and holds the tree for any other expression.
type DimExpr struct {
	Text string
	Expr Expr
	Span Span
}

// Stmt is a statement in a callable body.
type Stmt interface {
	stmtNode()
	StmtSpan() Span
}

// LetStmt binds a local name.
type LetStmt struct {
	Name string
	Expr Expr
	Span Span
}

func (s *LetStmt) stmtNode()      {}
func (s *LetStmt) StmtSpan() Span { return s.Span }

// VarStmt binds a local name that later statements may rebind.
type VarStmt struct {
	Name string
	Expr Expr
	Span Span
}

func (s *VarStmt) stmtNode()      {}
func (s *VarStmt) StmtSpan() Span { return s.Span }

// AssignStmt rebinds a var or writes a state. Target is an IdentExpr, or an
// IndexExpr on an IdentExpr without slices.
type AssignStmt struct {
	Target Expr
	Value  Expr
	Span   Span
}

func (s *AssignStmt) stmtNode()      {}
func (s *AssignStmt) StmtSpan() Span { return s.Span }

// ForStmt repeats its body for each value of a compile-time range.
type ForStmt struct {
	Var   string
	Range Range
	Body  []Stmt
	Span  Span
}

func (s *ForStmt) stmtNode()      {}
func (s *ForStmt) StmtSpan() Span { return s.Span }

// ReturnStmt returns a value from the callable.
type ReturnStmt struct {
	Expr  Expr
	Exprs []Expr
	Span  Span
}

func (s *ReturnStmt) stmtNode()      {}
func (s *ReturnStmt) StmtSpan() Span { return s.Span }

// ExprStmt evaluates an expression for effect.
type ExprStmt struct {
	Expr Expr
	Span Span
}

func (s *ExprStmt) stmtNode()      {}
func (s *ExprStmt) StmtSpan() Span { return s.Span }

// Expr is an expression node.
type Expr interface {
	exprNode()
	ExprSpan() Span
}

// IdentExpr references a named value.
type IdentExpr struct {
	Name string
	Span Span
}

func (e *IdentExpr) exprNode()      {}
func (e *IdentExpr) ExprSpan() Span { return e.Span }

// NumberExpr is a numeric literal or the constant "inf".
type NumberExpr struct {
	Text string
	Span Span
}

func (e *NumberExpr) exprNode()      {}
func (e *NumberExpr) ExprSpan() Span { return e.Span }

// StringExpr is a string literal.
type StringExpr struct {
	Value string
	Span  Span
}

func (e *StringExpr) exprNode()      {}
func (e *StringExpr) ExprSpan() Span { return e.Span }

// CallExpr is a regular or intrinsic call.
type CallExpr struct {
	Callee    string
	Intrinsic bool
	Args      []Expr     // positional arguments, which come first
	Named     []NamedArg // "name = value" arguments
	Span      Span
}

// NamedArg is one "name = value" call argument.
type NamedArg struct {
	Name  string
	Value Expr
	Span  Span
}

func (e *CallExpr) exprNode()      {}
func (e *CallExpr) ExprSpan() Span { return e.Span }

// BinaryExpr is a binary operator expression.
type BinaryExpr struct {
	Op    string
	Left  Expr
	Right Expr
	Span  Span
}

func (e *BinaryExpr) exprNode()      {}
func (e *BinaryExpr) ExprSpan() Span { return e.Span }

// BoolExpr is "true" or "false" as a config default. Elsewhere those words are
// ordinary names.
type BoolExpr struct {
	Value bool
	Span  Span
}

func (e *BoolExpr) exprNode()      {}
func (e *BoolExpr) ExprSpan() Span { return e.Span }

// FieldExpr is "x.name".
type FieldExpr struct {
	X    Expr
	Name string
	Span Span
}

func (e *FieldExpr) exprNode()      {}
func (e *FieldExpr) ExprSpan() Span { return e.Span }

// IndexExpr is "x[a, b]"; each index is an expression or a SliceExpr.
type IndexExpr struct {
	X       Expr
	Indices []Expr
	Span    Span
}

func (e *IndexExpr) exprNode()      {}
func (e *IndexExpr) ExprSpan() Span { return e.Span }

// SliceExpr is "low:high" inside an index; a nil bound is open.
type SliceExpr struct {
	Low  Expr
	High Expr
	Span Span
}

func (e *SliceExpr) exprNode()      {}
func (e *SliceExpr) ExprSpan() Span { return e.Span }

// ListExpr is "[a, b]", allowed as a call argument, const value or default.
type ListExpr struct {
	Elems []Expr
	Span  Span
}

func (e *ListExpr) exprNode()      {}
func (e *ListExpr) ExprSpan() Span { return e.Span }

// IfExpr is "if c { a } else { b }".
type IfExpr struct {
	Cond Expr
	Then Expr
	Else Expr
	Span Span
}

func (e *IfExpr) exprNode()      {}
func (e *IfExpr) ExprSpan() Span { return e.Span }

// MatchExpr picks the arm whose pattern letter equals Subject.
type MatchExpr struct {
	Subject Expr
	Arms    []MatchArm
	Span    Span
}

func (e *MatchExpr) exprNode()      {}
func (e *MatchExpr) ExprSpan() Span { return e.Span }

// MatchArm is one "Pattern => Value" arm.
type MatchArm struct {
	Pattern string
	Value   Expr
	Span    Span
}

// SumExpr is "sum (e, w) in zip(ids, weights) { body }": the body is added up
// over the pairs, in list order.
type SumExpr struct {
	Element  string
	Weight   string
	Elements Expr
	Weights  Expr
	Body     Expr
	Span     Span
}

func (e *SumExpr) exprNode()      {}
func (e *SumExpr) ExprSpan() Span { return e.Span }
