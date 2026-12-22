// Package dsl holds the Eos tree-sitter grammar definition. It is used only to
// regenerate the pre-generated parse table (syntax/grammar.bin) via
// cmd/eos-grammar; it pulls in grammargen (and the grammars registry), so it is
// kept out of the consumable syntax package, which loads the blob directly.
package dsl

import (
	"github.com/odvcencio/gotreesitter/grammargen"
)

// EosGrammar returns the tree-sitter grammar for the Eos source language.
func EosGrammar() *grammargen.Grammar {
	g := grammargen.NewGrammar("eos")
	delimitedItems := func(item string) *grammargen.Rule {
		return grammargen.Seq(
			grammargen.CommaSep1(grammargen.Sym(item)),
			grammargen.Optional(grammargen.Str(",")),
		)
	}

	g.Define("source_file", grammargen.Repeat(grammargen.Sym("_declaration")))

	g.Define("_declaration", grammargen.Choice(
		grammargen.Sym("const_declaration"),
		grammargen.Sym("param_declaration"),
		grammargen.Sym("kernel_declaration"),
		grammargen.Sym("pipeline_declaration"),
		grammargen.Sym("config_declaration"),
		grammargen.Sym("block_declaration"),
		grammargen.Sym("state_declaration"),
	))

	g.Define("const_declaration", grammargen.Seq(
		grammargen.Str("const"),
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Optional(grammargen.Seq(
			grammargen.Str(":"),
			grammargen.Field("type", grammargen.Sym("type_reference")),
		)),
		grammargen.Str("="),
		grammargen.Field("value", grammargen.Sym("_value")),
	))

	// A list literal is allowed only where a value is expected, never at the
	// start of a statement, so a "[" after a name is always an index.
	g.Define("_value", grammargen.Choice(
		grammargen.Sym("_expression"),
		grammargen.Sym("list_literal"),
	))

	g.Define("param_declaration", grammargen.Seq(
		grammargen.Str("param"),
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Optional(grammargen.Field("index", grammargen.Sym("index_binding"))),
		grammargen.Str(":"),
		grammargen.Field("type", grammargen.Sym("type_reference")),
		grammargen.Field("binding", grammargen.Sym("weight_annotation")),
		grammargen.Repeat(grammargen.Sym("param_modifier")),
	))

	g.Define("state_declaration", grammargen.Seq(
		grammargen.Str("state"),
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Optional(grammargen.Field("index", grammargen.Sym("index_binding"))),
		grammargen.Str(":"),
		grammargen.Field("mode", grammargen.Choice(grammargen.Str("append"), grammargen.Str("cell"))),
		grammargen.Field("type", grammargen.Sym("type_reference")),
	))

	g.Define("index_binding", grammargen.Seq(
		grammargen.Str("["),
		grammargen.Field("variable", grammargen.Sym("identifier")),
		grammargen.Str("in"),
		grammargen.Field("range", grammargen.Sym("range")),
		grammargen.Optional(grammargen.Seq(
			grammargen.Str("if"),
			grammargen.Field("filter", grammargen.Sym("_expression")),
		)),
		grammargen.Str("]"),
	))

	g.Define("range", grammargen.Seq(
		grammargen.Field("start", grammargen.Sym("_expression")),
		grammargen.Str(".."),
		grammargen.Field("end", grammargen.Sym("_expression")),
	))

	g.Define("config_declaration", grammargen.Seq(
		grammargen.Str("config"),
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Str("{"),
		grammargen.Repeat(grammargen.Seq(
			grammargen.Sym("config_field"),
			grammargen.Optional(grammargen.Str(",")),
		)),
		grammargen.Str("}"),
	))

	g.Define("config_field", grammargen.Seq(
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Str(":"),
		grammargen.Field("type", grammargen.Choice(
			grammargen.Sym("type_reference"),
			grammargen.Sym("pattern_type"),
		)),
		grammargen.Str("="),
		grammargen.Field("key", grammargen.Sym("string_literal")),
		grammargen.Optional(grammargen.Seq(
			grammargen.Str("default"),
			grammargen.Field("default", grammargen.Sym("_value")),
		)),
	))

	g.Define("pattern_type", grammargen.Seq(
		grammargen.Str("pattern"),
		grammargen.Str("{"),
		delimitedItems("pattern_letter"),
		grammargen.Str("}"),
	))

	g.Define("pattern_letter", grammargen.Seq(
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Optional(grammargen.Seq(
			grammargen.Str("="),
			grammargen.Field("letter", grammargen.Sym("string_literal")),
		)),
	))

	g.Define("block_declaration", grammargen.Seq(
		grammargen.Str("block"),
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Field("parameters", grammargen.Sym("parameter_list")),
		grammargen.Sym("arrow"),
		grammargen.Field("result", grammargen.Sym("type_reference")),
		grammargen.Field("body", grammargen.Sym("block")),
	))

	g.Define("kernel_declaration", grammargen.Seq(
		grammargen.Str("kernel"),
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Field("parameters", grammargen.Sym("parameter_list")),
		grammargen.Sym("arrow"),
		grammargen.Field("result", grammargen.Sym("type_reference")),
		grammargen.Field("body", grammargen.Sym("block")),
	))

	g.Define("pipeline_declaration", grammargen.Seq(
		grammargen.Str("pipeline"),
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Field("parameters", grammargen.Sym("parameter_list")),
		grammargen.Sym("arrow"),
		grammargen.Field("result", grammargen.Choice(
			grammargen.Sym("type_reference"),
			grammargen.Sym("result_list"),
		)),
		grammargen.Field("body", grammargen.Sym("block")),
	))

	g.Define("parameter_list", grammargen.Seq(
		grammargen.Str("("),
		grammargen.Optional(delimitedItems("field")),
		grammargen.Str(")"),
	))

	g.Define("result_list", grammargen.Seq(
		grammargen.Str("("),
		delimitedItems("field"),
		grammargen.Str(")"),
	))

	g.Define("field", grammargen.Seq(
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Str(":"),
		grammargen.Field("type", grammargen.Sym("type_reference")),
	))

	g.Define("type_reference", grammargen.Seq(
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Optional(grammargen.Field("shape", grammargen.Sym("shape"))),
	))

	g.Define("shape", grammargen.Seq(
		grammargen.Str("["),
		grammargen.CommaSep1(grammargen.Sym("dimension")),
		grammargen.Str("]"),
	))

	g.Define("dimension", grammargen.Sym("_expression"))

	g.Define("weight_annotation", grammargen.Seq(
		grammargen.Str("@"),
		grammargen.Str("weight"),
		grammargen.Str("("),
		grammargen.Field("binding", grammargen.Sym("string_literal")),
		grammargen.Str(")"),
	))

	g.Define("param_modifier", grammargen.Choice(
		grammargen.Sym("trainable_annotation"),
		grammargen.Sym("ste_annotation"),
		grammargen.Sym("frozen_annotation"),
		grammargen.Sym("lora_annotation"),
		grammargen.Sym("quant_annotation"),
	))

	g.Define("trainable_annotation", grammargen.Seq(
		grammargen.Str("@"),
		grammargen.Str("trainable"),
	))

	g.Define("ste_annotation", grammargen.Seq(
		grammargen.Str("@"),
		grammargen.Str("ste"),
	))

	g.Define("frozen_annotation", grammargen.Seq(
		grammargen.Str("@"),
		grammargen.Str("frozen"),
	))

	g.Define("lora_annotation", grammargen.Seq(
		grammargen.Str("@"),
		grammargen.Str("lora"),
		grammargen.Str("("),
		grammargen.Optional(delimitedItems("lora_arg")),
		grammargen.Str(")"),
	))

	g.Define("lora_arg", grammargen.Seq(
		grammargen.Field("key", grammargen.Sym("identifier")),
		grammargen.Str("="),
		grammargen.Field("value", grammargen.Sym("number")),
	))

	g.Define("quant_annotation", grammargen.Seq(
		grammargen.Str("@"),
		grammargen.Str("quant"),
		grammargen.Str("("),
		grammargen.Field("scheme", grammargen.Sym("string_literal")),
		grammargen.Str(")"),
	))

	g.Define("block", grammargen.Seq(
		grammargen.Str("{"),
		grammargen.Repeat(grammargen.Sym("_statement")),
		grammargen.Str("}"),
	))

	g.Define("_statement", grammargen.Choice(
		grammargen.Sym("let_statement"),
		grammargen.Sym("return_statement"),
		grammargen.Sym("expression_statement"),
		grammargen.Sym("var_statement"),
		grammargen.Sym("assignment_statement"),
		grammargen.Sym("for_statement"),
	))

	g.Define("var_statement", grammargen.Seq(
		grammargen.Str("var"),
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Str("="),
		grammargen.Field("value", grammargen.Sym("_expression")),
	))

	g.Define("assignment_statement", grammargen.Seq(
		grammargen.Field("target", grammargen.Choice(
			grammargen.Sym("identifier"),
			grammargen.Sym("index_expression"),
		)),
		grammargen.Str("="),
		grammargen.Field("value", grammargen.Sym("_expression")),
	))

	g.Define("for_statement", grammargen.Seq(
		grammargen.Str("for"),
		grammargen.Field("variable", grammargen.Sym("identifier")),
		grammargen.Str("in"),
		grammargen.Field("range", grammargen.Sym("range")),
		grammargen.Field("body", grammargen.Sym("block")),
	))

	g.Define("let_statement", grammargen.Seq(
		grammargen.Str("let"),
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Str("="),
		grammargen.Field("value", grammargen.Sym("_expression")),
	))

	g.Define("return_statement", grammargen.Seq(
		grammargen.Str("return"),
		grammargen.Field("values", grammargen.Sym("expression_list")),
	))

	g.Define("expression_statement", grammargen.Field("expression", grammargen.Sym("_expression")))

	g.Define("expression_list", grammargen.CommaSep1(grammargen.Sym("_expression")))

	g.Define("_expression", grammargen.Choice(
		grammargen.Sym("binary_expression"),
		grammargen.Sym("unary_expression"),
		grammargen.Sym("call_expression"),
		grammargen.Sym("intrinsic_call_expression"),
		grammargen.Sym("parenthesized_expression"),
		grammargen.Sym("field_expression"),
		grammargen.Sym("index_expression"),
		grammargen.Sym("if_expression"),
		grammargen.Sym("match_expression"),
		grammargen.Sym("sum_expression"),
		grammargen.Sym("identifier"),
		grammargen.Sym("number"),
		grammargen.Sym("string_literal"),
	))

	g.Define("binary_expression", grammargen.Choice(
		grammargen.PrecLeft(1, grammargen.Seq(
			grammargen.Field("left", grammargen.Sym("_expression")),
			grammargen.Field("operator", grammargen.Str("||")),
			grammargen.Field("right", grammargen.Sym("_expression")),
		)),
		grammargen.PrecLeft(2, grammargen.Seq(
			grammargen.Field("left", grammargen.Sym("_expression")),
			grammargen.Field("operator", grammargen.Str("&&")),
			grammargen.Field("right", grammargen.Sym("_expression")),
		)),
		grammargen.PrecLeft(3, grammargen.Seq(
			grammargen.Field("left", grammargen.Sym("_expression")),
			grammargen.Field("operator", grammargen.Choice(grammargen.Str("=="), grammargen.Str("!="), grammargen.Str("<"), grammargen.Str("<="), grammargen.Str(">"), grammargen.Str(">="))),
			grammargen.Field("right", grammargen.Sym("_expression")),
		)),
		grammargen.PrecLeft(4, grammargen.Seq(
			grammargen.Field("left", grammargen.Sym("_expression")),
			grammargen.Field("operator", grammargen.Choice(grammargen.Str("+"), grammargen.Str("-"))),
			grammargen.Field("right", grammargen.Sym("_expression")),
		)),
		grammargen.PrecLeft(5, grammargen.Seq(
			grammargen.Field("left", grammargen.Sym("_expression")),
			grammargen.Field("operator", grammargen.Choice(grammargen.Str("*"), grammargen.Str("/"))),
			grammargen.Field("right", grammargen.Sym("_expression")),
		)),
	))

	g.Define("unary_expression", grammargen.Prec(6, grammargen.Seq(
		grammargen.Field("operator", grammargen.Str("-")),
		grammargen.Field("operand", grammargen.Sym("_expression")),
	)))

	g.Define("field_expression", grammargen.PrecLeft(7, grammargen.Seq(
		grammargen.Field("operand", grammargen.Sym("_expression")),
		grammargen.Str("."),
		grammargen.Field("name", grammargen.Sym("identifier")),
	)))

	g.Define("index_expression", grammargen.PrecLeft(7, grammargen.Seq(
		grammargen.Field("operand", grammargen.Sym("_expression")),
		grammargen.Str("["),
		grammargen.CommaSep1(grammargen.Sym("_index")),
		grammargen.Optional(grammargen.Str(",")),
		grammargen.Str("]"),
	)))

	g.Define("_index", grammargen.Choice(
		grammargen.Sym("_expression"),
		grammargen.Sym("slice"),
	))

	g.Define("slice", grammargen.Seq(
		grammargen.Optional(grammargen.Field("low", grammargen.Sym("_expression"))),
		grammargen.Str(":"),
		grammargen.Optional(grammargen.Field("high", grammargen.Sym("_expression"))),
	))

	g.Define("if_expression", grammargen.Seq(
		grammargen.Str("if"),
		grammargen.Field("condition", grammargen.Sym("_expression")),
		grammargen.Str("{"),
		grammargen.Field("consequence", grammargen.Sym("_expression")),
		grammargen.Str("}"),
		grammargen.Str("else"),
		grammargen.Str("{"),
		grammargen.Field("alternative", grammargen.Sym("_expression")),
		grammargen.Str("}"),
	))

	g.Define("match_expression", grammargen.Seq(
		grammargen.Str("match"),
		grammargen.Field("subject", grammargen.Sym("_expression")),
		grammargen.Str("{"),
		grammargen.Repeat1(grammargen.Seq(
			grammargen.Sym("match_arm"),
			grammargen.Optional(grammargen.Str(",")),
		)),
		grammargen.Str("}"),
	))

	g.Define("match_arm", grammargen.Seq(
		grammargen.Field("pattern", grammargen.Sym("identifier")),
		grammargen.Str("=>"),
		grammargen.Field("value", grammargen.Sym("_expression")),
	))

	// "sum" is not a keyword: the syntax tree lowering requires the name.
	g.Define("sum_expression", grammargen.Seq(
		grammargen.Field("callee", grammargen.Sym("identifier")),
		grammargen.Str("("),
		grammargen.Field("element", grammargen.Sym("identifier")),
		grammargen.Str(","),
		grammargen.Field("weight", grammargen.Sym("identifier")),
		grammargen.Str(")"),
		grammargen.Str("in"),
		grammargen.Field("source", grammargen.Sym("call_expression")),
		grammargen.Str("{"),
		grammargen.Field("body", grammargen.Sym("_expression")),
		grammargen.Str("}"),
	))

	g.Define("list_literal", grammargen.Seq(
		grammargen.Str("["),
		grammargen.Optional(delimitedItems("_expression")),
		grammargen.Str("]"),
	))

	g.Define("named_argument", grammargen.Seq(
		grammargen.Field("name", grammargen.Sym("identifier")),
		grammargen.Str("="),
		grammargen.Field("value", grammargen.Sym("_value")),
	))

	g.Define("_argument", grammargen.Choice(
		grammargen.Sym("_value"),
		grammargen.Sym("named_argument"),
	))

	g.Define("parenthesized_expression", grammargen.Seq(
		grammargen.Str("("),
		grammargen.Field("expression", grammargen.Sym("_expression")),
		grammargen.Str(")"),
	))

	g.Define("call_expression", grammargen.Seq(
		grammargen.Field("callee", grammargen.Sym("identifier")),
		grammargen.Field("arguments", grammargen.Sym("argument_list")),
	))

	g.Define("intrinsic_call_expression", grammargen.Seq(
		grammargen.Str("@"),
		grammargen.Field("callee", grammargen.Sym("identifier")),
		grammargen.Field("arguments", grammargen.Sym("argument_list")),
	))

	g.Define("argument_list", grammargen.Seq(
		grammargen.Str("("),
		grammargen.Optional(delimitedItems("_argument")),
		grammargen.Str(")"),
	))

	g.Define("arrow", grammargen.Token(grammargen.Seq(grammargen.Str("-"), grammargen.Str(">"))))
	g.Define("identifier", grammargen.Pat(`[A-Za-z_][A-Za-z0-9_]*`))
	g.Define("integer", grammargen.Token(grammargen.Pat(`[0-9]+`)))
	g.Define("float_literal", grammargen.Token(grammargen.Pat(`[0-9]+\.[0-9]+([eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+`)))
	g.Define("number", grammargen.Choice(
		grammargen.Sym("integer"),
		grammargen.Sym("float_literal"),
	))
	g.Define("string_literal", grammargen.Token(grammargen.Seq(
		grammargen.Str(`"`),
		grammargen.Pat(`([^"\\]|\\.)*`),
		grammargen.Str(`"`),
	)))
	g.Define("comment", grammargen.Token(grammargen.Pat(`//[^\n\x00]*`)))

	g.SetExtras(
		grammargen.Pat(`[ \t\r\n]+`),
		grammargen.Sym("comment"),
	)
	g.SetWord("identifier")
	// After "sum(a", the parser cannot yet tell a call argument from the first
	// binding of an expert sum.
	g.SetConflicts([]string{"sum_expression", "_expression"})

	g.Test("tiny embed", `
param token_embedding: f16[V, D] @weight("weights/token_embedding")

pipeline embed(tokens: i32[T]) -> f16[T, D] {
    let hidden = gather(token_embedding, tokens)
    return normalize(hidden)
}
`, "")

	return g
}
