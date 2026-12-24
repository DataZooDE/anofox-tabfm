// The `tabfm` SQL dialect (DuckDB 2.0+):
//
//   PREDICT CLASS|VALUE <target> FROM <source> [FOR <source>] [clauses]
//   IMPUTE <column>[, ...] | ALL FROM <source> [clauses]
//   GENERATE <n> ROWS FROM <source> [clauses]
//   CROSS VALIDATE CLASS|VALUE <target> FROM <source> KEY <column> [FOLDS <k>] [WITH (...)]
//
// It is syntax only: every statement becomes `SELECT * FROM anofox_tabfm_*(...)`,
// so results are identical to the function form and everything a SelectStatement
// can do (CTEs, CTAS, INSERT, EXPLAIN, ORDER BY) works. The statements are
// SelectAtoms. None of the keywords is reserved: they are literals that only
// match at the start of a SelectAtom or at their fixed position after it.
#include "tabfm_peg_dialect.hpp"

// Set by CMakeLists.txt when the DuckDB being built has dialect extensions. Not
// __has_include: a system-wide DuckDB 2.0 in /usr/include would answer for the
// 1.5.x tree being compiled.
#ifdef ANOFOX_TABFM_PEG_DIALECT

#include "duckdb/common/case_insensitive_map.hpp"
#include "duckdb/common/sql_identifier.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/expression/star_expression.hpp"
#include "duckdb/parser/peg/dialect_extension.hpp"
#include "duckdb/parser/peg/parsed_grammar.hpp"
#include "duckdb/parser/peg/transformer/peg_transformer.hpp"
#include "duckdb/parser/query_node/select_node.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/basetableref.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"

#endif

namespace duckdb {
namespace anofox {

#ifdef ANOFOX_TABFM_PEG_DIALECT

namespace {

// ── Parse-tree helpers ───────────────────────────────────────────────────────

// A rule whose body is a choice arrives as a one-child list around the choice.
// This steps through both to the alternative that matched.
ParseResult &Unwrap(ParseResult &pr) {
	reference<ParseResult> current(pr);
	while (true) {
		auto &result = current.get();
		if (result.type == ParseResultType::CHOICE) {
			current = result.Cast<ChoiceParseResult>().GetResult();
			continue;
		}
		if (result.type == ParseResultType::LIST) {
			auto children = result.Cast<ListParseResult>().GetChildren();
			if (children.size() == 1 && children[0].get().type == ParseResultType::CHOICE) {
				current = children[0];
				continue;
			}
		}
		return result;
	}
}

bool KeywordIs(ParseResult &pr, const char *keyword) {
	auto &result = Unwrap(pr);
	return result.type == ParseResultType::KEYWORD &&
	       StringUtil::CIEquals(result.Cast<KeywordParseResult>().keyword, keyword);
}

vector<reference<ParseResult>> ListItems(ParseResult &parenthesised) {
	auto &inner = PEGTransformerFactory::ExtractResultFromParens(parenthesised);
	return PEGTransformerFactory::ExtractParseResultsFromList(inner);
}

// ── Call building ────────────────────────────────────────────────────────────

unique_ptr<ParsedExpression> StringList(const vector<string> &values) {
	vector<unique_ptr<ParsedExpression>> children;
	for (auto &value : values) {
		children.push_back(ConstantExpression::String(value));
	}
	return make_uniq<FunctionExpression>(Identifier("list_value"), std::move(children));
}

void AddNamed(vector<FunctionArgument> &args, const char *name, unique_ptr<ParsedExpression> value) {
	value->SetAlias(Identifier(name));
	args.emplace_back(Identifier(name), std::move(value));
}

unique_ptr<SelectStatement> SelectFromFunction(const char *function, vector<FunctionArgument> args) {
	auto ref = make_uniq<TableFunctionRef>();
	ref->function = make_uniq<FunctionExpression>(Identifier(function), std::move(args));

	auto node = make_uniq<SelectNode>();
	node->select_list.push_back(make_uniq<StarExpression>());
	node->from_table = std::move(ref);

	auto stmt = make_uniq<SelectStatement>();
	stmt->node = std::move(node);
	return stmt;
}

// ── Sources and columns ──────────────────────────────────────────────────────

// The functions take a relation as SQL text that follows `FROM`.
string SourceSql(PEGTransformer &transformer, ParseResult &pr, const char *statement) {
	// One step only: the alternative (BaseTableName) is itself such a wrapper.
	auto &source = pr.Cast<ListParseResult>().Child<ChoiceParseResult>(0).GetResult();
	if (source.type == ParseResultType::STRING) {
		auto path = source.Cast<StringLiteralParseResult>().result;
		return "'" + StringUtil::Replace(path, "'", "''") + "'";
	}
	if (source.Name() == "SubqueryReference") {
		auto &inner = PEGTransformerFactory::ExtractResultFromParens(source.Cast<ListParseResult>().GetChild(0));
		// The subquery leaves the statement as text, so a parameter inside it
		// could never be bound. Collect parameters separately to catch any use,
		// including a repeat of one already seen outside.
		auto outer_parameters = std::move(transformer.named_parameter_map);
		transformer.named_parameter_map.clear();
		auto stmt = transformer.Transform<unique_ptr<SelectStatement>>(inner);
		if (!transformer.named_parameter_map.empty()) {
			throw ParserException("A prepared parameter cannot be used inside a %s source: the source is passed to "
			                      "the function as text.",
			                      string(statement));
		}
		transformer.named_parameter_map = std::move(outer_parameters);
		return "(" + stmt->ToString() + ")";
	}
	auto table = transformer.Transform<unique_ptr<BaseTableRef>>(source);
	// Every component, not Catalog/Schema/Name: with nested schemas those give
	// only the innermost schema and would name another table.
	string sql;
	for (auto &part : table->GetQualifiedName().Path()) {
		if (!part.empty()) {
			sql += (sql.empty() ? "" : ".") + SQLQuotedIdentifier::ToString(part);
		}
	}
	return sql;
}

string ColumnName(PEGTransformer &transformer, ParseResult &pr) {
	return transformer.Transform<Identifier>(pr).GetIdentifierName();
}

vector<string> ColumnNames(PEGTransformer &transformer, const vector<reference<ParseResult>> &items) {
	vector<string> names;
	for (auto &item : items) {
		names.push_back(ColumnName(transformer, item.get()));
	}
	return names;
}

// ── Clauses ──────────────────────────────────────────────────────────────────

struct Clauses {
	optional_ptr<ParseResult> features;
	optional_ptr<ParseResult> keep;
	optional_ptr<ParseResult> model;
	optional_ptr<ParseResult> with;
};

// The grammar accepts any clause any number of times, in any order, so that the
// mistakes get a message naming the fix instead of a bare syntax error.
Clauses CollectClauses(ParseResult &repeated, const char *statement) {
	Clauses clauses;
	auto &optional = repeated.Cast<OptionalParseResult>();
	if (!optional.HasResult()) {
		return clauses;
	}
	for (auto &entry : optional.GetResult().Cast<RepeatParseResult>().GetChildren()) {
		auto &clause = Unwrap(entry.get());
		auto &rule = clause.Name();
		auto &slot = rule == "TabfmFeatures" ? clauses.features
		             : rule == "TabfmKeep"   ? clauses.keep
		             : rule == "TabfmModel"  ? clauses.model
		                                     : clauses.with;
		if (slot) {
			const char *keyword = rule == "TabfmFeatures" ? "FEATURES"
			                      : rule == "TabfmKeep"   ? "KEEP"
			                      : rule == "TabfmModel"  ? "MODEL"
			                                              : "WITH";
			throw ParserException("%s is given twice in %s.", string(keyword), string(statement));
		}
		slot = &clause;
	}
	return clauses;
}

struct Option {
	string name;
	unique_ptr<ParsedExpression> value;
};

// The options of `WITH (name := constant, ...)`, with the rules common to all
// statements: unique names, constant values, and no name that has a clause.
vector<Option> Options(PEGTransformer &transformer, Clauses &clauses, const char *statement) {
	vector<Option> options;
	if (!clauses.with) {
		return options;
	}
	case_insensitive_set_t seen;
	for (auto &entry : ListItems(clauses.with->Cast<ListParseResult>().GetChild(1))) {
		auto &option = Unwrap(entry.get()).Cast<ListParseResult>();
		auto name = transformer.Transform<Identifier>(option, 0).GetIdentifierName();
		auto lower = StringUtil::Lower(name);
		if (lower == "task") {
			throw ParserException("The task is set by CLASS or VALUE, not by WITH (task := ...).");
		}
		if (lower == "model" || lower == "features" || lower == "keep") {
			throw ParserException("Use the %s clause instead of WITH (%s := ...).", StringUtil::Upper(lower), name);
		}
		if (!seen.insert(name).second) {
			throw ParserException("Option %s is given twice in WITH (...).", name);
		}
		auto value = transformer.Transform<unique_ptr<ParsedExpression>>(option, 2);
		if (value->GetExpressionClass() != ExpressionClass::CONSTANT) {
			throw ParserException("WITH (%s := ...) in %s takes a constant.", name, string(statement));
		}
		options.push_back({std::move(name), std::move(value)});
	}
	return options;
}

// FEATURES, KEEP, MODEL and WITH as the functions' named parameters.
void AddClauseArguments(PEGTransformer &transformer, vector<FunctionArgument> &args, Clauses clauses,
                        const char *statement) {
	if (clauses.features) {
		auto items = ListItems(clauses.features->Cast<ListParseResult>().GetChild(1));
		AddNamed(args, "features", StringList(ColumnNames(transformer, items)));
	}
	if (clauses.keep) {
		auto items = ListItems(clauses.keep->Cast<ListParseResult>().GetChild(1));
		AddNamed(args, "keep", StringList(ColumnNames(transformer, items)));
	}
	if (clauses.model) {
		auto model = transformer.Transform<string>(clauses.model->Cast<ListParseResult>(), 1);
		AddNamed(args, "model", ConstantExpression::String(model));
	}
	auto options = Options(transformer, clauses, statement);
	if (options.empty()) {
		return;
	}
	// opts is MAP(VARCHAR, VARCHAR): values travel as text.
	vector<string> keys;
	vector<unique_ptr<ParsedExpression>> values;
	for (auto &option : options) {
		keys.push_back(option.name);
		auto value = option.value->Cast<ConstantExpression>().GetLiteral().ToValue();
		values.push_back(value.IsNull() ? ConstantExpression::Null() : ConstantExpression::String(value.ToString()));
	}
	vector<unique_ptr<ParsedExpression>> map_args;
	map_args.push_back(StringList(keys));
	map_args.push_back(make_uniq<FunctionExpression>(Identifier("list_value"), std::move(values)));
	AddNamed(args, "opts", make_uniq<FunctionExpression>(Identifier("map"), std::move(map_args)));
}

// ── Statements ───────────────────────────────────────────────────────────────

[[noreturn]] void ThrowNoTask(const char *statement) {
	throw ParserException("%s needs a task: write %s CLASS <target> for a label or %s VALUE <target> for a number.",
	                      string(statement), string(statement), string(statement));
}

// 'PREDICT' TabfmTask ColId 'FROM' TabfmSource TabfmFor? TabfmClause*
unique_ptr<SelectStatement> Predict(PEGTransformer &transformer, ListParseResult &list) {
	const char *statement = "PREDICT";
	const bool classify = KeywordIs(list.GetChild(1), "CLASS");
	auto target = ColumnName(transformer, list.GetChild(2));
	auto data = SourceSql(transformer, list.GetChild(4), statement);

	vector<FunctionArgument> args;
	args.emplace_back(ConstantExpression::String(data));
	args.emplace_back(ConstantExpression::String(target));
	auto &scored = list.Child<OptionalParseResult>(5);
	if (scored.HasResult()) {
		auto &for_list = scored.GetResult().Cast<ListParseResult>();
		AddNamed(args, "test", ConstantExpression::String(SourceSql(transformer, for_list.GetChild(1), statement)));
	}
	AddClauseArguments(transformer, args, CollectClauses(list.GetChild(6), statement), statement);
	return SelectFromFunction(classify ? "anofox_tabfm_classify" : "anofox_tabfm_regress", std::move(args));
}

// 'IMPUTE' TabfmColumns 'FROM' TabfmSource TabfmClause*
unique_ptr<SelectStatement> Impute(PEGTransformer &transformer, ListParseResult &list) {
	const char *statement = "IMPUTE";
	auto &columns = Unwrap(list.GetChild(1));
	auto data = SourceSql(transformer, list.GetChild(3), statement);

	vector<FunctionArgument> args;
	args.emplace_back(ConstantExpression::String(data));
	if (columns.type != ParseResultType::KEYWORD) {
		auto items = PEGTransformerFactory::ExtractParseResultsFromList(columns);
		AddNamed(args, "columns", StringList(ColumnNames(transformer, items)));
	}
	AddClauseArguments(transformer, args, CollectClauses(list.GetChild(4), statement), statement);
	return SelectFromFunction("anofox_tabfm_impute", std::move(args));
}

// 'GENERATE' NumberLiteral 'ROWS' 'FROM' TabfmSource TabfmClause*
unique_ptr<SelectStatement> Generate(PEGTransformer &transformer, ListParseResult &list) {
	const char *statement = "GENERATE";
	auto rows = transformer.Transform<unique_ptr<ParsedExpression>>(list, 1);
	auto data = SourceSql(transformer, list.GetChild(4), statement);
	auto clauses = CollectClauses(list.GetChild(5), statement);
	if (clauses.keep) {
		throw ParserException("GENERATE has no KEEP: a synthetic row has no source row to carry a key from.");
	}

	vector<FunctionArgument> args;
	args.emplace_back(ConstantExpression::String(data));
	args.emplace_back(std::move(rows));
	AddClauseArguments(transformer, args, clauses, statement);
	return SelectFromFunction("anofox_tabfm_generate", std::move(args));
}

// 'CROSS' 'VALIDATE' TabfmTask ColId 'FROM' TabfmSource 'KEY' ColId TabfmFolds? TabfmClause*
unique_ptr<SelectStatement> CrossValidate(PEGTransformer &transformer, ListParseResult &list) {
	const char *statement = "CROSS VALIDATE";
	const bool classify = KeywordIs(list.GetChild(2), "CLASS");
	auto target = ColumnName(transformer, list.GetChild(3));
	auto data = SourceSql(transformer, list.GetChild(5), statement);
	// The function splices the key into SQL as written, so quote it if needed.
	auto key = SQLQuotedIdentifier::ToString(ColumnName(transformer, list.GetChild(7)));

	auto clauses = CollectClauses(list.GetChild(9), statement);
	if (clauses.model) {
		throw ParserException("CROSS VALIDATE uses the default model: run SET anofox_tabfm_default_model = '<model>' "
		                      "first.");
	}
	if (clauses.features || clauses.keep) {
		throw ParserException("CROSS VALIDATE has no %s: select the columns in the source, for example FROM (SELECT "
		                      "... FROM t).",
		                      string(clauses.features ? "FEATURES" : "KEEP"));
	}

	vector<FunctionArgument> args;
	args.emplace_back(ConstantExpression::String(data));
	args.emplace_back(ConstantExpression::String(target));
	args.emplace_back(ConstantExpression::String(key));
	auto &folds = list.Child<OptionalParseResult>(8);
	if (folds.HasResult()) {
		auto &folds_list = folds.GetResult().Cast<ListParseResult>();
		AddNamed(args, "k", transformer.Transform<unique_ptr<ParsedExpression>>(folds_list, 1));
	}
	AddNamed(args, "task", ConstantExpression::String(classify ? "classification" : "regression"));
	for (auto &option : Options(transformer, clauses, statement)) {
		auto lower = StringUtil::Lower(option.name);
		if (lower != "seed" && lower != "metric") {
			throw ParserException("CROSS VALIDATE accepts WITH (seed := ..., metric := ...), not %s.", option.name);
		}
		AddNamed(args, lower == "seed" ? "seed" : "metric", std::move(option.value));
	}
	return SelectFromFunction("anofox_tabfm_cross_validate", std::move(args));
}

arena_ptr<TransformResultValue> TransformStatement(PEGTransformer &transformer, ParseResult &parse_result) {
	auto &list = Unwrap(parse_result).Cast<ListParseResult>();
	auto &rule = list.Name();
	unique_ptr<SelectStatement> stmt;
	if (rule == "TabfmPredict") {
		stmt = Predict(transformer, list);
	} else if (rule == "TabfmImpute") {
		stmt = Impute(transformer, list);
	} else if (rule == "TabfmGenerate") {
		stmt = Generate(transformer, list);
	} else if (rule == "TabfmCrossValidate") {
		stmt = CrossValidate(transformer, list);
	} else if (rule == "TabfmPredictNoTask") {
		ThrowNoTask("PREDICT");
	} else if (rule == "TabfmCrossValidateNoTask") {
		ThrowNoTask("CROSS VALIDATE");
	} else {
		throw InternalException("Unknown tabfm statement rule '%s'", rule);
	}
	return transformer.MakeResult<unique_ptr<SelectStatement>>(std::move(stmt));
}

arena_ptr<TransformProcess> TransformStatementProcess(PEGTransformer &transformer, ParseResult &parse_result) {
	return transformer.MakeProcess<FinalizeTransformProcess>(transformer, parse_result, TransformStatement);
}

// ── Dialect ──────────────────────────────────────────────────────────────────

class TabfmDialectExtension final : public DialectExtension {
public:
	TabfmDialectExtension() : DialectExtension("tabfm") {
	}

	void ApplyGrammarChanges(GrammarChangesInput &input) override {
		auto &grammar = input.parsed_grammar;
		static const char *const RULES[] = {
		    "TabfmFeatures <- 'FEATURES' Parens(List(ColId))", "TabfmKeep <- 'KEEP' Parens(List(ColId))",
		    "TabfmModel <- 'MODEL' StringLiteral", "TabfmAssign <- ':=' / '='",
		    "TabfmOption <- ColLabel TabfmAssign Expression", "TabfmWith <- 'WITH' Parens(List(TabfmOption))",
		    "TabfmClause <- TabfmFeatures / TabfmKeep / TabfmModel / TabfmWith",
		    "TabfmSource <- SubqueryReference / StringLiteral / BaseTableName", "TabfmTask <- 'CLASS' / 'VALUE'",
		    "TabfmFor <- 'FOR' TabfmSource", "TabfmColumns <- 'ALL' / List(ColId)",
		    "TabfmFolds <- 'FOLDS' NumberLiteral",
		    "TabfmPredict <- 'PREDICT' TabfmTask ColId 'FROM' TabfmSource TabfmFor? TabfmClause*",
		    // Same shape without the task, only to say what is missing. It comes
		    // second, so a target column named class or value still parses.
		    "TabfmPredictNoTask <- 'PREDICT' ColId 'FROM' TabfmSource TabfmFor? TabfmClause*",
		    "TabfmImpute <- 'IMPUTE' TabfmColumns 'FROM' TabfmSource TabfmClause*",
		    "TabfmGenerate <- 'GENERATE' NumberLiteral 'ROWS' 'FROM' TabfmSource TabfmClause*",
		    "TabfmCrossValidate <- 'CROSS' 'VALIDATE' TabfmTask ColId 'FROM' TabfmSource 'KEY' ColId TabfmFolds? "
		    "TabfmClause*",
		    "TabfmCrossValidateNoTask <- 'CROSS' 'VALIDATE' ColId 'FROM' TabfmSource 'KEY' ColId TabfmFolds? "
		    "TabfmClause*"};
		for (auto rule : RULES) {
			grammar.AddRule(rule);
		}
		grammar.AddRule("TabfmStatement <- TabfmPredict / TabfmPredictNoTask / TabfmImpute / TabfmGenerate / "
		                "TabfmCrossValidate / TabfmCrossValidateNoTask",
		                TransformStatementProcess);
		grammar.PrependChoice("SelectAtom", "TabfmStatement");
	}
};

} // namespace

#endif

void RegisterPegDialect(ExtensionLoader &loader) {
#ifdef ANOFOX_TABFM_PEG_DIALECT
	auto &config = DBConfig::GetConfig(loader.GetDatabaseInstance());
	try {
		DialectExtension::Register(config, make_shared_ptr<TabfmDialectExtension>());
	} catch (InvalidInputException &ex) {
		// A second LOAD into the same database finds the dialect already there.
		if (string(ex.what()).find("already registered") == string::npos) {
			throw;
		}
	}
#else
	(void)loader;
#endif
}

} // namespace anofox
} // namespace duckdb
