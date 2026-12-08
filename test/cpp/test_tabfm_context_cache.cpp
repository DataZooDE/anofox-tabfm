//===----------------------------------------------------------------------===//
// Catch2 tests for the context cache (docs/CONTEXT_CACHE_PLAN.md, #37):
//   - the bundled tabicl-v2 pair, the path users actually run, is compiled in, byte-equal to resources/,
//     and passes the exactness contract the engine checks before it serves a pair;
//   - the pair contract itself (ContextCachePairProblem);
//   - concurrency: several connections and threads against one shared cache;
//   - the admission rule: keep a context on its second sighting.
//===----------------------------------------------------------------------===//

#include "catch.hpp"
#include "duckdb.hpp"
#include "duckdb_compat.hpp"

#include "tabfm_bundled_resources.hpp"
#include "tabfm_context_cache.hpp"
#include "tabfm_state.hpp"
#include "tabfm_ggml.hpp"
#include "tabfm_predict.hpp"
#include "tabfm_session.hpp"

#include <atomic>
#include <fstream>
#include <iterator>
#include <map>
#include <thread>
#include <utility>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <set>

using namespace duckdb;
using namespace duckdb::anofox;

namespace {

//! What Connection::Query returns: MaterializedQueryResult before DuckDB 2.0, a different type after.
using QueryResultPtr = decltype(std::declval<Connection &>().Query(string()));

string ThisDir() {
	string file = __FILE__;
	return file.substr(0, file.find_last_of("/\\"));
}

string ReadDiskFile(const string &path) {
	std::ifstream file(path, std::ios::binary);
	return string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

vector<string> ToVec(const std::vector<std::string> &names) {
	return vector<string>(names.begin(), names.end());
}

::anofox::onnxread::Graph ParseBundled(const string &id) {
	auto res = GetBundledResource(id);
	REQUIRE(res.data != nullptr);
	return ::anofox::onnxread::ParseModelBytes(reinterpret_cast<const uint8_t *>(res.data), res.size, id);
}

} // namespace

// The built-in tabicl-v2 pair is found by name next to the bundled combined graph (FindSplitGraphs). If an
// embed entry or an id drifts, the engine silently serves the combined graph and every default test stays
// green -- the cache just never engages. This pins all eight artifacts and the contract the engine checks.
TEST_CASE("context cache: the bundled tabicl-v2 pair is compiled in and exact", "[tabfm][bundled][context_cache]") {
	const string resources = ThisDir() + "/../../resources/";
	for (auto *task : {"classification", "regression"}) {
		INFO("task " << task);
		for (auto *half : {"prepare", "query"}) {
			INFO("half " << half);
			const string graph_file = string("graph_") + half + "_tabicl_" + task + ".onnx";
			const string map_file = string("tensor_map_") + half + "_tabicl_" + task + ".json";
			// the ids FindSplitGraphs asks for: the graph by stem, the map by file name
			auto graph = GetBundledResource(string("graph_") + half + "_tabicl_" + task);
			auto map = GetBundledResource(map_file);
			REQUIRE(graph.data != nullptr);
			REQUIRE(map.data != nullptr);
			REQUIRE(string(graph.data, graph.size) == ReadDiskFile(resources + graph_file));
			REQUIRE(string(map.data, map.size) == ReadDiskFile(resources + map_file));
		}
		auto prepare = ParseBundled(string("graph_prepare_tabicl_") + task);
		auto query = ParseBundled(string("graph_query_tabicl_") + task);
		auto combined = ParseBundled(string("graph_tabicl_") + task);
		REQUIRE(ContextCachePairProblem(ToVec(prepare.inputs), ToVec(prepare.outputs), ToVec(query.inputs),
		                                ToVec(query.outputs), ToVec(combined.inputs)) == "");
		// 3 column-ISAB blocks + 12 ICL layers x (K, V), plus the scaler for regression
		idx_t state = 0;
		for (auto &name : query.inputs) {
			state += name != "x";
		}
		REQUIRE(state == (string(task) == "regression" ? 29 : 27));
	}
}

TEST_CASE("context cache: the pair contract", "[tabfm][context_cache]") {
	const vector<string> xy = {"x", "y"};
	const vector<string> prep_out = {"hidden_0", "icl_k_0", "icl_v_0", "context_logits", "val_3"};
	const vector<string> qry_in = {"x", "hidden_0", "icl_k_0", "icl_v_0"};
	const vector<string> logits = {"logits", "val_4"};
	REQUIRE(ContextCachePairProblem(xy, prep_out, qry_in, logits, xy) == "");
	SECTION("Kumo auxiliaries are explicit prepare inputs; support shape supplies train_size") {
		const vector<string> combined = {"x", "y", "cat_mask", "d", "train_size"};
		REQUIRE(ContextCachePairProblem({"x", "y", "cat_mask", "d"}, prep_out, qry_in, logits, combined).empty());
		REQUIRE_FALSE(ContextCachePairProblem({"x", "y", "cat_mask"}, prep_out, qry_in, logits, combined).empty());
		REQUIRE_FALSE(ContextCachePairProblem({"x", "y", "d"}, prep_out, qry_in, logits, combined).empty());
	}
	// a query graph that also reads y is fine
	REQUIRE(ContextCachePairProblem(xy, prep_out, {"x", "y", "hidden_0"}, logits, xy) == "");

	SECTION("no context_logits: the context rows' outputs would differ") {
		REQUIRE(ContextCachePairProblem(xy, {"hidden_0", "icl_k_0", "icl_v_0"}, qry_in, logits, xy) != "");
	}
	SECTION("query reads a tensor prepare does not emit") {
		REQUIRE(ContextCachePairProblem(xy, prep_out, {"x", "hidden_0", "icl_k_1"}, logits, xy) != "");
	}
	SECTION("query reads context_logits") {
		REQUIRE(ContextCachePairProblem(xy, prep_out, {"x", "context_logits"}, logits, xy) != "");
	}
	SECTION("query takes no state") {
		REQUIRE(ContextCachePairProblem(xy, prep_out, {"x", "y"}, logits, xy) != "");
	}
	SECTION("prepare takes more than x and y") {
		REQUIRE(ContextCachePairProblem({"x", "y", "cat_mask"}, prep_out, qry_in, logits, xy) != "");
	}
	SECTION("the combined graph takes inputs the key does not cover (cat_mask, d, train_size)") {
		REQUIRE(ContextCachePairProblem(xy, prep_out, qry_in, logits, {"x", "y", "cat_mask", "d", "train_size"}) !=
		        "");
	}
	SECTION("query emits no logits") {
		REQUIRE(ContextCachePairProblem(xy, prep_out, qry_in, {"val_4"}, xy) != "");
	}
}

namespace {

struct KvFixture {
	DuckDB db;
	Connection setup;
	static constexpr int TABLES = 4;

	KvFixture() : db(nullptr), setup(db) {
		Q("LOAD anofox_tabfm");
		const string dir = ThisDir() + "/../fixtures/tabicl_kv";
		Q("CALL tabfm_register_model(id := 'kvfx', base_dir := '" + dir +
		  "', classification_graph := 'graph_tabicl_classification.onnx', "
		  "classification_weights := '../tabicl/model_classification.safetensors', "
		  "tensor_map := 'tensor_map_tabicl_classification.json', license := 'bsd-3-clause', commercial := true, "
		  "weights_repo := 'local:kvfx', weights_revision := 'kvfx-1', preprocessing_profile := 'tabicl_v2_raw', "
		  "max_rows := 4096, max_features := 64, max_classes := 3)");
		// TABLES support sets of the same shape (so every context costs the same), 30 labelled + 10 to score
		for (int k = 0; k < TABLES; k++) {
			Q("CREATE TABLE s" + std::to_string(k) + " AS SELECT i AS id, (i % 7) * 0.3 + " + std::to_string(k) +
			  " * 0.01 AS f1, (i % 5) * 0.2 AS f2, (i % 3) * 0.25 AS f3, CASE WHEN i < 30 THEN 'c' || (i % 3) END "
			  "AS label FROM range(40) r(i)");
		}
	}

	QueryResultPtr Q(const string &sql) {
		return Q(setup, sql);
	}
	static QueryResultPtr Q(Connection &con, const string &sql) {
		auto result = con.Query(sql);
		if (result->HasError()) {
			FAIL(sql << ": " << result->GetError());
		}
		return result;
	}
	//! The full answer for table k, in id order, as text: the label and the score to 1e-6. Not every digit:
	//! a query batch of a different size can take a different kernel (a one-row batch differs from the
	//! unbatched pass at ~1e-9), so batching is exact to float rounding, not bit for bit.
	static string Answer(Connection &con, int k, const string &query_batch) {
		const string opts = query_batch.empty() ? "" : ", opts := MAP{'query_batch': '" + query_batch + "'}";
		auto result = con.Query("SELECT string_agg(yhat || ':' || printf('%.6f', yhat_score), ',' ORDER BY id) "
		                        "FROM tabfm_classify('s" +
		                        std::to_string(k) + "', 'label', features := ['f1', 'f2', 'f3'], model := 'kvfx'" +
		                        opts + ") JOIN s" + std::to_string(k) + " USING (f1, f2, f3)");
		if (result->HasError()) {
			return "ERROR " + result->GetError();
		}
		return duckdb_compat::ResultValue(*result, 0, 0).ToString();
	}
	//! entries, bytes, hits, misses, first_seen of the context-cache session (zeros when not loaded)
	vector<int64_t> Counters() {
		auto r = Q("SELECT coalesce(sum(context_entries), 0), coalesce(sum(context_bytes), 0), "
		           "coalesce(sum(context_hits), 0), coalesce(sum(context_misses), 0), "
		           "coalesce(sum(context_first_seen), 0) FROM tabfm_models() "
		           "WHERE model = 'kvfx' AND loaded AND context_cache");
		vector<int64_t> out;
		for (idx_t col = 0; col < 5; col++) {
			out.push_back(duckdb_compat::ResultValue(*r, col, 0).GetValue<int64_t>());
		}
		return out;
	}
	//! Prepare-graph runs of every loaded kvfx session (not reported by tabfm_models()).
	int64_t Encodes() {
		auto state = TabFMState::Get(*db.instance);
		int64_t total = 0;
		for (auto &key : state->LoadedKeys()) {
			if (key.rfind("kvfx:", 0) != 0) {
				continue;
			}
			for (auto &model : state->SnapshotsFor(key)) {
				if (model->context_stats) {
					total += NumericCast<int64_t>(model->context_stats->encodes.load());
				}
			}
		}
		return total;
	}
	//! The answer for an arbitrary relation over s<k>'s rows (e.g. a reordering), in id order, as Answer.
	static string AnswerFor(Connection &con, int k, const string &relation, const string &query_batch = "") {
		const string opts = query_batch.empty() ? "" : ", opts := MAP{'query_batch': '" + query_batch + "'}";
		auto result =
		    con.Query("SELECT string_agg(yhat || ':' || printf('%.6f', yhat_score), ',' ORDER BY id) FROM "
		              "tabfm_classify('" +
		              relation + "', 'label', features := ['f1', 'f2', 'f3'], model := 'kvfx'" + opts + ") JOIN s" +
		              std::to_string(k) + " USING (f1, f2, f3)");
		if (result->HasError()) {
			return "ERROR " + result->GetError();
		}
		return duckdb_compat::ResultValue(*result, 0, 0).ToString();
	}
};

} // namespace

// The cache is one per loaded model, shared by every connection and by parallel finalize threads. Its list
// is guarded by its own lock (and, today, also by the per-device lock the caller holds). Several
// connections -- 'auto' and 'cpu', which resolve to one backend and so one cache -- hammer it with mixed
// contexts, query_batch values and budgets; every answer must equal the sequential one, and the counters
// must stay consistent.
TEST_CASE("context cache: concurrent connections share one cache safely", "[tabfm][context_cache]") {
	KvFixture fx;
	std::map<int, string> reference;
	for (int k = 0; k < KvFixture::TABLES; k++) {
		reference[k] = KvFixture::Answer(fx.setup, k, "");
		REQUIRE(reference[k].find("ERROR") == string::npos);
	}
	// one context's size, as the cache accounts it (every table has the same shape); kept on its second
	// sighting
	fx.Q("CALL tabfm_unload()");
	REQUIRE(KvFixture::Answer(fx.setup, 0, "") == reference[0]);
	REQUIRE(KvFixture::Answer(fx.setup, 0, "") == reference[0]);
	const int64_t one = fx.Counters()[1];
	REQUIRE(one > 0);

	const vector<string> batches = {"", "3", "7", "100"};
	const int THREADS = 4, ITERS = 12;

	SECTION("mixed contexts and query_batch: answers, hits + misses == calls, bytes == entries x one") {
		fx.Q("CALL tabfm_unload()");
		std::atomic<int> mismatches {0}, calls {0};
		vector<string> errors(THREADS);
		vector<std::thread> pool;
		for (int t = 0; t < THREADS; t++) {
			pool.emplace_back([&, t]() {
				Connection con(fx.db);
				con.Query(t % 2 ? "SET anofox_tabfm_device = 'cpu'" : "SET anofox_tabfm_device = 'auto'");
				for (int i = 0; i < ITERS; i++) {
					const int k = (t + i) % KvFixture::TABLES;
					auto got = KvFixture::Answer(con, k, batches[(t + i) % batches.size()]);
					calls++;
					if (got != reference[k]) {
						mismatches++;
						size_t d = 0;
						while (d < got.size() && d < reference[k].size() && got[d] == reference[k][d]) {
							d++;
						}
						errors[t] = "k=" + std::to_string(k) + " batch='" + batches[(t + i) % batches.size()] +
						            "' t=" + std::to_string(t) + " at " + std::to_string(d) + ": got " +
						            got.substr(d > 20 ? d - 20 : 0, 60) + " want " +
						            reference[k].substr(d > 20 ? d - 20 : 0, 60) + "\n";
					}
				}
			});
		}
		for (auto &th : pool) {
			th.join();
		}
		INFO("first error: " << errors[0] << errors[1] << errors[2] << errors[3]);
		REQUIRE(mismatches == 0);
		auto c = fx.Counters();
		REQUIRE(c[2] + c[3] == calls.load()); // one lookup per call
		REQUIRE(c[0] == KvFixture::TABLES);     // every context fits in the default budget
		REQUIRE(c[3] == 2 * KvFixture::TABLES); // each encoded twice: first sighting (not kept), then kept
		REQUIRE(c[4] == KvFixture::TABLES);     // one first sighting per table
		REQUIRE(fx.Encodes() == c[3]);          // one encode per miss, whatever query_batch is
		REQUIRE(c[1] == c[0] * one);
	}

	SECTION("budgets changing underneath, including '0', and unloads in flight: answers stay exact") {
		std::atomic<bool> done {false};
		std::atomic<int> mismatches {0};
		vector<std::thread> pool;
		for (int t = 0; t < THREADS; t++) {
			pool.emplace_back([&, t]() {
				Connection con(fx.db);
				con.Query(t % 2 ? "SET anofox_tabfm_device = 'cpu'" : "SET anofox_tabfm_device = 'auto'");
				for (int i = 0; i < ITERS; i++) {
					const int k = (t * 3 + i) % KvFixture::TABLES;
					if (KvFixture::Answer(con, k, batches[i % batches.size()]) != reference[k]) {
						mismatches++;
					}
				}
			});
		}
		// one more connection flips the instance-wide budget and unloads while the others score
		std::thread churn([&]() {
			Connection con(fx.db);
			const vector<string> budgets = {"0", "1KB", "100KB", "0", "1GB"};
			for (int i = 0; !done.load() && i < 200; i++) {
				con.Query("SET anofox_tabfm_context_cache_memory = '" + budgets[i % budgets.size()] + "'");
				if (i % 3 == 2) {
					con.Query("CALL tabfm_unload()");
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
			}
		});
		for (auto &th : pool) {
			th.join();
		}
		done = true;
		churn.join();
		REQUIRE(mismatches == 0);
		// settle: a fixed budget, one more call, and the accounting is consistent again
		fx.Q("SET anofox_tabfm_context_cache_memory = '1GB'");
		// twice: an unload in flight may have dropped the sightings, so the first may not be kept
		REQUIRE(KvFixture::Answer(fx.setup, 1, "3") == reference[1]);
		REQUIRE(KvFixture::Answer(fx.setup, 1, "3") == reference[1]);
		auto c = fx.Counters();
		REQUIRE(c[0] >= 1);
		REQUIRE(c[1] == c[0] * one);
	}
}

//===----------------------------------------------------------------------===//
// The admission rule (docs/CONTEXT_CACHE_PLAN.md, "Phase 1b")
//===----------------------------------------------------------------------===//

TEST_CASE("context cache: sightings window", "[tabfm][context_cache]") {
	ContextSightings window(3);
	REQUIRE(window.Capacity() == 3);
	REQUIRE_FALSE(window.Sight(1)); // first sighting
	REQUIRE(window.Sight(1));       // second
	REQUIRE(window.Sight(1));
	REQUIRE_FALSE(window.Sight(2));
	REQUIRE_FALSE(window.Sight(3));
	REQUIRE(window.Size() == 3);
	// 1 is the least recently seen; a fourth key pushes it out
	REQUIRE(window.Sight(2)); // order now 2, 3, 1
	REQUIRE(window.Sight(1)); // order now 1, 2, 3
	REQUIRE_FALSE(window.Sight(4));
	REQUIRE(window.Size() == 3);
	REQUIRE_FALSE(window.Sight(3)); // evicted: a first sighting again
	REQUIRE(window.Sight(1));

	SECTION("bounded at any volume") {
		ContextSightings big(CONTEXT_SIGHTING_WINDOW);
		for (hash_t k = 0; k < CONTEXT_SIGHTING_WINDOW * 3; k++) {
			REQUIRE_FALSE(big.Sight(k * 7919));
		}
		REQUIRE(big.Size() == CONTEXT_SIGHTING_WINDOW);
		REQUIRE_FALSE(big.Sight(0)); // the oldest are gone
		REQUIRE(big.Sight((CONTEXT_SIGHTING_WINDOW * 3 - 1) * 7919));
	}
	SECTION("capacity 0 remembers nothing") {
		ContextSightings none(0);
		REQUIRE_FALSE(none.Sight(5));
		REQUIRE_FALSE(none.Sight(5));
		REQUIRE(none.Size() == 0);
	}
}

TEST_CASE("context cache: a context is kept on its second sighting", "[tabfm][context_cache]") {
	KvFixture fx;
	const string ref = KvFixture::Answer(fx.setup, 0, "");
	REQUIRE(ref.find("ERROR") == string::npos);
	// the kill switch's answer for every table
	fx.Q("SET anofox_tabfm_context_cache = false");
	REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
	const string ref1 = KvFixture::Answer(fx.setup, 1, "");
	fx.Q("RESET anofox_tabfm_context_cache");
	fx.Q("CALL tabfm_unload()");

	SECTION("first sighting: answered, not kept; second: kept; third: a hit") {
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		REQUIRE(fx.Counters() == vector<int64_t> {0, 0, 0, 1, 1});
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		auto c = fx.Counters();
		REQUIRE(c[0] == 1);
		REQUIRE(c[1] > 0);
		REQUIRE(c[2] == 0);
		REQUIRE(c[3] == 2);
		REQUIRE(c[4] == 1);
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		c = fx.Counters();
		REQUIRE(c[2] == 1);
		REQUIRE(c[3] == 2);
		REQUIRE(fx.Encodes() == 2);
	}
	SECTION("query_batch on a first sighting: one encode for the whole call") {
		REQUIRE(KvFixture::Answer(fx.setup, 1, "3") == ref1); // 10 query rows: four passes
		REQUIRE(fx.Encodes() == 1);
		REQUIRE(fx.Counters() == vector<int64_t> {0, 0, 0, 1, 1});
		REQUIRE(KvFixture::Answer(fx.setup, 1, "3") == ref1);
		REQUIRE(fx.Encodes() == 2);
		REQUIRE(KvFixture::Answer(fx.setup, 1, "3") == ref1);
		REQUIRE(fx.Encodes() == 2);
		REQUIRE(fx.Counters()[2] == 1);
	}
	SECTION("canonical support order: the same rows reordered hit the admitted context") {
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		REQUIRE(fx.Counters()[0] == 1);
		REQUIRE(KvFixture::AnswerFor(fx.setup, 0, "(SELECT * FROM s0 ORDER BY f1 DESC, f2, f3, id)") == ref);
		auto c = fx.Counters();
		REQUIRE(c[2] == 1);
		REQUIRE(c[3] == 2);
		REQUIRE(c[4] == 1);
		REQUIRE(c[0] == 1);
		REQUIRE(fx.Encodes() == 2);
	}
	SECTION("'first' keeps a context at once") {
		fx.Q("SET anofox_tabfm_context_cache_admit = 'first'");
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		auto c = fx.Counters();
		REQUIRE(c[0] == 1);
		REQUIRE(c[4] == 1); // still a first sighting, counted, but kept
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		REQUIRE(fx.Counters()[2] == 1);
		fx.Q("RESET anofox_tabfm_context_cache_admit");
	}
	SECTION("a context seen once, then pushed out of the window, is a first sighting again") {
		// Scored through the aggregate: one context per group. CONTEXT_SIGHTING_WINDOW + 1 distinct groups
		// after s0's first sighting push it out of the window.
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		fx.Q("CREATE TABLE many AS SELECT g, (i % 4) * 0.5 + g * 1e-3 AS f1, (i % 3) * 0.25 AS f2, "
		     "CASE WHEN i < 4 THEN 'c' || (i % 2) END AS label FROM range(" +
		     std::to_string(CONTEXT_SIGHTING_WINDOW + 1) + ") g(g), range(5) r(i)");
		// count(len(res)), not count(*): an unused aggregate would be optimized away
		auto r = fx.Q("SELECT count(len(res)) FROM (SELECT g, __anofox_tabfm_predict_agg({'f1': f1, 'f2': f2, "
		              "'label': label}, 'label', MAP{'model': 'kvfx', 'task': 'classification'}) AS res FROM many "
		              "GROUP BY g)");
		REQUIRE(duckdb_compat::ResultValue(*r, 0, 0).GetValue<int64_t>() ==
		        static_cast<int64_t>(CONTEXT_SIGHTING_WINDOW + 1));
		auto c = fx.Counters();
		REQUIRE(c[0] == 0); // every group seen once: nothing kept
		REQUIRE(c[4] == static_cast<int64_t>(CONTEXT_SIGHTING_WINDOW + 2));
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		c = fx.Counters();
		REQUIRE(c[0] == 0); // s0 had dropped out of the window: not kept
		REQUIRE(c[4] == static_cast<int64_t>(CONTEXT_SIGHTING_WINDOW + 3));
		REQUIRE(KvFixture::Answer(fx.setup, 0, "") == ref);
		REQUIRE(fx.Counters()[0] == 1);
	}
}

// Phase 3: exercise the engine, including preprocessing and decode, with a
// non-degenerate order-sensitive graph. No proposed sorting API is mocked here.
TEST_CASE("context cache: canonical encoded order and caller fitted order", "[tabfm][context_cache][context_order]") {
	DuckDB db(nullptr);
	Connection con(db);
	auto q = [&](const string &sql) { return KvFixture::Q(con, sql); };
	q("LOAD anofox_tabfm");
	q("CALL tabfm_register_model(id := 'orderfx', base_dir := '" + ThisDir() +
	  "/../fixtures/context_order', classification_graph := 'graph_order_classification.onnx', "
	  "classification_weights := 'model.safetensors', tensor_map := 'tensor_map_order_classification.json', "
	  "license := 'mit', commercial := true, weights_repo := 'local:orderfx', weights_revision := '1', "
	  "preprocessing_profile := 'tabicl_v2_raw', max_rows := 4096, max_features := 3, max_classes := 3)");
	// Numeric lexicographic order, then original target; equal rows have equal
	// predictions and retain their original positions. Negative values catch a
	// bytewise/little-endian comparator. Features tie at the minimum: label breaks it.
	const vector<vector<Value>> canonical = {
	    {Value::DOUBLE(-2), Value::DOUBLE(1), Value::DOUBLE(1), Value("a")},
	    {Value::DOUBLE(-2), Value::DOUBLE(1), Value::DOUBLE(1), Value("z")},
	    {Value::DOUBLE(-1), Value::DOUBLE(-2), Value::DOUBLE(2), Value("m")},
	    {Value::DOUBLE(-0.0), Value::DOUBLE(3), Value::DOUBLE(-1), Value("z")},
	    {Value::DOUBLE(0), Value::DOUBLE(3), Value::DOUBLE(-1), Value("z")},
	    {Value::DOUBLE(2), Value::DOUBLE(-1), Value::DOUBLE(3), Value("a")},
	    {Value::DOUBLE(-3), Value::DOUBLE(2), Value::DOUBLE(1), Value(LogicalType::VARCHAR)},
	    {Value::DOUBLE(4), Value::DOUBLE(1), Value::DOUBLE(-2), Value(LogicalTypeId::VARCHAR)}};
	const auto row_type = LogicalType::STRUCT({{"f1", LogicalType::DOUBLE}, {"f2", LogicalType::DOUBLE},
	                                          {"f3", LogicalType::DOUBLE}, {"label", LogicalType::VARCHAR}});
	const string target = "label";
	TabFMPredictOptions opts;
	opts.model = "orderfx";
	opts.detail = true;
	opts.query_batch = 1;
	PredictContext ctx;
	ctx.db = db.instance.get();
	ctx.device = "cpu";
	auto predict = [&](const vector<vector<Value>> &rows) {
		return GetPredictEngine().Predict({rows, row_type, 3, LogicalType::VARCHAR, target, opts, ctx});
	};
	const auto expected = predict(canonical); // cache off, already in the specified canonical order
	// Independent oracle: the first encoded support row MUST be (-2,1,1,'a'),
	// giving bias (-.25,.25,.5). This pins numeric lexicographic/target ordering;
	// comparing two engine calls alone could bless a platform-specific hash order.
	for (idx_t r = 0; r < canonical.size(); r++) {
		vector<double> logits = {canonical[r][0].GetValue<double>() - 0.25,
		                         canonical[r][1].GetValue<double>() + 0.25,
		                         canonical[r][2].GetValue<double>() + 0.5};
		const double top = *std::max_element(logits.begin(), logits.end());
		double sum = 0;
		for (auto v : logits) sum += std::exp((v - top) / opts.softmax_temperature);
		CHECK(expected.yhat_score[r].GetValue<double>() == Approx(1 / sum).epsilon(1e-12));
	}
	REQUIRE(expected.yhat_score[0] != expected.yhat_score[2]); // inverse permutation check is meaningful
	const vector<vector<idx_t>> permutations = {{5, 4, 3, 2, 1, 0, 7, 6}, {1, 7, 3, 5, 0, 6, 4, 2},
	                                          {0, 1, 2, 3, 4, 5, 6, 7}};
	for (auto threads : {1, 8}) {
		for (auto cache : {false, true}) {
			DYNAMIC_SECTION("threads=" << threads << " cache=" << cache) {
				ctx.threads = threads;
				ctx.context_cache = cache;
				for (auto &order : permutations) {
					vector<vector<Value>> rows;
					for (auto i : order) rows.push_back(canonical[i]);
					auto got = predict(rows);
					REQUIRE(got.yhat.size() == order.size());
					for (idx_t i = 0; i < order.size(); i++) {
						INFO("source row " << i << " canonical row " << order[i]);
						CHECK(got.yhat[i] == expected.yhat[order[i]]);
						CHECK(got.yhat_score[i] == expected.yhat_score[order[i]]);
						CHECK(got.proba[i] == expected.proba[order[i]]);
					}
				}
				if (cache) {
					auto c = q("SELECT context_entries, context_hits, context_misses, context_first_seen "
					           "FROM tabfm_models() WHERE model='orderfx' AND loaded AND context_cache");
					REQUIRE(c->RowCount() == 1);
					CHECK(duckdb_compat::ResultValue(*c, 0, 0).GetValue<int64_t>() == 1);
					CHECK(duckdb_compat::ResultValue(*c, 1, 0).GetValue<int64_t>() == 1);
					CHECK(duckdb_compat::ResultValue(*c, 2, 0).GetValue<int64_t>() == 2);
					CHECK(duckdb_compat::ResultValue(*c, 3, 0).GetValue<int64_t>() == 1);
				}
			}
		}
	}
}

namespace {

// These are the release's entire Phase 4 scope. Orion has classification only.
void RequireBundledPair(const string &stem, const string &task) {
	const string suffix = stem + "_" + task;
	const auto combined = ParseBundled("graph_" + suffix);
	std::set<string> names;
	for (auto &init : combined.initializers) names.insert(init.name);
	for (auto half : {"prepare", "query"}) {
		const string graph_id = string("graph_") + half + "_" + suffix;
		const string map_id = string("tensor_map_") + half + "_" + suffix + ".json";
		auto graph = GetBundledResource(graph_id), map = GetBundledResource(map_id);
		INFO(graph_id);
		REQUIRE(graph.data != nullptr);
		REQUIRE(map.data != nullptr);
		CHECK(string(graph.data, graph.size) == ReadDiskFile(ThisDir() + "/../../resources/" + graph_id + ".onnx"));
		CHECK(string(map.data, map.size) == ReadDiskFile(ThisDir() + "/../../resources/" + map_id));
		// Checkpoint-backed names must be preserved, so existing mirrored files
		// can be injected unchanged. Inline constants need not occur in combined.
		for (auto &init : ParseBundled(graph_id).initializers) {
			if (init.location == ::anofox::onnxread::DataLocation::EXTERNAL) {
				INFO("external initializer " << init.name);
				CHECK(names.count(init.name) == 1);
			}
		}
	}
	auto prep = ParseBundled("graph_prepare_" + suffix), query = ParseBundled("graph_query_" + suffix);
	CHECK(ContextCachePairProblem(ToVec(prep.inputs), ToVec(prep.outputs), ToVec(query.inputs),
	                              ToVec(query.outputs), ToVec(combined.inputs)).empty());
}

shared_ptr<LoadedModel> LoadedContextModel(DuckDB &db, const string &id, bool split) {
	auto state = TabFMState::Get(*db.instance);
	for (auto &key : state->LoadedKeys()) {
		if (key.rfind(id + ":", 0) != 0) continue;
		for (auto &model : state->SnapshotsFor(key)) {
			if (model->split_context == split) return model;
		}
	}
	return nullptr;
}

// Float text with max_digits10 round-trips the pre-change ggml output exactly.
// Capture is explicit and writes only predictions, never weight bytes.
void CheckOrCaptureCombined(const string &name, const TabFMRunOutput &out, bool regression) {
	const char *capture = std::getenv("TABFM_CONTEXT_CAPTURE");
	const string path = (capture ? string(capture) : ThisDir() + "/../fixtures/context_cache_baselines") + "/" + name + ".txt";
	if (capture) {
		std::ofstream file(path);
		REQUIRE(file.good());
		file << out.shape[1] << " " << out.shape[2] << "\n" << std::setprecision(9);
		for (auto v : out.logits) file << v << "\n";
		return;
	}
	std::ifstream file(path);
	REQUIRE(file.good());
	int64_t rows, classes;
	file >> rows >> classes;
	REQUIRE(rows == out.shape[1]);
	REQUIRE(classes == out.shape[2]);
	// The files were captured on one CPU; another SIMD width reorders fp32 sums.
	// Kumo's deep stacks drift up to 8.2e-4 across GitHub runners, so it gets a
	// wider cross-machine bound. The same-machine split/combined gate stays strict.
	const double tol = name.rfind("kumo-", 0) == 0 ? 2e-3 : 1e-4;
	for (auto got : out.logits) {
		float expected;
		REQUIRE(static_cast<bool>(file >> expected));
		REQUIRE(std::isfinite(got));
		CHECK(std::abs(got - expected) <= (regression ? tol * std::max(1e-12f, std::abs(expected)) : tol));
	}
	string extra;
	REQUIRE_FALSE(static_cast<bool>(file >> extra));
}

double CompareContextOutputs(const TabFMRunOutput &base, const TabFMRunOutput &got, bool regression) {
	REQUIRE(got.shape == base.shape);
	REQUIRE(got.logits.size() == base.logits.size());
	double max_diff = 0;
	for (idx_t i = 0; i < base.logits.size(); i++) {
		REQUIRE(std::isfinite(got.logits[i]));
		double d = std::abs(double(got.logits[i]) - base.logits[i]);
		if (regression) d /= std::max(1e-12, std::abs(double(base.logits[i])));
		max_diff = std::max(max_diff, d);
	}
	INFO("max " << (regression ? "relative regression" : "absolute logit") << " difference " << max_diff);
	CHECK(max_diff <= 1e-4);
	if (!regression) {
		const idx_t c = base.shape.back();
		for (idx_t r = 0; r < idx_t(base.shape[1]); r++) {
			auto argmax = [&](const TabFMRunOutput &o) {
				return std::max_element(o.logits.begin() + r * c, o.logits.begin() + r * c + 3) - o.logits.begin() - r * c;
			};
			CHECK(argmax(base) == argmax(got));
		}
	}
	return max_diff;
}

void RealContextPair(const string &id, const string &task) {
	REQUIRE(std::getenv("TABFM_REAL_WEIGHTS") != nullptr); // explicit opt-in, never a silent skip
	DuckDB db(nullptr);
	Connection con(db);
	auto q = [&](const string &sql) { return KvFixture::Q(con, sql); };
	q("LOAD anofox_tabfm");
	q("SET anofox_tabfm_device='cpu'");
	q("SET anofox_tabfm_threads=4");
	q("SET anofox_tabfm_context_cache=false");
	q("CALL tabfm_gpu_precompile('" + task + "', model := '" + id + "')");
	auto off = LoadedContextModel(db, id, false);
	REQUIRE(off != nullptr);
	const bool regression = task == "regression";
	// TabICL's Phase 3 timing shapes supplement its existing real SQL gate.
	const vector<vector<int64_t>> shapes = id == "tabicl-v2"
	    ? vector<vector<int64_t>>{{64, 16, 10}, {375, 16, 10}}
	    : vector<vector<int64_t>>{{12, 5, 4}, {33, 9, 7}, {375, 16, 10}};
	for (auto shape : shapes) {
		const auto s = shape[0], n = shape[1], h = shape[2], t = s + n;
		DYNAMIC_SECTION(id << " " << task << " S/Q/H=" << s << "/" << n << "/" << h) {
			vector<float> x(t * h), y(t, -100);
			// Dyadic features/targets avoid platform libm/random-generator differences.
			// Feature zero is increasing: already canonical, including with cache off.
			for (int64_t r = 0; r < t; r++) {
				for (int64_t f = 0; f < h; f++)
					x[r * h + f] = f == 0 ? float(r) / 32 : float((r * (2 * f + 3) + f * 7) % 31 - 15) / 8;
				if (r < s) y[r] = regression ? 40 + float((r * 7) % 19) / 4 : float(r % 3);
			}
			bool cat_mask[10] = {};
			TabFMRunInput input;
			input.cat_mask = cat_mask;
			input.x = x.data(); input.y = y.data(); input.t = t; input.h = h; input.d = h; input.train_size = s;
			input.context_cache_bytes = 256000000;
			input.context_cache_admit_first = false;
			auto base = reinterpret_cast<TabFMBackend *>(off->session.get())->Run(input);
			const string fixture = id + "_" + task + "_" + std::to_string(s) + "_" + std::to_string(n) + "_" + std::to_string(h);
			// Stage 1's two frozen fixtures remain untouched. Also gate the larger
			// timing shape against the unchanged bundled combined graph directly.
			if (s == 12 || s == 33) CheckOrCaptureCombined(fixture, base, regression);
			if (std::getenv("TABFM_CONTEXT_CAPTURE")) continue;

			q("SET anofox_tabfm_context_cache=true");
			q("CALL tabfm_gpu_precompile('" + task + "', model := '" + id + "')");
			auto split = LoadedContextModel(db, id, true);
			REQUIRE(split != nullptr); // fails today: fallback must never masquerade as a pair
			REQUIRE(split->context_stats != nullptr);
			auto &stats = *split->context_stats;
			auto *backend = reinterpret_cast<TabFMBackend *>(split->session.get());
			// n=5/9, batch=2 => multiple query passes and a final one-row batch.
			double max_diff = 0;
			for (idx_t call = 0; call < 3; call++) {
				auto got = backend->RunBatched(input, 2);
				max_diff = std::max(max_diff, CompareContextOutputs(base, got, regression)); // context_logits included
				CHECK(stats.encodes.load() == std::min<idx_t>(call + 1, 2));
				CHECK(stats.misses.load() == std::min<idx_t>(call + 1, 2));
				CHECK(stats.hits.load() == (call == 2 ? 1 : 0));
				CHECK(stats.entries.load() == (call == 0 ? 0 : 1));
			}
			auto whole = backend->Run(input);
			max_diff = std::max(max_diff, CompareContextOutputs(base, whole, regression));
			std::cout << "context parity " << fixture << " max_" << (regression ? "relative" : "absolute")
			          << "=" << std::setprecision(9) << max_diff << std::endl;
			CHECK(stats.encodes.load() == 2);
			// A label permutation must move QUERY answers; otherwise parity is vacuous.
			std::rotate(y.begin(), y.begin() + 1, y.begin() + s);
			auto control = backend->Run(input);
			double moved = 0;
			for (idx_t i = s * base.shape.back(); i < base.logits.size(); i++)
				moved = std::max(moved, std::abs(double(control.logits[i]) - base.logits[i]));
			CHECK(moved > 1e-5);
			CHECK(stats.encodes.load() == 3);
			if (id.rfind("kumo-", 0) == 0) {
				// These values are independent of x/y: changing either must prepare
				// again and agree with the unchanged combined five-input graph.
				std::rotate(y.begin(), y.begin() + s - 1, y.begin() + s);
				input.context_cache_admit_first = true;
				for (idx_t variant = 0; variant < 2; variant++) {
					cat_mask[0] = variant == 0;
					input.d = variant == 0 ? h : h - 1;
					auto expected = reinterpret_cast<TabFMBackend *>(off->session.get())->Run(input);
					auto got = backend->RunBatched(input, 2);
					CompareContextOutputs(expected, got, regression);
					CHECK(stats.encodes.load() == 4 + variant);
					CompareContextOutputs(expected, backend->Run(input), regression);
					CHECK(stats.encodes.load() == 4 + variant);
					double changed = 0;
					for (idx_t i = s * base.shape.back(); i < base.logits.size(); i++)
						changed = std::max(changed, std::abs(double(expected.logits[i]) - base.logits[i]));
					CHECK(changed > 1e-5);
				}
			}
		}
	}
}

} // namespace

TEST_CASE("context cache: bundled orion pairs", "[tabfm][context_cache][context_phase4][orion]") {
	for (auto stem : {"orion_bix", "orion_msp"}) {
		DYNAMIC_SECTION(stem) { RequireBundledPair(stem, "classification"); }
	}
}
TEST_CASE("context cache: bundled kumo pairs", "[tabfm][context_cache][context_phase4][kumo]") {
	for (auto stem : {"kumo_small", "kumo_medium", "kumo_large"}) {
		for (auto task : {"classification", "regression"}) {
			DYNAMIC_SECTION(stem << " " << task) { RequireBundledPair(stem, task); }
		}
	}
}
TEST_CASE("context cache: bundled tabdpt pairs", "[tabfm][context_cache][context_phase4][tabdpt]") {
	for (auto stem : {"tabdpt", "tabdpt13"}) {
		for (auto task : {"classification", "regression"}) {
			DYNAMIC_SECTION(stem << " " << task) { RequireBundledPair(stem, task); }
		}
	}
}

// Hidden from the weight-free suite. CI and local runs explicitly select this
// tag and set TABFM_REAL_WEIGHTS=1. A selected missing model is a failure.
TEST_CASE("context cache: real phase4 pairs and one prepare per batched call", "[.][context_cache_real][context_phase4_real]") {
	const char *selected = std::getenv("TABFM_CONTEXT_MODEL");
	for (auto id : {"tabicl-v2", "orion-bix", "orion-msp", "kumo-tabular-small", "kumo-tabular-medium", "kumo-tabular-large", "tabdpt", "tabdpt-v1-3"}) {
		if (selected && string(selected) != id) continue;
		for (auto task : {"classification", "regression"}) {
			if (string(id).rfind("orion-", 0) == 0 && string(task) == "regression") continue;
			DYNAMIC_SECTION(id << " " << task) { RealContextPair(id, task); }
		}
	}
}
