#include "catch.hpp"
#include "anofox_ggml_adapter/ggml_lower.hpp"
#include "anofox_ggml_adapter/onnx_reader.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <set>

using namespace anofox::ggml_adapter;

namespace {

// Slice the FIRST row SDPA from the production graph, cutting only its Q/K/V
// projections. Keep the actual exported mask construction: a hand-written SDPA
// with scalar Where arms would already fuse and would miss #107.
anofox::onnxread::Graph MitraRowAttention() {
	auto graph = anofox::onnxread::ParseModelFile("resources/graph_mitra_regression.onnx");
	std::map<std::string, anofox::onnxread::Node> producer;
	for (const auto &node : graph.nodes) {
		for (const auto &name : node.outputs) producer[name] = node;
	}
	std::string probabilities;
	for (const auto &node : graph.nodes) {
		if (node.op_type == "Softmax") { probabilities = node.outputs.at(0); break; }
	}
	REQUIRE_FALSE(probabilities.empty());
	const auto &sm = producer.at(probabilities);
	const auto &add = producer.at(sm.inputs.at(0));
	REQUIRE(add.op_type == "Add");
	const auto &qk = producer.at(add.inputs.at(0));
	REQUIRE(qk.op_type == "MatMul");
	std::string output, value;
	for (const auto &node : graph.nodes) {
		if (node.op_type == "MatMul" && node.inputs.at(0) == probabilities) {
			output = node.outputs.at(0); value = node.inputs.at(1); break;
		}
	}
	REQUIRE_FALSE(output.empty());
	const std::map<std::string, std::string> cuts = {{qk.inputs.at(0), "q"}, {qk.inputs.at(1), "kt"}, {value, "v"}};
	std::set<std::string> needed;
	std::function<void(const std::string &)> visit = [&](const std::string &name) {
		if (cuts.count(name) || !needed.insert(name).second) return;
		const auto it = producer.find(name);
		if (it != producer.end()) for (const auto &input : it->second.inputs) visit(input);
	};
	visit(output);
	anofox::onnxread::Graph slice;
	slice.inputs = {"q", "kt", "v", "x", "train_size"};
	slice.outputs = {output};
	for (auto node : graph.nodes) {
		if (!needed.count(node.outputs.at(0))) continue;
		for (auto &input : node.inputs) if (cuts.count(input)) input = cuts.at(input);
		slice.nodes.push_back(std::move(node));
	}
	for (auto init : graph.initializers) if (needed.count(init.name)) slice.initializers.push_back(std::move(init));
	return slice;
}

HostTensor Constant(std::vector<int64_t> shape, float value) {
	size_t n = 1;
	for (auto d : shape) n *= static_cast<size_t>(d);
	return {std::move(shape), std::vector<float>(n, value)};
}

} // namespace

TEST_CASE("mitra row attention scratch is linear through 4000 rows", "[tabfm][ggml][attention_memory]") {
	const auto graph = MitraRowAttention();
	// 15 features + label token, four heads as released. Only head width is
	// reduced (128 -> 8); this changes linear Q/K/V storage, never score size.
	const int64_t T = GENERATE(1000, 2000, 4000);
	constexpr int64_t B = 16, heads = 4, width = 8;
	HostTensors inputs = {{"q", Constant({B, heads, T, width}, 0.125f)},
	                     {"kt", Constant({B, heads, width, T}, 0.125f)},
	                     {"v", Constant({B, heads, T, width}, 0.25f)},
	                     {"x", Constant({1, T, B - 1}, 0.0f)}};
	GgmlRunOptions options;
	options.int_inputs["train_size"] = {{1}, {T - 250}};
	GgmlExecutorConfig config;
	config.threads = 4;
	config.batch_invariant = true;
	GgmlExecutor executor(graph, config);
	const auto counts = executor.GraphOpCounts(inputs, options);
	const auto output = executor.Run(inputs, options);
	for (float v : output.at(graph.outputs.at(0)).data) {
		if (!std::isfinite(v) || std::abs(v - 0.25f) > 1e-5f) FAIL("SDPA output is wrong");
	}
	const auto bytes = executor.ActivationBytes();
	std::cout << "mitra_attention T=" << T << " activation_bytes=" << bytes
	          << " flash_ops=" << (counts.count("FLASH_ATTN_EXT") ? counts.at("FLASH_ATTN_EXT") : 0) << '\n';
	INFO("The measured arena excludes caller-owned Q/K/V; includes all attention intermediates and output. Bytes=" << bytes);
	REQUIRE(bytes <= (256ULL * 1024 * 1024) * T / 4000);
}
