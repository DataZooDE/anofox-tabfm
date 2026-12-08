// Standalone access to the SAME adapter and batch-invariant CPU settings used by
// TabFMSession. No ORT, network, weight conversion, or alternate attention code.
#include "anofox_ggml_adapter/ggml_lower.hpp"
#include "anofox_ggml_adapter/shape_eval.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>

using namespace anofox::ggml_adapter;

int main(int argc, char **argv) {
	try {
		if (argc != 9) throw std::runtime_error("usage: attention_probe predict|inventory graph weights|- T S H seed output.json");
		const bool inventory = std::string(argv[1]) == "inventory";
		if (!inventory && std::string(argv[1]) != "predict") throw std::runtime_error("unknown mode");
		const auto graph = anofox::onnxread::ParseModelFile(argv[2]);
		const int64_t T = std::stoll(argv[4]), S = std::stoll(argv[5]), H = std::stoll(argv[6]);
		if (T <= S || S <= 0 || H <= 0) throw std::runtime_error("require T > S > 0 and H > 0");
		uint32_t state = static_cast<uint32_t>(std::stoul(argv[7]));
		auto random = [&]() { state = state * 1664525u + 1013904223u; return float(state >> 8) / 16777216.0f; };
		const std::set<std::string> names(graph.inputs.begin(), graph.inputs.end());
		const bool train_input = names.count("train_size");
		const bool classification = std::string(argv[2]).find("classification") != std::string::npos;
		HostTensors inputs;
		inputs["x"] = {{1, T, H}, std::vector<float>(T * H)};
		for (auto &v : inputs["x"].data) v = random();
		inputs["y"] = {{1, train_input ? T : S}, std::vector<float>(train_input ? T : S, -100.0f)};
		for (int64_t i = 0; i < S; ++i) {
			const float x0 = inputs["x"].data[i * H], x1 = inputs["x"].data[i * H + (H > 1 ? 1 : 0)];
			inputs["y"].data[i] = classification ? float(std::min(2, int(3 * x0))) : 0.1f + 0.6f * x0 + 0.2f * x1;
		}
		GgmlRunOptions options;
		if (train_input) options.int_inputs["train_size"] = {{1}, {S}};
		if (names.count("d")) options.int_inputs["d"] = {{1}, {H}};
		if (names.count("cat_mask")) {
			inputs["cat_mask"] = {{1, H}, std::vector<float>(H, 0)};
			options.bool_inputs.insert("cat_mask");
		}
		std::vector<char> weight_bytes;
		std::vector<float> synthetic;
		std::map<std::string, ExternalWeight> weights;
		if (!inventory) {
			std::ifstream f(argv[3], std::ios::binary | std::ios::ate);
			if (!f) throw std::runtime_error("cached weights missing");
			weight_bytes.resize(static_cast<size_t>(f.tellg()));
			f.seekg(0);
			if (!f.read(weight_bytes.data(), weight_bytes.size())) throw std::runtime_error("weights read failed");
		} else {
			size_t maximum = 1;
			for (const auto &t : graph.initializers) {
				size_t count = 1; for (auto d : t.dims) count *= d;
				maximum = std::max(maximum, count);
			}
			synthetic.resize(maximum, 0.01f);
		}
		for (const auto &t : graph.initializers) {
			if (t.location != anofox::onnxread::DataLocation::EXTERNAL) continue;
			size_t count = 1; for (auto d : t.dims) count *= d;
			if (t.data_type != 1) throw std::runtime_error("only F32 external weights supported");
			if (inventory) weights[t.name] = {synthetic.data(), count};
			else {
				const size_t offset = std::stoull(t.external.at("offset"));
				if (offset % 4 || offset > weight_bytes.size() || count * 4 > weight_bytes.size() - offset)
					throw std::runtime_error("invalid external weight offset: use the ext graph for safetensors");
				weights[t.name] = {reinterpret_cast<const float *>(weight_bytes.data() + offset), count};
			}
		}
		GgmlExecutorConfig config;
		config.threads = 4;
		config.batch_invariant = true;
		config.weights = [&](const std::string &name, const std::vector<int64_t> &) { return weights.at(name); };
		GgmlExecutor executor(graph, config);
		const auto counts = executor.GraphOpCounts(inputs, options);
		std::ofstream out(argv[8]);
		if (!out) throw std::runtime_error("cannot open output");
		out << std::setprecision(9) << "{\"ops\":{";
		bool first = true;
		for (const auto &kv : counts) { if (!first) out << ','; first = false; out << '"' << kv.first << "\":" << kv.second; }
		out << '}';
		if (inventory) {
			ShapeEvalInput shape_inputs;
			for (const auto &kv : inputs) shape_inputs.shapes[kv.first] = kv.second.shape;
			for (const auto &kv : options.int_inputs) {
				shape_inputs.ints[kv.first] = kv.second.values;
				shape_inputs.int_shapes[kv.first] = kv.second.shape;
			}
			for (const auto &name : options.bool_inputs) shape_inputs.dtypes[name] = ShapeDtype::BOOL;
			const auto shapes = EvaluateShapes(graph, shape_inputs);
			out << ",\"softmax\":[";
			first = true;
			for (const auto &node : graph.nodes) {
				if (node.op_type != "Softmax") continue;
				const auto &shape = shapes.values.at(node.inputs.at(0)).shape;
				if (!first) out << ','; first = false;
				out << "{\"name\":\"" << node.name << "\",\"shape\":[";
				size_t bytes = 4;
				for (size_t j = 0; j < shape.size(); ++j) { if (j) out << ','; out << shape[j]; bytes *= shape[j]; }
				out << "],\"unfused_score_bytes\":" << bytes << '}';
			}
			out << ']';
		} else {
			const auto outputs = executor.Run(inputs, options);
			const auto &logits = outputs.at("logits");
			out << ",\"activation_bytes\":" << executor.ActivationBytes() << ",\"shape\":[";
			for (size_t j = 0; j < logits.shape.size(); ++j) { if (j) out << ','; out << logits.shape[j]; }
			out << "],\"logits\":[";
			for (size_t j = 0; j < logits.data.size(); ++j) {
				if (!std::isfinite(logits.data[j])) throw std::runtime_error("nonfinite model output");
				if (j) out << ','; out << logits.data[j];
			}
			out << ']';
		}
		out << "}\n";
		if (!out) throw std::runtime_error("output write failed");
		return 0;
	} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
