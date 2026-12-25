#include "catch.hpp"

#include "tabfm_weights.hpp"
#include "tabfm_predict.hpp" // ResolveEpPath — shared by download and dispatch
#include "tabfm_ckpt.hpp"
#include "tabfm_model_spec.hpp"
#include "tabfm_registry.hpp"
#include "tabfm_state.hpp"
#include "duckdb_compat.hpp"
#include "yyjson.hpp"

#include "duckdb.hpp"
#include "duckdb/common/file_system.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
#include <set>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace duckdb;
using namespace duckdb::anofox;

// A gated HuggingFace repo answers an anonymous GET with 401 (no token) or 403
// (token present, license not accepted). Both must become an actionable error
// naming the exact SQL that fixes them (SQL-API §5) — the raw httpfs text names
// neither the secret nor the license page.

TEST_CASE("tabfm_weights: HTTP 401 maps to an actionable remediation", "[tabfm][weights]") {
	const string url = "https://huggingface.co/Prior-Labs/tabpfn_2_5/resolve/main/model.ckpt";
	auto hint = HttpAuthRemediation("HTTP GET error: HTTP 401 (Unauthorized)", url);
	REQUIRE(!hint.empty());
	// names the fix: the secret, the token parameter, and the scope
	REQUIRE(hint.find("CREATE SECRET") != string::npos);
	REQUIRE(hint.find("BEARER_TOKEN") != string::npos);
	REQUIRE(hint.find("TYPE http") != string::npos);
	// and points at the repo whose license must be accepted
	REQUIRE(hint.find("Prior-Labs/tabpfn_2_5") != string::npos);
	// never leaks the resolve/ path or a query string
	REQUIRE(hint.find("resolve/main") == string::npos);
}

TEST_CASE("tabfm_weights: HTTP 403 also maps, and mentions license acceptance", "[tabfm][weights]") {
	const string url = "https://huggingface.co/stable-ai/LimiX-2M/resolve/main/LimiX-2M.ckpt";
	auto hint = HttpAuthRemediation("HTTP GET error on ... (HTTP 403 Forbidden)", url);
	REQUIRE(!hint.empty());
	REQUIRE(hint.find("stable-ai/LimiX-2M") != string::npos);
	REQUIRE(hint.find("license") != string::npos);
}

TEST_CASE("tabfm_weights: non-auth failures are not rewritten", "[tabfm][weights]") {
	const string url = "https://huggingface.co/autogluon/mitra-classifier/resolve/main/model.safetensors";
	// 404, connection refused, and the httpfs-missing case must pass through
	// untouched — rewriting them would hide their own remediation.
	REQUIRE(HttpAuthRemediation("HTTP GET error: HTTP 404 (Not Found)", url).empty());
	REQUIRE(HttpAuthRemediation("Connection refused", url).empty());
	REQUIRE(HttpAuthRemediation("Extension \"httpfs\" not found", url).empty());
	// a bare "403" inside an unrelated word/number must not trigger it
	REQUIRE(HttpAuthRemediation("wrote 4031 of 5000 bytes", url).empty());
}

TEST_CASE("tabfm_weights: a non-HuggingFace host still gets the secret hint", "[tabfm][weights]") {
	auto hint = HttpAuthRemediation("HTTP 401", "https://models.example.com/a/b/weights.safetensors");
	REQUIRE(!hint.empty());
	REQUIRE(hint.find("CREATE SECRET") != string::npos);
	REQUIRE(hint.find("models.example.com") != string::npos);
	// no HuggingFace-specific license line for a generic host
	REQUIRE(hint.find("huggingface.co/") == string::npos);
}

//===----------------------------------------------------------------------===//
// ep_path resolution
//
// tabfm_download_runtime has always written the plugin into
// <cache_dir>/runtime, but the two predict bind paths read
// anofox_tabfm_ep_path raw and dispatch throws on an empty one — so
// download-then-predict failed until the user also issued a SET naming the
// directory the download had just chosen for them. One shared resolver gives
// both sides the same default, and the SET goes back to being an override.
//===----------------------------------------------------------------------===//

TEST_CASE("tabfm_weights: an unset ep_path resolves to the directory downloads land in",
          "[tabfm][weights][ep_path]") {
	// The empty setting is the default (anofox_tabfm_ep_path defaults to ''),
	// so this is the path every user who never issued a SET takes.
	REQUIRE(ResolveEpPath("", "/home/u/.cache/anofox-tabfm") == "/home/u/.cache/anofox-tabfm/runtime");
}

TEST_CASE("tabfm_weights: a set ep_path overrides the default and is ~-expanded",
          "[tabfm][weights][ep_path]") {
	REQUIRE(ResolveEpPath("/opt/plugins", "/home/u/.cache/anofox-tabfm") == "/opt/plugins");
	// ~ must expand here exactly as it does for cache_dir: the setting is a
	// directory a human types.
	const auto expanded = ResolveEpPath("~/plugins", "/home/u/.cache/anofox-tabfm");
	REQUIRE(expanded.find('~') == string::npos);
	REQUIRE(StringUtil::EndsWith(expanded, "/plugins"));
}

TEST_CASE("tabfm_weights: ep_path resolution never yields an empty directory",
          "[tabfm][weights][ep_path]") {
	// Dispatch throws on an empty ep_path naming a SET as the fix. With a
	// default in place that message becomes unreachable through the settings
	// path, so no combination of blank inputs may produce one.
	REQUIRE(!ResolveEpPath("", "/c").empty());
	REQUIRE(!ResolveEpPath("   ", "/c").empty());
}

//===----------------------------------------------------------------------===//
// Stale converted weights beside a checkpoint (2026-11-12, ROCm probe). A cache whose model.safetensors was
// converted by an older release has another header than the bundled GPU graph's, and only tabfm_download ran
// the converter, so every GPU path compared the stale header and refused the model, advising a graph
// registration that could not help. RefreshConvertedWeights runs first on those paths now.
//===----------------------------------------------------------------------===//

//! What Connection::Query returns: MaterializedQueryResult before DuckDB 2.0, a different type after.
using QueryResultPtr = decltype(std::declval<duckdb::Connection &>().Query(duckdb::string()));

namespace {
namespace stdfs = std::filesystem;

std::string SlurpFile(const stdfs::path &p) {
	std::ifstream in(p, std::ios::binary);
	return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

//! A valid safetensors file with a header no bundled graph was built against.
void WriteStaleSafetensors(const stdfs::path &p) {
	std::string json = R"({"stale.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
	while (json.size() % 8 != 0) {
		json += ' ';
	}
	const uint64_t n = json.size();
	std::ofstream out(p, std::ios::binary | std::ios::trunc);
	out.write(reinterpret_cast<const char *>(&n), 8);
	out << json;
	const float one = 1.0f;
	out.write(reinterpret_cast<const char *>(&one), 4);
}

//! A fresh directory holding the tiny fixture checkpoint as <dir>/model.ckpt, removed again when the test
//! ends (also on a failed REQUIRE). Process-unique, so concurrent test runs cannot collide.
struct CkptDir {
	stdfs::path dir;
	explicit CkptDir(const char *name) {
#ifdef _WIN32
		const auto pid = std::to_string(_getpid());
#else
		const auto pid = std::to_string(getpid());
#endif
		dir = stdfs::temp_directory_path() / (std::string(name) + "_" + pid);
			stdfs::create_directories(dir);
		stdfs::copy_file("test/fixtures/ckpt/tiny.ckpt", dir / "model.ckpt");
	}
	~CkptDir() {
		std::error_code ec;
		stdfs::permissions(dir, stdfs::perms::owner_all, stdfs::perm_options::add, ec);
		stdfs::remove_all(dir, ec);
	}
	stdfs::path operator/(const char *leaf) const {
		return dir / leaf;
	}
};

bool AnyPartFile(const stdfs::path &dir) {
	for (auto &entry : stdfs::directory_iterator(dir)) {
		if (entry.path().filename().string().find(".part") != std::string::npos) {
			return true;
		}
	}
	return false;
}

//! The header the native converter writes for the tiny checkpoint: what a bundled graph built against a
//! fresh conversion of it would pin.
string TinyConvertedHeaderSha() {
	const auto bytes = SlurpFile("test/fixtures/ckpt/tiny.ckpt");
	auto sd = ReadTorchCkpt(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
	const auto header = CkptSafetensorsHeader(sd);
	return Sha256Hex(const_data_ptr_cast(header.data()), header.size());
}
} // namespace

TEST_CASE("tabfm_weights: a stale model.safetensors beside a .ckpt is reconverted before its header is judged",
          "[tabfm][weights][stale_weights]") {
	const CkptDir dir("tabfm_stale_weights_reconvert");
	WriteStaleSafetensors(dir / "model.safetensors");
	auto fs = FileSystem::CreateLocal();
	const auto expected = TinyConvertedHeaderSha();
	const auto sibling = (dir / "model.safetensors").string();
	REQUIRE(WeightsHeaderSha(*fs, sibling) != expected); // the precondition of the bug

	auto first = RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), expected, string());
	REQUIRE(first.state == ConvertedWeightsState::CONVERTED);
	REQUIRE(first.path == sibling);
	REQUIRE(WeightsHeaderSha(*fs, sibling) == expected);
	REQUIRE(first.bytes == NumericCast<int64_t>(stdfs::file_size(dir / "model.safetensors")));
	REQUIRE(!AnyPartFile(dir.dir));

	// Idempotent: a matching file is left alone.
	auto second = RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), expected, string());
	REQUIRE(second.state == ConvertedWeightsState::MATCHES);
}

TEST_CASE("tabfm_weights: a missing converted file is written from the checkpoint",
          "[tabfm][weights][stale_weights]") {
	const CkptDir dir("tabfm_stale_weights_missing");
	auto fs = FileSystem::CreateLocal();
	const auto expected = TinyConvertedHeaderSha();
	auto res = RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), expected, string());
	REQUIRE(res.state == ConvertedWeightsState::CONVERTED);
	REQUIRE(WeightsHeaderSha(*fs, (dir / "model.safetensors").string()) == expected);
}

TEST_CASE("tabfm_weights: a checkpoint that cannot produce the pinned header leaves the stale file alone",
          "[tabfm][weights][stale_weights]") {
	// TabPFN v2 / 2.5: their bundled graphs want the output of the Python convert step (split and transposed
	// attention weights), which the native converter cannot produce. Overwriting the file with a conversion
	// no graph reads would only make it worse; the caller reports STALE and says how to fix it.
	const CkptDir dir("tabfm_stale_weights_unconvertible");
	WriteStaleSafetensors(dir / "model.safetensors");
	const auto before = SlurpFile(dir / "model.safetensors");
	auto fs = FileSystem::CreateLocal();
	const string other(64, '0');
	auto res = RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), other, string());
	REQUIRE(res.state == ConvertedWeightsState::STALE);
	REQUIRE(res.ckpt_present); // the remedy then names the Python step, not a re-download
	REQUIRE(SlurpFile(dir / "model.safetensors") == before);
	// Memoized by file sizes: asking again gives the same answer without reconverting.
	REQUIRE(RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), other, string()).state ==
	        ConvertedWeightsState::STALE);

	// No checkpoint to reconvert from (convert_weights.py deletes its transient copy): STALE, not present.
	stdfs::rename(dir / "model.ckpt", dir / "moved.bin");
	res = RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), other, string());
	REQUIRE(res.state == ConvertedWeightsState::STALE);
	REQUIRE(!res.ckpt_present);
	stdfs::rename(dir / "moved.bin", dir / "model.ckpt");

	stdfs::remove(dir / "model.safetensors");
	res = RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), other, string());
	REQUIRE(res.state == ConvertedWeightsState::UNCONVERTIBLE);
	REQUIRE(!stdfs::exists(dir / "model.safetensors"));
}

TEST_CASE("tabfm_weights: a declared safetensors or a model without a pinned header is not touched",
          "[tabfm][weights][stale_weights]") {
	const CkptDir dir("tabfm_stale_weights_na");
	WriteStaleSafetensors(dir / "model.safetensors");
	auto fs = FileSystem::CreateLocal();
	REQUIRE(RefreshConvertedWeights(*fs, (dir / "model.safetensors").string(), TinyConvertedHeaderSha(), string())
	            .state == ConvertedWeightsState::NOT_APPLICABLE);
	REQUIRE(RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), string(), string()).state ==
	        ConvertedWeightsState::NOT_APPLICABLE);
	REQUIRE(WeightsHeaderSha(*fs, (dir / "model.safetensors").string()) != TinyConvertedHeaderSha());
}

TEST_CASE("tabfm_weights: concurrent refreshes of one stale file publish one complete conversion",
          "[tabfm][weights][stale_weights]") {
	// Two connections resolving the same stale model both refresh it. They used to share one ".part" that
	// DuckDB opens with O_TRUNC, so one could truncate the file the other was about to rename into place.
	const CkptDir dir("tabfm_stale_weights_threads");
	WriteStaleSafetensors(dir / "model.safetensors");
	const auto expected = TinyConvertedHeaderSha();
	const auto ckpt = (dir / "model.ckpt").string();
	std::atomic<int> converted {0};
	std::atomic<int> bad {0};
	std::vector<std::thread> threads;
	for (int i = 0; i < 8; i++) {
		threads.emplace_back([&]() {
			auto fs = FileSystem::CreateLocal();
			for (int round = 0; round < 4; round++) {
				auto res = RefreshConvertedWeights(*fs, ckpt, expected, string());
				if (res.state == ConvertedWeightsState::CONVERTED) {
					converted++;
				} else if (res.state != ConvertedWeightsState::MATCHES) {
					bad++;
				}
			}
		});
	}
	for (auto &t : threads) {
		t.join();
	}
	REQUIRE(bad == 0);
	REQUIRE(converted == 1); // the others find it current once they hold the lock
	auto fs = FileSystem::CreateLocal();
	REQUIRE(WeightsHeaderSha(*fs, (dir / "model.safetensors").string()) == expected);
	REQUIRE(!AnyPartFile(dir.dir));
	// A complete file: the converter's own output, byte for byte, from a fresh directory.
	const CkptDir fresh("tabfm_stale_weights_threads_ref");
	REQUIRE(RefreshConvertedWeights(*fs, (fresh / "model.ckpt").string(), expected, string()).state ==
	        ConvertedWeightsState::CONVERTED);
	REQUIRE(SlurpFile(dir / "model.safetensors") == SlurpFile(fresh / "model.safetensors"));
}

#ifndef _WIN32
TEST_CASE("tabfm_weights: a cache that will not take the converted file reports the write error, not the Python step",
          "[tabfm][weights][stale_weights]") {
	if (geteuid() == 0) {
		WARN("skipped: root ignores directory permissions");
		return;
	}
	const CkptDir dir("tabfm_stale_weights_readonly");
	WriteStaleSafetensors(dir / "model.safetensors");
	const auto before = SlurpFile(dir / "model.safetensors");
	stdfs::permissions(dir.dir, stdfs::perms::owner_read | stdfs::perms::owner_exec, stdfs::perm_options::replace);
	auto fs = FileSystem::CreateLocal();
	const auto expected = TinyConvertedHeaderSha();
	auto res = RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), expected, string());
	REQUIRE(res.state == ConvertedWeightsState::FAILED);
	REQUIRE(res.status.find("could not write") != string::npos);
	REQUIRE(SlurpFile(dir / "model.safetensors") == before);
	REQUIRE(!AnyPartFile(dir.dir));
	// Memoized: the next resolve does not re-read and re-convert the checkpoint, and says the same thing.
	auto again = RefreshConvertedWeights(*fs, (dir / "model.ckpt").string(), expected, string());
	REQUIRE(again.state == ConvertedWeightsState::FAILED);
	REQUIRE(again.status == res.status);

	const auto remedy = ConvertedWeightsRemedy("nori-30m", "classification", res.path, true, true, res.status);
	REQUIRE(remedy.find("writable") != string::npos);
	REQUIRE(remedy.find("could not write") != string::npos);
	REQUIRE(remedy.find("convert_weights.py") == string::npos);
}
#endif

TEST_CASE("tabfm_weights: the converted file sits beside the checkpoint whichever separator the path uses",
          "[tabfm][weights][stale_weights]") {
	// Windows CI: FileSystem::JoinPath writes '\\', so a resolved checkpoint path held no '/', and the
	// sibling came out as "./model.safetensors" -- the current directory, not the cache.
	REQUIRE(ConvertedSiblingPath("C:\\cache\\slug@rev\\classification\\model.ckpt") ==
	        "C:\\cache\\slug@rev\\classification\\model.safetensors");
	REQUIRE(ConvertedSiblingPath("C:/cache\\slug@rev\\classification/model.ckpt") ==
	        "C:/cache\\slug@rev\\classification/model.safetensors");
	REQUIRE(ConvertedSiblingPath("C:\\cache/slug@rev/classification\\model.ckpt") ==
	        "C:\\cache/slug@rev/classification\\model.safetensors");
	REQUIRE(ConvertedSiblingPath("/home/u/.cache/slug@rev/model.ckpt") == "/home/u/.cache/slug@rev/model.safetensors");
	REQUIRE(ConvertedSiblingPath("model.ckpt") == "./model.safetensors");
}

//===----------------------------------------------------------------------===//
// Installing a GPU plugin (InstallPlugin), with a directory as the release
//===----------------------------------------------------------------------===//

namespace {

struct PluginRelease {
	explicit PluginRelease(const string &name) {
		root = std::filesystem::temp_directory_path() / ("tabfm_plugin_" + name + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
		std::filesystem::create_directories(root / "release");
		artifact.plugin_name = "libtest_plugin.so";
		artifact.plugin_url = (root / "release" / "plugin").string();
		sidecar = (root / "release" / "plugin.sha256").string();
		ep = (root / "ep").string();
		installed = ep + "/" + artifact.plugin_name;
	}
	~PluginRelease() {
		std::error_code ec;
		std::filesystem::remove_all(root, ec);
	}
	static void Write(const string &path, const string &content) {
		std::ofstream(path, std::ios::binary | std::ios::trunc) << content;
	}
	static string Read(const string &path) {
		std::ifstream in(path, std::ios::binary);
		return string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
	}
	//! Publishes `content` with the checksum of `vouched`.
	void Publish(const string &content, const string &vouched) {
		Write(artifact.plugin_url, content);
		Write(sidecar, Sha256Hex(const_data_ptr_cast(vouched.data()), vouched.size()) + "  " + artifact.plugin_name + "\n");
	}
	PluginInstall Install(Connection &con) {
		return InstallPlugin(*con.context, "rocm", artifact, sidecar, ep);
	}
	size_t Files() const {
		return std::distance(std::filesystem::directory_iterator(ep), std::filesystem::directory_iterator());
	}
	std::filesystem::path root;
	RuntimeArtifact artifact;
	string sidecar, ep, installed;
};

} // namespace

TEST_CASE("tabfm_weights: an older GPU plugin is replaced by the release's, and kept when that fails", "[tabfm][weights][plugin_install]") {
	PluginRelease release("update");
	DuckDB db(nullptr);
	Connection con(db);
	release.Publish("older", "older");
	REQUIRE(release.Install(con).status == "downloaded");
	REQUIRE(release.Install(con).status == "cached");

	// the new plugin arrives damaged: refused, the installed one and its checksum stay
	release.Publish("damaged", "newer");
	REQUIRE_THROWS_WITH(release.Install(con), Catch::Matchers::Contains("installed plugin was kept"));
	REQUIRE(PluginRelease::Read(release.installed) == "older");
	REQUIRE(release.Files() == 2);

	// the release cannot be reached: the installed plugin is still the verified one, and the caller learns that nothing was compared
	std::filesystem::remove(release.sidecar);
	auto offline = release.Install(con);
	REQUIRE(offline.status == "cached");
	REQUIRE(!offline.unchecked.empty());
	REQUIRE(PluginRelease::Read(release.installed) == "older");

	release.Publish("newer", "newer");
	auto updated = release.Install(con);
	REQUIRE(updated.status == "updated");
	REQUIRE(updated.bytes == 5);
	REQUIRE(PluginRelease::Read(release.installed) == "newer");
	REQUIRE(release.Install(con).status == "cached");
	REQUIRE(release.Files() == 2); // the plugin and its checksum, no temporary files
}

TEST_CASE("tabfm_weights: an installed plugin that does not match its saved checksum is deleted, not updated", "[tabfm][weights][plugin_install]") {
	PluginRelease release("damaged");
	DuckDB db(nullptr);
	Connection con(db);
	release.Publish("plugin", "plugin");
	release.Install(con);
	PluginRelease::Write(release.installed, "tampered");
	REQUIRE_THROWS_WITH(release.Install(con), Catch::Matchers::Contains("does not match its published checksum"));
	REQUIRE(!std::filesystem::exists(release.installed));
	REQUIRE(release.Install(con).status == "downloaded");
}

// Stage 1 mirror contract. No public network or real weight files are needed.
// The v2 fixture file declares url/sha256 plus fallback {url, sha256, bytes}.
// A checkpoint fallback additionally declares format="ckpt": its own source
// digest is verified before conversion, then the PRIMARY digest is verified.
namespace {
const string MIRROR_ROOT = "https://huggingface.co/datazoo/anofox-tabfm-models/resolve/";
const string MIRROR_TEST_REV(40, '1');
const string UPSTREAM_TEST_REV(40, '2');
const string MIRROR_REL = "mirror-fixture/classification/model.safetensors";
const string MIRROR_URL = MIRROR_ROOT + MIRROR_TEST_REV + "/" + MIRROR_REL;
const string UPSTREAM_URL = "https://huggingface.co/acme/original/resolve/" + UPSTREAM_TEST_REV + "/model.safetensors";
const string UPSTREAM_CKPT_URL = "https://huggingface.co/acme/original/resolve/" + UPSTREAM_TEST_REV + "/model.ckpt";
const std::set<string> MIRROR_MODELS = {"mitra", "mitra-v2", "tabdpt", "tabdpt-v1-3", "orion-bix", "orion-msp",
                                      "tabicl-v2", "nori-30m", "nori-1-5", "nori-1-5-62m", "kumo-tabular-small",
                                      "kumo-tabular-medium", "kumo-tabular-large"};

string MirrorDigest(const string &bytes) {
	return Sha256Hex(const_data_ptr_cast(bytes.data()), bytes.size());
}

string SqlLiteral(const string &s) {
	return "'" + StringUtil::Replace(s, "'", "''") + "'";
}

// The actual downloader opens this through DuckDB's filesystem. Only the
// transport is substituted; SQL binding, caching, hashing, atomic publication
// and conversion remain production code. Unconfigured URLs fail closed.
class MirrorTransport : public FileSystem {
public:
	std::map<string, string> files;
	std::map<string, string> errors;
	std::vector<string> requests;
	unique_ptr<FileSystem> local = FileSystem::CreateLocal();
	string GetName() const override { return "tabfm-mirror-test"; }
	bool CanHandleFile(const string &path) override { return StringUtil::StartsWith(path, "https://"); }
	unique_ptr<FileHandle> OpenFile(const string &path, FileOpenFlags flags, optional_ptr<FileOpener> opener) override {
		requests.push_back(path);
		auto error = errors.find(path);
		if (error != errors.end()) {
			throw IOException(error->second);
		}
		auto file = files.find(path);
		if (file == files.end()) {
			throw IOException("mirror test: no route for %s", path);
		}
		return local->OpenFile(file->second, flags, opener);
	}
};

struct MirrorHarness {
	stdfs::path root;
	DuckDB db {nullptr};
	Connection con {db};
	MirrorTransport *transport;

	MirrorHarness() {
		static std::atomic<uint64_t> serial {0};
		root = stdfs::temp_directory_path() /
		       ("tabfm_mirror_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
		        "_" + std::to_string(serial++));
		stdfs::create_directories(root);
		Ok("LOAD anofox_tabfm");
		Ok("SET autoload_known_extensions = false");
		Ok("SET autoinstall_known_extensions = false");
		Ok("SET anofox_tabfm_device = 'cpu'");
		Ok("SET anofox_tabfm_cache_dir = " + SqlLiteral((root / "cache").string()));
		auto fs = make_uniq<MirrorTransport>();
		transport = fs.get();
		FileSystem::GetFileSystem(*con.context).RegisterSubSystem(std::move(fs));
	}
	~MirrorHarness() {
		std::error_code ec;
		stdfs::remove_all(root, ec);
	}
	QueryResultPtr Ok(const string &sql) {
		auto result = con.Query(sql);
		INFO(sql);
		INFO((result->HasError() ? result->GetError() : "query succeeded"));
		REQUIRE(!result->HasError());
		return result;
	}
	stdfs::path Write(const stdfs::path &rel, const string &bytes) {
		auto path = root / rel;
		stdfs::create_directories(path.parent_path());
		std::ofstream out(path, std::ios::binary);
		out.write(bytes.data(), bytes.size());
		out.close();
		REQUIRE(out.good());
		return path;
	}
	string FixtureBytes() const { return SlurpFile("test/fixtures/mitra/model_classification.safetensors"); }
	stdfs::path CachePath(const string &leaf = "model.safetensors") const {
		return root / "cache" / ("acme__original@" + UPSTREAM_TEST_REV) / leaf;
	}
	void Register(const string &payload, const string &fallback_bytes = "", bool checkpoint = false) {
		const auto original = fallback_bytes.empty() ? payload : fallback_bytes;
		const auto fixture_dir = stdfs::absolute("test/fixtures/mitra").generic_string();
		// Parse through the real schema parser: today's parser silently ignores
		// sha256/fallback, so these tests compile and fail on BEHAVIOUR in red.
		const auto json = R"({"schema_version":2,"id":"mirror-fixture",
		 "license":{"id":"apache-2.0","commercial":true,"redistributable":true},
		 "preprocessing_profile":"mitra_v1_minimal",
		 "weights":{"classification":{"repo":"acme/original","revision":")" + UPSTREAM_TEST_REV + R"(",
		 "files":[{"path":"model.safetensors","url":")" + MIRROR_URL + R"(","bytes":)" +
		 std::to_string(payload.size()) + R"(,"sha256":")" + MirrorDigest(payload) + R"(","fallback":{"url":")" +
		 (checkpoint ? UPSTREAM_CKPT_URL : UPSTREAM_URL) + R"(","sha256":")" + MirrorDigest(original) + R"(","bytes":)" + std::to_string(original.size()) +
		 R"(,"path":")" + (checkpoint ? "model.ckpt" : "model.safetensors") +
		 R"(","format":")" + (checkpoint ? "ckpt" : "safetensors") + R"("}}]}},
		 "graph":{"classification":")" + fixture_dir + R"(/graph_mitra_classification.onnx",
		 "tensor_map":{"classification":")" + fixture_dir + R"(/tensor_map_mitra_classification.json"}}})";
		TabFMState::Get(*con.context)->RegisterModelSpec(ParseModelSpec(json));
	}
	QueryResultPtr Download() {
		return con.Query("SELECT * FROM tabfm_download('classification', model := 'mirror-fixture')");
	}
	template <class RESULT>
	void AssertPublished(RESULT &result, const string &payload) {
		INFO((result.HasError() ? result.GetError() : "query succeeded"));
		REQUIRE(!result.HasError());
		REQUIRE(result.RowCount() == 1);
		CHECK(stdfs::path(duckdb_compat::ResultValue(result, 0, 0).ToString()) == CachePath());
		CHECK(SlurpFile(CachePath()) == payload);
		CHECK(!stdfs::exists(CachePath("model.ckpt")));
		CHECK(!AnyPartFile(CachePath().parent_path()));
	}
	void AssertFixturePredictions() {
		// The runtime must use the downloaded file, without Python or a checkpoint.
		Ok("CREATE TABLE mirror_rows AS SELECT i AS row_id, i::DOUBLE AS x, (i % 2)::VARCHAR AS y FROM range(8) r(i)");
		auto prediction = Ok("SELECT row_id, yhat FROM tabfm_classify('mirror_rows', 'y', model := 'mirror-fixture') ORDER BY row_id");
		REQUIRE(prediction->RowCount() == 8);
		// Independent path through today's on-disk fixture; exact predictions.
		Ok("CALL tabfm_register_model(id := 'original-fixture', classification_graph := " +
		     SqlLiteral(stdfs::absolute("test/fixtures/mitra/graph_mitra_classification.onnx").generic_string()) +
		     ", classification_weights := " + SqlLiteral(stdfs::absolute("test/fixtures/mitra/model_classification.safetensors").generic_string()) +
		     ", classification_tensor_map := " + SqlLiteral(stdfs::absolute("test/fixtures/mitra/tensor_map_mitra_classification.json").generic_string()) +
		     ", license := 'apache-2.0', preprocessing_profile := 'mitra_v1_minimal', max_classes := 10)");
		auto original = Ok("SELECT row_id, yhat FROM tabfm_classify('mirror_rows', 'y', model := 'original-fixture') ORDER BY row_id");
		CHECK(prediction->ToString() == original->ToString());
		CHECK(!stdfs::exists(CachePath("model.ckpt")));
	}

};

vector<ModelSpec> BeforeMirrorSpecs() {
	using namespace duckdb_yyjson;
	auto bytes = SlurpFile("test/fixtures/mirror/upstream_catalog.json");
	auto doc = yyjson_read(bytes.data(), bytes.size(), 0);
	REQUIRE(doc != nullptr);
	vector<ModelSpec> specs;
	size_t idx, max;
	yyjson_val *val;
	yyjson_arr_foreach(yyjson_doc_get_root(doc), idx, max, val) {
		auto json = yyjson_val_write(val, 0, nullptr);
		specs.push_back(ParseModelSpec(json));
		free(json);
	}
	yyjson_doc_free(doc);
	return specs;
}
} // namespace

TEST_CASE("tabfm mirror: eligible builtins request pinned compute artifacts first", "[tabfm][weights][mirror]") {
	for (const auto &spec : BeforeMirrorSpecs()) {
		if (!MIRROR_MODELS.count(spec.id)) { continue; }
		for (const auto &task : spec.tasks) {
			DYNAMIC_SECTION(spec.id << "/" << TabFMTaskName(task.first)) {
				MirrorHarness h;
				// No transport route: inspect the very first requested URL, without
				// fetching weights or depending on any particular registry layout.
				auto result = h.con.Query("CALL tabfm_download('" + string(TabFMTaskName(task.first)) +
				                          "', model := '" + spec.id + "')");
				REQUIRE(result->HasError());
				REQUIRE(!h.transport->requests.empty());
				const auto &url = h.transport->requests.front();
				CHECK(StringUtil::StartsWith(url, MIRROR_ROOT));
				CHECK(StringUtil::EndsWith(url, ".safetensors"));
				CHECK(url.find("/" + spec.id + "/") != string::npos);
				CHECK(url.find("/resolve/main/") == string::npos);
				if (StringUtil::StartsWith(url, MIRROR_ROOT)) {
					const auto rev = url.substr(MIRROR_ROOT.size(), url.find('/', MIRROR_ROOT.size()) - MIRROR_ROOT.size());
					CHECK(rev == "a8739c78a86631154a7058385f5e5f86b3510f9b"); // the published datazoo/anofox-tabfm-models commit
				}
			}
		}
	}
}

TEST_CASE("tabfm mirror: excluded catalog sources and license gates stay unchanged", "[tabfm][weights][mirror]") {
	const auto registry = ModelRegistry::Build();
	for (const auto &before : BeforeMirrorSpecs()) {
		const auto &after = registry.Get(before.id);
		DYNAMIC_SECTION(before.id) {
			CHECK(after.license.id == before.license.id);
			CHECK(after.license.commercial == before.license.commercial);
			CHECK(after.license.redistributable == before.license.redistributable);
			CHECK(after.license.gate_setting == before.license.gate_setting);
			CHECK(after.license.text_resource == before.license.text_resource);
			CHECK(after.license.attribution.find(before.license.attribution) != string::npos);
			if (!MIRROR_MODELS.count(before.id)) {
				CHECK(after.license.attribution == before.license.attribution);
				for (const auto &task : before.tasks) {
					const auto &art = after.tasks.at(task.first);
					CHECK(art.repo == task.second.repo);
					CHECK(art.revision == task.second.revision);
					REQUIRE(art.files.size() == task.second.files.size());
					for (idx_t i = 0; i < art.files.size(); i++) {
						CHECK(art.files[i].url == task.second.files[i].url);
						CHECK(art.files[i].path == task.second.files[i].path);
						CHECK(art.files[i].bytes == task.second.files[i].bytes);
					}
				}
			}
		}
	}
}

TEST_CASE("tabfm mirror: attribution output retains authors and adds the mirror", "[tabfm][weights][mirror]") {
	MirrorHarness h;
	for (const auto &spec : BeforeMirrorSpecs()) {
		if (!MIRROR_MODELS.count(spec.id)) { continue; }
		DYNAMIC_SECTION(spec.id) {
			auto result = h.Ok("SELECT attribution FROM tabfm_list_models() WHERE model = '" + spec.id + "'");
			REQUIRE(result->RowCount() == 1);
			auto attribution = duckdb_compat::ResultValue(*result, 0, 0).ToString();
			CHECK(attribution.find(spec.license.attribution) != string::npos);
			CHECK(attribution.find("https://huggingface.co/datazoo/anofox-tabfm-models") != string::npos);
		}
	}
}

TEST_CASE("tabfm mirror: file URL base serves byte identical ready to infer weights", "[tabfm][weights][mirror]") {
	MirrorHarness h;
	const auto payload = h.FixtureBytes();
	h.Register(payload);
	h.Write(stdfs::path("staging") / MIRROR_REL, payload);
	h.Ok("SET anofox_tabfm_model_base_url = " + SqlLiteral("file://" + (h.root / "staging").generic_string()));
	auto result = h.Download();
	h.AssertPublished(*result, payload);
	CHECK(h.transport->requests.empty());
	CHECK(StringUtil::StartsWith(duckdb_compat::ResultValue(*result, 1, 0).ToString(), "file://"));
	CHECK(duckdb_compat::ResultValue(*result, 3, 0).ToString() == "downloaded");
	h.AssertFixturePredictions();
}

TEST_CASE("tabfm mirror: unavailable mirror falls back once to pinned upstream", "[tabfm][weights][mirror]") {
	for (const auto &error : {"HTTP GET error: HTTP 404 (Not Found)", "Could not connect: Connection refused"}) {
		DYNAMIC_SECTION(error) {
			MirrorHarness h;
			const auto payload = h.FixtureBytes();
			h.Register(payload);
			h.transport->errors[MIRROR_URL] = error;
			h.transport->files[UPSTREAM_URL] = h.Write("upstream.safetensors", payload).string();
			auto result = h.Download();
			CHECK((h.transport->requests == std::vector<string> {MIRROR_URL, UPSTREAM_URL}));
			h.AssertPublished(*result, payload);
			CHECK(duckdb_compat::ResultValue(*result, 1, 0).ToString() == UPSTREAM_URL);
		}
	}
}

TEST_CASE("tabfm mirror: same size corruption is fatal and never falls back", "[tabfm][weights][mirror]") {
	MirrorHarness h;
	const auto payload = h.FixtureBytes();
	h.Register(payload);
	auto corrupt = payload;
	corrupt.back() ^= 1;
	h.transport->files[MIRROR_URL] = h.Write("corrupt.safetensors", corrupt).string();
	h.transport->files[UPSTREAM_URL] = h.Write("good.safetensors", payload).string();
	auto result = h.Download();
	CHECK(h.transport->requests == std::vector<string> {MIRROR_URL});
	CHECK(result->HasError());
	CHECK(StringUtil::Lower(result->HasError() ? result->GetError() : "").find("sha256") != string::npos);
	CHECK(!stdfs::exists(h.CachePath()));
	CHECK(!AnyPartFile(h.CachePath().parent_path()));
}

TEST_CASE("tabfm mirror: fallback is checked against the same expected digest", "[tabfm][weights][mirror]") {
	MirrorHarness h;
	const auto payload = h.FixtureBytes();
	h.Register(payload);
	auto corrupt = payload;
	corrupt.back() ^= 1;
	h.transport->errors[MIRROR_URL] = "HTTP GET error: HTTP 404 (Not Found)";
	h.transport->files[UPSTREAM_URL] = h.Write("corrupt-upstream.safetensors", corrupt).string();
	auto result = h.Download();
	CHECK((h.transport->requests == std::vector<string> {MIRROR_URL, UPSTREAM_URL}));
	CHECK(result->HasError());
	CHECK(StringUtil::Lower(result->HasError() ? result->GetError() : "").find("sha256") != string::npos);
	CHECK(!stdfs::exists(h.CachePath()));
}

TEST_CASE("tabfm mirror: old upstream cache and converted-only cache avoid all fetches", "[tabfm][weights][mirror]") {
	for (const string kind : {"unchanged safetensors", "converted only", "converted beside checkpoint"}) {
		DYNAMIC_SECTION(kind) {
			MirrorHarness h;
			const auto payload = h.FixtureBytes();
			h.Register(payload, kind == "unchanged safetensors" ? "" : "must not be parsed",
			           kind != "unchanged safetensors");
			h.Write(h.CachePath(), payload);
			// If present, a deliberately unreadable ckpt catches an unnecessary
			// conversion. If absent, the old converted-only cache still works.
			if (kind == "converted beside checkpoint") { h.Write(h.CachePath("model.ckpt"), "must not be parsed"); }
			const auto timestamp = stdfs::last_write_time(h.CachePath());
			auto result = h.Download();
			INFO((result->HasError() ? result->GetError() : "query succeeded"));
			REQUIRE(!result->HasError());
			REQUIRE(result->RowCount() == 1);
			CHECK(duckdb_compat::ResultValue(*result, 3, 0).ToString() == "cached");
			CHECK(h.transport->requests.empty());
			CHECK(SlurpFile(h.CachePath()) == payload);
			CHECK(stdfs::last_write_time(h.CachePath()) == timestamp);
			auto models = h.Ok("SELECT path FROM tabfm_models() WHERE model = 'mirror-fixture'");
			REQUIRE(models->RowCount() == 1);
			CHECK(stdfs::path(duckdb_compat::ResultValue(*models, 0, 0).ToString()) == h.CachePath());
		}
	}
}

TEST_CASE("tabfm mirror: preconverted artifact never opens or converts an upstream checkpoint", "[tabfm][weights][mirror]") {
	MirrorHarness h;
	const auto payload = h.FixtureBytes();
	h.Register(payload, "not a checkpoint", true);
	h.transport->files[MIRROR_URL] = h.Write("ready.safetensors", payload).string();
	h.transport->errors[UPSTREAM_CKPT_URL] = "checkpoint conversion must not be needed";
	auto result = h.Download();
	h.AssertPublished(*result, payload);
	CHECK(h.transport->requests == std::vector<string> {MIRROR_URL});
	auto fs = FileSystem::CreateLocal();
	CHECK(WeightsHeaderSha(*fs, h.CachePath().string()) ==
	      WeightsHeaderSha(*fs, "test/fixtures/mitra/model_classification.safetensors"));
	h.AssertFixturePredictions();
}

TEST_CASE("tabfm mirror: checkpoint fallback must produce exactly the pinned compute bytes", "[tabfm][weights][mirror]") {
	MirrorHarness h;
	const auto checkpoint = SlurpFile("test/fixtures/ckpt/tiny.ckpt");
	const auto tensors = ReadTorchCkpt(reinterpret_cast<const uint8_t *>(checkpoint.data()), checkpoint.size());
	string compute;
	WriteCkptAsSafetensors(tensors, [&](const void *bytes, idx_t size) {
		compute.append(static_cast<const char *>(bytes), size);
	});
	h.Register(compute, checkpoint, true);
	h.transport->errors[MIRROR_URL] = "HTTP GET error: HTTP 404 (Not Found)";
	h.transport->files[UPSTREAM_CKPT_URL] = h.Write("upstream.ckpt", checkpoint).string();
	auto result = h.Download();
	CHECK((h.transport->requests == std::vector<string> {MIRROR_URL, UPSTREAM_CKPT_URL}));
	h.AssertPublished(*result, compute);
}

TEST_CASE("tabfm mirror: a corrupted fallback checkpoint is refused before conversion", "[tabfm][weights][mirror]") {
	MirrorHarness h;
	const auto checkpoint = SlurpFile("test/fixtures/ckpt/tiny.ckpt");
	const auto tensors = ReadTorchCkpt(reinterpret_cast<const uint8_t *>(checkpoint.data()), checkpoint.size());
	string compute;
	WriteCkptAsSafetensors(tensors, [&](const void *bytes, idx_t size) { compute.append(static_cast<const char *>(bytes), size); });
	h.Register(compute, checkpoint, true);
	auto corrupt = checkpoint;
	corrupt.back() ^= 1;
	h.transport->errors[MIRROR_URL] = "Could not connect: Connection refused";
	h.transport->files[UPSTREAM_CKPT_URL] = h.Write("corrupt.ckpt", corrupt).string();
	auto result = h.Download();
	CHECK((h.transport->requests == std::vector<string> {MIRROR_URL, UPSTREAM_CKPT_URL}));
	REQUIRE(result->HasError());
	CHECK(StringUtil::Lower(result->HasError() ? result->GetError() : "").find("sha256") != string::npos);
	CHECK(!stdfs::exists(h.CachePath()));
}

TEST_CASE("tabfm mirror: auth errors are not treated as an unavailable mirror", "[tabfm][weights][mirror]") {
	for (const auto &status : {"HTTP 401 Unauthorized", "HTTP 403 Forbidden"}) {
		DYNAMIC_SECTION(status) {
			MirrorHarness h;
			const auto payload = h.FixtureBytes();
			h.Register(payload);
			h.transport->errors[MIRROR_URL] = status;
			h.transport->files[UPSTREAM_URL] = h.Write("good.safetensors", payload).string();
			auto result = h.Download();
			REQUIRE(result->HasError());
			CHECK(h.transport->requests == std::vector<string> {MIRROR_URL});
			CHECK(result->GetError().find("CREATE SECRET") != string::npos);
			CHECK(!stdfs::exists(h.CachePath()));
		}
	}
}

TEST_CASE("tabfm mirror: a legacy checkpoint cache is converted without fetching again", "[tabfm][weights][mirror]") {
	MirrorHarness h;
	const auto checkpoint = SlurpFile("test/fixtures/ckpt/tiny.ckpt");
	const auto tensors = ReadTorchCkpt(reinterpret_cast<const uint8_t *>(checkpoint.data()), checkpoint.size());
	string compute;
	WriteCkptAsSafetensors(tensors, [&](const void *bytes, idx_t size) { compute.append(static_cast<const char *>(bytes), size); });
	h.Register(compute, checkpoint, true);
	h.Write(h.CachePath("model.ckpt"), checkpoint);
	auto result = h.Download();
	CHECK(h.transport->requests.empty());
	INFO((result->HasError() ? result->GetError() : "query succeeded"));
	REQUIRE(!result->HasError());
	CHECK(SlurpFile(h.CachePath()) == compute);
	CHECK(SlurpFile(h.CachePath("model.ckpt")) == checkpoint);
	CHECK(!AnyPartFile(h.CachePath().parent_path()));
}

TEST_CASE("tabfm mirror: default compute artifacts retain the existing upstream cache locations", "[tabfm][weights][mirror]") {
	const auto registry = ModelRegistry::Build();
	for (const auto &before : BeforeMirrorSpecs()) {
		if (!MIRROR_MODELS.count(before.id)) { continue; }
		for (const auto &task : before.tasks) {
			DYNAMIC_SECTION(before.id << "/" << TabFMTaskName(task.first)) {
				const auto &after = registry.Get(before.id).tasks.at(task.first);
				CHECK(after.repo == task.second.repo);
				CHECK(after.revision == task.second.revision);
				REQUIRE(after.files.size() == task.second.files.size());
				for (idx_t i = 0; i < after.files.size(); i++) {
					const auto &file = task.second.files[i];
					const bool converted = StringUtil::EndsWith(file.path, ".ckpt");
					const auto expected = stdfs::path(converted ? ConvertedSiblingPath(file.path) : file.path)
					                          .lexically_normal().generic_string();
					CHECK(after.files[i].path == expected);
					CHECK(after.files[i].bytes <= file.bytes);
					if (!converted) { CHECK(after.files[i].bytes == file.bytes); }
				}
			}
		}
	}
}

TEST_CASE("tabfm mirror: converted fallback must also match the final artifact digest", "[tabfm][weights][mirror]") {
	MirrorHarness h;
	const auto checkpoint = SlurpFile("test/fixtures/ckpt/tiny.ckpt");
	const auto tensors = ReadTorchCkpt(reinterpret_cast<const uint8_t *>(checkpoint.data()), checkpoint.size());
	string compute;
	WriteCkptAsSafetensors(tensors, [&](const void *bytes, idx_t size) { compute.append(static_cast<const char *>(bytes), size); });
	// The source checkpoint has the correct source hash, but cannot produce the
	// advertised artifact. Verifying only the checkpoint would silently publish
	// a different payload under the mirror artifact's identity.
	compute.back() ^= 1;
	h.Register(compute, checkpoint, true);
	h.transport->errors[MIRROR_URL] = "HTTP GET error: HTTP 404 (Not Found)";
	h.transport->files[UPSTREAM_CKPT_URL] = h.Write("upstream.ckpt", checkpoint).string();
	auto result = h.Download();
	CHECK((h.transport->requests == std::vector<string> {MIRROR_URL, UPSTREAM_CKPT_URL}));
	REQUIRE(result->HasError());
	CHECK(StringUtil::Lower(result->GetError()).find("sha256") != string::npos);
	CHECK(!stdfs::exists(h.CachePath()));
}

namespace {
struct Q8TinyHarness {
	DuckDB db {nullptr};
	Connection con {db};
	Q8TinyHarness(const string &expected, const string &actual) {
		Ok("LOAD anofox_tabfm");
		Ok("SET anofox_tabfm_device='cpu'");
		Ok("SET anofox_tabfm_threads=1");
		Ok("SET anofox_tabfm_context_cache=false");
		TabFMState::Get(*con.context)->RegisterModelSpec(LoadModelSpecFile(
		    stdfs::absolute("test/fixtures/q8_variants/tiny/" + expected + "-" + actual + ".json").generic_string()));
		string columns;
		for (int i = 0; i < 32; ++i) {
			columns += ", (CASE WHEN i % 2 = 0 THEN -1.0 ELSE 1.0 END)::DOUBLE AS x" + std::to_string(i);
		}
		Ok("CREATE TABLE q8_tiny AS SELECT i AS row_id" + columns +
		   ", CASE WHEN i < 4 THEN CASE WHEN i % 2 = 0 THEN 'a' ELSE 'b' END END AS label FROM range(6) t(i)");
	}
	void Ok(const string &sql) {
		auto result = con.Query(sql);
		INFO((result->HasError() ? result->GetError() : sql));
		REQUIRE(!result->HasError());
	}
	auto Predict() { // Query()'s result type differs between DuckDB 1.5 and 2.0
		return con.Query("SELECT row_id,yhat,yhat_score FROM tabfm_classify('q8_tiny','label',keep := ['row_id'],"
		                 " opts := MAP{'context_values':'false'}) WHERE NOT is_training ORDER BY row_id");
	}
};
}

TEST_CASE("q8 injection: tiny offline packed checkpoint runs through SQL", "[tabfm][weights][q8_variants]") {
	Q8TinyHarness baseline("f32", "f32");
	auto a = baseline.Predict();
	INFO((a->HasError() ? a->GetError() : "fp32 control succeeded"));
	REQUIRE(!a->HasError());
	REQUIRE(a->RowCount() == 2);
	Q8TinyHarness packed("q8_0", "q8_0");
	auto b = packed.Predict();
	INFO((b->HasError() ? b->GetError() : "packed injection succeeded"));
	REQUIRE(!b->HasError());
	REQUIRE(b->RowCount() == 2);
	for (idx_t row = 0; row < 2; ++row) {
		CHECK(duckdb_compat::ResultValue(*b, 0, row) == duckdb_compat::ResultValue(*a, 0, row));
		CHECK(duckdb_compat::ResultValue(*b, 1, row) == duckdb_compat::ResultValue(*a, 1, row));
		CHECK(duckdb_compat::ResultValue(*b, 2, row).GetValue<double>() ==
		      Approx(duckdb_compat::ResultValue(*a, 2, row).GetValue<double>()).margin(.002));
	}
}

TEST_CASE("q8 cache identity: fp32 bytes never satisfy a packed manifest", "[tabfm][weights][q8_variants]") {
	Q8TinyHarness h("q8_0", "f32");
	auto result = h.Predict();
	REQUIRE(result->HasError());
	CHECK(result->GetError().find("header") != string::npos);
}

TEST_CASE("q8 cache identity: packed bytes never satisfy an fp32 manifest", "[tabfm][weights][q8_variants]") {
	Q8TinyHarness h("f32", "q8_0");
	auto result = h.Predict();
	REQUIRE(result->HasError());
	CHECK(result->GetError().find("header") != string::npos);
}

TEST_CASE("q8 control: original fp32 tiny checkpoint executes", "[tabfm][weights][q8_control]") {
	Q8TinyHarness h("f32", "f32");
	auto result = h.Predict();
	INFO((result->HasError() ? result->GetError() : "fp32 control succeeded"));
	REQUIRE(!result->HasError());
	REQUIRE(result->RowCount() == 2);
	CHECK(duckdb_compat::ResultValue(*result, 0, 0).GetValue<int64_t>() == 4);
	CHECK(duckdb_compat::ResultValue(*result, 0, 1).GetValue<int64_t>() == 5);
	CHECK(duckdb_compat::ResultValue(*result, 1, 0) != duckdb_compat::ResultValue(*result, 1, 1));
}

TEST_CASE("q8 cache identity: re-registering a name cannot reuse the old fp32 session", "[tabfm][weights][q8_variants]") {
    Q8TinyHarness h("f32", "f32");
    REQUIRE(!h.Predict()->HasError());
    auto spec = LoadModelSpecFile(stdfs::absolute("test/fixtures/q8_variants/tiny/q8_0-f32.json").generic_string());
    spec.id = "tiny-f32-f32";
    TabFMState::Get(*h.con.context)->RegisterModelSpec(spec);
    auto result = h.Predict();
    REQUIRE(result->HasError());
    CHECK(result->GetError().find("header") != string::npos);
}
