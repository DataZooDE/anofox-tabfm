//===----------------------------------------------------------------------===//
//                         anofox-tabfm
//
// tabfm_weights.hpp — the weights-lifecycle module's testable surface (WS-D).
// The SQL functions themselves register through tabfm_registration.hpp; this
// header exposes only the pure helpers that carry their own unit tests.
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/string.hpp"
#include "duckdb/common/vector.hpp"
#include "tabfm_manifest.hpp"

namespace duckdb {

class ClientContext;
class FileSystem;

namespace anofox {

//! Restore a mirrored compute artifact from a pre-existing, pinned checkpoint.
//! Returns false if no legacy checkpoint exists. Never uses the network.
bool RestoreMirrorCache(FileSystem &fs, const ManifestFile &file, const string &target,
                        const string &legacy, const string &header_sha, const string &tensor_map);

//! Map an HTTP auth failure raised while fetching `url` into an actionable
//! remediation (SQL-API §5: every error names the SET/CALL that fixes it).
//!
//! A gated HuggingFace repo answers an anonymous GET with **401** (no
//! credentials) or **403** (credentials present, license not accepted), and
//! httpfs surfaces that as a bare status line naming neither the secret nor the
//! license page. Returns the replacement message, or **""** when `error` is not
//! an auth failure — 404s, connection errors and the missing-httpfs
//! MissingExtensionException must keep their own remediation.
string HttpAuthRemediation(const string &error, const string &url);

//! What tabfm_download_runtime fetches for a backend: its plugin, from anofox-ggml-adapter's release assets (built by its plugins.yml).
struct RuntimeArtifact {
	string plugin_name;
	string plugin_url;
};

//! Resolve what tabfm_download_runtime(`backend`) must fetch on THIS host. False with `error` set for a backend that is unknown or not published here.
bool ResolveRuntimeArtifact(const string &backend, RuntimeArtifact &out, string &error);

struct PluginInstall {
	string path;
	int64_t bytes = 0;
	string status; // "cached", "updated" or "downloaded"
	//! Why the installed plugin could not be compared with the release; empty when it was. The plugin is still verified against its saved checksum.
	string unchecked;
};

//! Puts the plugin at `artifact.plugin_url` into `ep_path`, verified against the checksum file at `sidecar_url` before anything loads it. An
//! installed plugin that is intact but not the release's is replaced; when that fails the installed one stays.
PluginInstall InstallPlugin(ClientContext &context, const string &backend, const RuntimeArtifact &artifact, const string &sidecar_url,
                            const string &ep_path);

} // namespace anofox
} // namespace duckdb
