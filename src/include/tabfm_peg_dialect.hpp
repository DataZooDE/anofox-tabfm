#pragma once

#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {
namespace anofox {

// The `tabfm` SQL dialect (PREDICT / IMPUTE / GENERATE / CROSS VALIDATE), syntax
// sugar over the anofox_tabfm_* table macros. Enabled per session with
// `SET current_dialect = 'tabfm'`. A no-op on DuckDB versions without PEG
// dialect support (1.5.x), where the functions remain the interface.
void RegisterPegDialect(ExtensionLoader &loader); // tabfm_peg_dialect.cpp

} // namespace anofox
} // namespace duckdb
