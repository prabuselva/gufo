#include "staging/integration/staging_dialects.hpp"

#include "staging/models/gemma4/tool_calls.hpp"
#include "staging/models/ling3_0/tool_calls.hpp"

namespace gufo::server {

void RegisterStagingToolDialects() {
  // Thread-safe one-time registration; re-registering an identity replaces
  // it, but the dialects are static so the work happens once.
  static const bool registered = [] {
    models::gemma4::RegisterToolDialect();
    models::ling3_0::RegisterToolDialect();
    return true;
  }();
  static_cast<void>(registered);
}

}  // namespace gufo::server
