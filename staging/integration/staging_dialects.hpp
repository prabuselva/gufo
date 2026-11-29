#ifndef GUFO_STAGING_INTEGRATION_STAGING_DIALECTS_HPP_
#define GUFO_STAGING_INTEGRATION_STAGING_DIALECTS_HPP_

namespace gufo::server {

// Staging model packages are pre-extension-registry: their native tool-call
// dialects reach the shared serve pipeline through explicit registration.
// Idempotent; every staging entry point calls it before creating a runner.
void RegisterStagingToolDialects();

}  // namespace gufo::server

#endif  // GUFO_STAGING_INTEGRATION_STAGING_DIALECTS_HPP_
