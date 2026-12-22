#ifndef __SD_DFLOW_COREML_H__
#define __SD_DFLOW_COREML_H__

#include <memory>
#include <string>
#include <vector>
#include "ggml-backend.h"

namespace DFlowNative {
    struct CoreMLPrefix;
    void validate_prefix(const std::string& path);
    std::shared_ptr<CoreMLPrefix> load_prefix(const std::string& path, ggml_backend_t backend);
    void compute_prefix(CoreMLPrefix& prefix, ggml_backend_t backend, ggml_cgraph* graph, const std::vector<ggml_tensor*>& mlps);
}
#endif
