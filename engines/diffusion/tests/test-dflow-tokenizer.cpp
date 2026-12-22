#include <cstdlib>
#include <iostream>
#include "model/te/dflow_tokenizer.hpp"
#include "tokenizers/tokenizer_config.h"

int main(int argc, char** argv) {
    const char* path = std::getenv("DFLOW_TEST_TOKENIZER");
    if (!path || !*path)
        return 77;
    try {
        DFlowNative::require(argc == 2, "expected tokenizer case file");
        std::ifstream input(argv[1]);
        nlohmann::json cases;
        input >> cases;
        TokenizerConfig bare(path), assigned((std::string("main=") + path).c_str());
        DFlowNative::require(bare.path(TokenizerConfig::MAIN) == assigned.path(TokenizerConfig::MAIN), "tokenizer slot mismatch");
        bare.validate_usage();
        assigned.validate_usage();
        for (const auto& test : cases) {
            const auto actual = DFlowNative::tokenize(test.at("prompt"), bare.path(TokenizerConfig::MAIN));
            DFlowNative::require(actual == test.at("reference_ids").get<std::vector<int>>(), "tokenizer ID mismatch");
        }
        std::cout << cases.size() << " tokenizer reference cases passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
