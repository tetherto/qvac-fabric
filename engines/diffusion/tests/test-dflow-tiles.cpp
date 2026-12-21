#include <iostream>
#include "model/vae/dinac3.hpp"

int main() {
    using Decoder = DFlowNative::Dinac3Decoder;
    for (int size = 1; size <= 512; ++size) {
        std::vector<int> coverage(size);
        for (int begin = 0; begin < size;) {
            const int origin    = Decoder::tile_origin(begin, size);
            const int patch_end = origin + std::min(size, Decoder::tile_size + 2 * Decoder::tile_halo);
            int end             = begin + Decoder::tile_size;
            while (end < size && Decoder::tile_origin(end, size) == origin)
                end += Decoder::tile_size;
            end = std::min(end, size);
            if (origin < 0 || origin > begin || patch_end > size || patch_end < end ||
                origin > std::max(0, begin - Decoder::tile_halo) || patch_end < std::min(size, end + Decoder::tile_halo)) {
                std::cerr << "invalid tile bounds or halo at size " << size << '\n';
                return 1;
            }
            for (int at = begin; at < end; ++at)
                ++coverage[at];
            begin = end;
        }
        for (int count : coverage)
            if (count != 1)
                return 1;
    }
    std::cout << "all 512 supported VAE axis lengths have exact coverage, valid bounds and halo\n";
    return 0;
}
