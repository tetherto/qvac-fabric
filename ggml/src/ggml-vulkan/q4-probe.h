#pragma once

#include <cstdint>

namespace q4_probe {
constexpr char env[] = "DFLOW_Q4_PROBE";
constexpr int columns = 7329;
struct shape {
    int rows, depth;
};
constexpr shape projections[] = {{2304, 2304}, {2304, 9216}, {6912, 2304}, {9216, 2304}};
enum class route { standard, direct, scalar, packed };
struct trial {
    char code;
    route mode;
    uint32_t rows, cols, panel_mib;
    bool decode() const { return mode == route::scalar || mode == route::packed; }
};
constexpr trial trials[] = {
    {'b', route::standard, 128, 256, 8},
    {'i', route::direct,   128, 128, 8},
    {'s', route::scalar,    64,  64, 8},
    {'m', route::scalar,   128, 128, 8},
    {'l', route::scalar,   128, 256, 8},
    {'S', route::packed,    64,  64, 8},
    {'M', route::packed,   128, 128, 8},
    {'L', route::packed,   128, 256, 8},
    {'d', route::direct,   128, 256, 2},
    {'e', route::direct,   128, 256, 4},
    {'f', route::direct,   128, 256, 16},
    {'g', route::direct,   128, 256, 24},
    {'p', route::packed,   128, 128, 4},
    {'q', route::packed,   128, 128, 16},
    {'r', route::packed,   128, 128, 24},
    {'x', route::packed,   128, 256, 4},
    {'y', route::packed,   128, 256, 16},
    {'z', route::packed,   128, 256, 24},
};
constexpr unsigned count = sizeof(projections) / sizeof(*projections);
}
