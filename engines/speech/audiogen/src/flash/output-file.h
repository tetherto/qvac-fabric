#pragma once

#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>

namespace flash {
class OutputFile {
    std::filesystem::path                              path;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file{ nullptr, std::fclose };
    bool                                               published = false;

  public:
    explicit OutputFile(const std::filesystem::path & name, const char * suffix = "") : path(name) {
        path += suffix;
#ifdef _WIN32
        file.reset(_wfopen(path.c_str(), L"wbx"));
#else
        file.reset(std::fopen(path.c_str(), "wbx"));
#endif
        if (!file) {
            const int error = errno;
            throw std::system_error(error, std::generic_category(), "Cannot create output " + path.string());
        }
    }

    ~OutputFile() {
        if (!published) {
            file.reset();
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }

    void write(const void * data, size_t size) {
        if (size && std::fwrite(data, 1, size, file.get()) != size) {
            throw std::runtime_error("Cannot write " + path.string());
        }
    }

    void seek(long offset, int origin = SEEK_SET) {
        if (std::fseek(file.get(), offset, origin) != 0) {
            throw std::runtime_error("Cannot seek " + path.string());
        }
    }

    void publish() {
        if (std::fflush(file.get()) != 0) {
            throw std::runtime_error("Cannot flush " + path.string());
        }
        published = true;
    }

    void write_text(const std::string & text) {
        write(text.data(), text.size());
        write("\n", 1);
        publish();
    }
};
}  // namespace flash
