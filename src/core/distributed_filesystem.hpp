#pragma once

#include <filesystem>
#include <string>

namespace ctboost::detail {

inline std::filesystem::path DistributedRunDirectory(const std::string& root,
                                                     const std::string& run_id) {
  auto path = std::filesystem::u8path(root) / std::filesystem::u8path(run_id);
#ifdef _WIN32
  // The two nonces in a worker request can push even a short run directory
  // past MAX_PATH. Extended-length paths need absolute, normalized backslashes.
  path = std::filesystem::absolute(path).lexically_normal();
  path.make_preferred();
  const auto& name = path.native();
  if (name.rfind(L"\\\\?\\", 0) == 0 || name.rfind(L"\\\\.\\", 0) == 0) {
    return path;
  }
  if (name.rfind(L"\\\\", 0) == 0) {
    return L"\\\\?\\UNC\\" + name.substr(2);
  }
  return L"\\\\?\\" + name;
#else
  return path;
#endif
}

}  // namespace ctboost::detail
