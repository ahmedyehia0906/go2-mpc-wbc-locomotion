#pragma once
// Buffered CSV logger: fixed columns chosen at construction, rows kept in memory, written once.
#include <string>
#include <vector>

namespace loco {
class Logger {
 public:
  Logger(std::string path, std::vector<std::string> columns, std::size_t reserve_rows);
  ~Logger();
  void write(const std::vector<double>& row);   // must have columns().size() entries
  void flush();
  const std::vector<std::string>& columns() const { return cols_; }

 private:
  std::string path_;
  std::vector<std::string> cols_;
  std::vector<double> data_;                    // row-major, one flat buffer
  bool flushed_ = false;
};
}  // namespace loco
