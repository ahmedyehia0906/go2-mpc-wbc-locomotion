#include "loco/logger.hpp"
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace loco {
Logger::Logger(std::string path, std::vector<std::string> columns, std::size_t reserve_rows)
    : path_(std::move(path)), cols_(std::move(columns)) {
  data_.reserve(reserve_rows * cols_.size());
}
Logger::~Logger() { flush(); }

void Logger::write(const std::vector<double>& row) {
  if (row.size() != cols_.size()) throw std::runtime_error("Logger: row size does not match the header");
  data_.insert(data_.end(), row.begin(), row.end());
}

void Logger::flush() {
  if (flushed_) return;
  std::ofstream f(path_);
  for (std::size_t i = 0; i < cols_.size(); ++i) f << (i ? "," : "") << cols_[i];
  f << "\n" << std::setprecision(6);
  const std::size_t n = cols_.size();
  for (std::size_t r = 0; r * n < data_.size(); ++r) {
    for (std::size_t c = 0; c < n; ++c) f << (c ? "," : "") << data_[r * n + c];
    f << "\n";
  }
  flushed_ = true;
}
}  // namespace loco
