// BGEN reader: layouts 1 and 2 (v1.1, v1.2, v1.3), no / zlib / zstd
// compression, 1-32 bit probabilities, phased and unphased, haploid and
// diploid samples. Multi-allelic variants are skipped.
#include <zlib.h>
#include <zstd.h>

#include <cstdio>
#include <cstring>

#include "genosource.hpp"
#include "sample.hpp"
#include "util.hpp"

namespace pg {

namespace {

uint32_t rd_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint16_t rd_u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

class BgenSource : public GenoSource {
 public:
  BgenSource(const std::string& path, const std::string& sample_path) : path_(path) {
    f_ = fopen(path.c_str(), "rb");
    if (!f_) fail("cannot open BGEN file: " + path);
    setvbuf(f_, nullptr, _IOFBF, 1 << 22);
    uint8_t b4[4];
    read_exact(b4, 4);
    offset_ = rd_u32(b4);
    read_exact(b4, 4);
    const uint32_t LH = rd_u32(b4);
    if (LH < 20 || LH > offset_) fail("BGEN header length is invalid: " + path);
    std::vector<uint8_t> hdr(LH - 4);
    read_exact(hdr.data(), hdr.size());
    M_ = rd_u32(&hdr[0]);
    N_ = rd_u32(&hdr[4]);
    const uint32_t flags = rd_u32(&hdr[LH - 4 - 4]);
    compression_ = flags & 3u;
    layout_ = (flags >> 2) & 0xFu;
    const bool has_ids = (flags >> 31) & 1u;
    if (layout_ != 1 && layout_ != 2) fail("unsupported BGEN layout " + std::to_string(layout_));
    if (compression_ > 2) fail("unsupported BGEN compression flag");
    if (layout_ == 1 && compression_ == 2) fail("BGEN layout 1 does not support zstd");

    std::vector<std::string> embedded;
    if (has_ids) {
      read_exact(b4, 4);
      read_exact(b4, 4);
      const uint32_t n = rd_u32(b4);
      if (n != N_) fail("BGEN sample block count differs from header");
      embedded.reserve(n);
      for (uint32_t i = 0; i < n; ++i) {
        uint8_t b2[2];
        read_exact(b2, 2);
        std::string s(rd_u16(b2), '\0');
        read_exact(reinterpret_cast<uint8_t*>(&s[0]), s.size());
        embedded.push_back(s);
      }
    }
    if (!sample_path.empty()) {
      SampleFile sf = SampleFile::read(sample_path);
      if (sf.size() != N_)
        fail(".sample file has " + std::to_string(sf.size()) + " samples but BGEN has " +
             std::to_string(N_));
      fid_ = sf.fid;
      iid_ = sf.iid;
    } else if (has_ids) {
      iid_ = embedded;
      fid_ = embedded;
    } else {
      fail("BGEN file has no embedded sample IDs; give --sample");
    }
    rewind();
  }
  ~BgenSource() override {
    if (f_) fclose(f_);
  }

  size_t num_variants() const override { return M_; }
  std::string describe() const override {
    static const char* comp[] = {"none", "zlib", "zstd"};
    return "BGEN " + path_ + " (layout " + std::to_string(layout_) + ", compression " +
           comp[compression_] + ", " + std::to_string(N_) + " samples, " + std::to_string(M_) +
           " variants)";
  }

  void rewind() override {
    if (fseeko(f_, static_cast<off_t>(offset_) + 4, SEEK_SET) != 0) fail("BGEN seek failed");
    read_count_ = 0;
  }

  bool next_raw(RawVariant& rv) override {
    if (read_count_ >= M_) return false;
    ++read_count_;
    uint8_t b4[4], b2[2];
    if (layout_ == 1) {
      read_exact(b4, 4);  // number of individuals in this row
    }
    rv.info.id = read_str16();
    rv.info.rsid = read_str16();
    rv.info.chrom = read_str16();
    read_exact(b4, 4);
    rv.info.pos = rd_u32(b4);
    uint32_t K = 2;
    if (layout_ == 2) {
      read_exact(b2, 2);
      K = rd_u16(b2);
    }
    std::vector<std::string> alleles(K);
    for (uint32_t k = 0; k < K; ++k) alleles[k] = read_str32();
    rv.skip = (K != 2);
    if (K >= 1) rv.info.a1 = alleles[0];
    if (K >= 2) rv.info.a2 = alleles[1];

    // Genotype block.
    if (layout_ == 1) {
      if (compression_ == 1) {
        read_exact(b4, 4);
        rv.bytes.resize(rd_u32(b4));
        rv.ulen = 6 * N_;
      } else {
        rv.bytes.resize(6ull * N_);
        rv.ulen = 0;
      }
      read_exact(rv.bytes.data(), rv.bytes.size());
    } else {
      read_exact(b4, 4);
      uint32_t C = rd_u32(b4);
      if (compression_ != 0) {
        read_exact(b4, 4);
        rv.ulen = rd_u32(b4);
        C -= 4;
      } else {
        rv.ulen = 0;
      }
      rv.bytes.resize(C);
      read_exact(rv.bytes.data(), C);
    }
    if (rv.skip) rv.bytes.clear();
    return true;
  }

  void decode(const RawVariant& rv, float* p0, float* p1, float* p2,
              uint8_t* miss) const override {
    std::vector<uint8_t> ubuf;
    const uint8_t* d = rv.bytes.data();
    size_t dlen = rv.bytes.size();
    if (rv.ulen) {
      ubuf.resize(rv.ulen + 8);
      if (compression_ == 1) {
        uLongf out = rv.ulen;
        if (uncompress(ubuf.data(), &out, rv.bytes.data(), rv.bytes.size()) != Z_OK)
          fail("zlib decompression failed at variant " + rv.info.id);
      } else {
        const size_t r = ZSTD_decompress(ubuf.data(), rv.ulen, rv.bytes.data(), rv.bytes.size());
        if (ZSTD_isError(r)) fail("zstd decompression failed at variant " + rv.info.id);
      }
      d = ubuf.data();
      dlen = rv.ulen;
    }
    if (layout_ == 1) {
      if (dlen < 6ull * N_) fail("BGEN layout 1 block too short");
      for (uint32_t i = 0; i < N_; ++i) {
        const double a = rd_u16(d + 6 * i) / 32768.0;
        const double b = rd_u16(d + 6 * i + 2) / 32768.0;
        const double c = rd_u16(d + 6 * i + 4) / 32768.0;
        if (a + b + c <= 0.0)
          put_missing(i, p0, p1, p2, miss);
        else
          put_diploid(i, a, b, c, p0, p1, p2, miss);
      }
      return;
    }
    // Layout 2 probability data.
    if (dlen < 10) fail("BGEN layout 2 block too short");
    const uint32_t n = rd_u32(d);
    if (n != N_) fail("BGEN variant block sample count mismatch");
    const uint16_t K = rd_u16(d + 4);
    if (K != 2) return;
    const uint8_t* ploidy = d + 8;
    const uint8_t phased = d[8 + N_];
    const uint8_t B = d[9 + N_];
    if (B < 1 || B > 32) fail("BGEN: invalid bits per probability");
    const uint8_t* data = d + 10 + N_;
    const size_t data_len = dlen - (10 + N_);
    const double denom = static_cast<double>((B == 32) ? 0xFFFFFFFFull : ((1ull << B) - 1));
    const uint64_t mask = (B == 32) ? 0xFFFFFFFFull : ((1ull << B) - 1);
    size_t bit = 0;
    auto get = [&](void) -> double {
      const size_t byte = bit >> 3, sh = bit & 7;
      uint64_t w = 0;
      const size_t take = std::min<size_t>(8, data_len > byte ? data_len - byte : 0);
      std::memcpy(&w, data + byte, take);
      bit += B;
      return static_cast<double>((w >> sh) & mask) / denom;
    };
    for (uint32_t i = 0; i < N_; ++i) {
      const uint8_t pl = ploidy[i] & 0x3F;
      const bool missing = (ploidy[i] & 0x80) != 0;
      // For biallelic variants both phased and unphased layouts store `ploidy` values.
      if (pl == 2) {
        const double a = get(), b = get();
        if (missing) {
          put_missing(i, p0, p1, p2, miss);
          continue;
        }
        if (phased) {
          // a, b = P(haplotype 1 = A), P(haplotype 2 = A)
          const double q1 = 1.0 - a, q2 = 1.0 - b;  // P(hap = B)
          put_diploid(i, (1 - q1) * (1 - q2), q1 * (1 - q2) + (1 - q1) * q2, q1 * q2, p0, p1, p2,
                      miss);
        } else {
          put_diploid(i, a, b, std::max(0.0, 1.0 - a - b), p0, p1, p2, miss);
        }
      } else if (pl == 1) {
        const double a = get();
        if (missing)
          put_missing(i, p0, p1, p2, miss);
        else
          put_haploid(i, a, std::max(0.0, 1.0 - a), p0, p1, p2, miss);
      } else {
        for (int k = 0; k < pl; ++k) get();
        put_missing(i, p0, p1, p2, miss);
      }
    }
  }

 private:
  void read_exact(uint8_t* buf, size_t n) {
    if (n && fread(buf, 1, n, f_) != n) fail("unexpected end of BGEN file: " + path_);
  }
  std::string read_str16() {
    uint8_t b2[2];
    read_exact(b2, 2);
    std::string s(rd_u16(b2), '\0');
    if (!s.empty()) read_exact(reinterpret_cast<uint8_t*>(&s[0]), s.size());
    return s;
  }
  std::string read_str32() {
    uint8_t b4[4];
    read_exact(b4, 4);
    std::string s(rd_u32(b4), '\0');
    if (!s.empty()) read_exact(reinterpret_cast<uint8_t*>(&s[0]), s.size());
    return s;
  }

  std::string path_;
  FILE* f_ = nullptr;
  uint32_t offset_ = 0, M_ = 0, N_ = 0, compression_ = 0, layout_ = 0;
  uint32_t read_count_ = 0;
};

}  // namespace

std::unique_ptr<GenoSource> open_bgen(const std::string& path, const std::string& sample_path) {
  return std::make_unique<BgenSource>(path, sample_path);
}

}  // namespace pg
