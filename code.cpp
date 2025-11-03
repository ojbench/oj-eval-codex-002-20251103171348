// Combined header + implementation for ACMOJ submission
// Includes
#include <complex>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

#pragma once
#ifndef SJTU_BIGINTEGER
#define SJTU_BIGINTEGER

namespace sjtu {
class int2048 {
  // Internal representation: sign and base-1e9 little-endian digits
  // sign: 0 for zero, +1 for positive, -1 for negative
  int sign_;
  std::vector<int> d_;

  static constexpr int BASE = 1000000000; // 1e9
  static constexpr int BASE_DIGS = 9;

  // helpers
  void trim();
  static int abs_cmp(const int2048 &a, const int2048 &b);
  static void abs_add_to(std::vector<int> &a, const std::vector<int> &b);
  static void abs_sub_from(std::vector<int> &a, const std::vector<int> &b); // assumes |a|>=|b|

  static int2048 mul_naive(const int2048 &a, const int2048 &b);
  static int2048 mul_fft(const int2048 &a, const int2048 &b);

  static void divmod_abs(const int2048 &a, const int2048 &b, int2048 &q, int2048 &r);
  static int2048 from_base_chunks(const std::vector<int> &chunks); // base=BASE
 public:
  // Constructors
  int2048();
  int2048(long long);
  int2048(const std::string &);
  int2048(const int2048 &);

  // Integer1
  // Read a big integer
  void read(const std::string &);
  // Output the stored big integer, no need for newline
  void print();

  // Add a big integer
  int2048 &add(const int2048 &);
  // Return the sum of two big integers
  friend int2048 add(int2048, const int2048 &);

  // Subtract a big integer
  int2048 &minus(const int2048 &);
  // Return the difference of two big integers
  friend int2048 minus(int2048, const int2048 &);

  // Integer2
  int2048 operator+() const;
  int2048 operator-() const;

  int2048 &operator=(const int2048 &);

  int2048 &operator+=(const int2048 &);
  friend int2048 operator+(int2048, const int2048 &);

  int2048 &operator-=(const int2048 &);
  friend int2048 operator-(int2048, const int2048 &);

  int2048 &operator*=(const int2048 &);
  friend int2048 operator*(int2048, const int2048 &);

  int2048 &operator/=(const int2048 &);
  friend int2048 operator/(int2048, const int2048 &);

  int2048 &operator%=(const int2048 &);
  friend int2048 operator%(int2048, const int2048 &);

  friend std::istream &operator>>(std::istream &, int2048 &);
  friend std::ostream &operator<<(std::ostream &, const int2048 &);

  friend bool operator==(const int2048 &, const int2048 &);
  friend bool operator!=(const int2048 &, const int2048 &);
  friend bool operator<(const int2048 &, const int2048 &);
  friend bool operator>(const int2048 &, const int2048 &);
  friend bool operator<=(const int2048 &, const int2048 &);
  friend bool operator>=(const int2048 &, const int2048 &);
};
} // namespace sjtu

#endif

// Implementation
namespace sjtu {

// ===== helpers =====
void int2048::trim() {
  while (!d_.empty() && d_.back() == 0) d_.pop_back();
  if (d_.empty()) sign_ = 0;
}

int int2048::abs_cmp(const int2048 &a, const int2048 &b) {
  if (a.d_.size() != b.d_.size()) return a.d_.size() < b.d_.size() ? -1 : 1;
  for (int i = (int)a.d_.size() - 1; i >= 0; --i) {
    if (a.d_[i] != b.d_[i]) return a.d_[i] < b.d_[i] ? -1 : 1;
  }
  return 0;
}

void int2048::abs_add_to(std::vector<int> &a, const std::vector<int> &b) {
  size_t n = std::max(a.size(), b.size());
  a.resize(n, 0);
  long long carry = 0;
  for (size_t i = 0; i < n; ++i) {
    long long cur = carry + a[i] + (i < b.size() ? b[i] : 0);
    a[i] = int(cur % BASE);
    carry = cur / BASE;
  }
  if (carry) a.push_back((int)carry);
}

void int2048::abs_sub_from(std::vector<int> &a, const std::vector<int> &b) {
  // assumes |a| >= |b|
  long long carry = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    long long cur = (long long)a[i] - (i < b.size() ? b[i] : 0) - carry;
    if (cur < 0) { cur += BASE; carry = 1; }
    else carry = 0;
    a[i] = int(cur);
  }
  while (!a.empty() && a.back() == 0) a.pop_back();
}

int2048 int2048::mul_naive(const int2048 &a, const int2048 &b) {
  if (a.sign_ == 0 || b.sign_ == 0) return int2048();
  int2048 res;
  res.sign_ = a.sign_ * b.sign_;
  res.d_.assign(a.d_.size() + b.d_.size(), 0);
  for (size_t i = 0; i < a.d_.size(); ++i) {
    long long carry = 0;
    long long ai = a.d_[i];
    for (size_t j = 0; j < b.d_.size() || carry; ++j) {
      long long cur = res.d_[i + j] + ai * 1LL * (j < b.d_.size() ? b.d_[j] : 0) + carry;
      res.d_[i + j] = int(cur % BASE);
      carry = cur / BASE;
    }
  }
  res.trim();
  return res;
}

// FFT multiply using base 1000 packing (3 digits per BASE chunk)
static void fft(std::vector<std::complex<double>> &a, bool invert) {
  size_t n = a.size();
  static std::vector<int> rev;
  static std::vector<std::complex<double>> roots{0, 1};

  if (rev.size() != n) {
    rev.assign(n, 0);
    for (size_t i = 0, j = 0; i < n; ++i) {
      rev[i] = j;
      size_t bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
    }
  }
  if (roots.size() < n) {
    size_t k = __builtin_ctz(roots.size());
    roots.resize(n);
    while ((1u << k) < n) {
      double ang = 2 * M_PI / (1u << (k + 1));
      for (size_t i = 1u << (k - 1); i < (1u << k); ++i) {
        roots[2 * i] = roots[i];
        double ang_i = ang * (2 * i + 1 - (1u << k));
        roots[2 * i + 1] = std::complex<double>(cos(ang_i), sin(ang_i));
      }
      ++k;
    }
  }

  for (size_t i = 0; i < n; ++i) if (i < (size_t)rev[i]) std::swap(a[i], a[rev[i]]);
  for (size_t len = 1; len < n; len <<= 1) {
    for (size_t i = 0; i < n; i += 2 * len) {
      for (size_t j = 0; j < len; ++j) {
        std::complex<double> u = a[i + j];
        std::complex<double> v = a[i + j + len] * roots[len + j];
        a[i + j] = u + v;
        a[i + j + len] = u - v;
      }
    }
  }
  if (invert) {
    std::reverse(a.begin() + 1, a.end());
    for (size_t i = 0; i < n; ++i) a[i] /= (double)n;
  }
}

int2048 int2048::mul_fft(const int2048 &a, const int2048 &b) {
  if (a.sign_ == 0 || b.sign_ == 0) return int2048();
  // convert to base 1000 digits
  std::vector<int> x; x.reserve(a.d_.size() * 3);
  for (size_t i = 0; i < a.d_.size(); ++i) {
    int v = a.d_[i];
    x.push_back(v % 1000); v /= 1000;
    x.push_back(v % 1000); v /= 1000;
    x.push_back(v);
  }
  while (!x.empty() && x.back() == 0) x.pop_back();
  std::vector<int> y; y.reserve(b.d_.size() * 3);
  for (size_t i = 0; i < b.d_.size(); ++i) {
    int v = b.d_[i];
    y.push_back(v % 1000); v /= 1000;
    y.push_back(v % 1000); v /= 1000;
    y.push_back(v);
  }
  while (!y.empty() && y.back() == 0) y.pop_back();

  size_t n1 = x.size(), n2 = y.size();
  if (n1 == 0 || n2 == 0) return int2048();
  size_t n = 1; while (n < n1 + n2) n <<= 1;
  std::vector<std::complex<double>> fa(n), fb(n);
  for (size_t i = 0; i < n1; ++i) fa[i] = std::complex<double>(x[i], 0);
  for (size_t i = 0; i < n2; ++i) fb[i] = std::complex<double>(y[i], 0);

  fft(fa, false); fft(fb, false);
  for (size_t i = 0; i < n; ++i) fa[i] *= fb[i];
  fft(fa, true);

  std::vector<long long> c(n);
  for (size_t i = 0; i < n; ++i) c[i] = (long long) llround(fa[i].real());
  long long carry = 0;
  for (size_t i = 0; i < n; ++i) {
    long long cur = c[i] + carry;
    c[i] = cur % 1000;
    carry = cur / 1000;
  }
  while (carry) { c.push_back(carry % 1000); carry /= 1000; }
  while (!c.empty() && c.back() == 0) c.pop_back();

  // pack back to base 1e9 (3 blocks per chunk)
  int2048 res;
  res.sign_ = a.sign_ * b.sign_;
  for (size_t i = 0; i < c.size(); ) {
    long long val = 0;
    long long p = 1;
    for (int k = 0; k < 3 && i < c.size(); ++k, ++i) {
      val += c[i] * p; p *= 1000;
    }
    res.d_.push_back((int)val);
  }
  res.trim();
  return res;
}

int2048 int2048::from_base_chunks(const std::vector<int> &chunks) {
  int2048 r; r.sign_ = 1; r.d_ = chunks; r.trim(); return r;
}

void int2048::divmod_abs(const int2048 &a, const int2048 &b, int2048 &q, int2048 &r) {
  // assumes |b| > 0
  if (b.d_.empty()) { q = int2048(); r = int2048(); return; }
  if (abs_cmp(a, b) < 0) { q = int2048(); r = a; r.sign_ = (r.d_.empty() ? 0 : 1); return; }
  if (b.d_.size() == 1) {
    // simple division by single limb
    unsigned long long div = (unsigned long long)b.d_[0];
    q.sign_ = a.d_.empty() ? 0 : 1; q.d_.assign(a.d_.size(), 0);
    unsigned long long rem = 0;
    for (int i = (int)a.d_.size() - 1; i >= 0; --i) {
      unsigned long long cur = a.d_[i] + rem * (unsigned long long)BASE;
      q.d_[i] = (int)(cur / div);
      rem = cur % div;
    }
    q.trim();
    r.sign_ = rem ? 1 : 0; r.d_.clear(); if (rem) r.d_.push_back((int)rem);
    return;
  }
  // Knuth division (D)
  const int n = (int)b.d_.size();
  const int m = (int)a.d_.size() - n;
  unsigned long long f = (unsigned long long)( (unsigned long long)BASE / ( (unsigned long long)b.d_.back() + 1ULL) );

  // normalize u and v
  std::vector<unsigned long long> u(a.d_.size() + 1, 0), v(n);
  unsigned long long carry = 0;
  for (int i = 0; i < (int)a.d_.size(); ++i) {
    unsigned __int128 cur = (unsigned __int128)a.d_[i] * f + carry;
    u[i] = (unsigned long long)(cur % BASE); carry = (unsigned long long)(cur / BASE);
  }
  u[a.d_.size()] = carry;
  carry = 0;
  for (int i = 0; i < n; ++i) {
    unsigned __int128 cur = (unsigned __int128)b.d_[i] * f + carry;
    v[i] = (unsigned long long)(cur % BASE); carry = (unsigned long long)(cur / BASE);
  }

  q.sign_ = 1; q.d_.assign(m + 1, 0);
  for (int j = m; j >= 0; --j) {
    unsigned long long uj_n = u[j + n];
    unsigned long long uj_n1 = u[j + n - 1];
    unsigned long long uj_n2 = (n >= 2 ? u[j + n - 2] : 0);
    unsigned __int128 numerator = (unsigned __int128)uj_n * BASE + uj_n1;
    unsigned long long qhat = (unsigned long long)(numerator / v[n - 1]);
    unsigned long long rhat = (unsigned long long)(numerator % v[n - 1]);
    if (qhat >= (unsigned long long)BASE) { qhat = BASE - 1; rhat += v[n - 1]; }
    while (n >= 2 && qhat * v[n - 2] > (unsigned __int128)rhat * BASE + uj_n2) {
      --qhat; rhat += v[n - 1]; if (rhat >= BASE) break;
    }
    // multiply and subtract
    long long borrow = 0;
    unsigned long long carry2 = 0;
    for (int i = 0; i < n; ++i) {
      unsigned __int128 prod = (unsigned __int128)qhat * v[i] + carry2;
      carry2 = (unsigned long long)(prod / BASE);
      long long sub = (long long)u[j + i] - (long long)(prod % BASE) - borrow;
      if (sub < 0) { sub += BASE; borrow = 1; } else borrow = 0;
      u[j + i] = (unsigned long long)sub;
    }
    long long sub = (long long)u[j + n] - (long long)carry2 - borrow;
    if (sub < 0) {
      // qhat was too big, decrement and add back v
      --qhat;
      unsigned long long c = 0;
      for (int i = 0; i < n; ++i) {
        unsigned long long sum = u[j + i] + v[i] + c;
        if (sum >= (unsigned long long)BASE) { u[j + i] = sum - BASE; c = 1; }
        else { u[j + i] = sum; c = 0; }
      }
      u[j + n] += c;
    } else {
      u[j + n] = (unsigned long long)sub;
    }
    q.d_[j] = (int)qhat;
  }
  q.trim();
  // remainder: unnormalize
  r.d_.assign(n, 0);
  unsigned long long rem_carry = 0;
  for (int i = n - 1; i >= 0; --i) {
    unsigned __int128 cur = (unsigned __int128)u[i] + rem_carry * BASE;
    r.d_[i] = (int)(cur / f);
    rem_carry = (unsigned long long)(cur % f);
  }
  r.sign_ = r.d_.empty() ? 0 : 1; r.trim();
}

// ===== constructors =====
int2048::int2048() : sign_(0) {}

int2048::int2048(long long v) { *this = int2048(); if (v == 0) return; if (v < 0) { sign_ = -1; v = -v; } else sign_ = 1; while (v) { d_.push_back((int)(v % BASE)); v /= BASE; } }

int2048::int2048(const std::string &s) { read(s); }

int2048::int2048(const int2048 &o) = default;

// ===== Integer1 =====
void int2048::read(const std::string &s) {
  sign_ = 0; d_.clear();
  size_t i = 0; while (i < s.size() && isspace((unsigned char)s[i])) ++i;
  int sgn = 1; if (i < s.size() && (s[i] == '+' || s[i] == '-')) { if (s[i] == '-') sgn = -1; ++i; }
  while (i < s.size() && s[i] == '0') ++i; // skip leading zeros
  std::vector<int> tmp;
  for (size_t j = s.size(); j > i; ) {
    size_t start = (j >= BASE_DIGS ? j - BASE_DIGS : 0);
    if (start < i) start = i;
    int x = 0;
    for (size_t k = start; k < j; ++k) x = x * 10 + (s[k] - '0');
    tmp.push_back(x);
    j = start;
  }
  d_ = tmp; sign_ = d_.empty() ? 0 : sgn; trim();
}

void int2048::print() {
  if (sign_ == 0) { std::cout << 0; return; }
  if (sign_ < 0) std::cout << '-';
  std::cout << d_.back();
  for (int i = (int)d_.size() - 2; i >= 0; --i) {
    char buf[16]; std::snprintf(buf, sizeof(buf), "%09d", d_[i]);
    std::cout << buf;
  }
}

int2048 &int2048::add(const int2048 &b) {
  if (b.sign_ == 0) return *this;
  if (sign_ == 0) { *this = b; return *this; }
  if (sign_ == b.sign_) {
    abs_add_to(d_, b.d_);
  } else {
    int cmp = abs_cmp(*this, b);
    if (cmp == 0) { d_.clear(); sign_ = 0; }
    else if (cmp > 0) { abs_sub_from(d_, b.d_); }
    else { std::vector<int> t = b.d_; abs_sub_from(t, d_); d_.swap(t); sign_ = b.sign_; }
  }
  trim();
  return *this;
}

int2048 add(int2048 a, const int2048 &b) { return a.add(b); }

int2048 &int2048::minus(const int2048 &b) {
  int2048 nb = b; if (nb.sign_) nb.sign_ = -nb.sign_;
  return add(nb);
}

int2048 minus(int2048 a, const int2048 &b) { return a.minus(b); }

// ===== Integer2 =====
int2048 int2048::operator+() const { return *this; }
int2048 int2048::operator-() const { int2048 t = *this; if (t.sign_) t.sign_ = -t.sign_; return t; }

int2048 &int2048::operator=(const int2048 &) = default;

int2048 &int2048::operator+=(const int2048 &rhs) { return add(rhs); }
int2048 operator+(int2048 a, const int2048 &b) { return a.add(b); }

int2048 &int2048::operator-=(const int2048 &rhs) { return minus(rhs); }
int2048 operator-(int2048 a, const int2048 &b) { return a.minus(b); }

int2048 &int2048::operator*=(const int2048 &rhs) {
  if (d_.empty() || rhs.d_.empty()) { d_.clear(); sign_ = 0; return *this; }
  // choose method based on size
  size_t n = d_.size(), m = rhs.d_.size();
  int2048 res;
  if ((long long)n * m <= 2000) res = mul_naive(*this, rhs);
  else res = mul_fft(*this, rhs);
  *this = res; return *this;
}
int2048 operator*(int2048 a, const int2048 &b) { a *= b; return a; }

int2048 &int2048::operator/=(const int2048 &rhs) {
  if (rhs.sign_ == 0) { d_.clear(); sign_ = 0; return *this; }
  if (sign_ == 0) return *this;
  int sgn = (sign_ >= 0 ? 1 : -1) * (rhs.sign_ >= 0 ? 1 : -1);
  int2048 a = *this; a.sign_ = a.d_.empty() ? 0 : 1;
  int2048 b = rhs; b.sign_ = b.d_.empty() ? 0 : 1;
  int2048 q, r;
  divmod_abs(a, b, q, r); // q,r non-negative abs
  // set quotient sign tentatively
  q.sign_ = q.d_.empty() ? 0 : (sgn);
  if (sgn < 0 && r.sign_ != 0) {
    // floor toward -inf: decrement quotient by 1 in magnitude
    std::vector<int> one(1, 1);
    abs_add_to(q.d_, one);
    q.sign_ = -1;
    // r = |b| - r, sign same as divisor
    int2048 rb = b; rb.sign_ = 1; int2048 rr = r; rr.sign_ = 1;
    if (abs_cmp(rb, rr) >= 0) {
      std::vector<int> t = rb.d_;
      abs_sub_from(t, rr.d_);
      r.d_.swap(t);
    } else r = int2048();
    r.sign_ = rhs.sign_ >= 0 ? 1 : -1;
  } else {
    // remainder sign same as divisor
    if (r.d_.empty()) r.sign_ = 0; else r.sign_ = (rhs.sign_ >= 0 ? 1 : -1);
  }
  *this = q; return *this;
}

int2048 operator/(int2048 a, const int2048 &b) { a /= b; return a; }

int2048 &int2048::operator%=(const int2048 &rhs) {
  if (rhs.sign_ == 0 || sign_ == 0) { return *this = int2048(); }
  int2048 a = *this, b = rhs;
  a.sign_ = a.d_.empty() ? 0 : 1; b.sign_ = b.d_.empty() ? 0 : 1;
  int2048 q, r; divmod_abs(a, b, q, r);
  int sgn_q = (sign_ >= 0 ? 1 : -1) * (rhs.sign_ >= 0 ? 1 : -1);
  if (sgn_q < 0 && r.sign_ != 0) {
    // r = |b| - r
    int2048 rb = b; rb.sign_ = 1; int2048 rr = r; rr.sign_ = 1;
    if (abs_cmp(rb, rr) >= 0) {
      std::vector<int> t = rb.d_;
      abs_sub_from(t, rr.d_);
      r.d_.swap(t);
    } else r = int2048();
  }
  r.sign_ = r.d_.empty() ? 0 : (rhs.sign_ >= 0 ? 1 : -1);
  *this = r; return *this;
}

int2048 operator%(int2048 a, const int2048 &b) { a %= b; return a; }

std::istream &operator>>(std::istream &is, int2048 &x) {
  std::string s; is >> s; x.read(s); return is;
}

std::ostream &operator<<(std::ostream &os, const int2048 &x) {
  if (x.sign_ == 0) { os << 0; return os; }
  if (x.sign_ < 0) os << '-';
  os << x.d_.back();
  for (int i = (int)x.d_.size() - 2; i >= 0; --i) {
    char buf[16]; std::snprintf(buf, sizeof(buf), "%09d", x.d_[i]); os << buf;
  }
  return os;
}

bool operator==(const int2048 &a, const int2048 &b) {
  if (a.sign_ != b.sign_) return false;
  return a.d_ == b.d_;
}
bool operator!=(const int2048 &a, const int2048 &b) { return !(a == b); }
bool operator<(const int2048 &a, const int2048 &b) {
  if (a.sign_ != b.sign_) return a.sign_ < b.sign_;
  if (a.sign_ == 0) return false;
  int cmp = int2048::abs_cmp(a, b);
  return a.sign_ > 0 ? (cmp < 0) : (cmp > 0);
}
bool operator>(const int2048 &a, const int2048 &b) { return b < a; }
bool operator<=(const int2048 &a, const int2048 &b) { return !(b < a); }
bool operator>=(const int2048 &a, const int2048 &b) { return !(a < b); }

} // namespace sjtu

