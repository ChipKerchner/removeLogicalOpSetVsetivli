#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <complex>
#include <riscv_vector.h>

#define EIGEN_STRONG_INLINE inline
#define EIGEN_ALWAYS_INLINE __attribute__((always_inline)) inline

#if defined(__riscv_v_fixed_vlen)
#define EIGEN_RISCV64_RVV_VL __riscv_v_fixed_vlen
#else
#error "Eigen requires a fixed RVV vector length but -mrvv-vector-bits=zvl is not set."
#endif

template <typename T, int unique_id = 0>
struct eigen_packet_wrapper {
  EIGEN_ALWAYS_INLINE operator T&() { return m_val; }
  EIGEN_ALWAYS_INLINE operator const T&() const { return m_val; }
  EIGEN_ALWAYS_INLINE eigen_packet_wrapper() = default;
  EIGEN_ALWAYS_INLINE eigen_packet_wrapper(const T& v) : m_val(v) {}
  EIGEN_ALWAYS_INLINE eigen_packet_wrapper& operator=(const T& v) {
    m_val = v;
    return *this;
  }

  T m_val;
};

typedef vbool16_t PacketMask16;

typedef eigen_packet_wrapper<vint64m2_t __attribute__((riscv_rvv_vector_bits(EIGEN_RISCV64_RVV_VL * 2))), 11> Packet2Xl;
typedef eigen_packet_wrapper<vuint64m2_t __attribute__((riscv_rvv_vector_bits(EIGEN_RISCV64_RVV_VL * 2))), 12>
    Packet2Xul;
typedef eigen_packet_wrapper<vfloat32m2_t __attribute__((riscv_rvv_vector_bits(EIGEN_RISCV64_RVV_VL * 2))), 16>
    Packet2Xf;
typedef eigen_packet_wrapper<vint16m1_t __attribute__((riscv_rvv_vector_bits(EIGEN_RISCV64_RVV_VL))), 18> Packet1Xs;

struct default_unpacket_traits {
  enum { vectorizable = false, masked_load_available = false, masked_store_available = false };
};

template <typename T>
struct unpacket_traits : default_unpacket_traits {
  typedef T type;
  enum {
    size = 1,
  };
};

template <typename T>
struct unpacket_traits<const T> : unpacket_traits<T> {};

template <>
struct unpacket_traits<Packet2Xl>: default_unpacket_traits {
  typedef int64_t type;
  enum {
    size = 8,
  };
};

template <>
struct unpacket_traits<Packet2Xf>: default_unpacket_traits {
  typedef float type;
  enum {
    size = 16,
  };
};

template <>
struct unpacket_traits<Packet1Xs>: default_unpacket_traits {
  typedef short type;
  enum {
    size = 16,
  };
};

struct Packet1Xcf {
  EIGEN_STRONG_INLINE Packet1Xcf() {}
  EIGEN_STRONG_INLINE explicit Packet1Xcf(const Packet2Xf& a) : v(a) {}

  Packet2Xf v;
};

template <>
struct unpacket_traits<Packet1Xcf>: default_unpacket_traits {
  typedef std::complex<float> type;
  enum {
    size = 8,
  };
};

template <typename Packet>
inline Packet pmadd(const Packet& a, const Packet& b, const Packet& c) {
  return c;  // Not correct
}

template <typename Packet>
inline Packet pconj(const Packet& a) {
  return a;  // Not correct
}

template <typename Packet>
inline Packet pcplxflip(const Packet& a) {
  return a;  // Not correct
}

EIGEN_STRONG_INLINE Packet2Xul __riscv_vreinterpret_v_f32m2_u64m2(const Packet2Xf& a) {
  return __riscv_vreinterpret_v_u32m2_u64m2(__riscv_vreinterpret_v_f32m2_u32m2(a));
}

EIGEN_STRONG_INLINE Packet2Xf __riscv_vreinterpret_v_u64m2_f32m2(const Packet2Xul& a) {
  return __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vreinterpret_v_u64m2_u32m2(a));
}

template <>
EIGEN_STRONG_INLINE Packet1Xcf pconj(const Packet1Xcf& a) {
  return Packet1Xcf(__riscv_vreinterpret_v_u64m2_f32m2(__riscv_vxor_vx_u64m2(
      __riscv_vreinterpret_v_f32m2_u64m2(a.v), 0x8000000000000000ull, unpacket_traits<Packet2Xl>::size)));
}

template <>
EIGEN_STRONG_INLINE Packet1Xcf pcplxflip<Packet1Xcf>(const Packet1Xcf& a) {
  Packet2Xul res = __riscv_vreinterpret_v_f32m2_u64m2(a.v);
  Packet2Xf res2 = __riscv_vreinterpret_v_u64m2_f32m2(__riscv_vor_vv_u64m2(
    __riscv_vsll_vx_u64m2(res, 32, unpacket_traits<Packet2Xl>::size),
    __riscv_vsrl_vx_u64m2(res, 32, unpacket_traits<Packet2Xl>::size), unpacket_traits<Packet2Xl>::size));
  return Packet1Xcf(res2);
}

template <>
EIGEN_STRONG_INLINE Packet2Xf pmadd(const Packet2Xf& a, const Packet2Xf& b, const Packet2Xf& c) {
  return __riscv_vfmadd_vv_f32m2(a, b, c, unpacket_traits<Packet2Xf>::size);
}

EIGEN_STRONG_INLINE void prealimag2(const Packet1Xcf& a, Packet2Xf& real, Packet2Xf& imag) {
  const PacketMask16 mask = __riscv_vreinterpret_v_i8m1_b16(__riscv_vmv_v_x_i8m1(static_cast<char>(0xaa),
      unpacket_traits<Packet1Xs>::size * 2));
  real = __riscv_vfslide1up_vf_f32m2_tumu(mask, a.v, a.v, 0.0f, unpacket_traits<Packet2Xf>::size);
  imag = __riscv_vfslide1down_vf_f32m2_tumu(__riscv_vmnot_m_b16(mask, unpacket_traits<Packet1Xs>::size),
      a.v, a.v, 0.0f, unpacket_traits<Packet2Xf>::size);
}

template <>
EIGEN_STRONG_INLINE Packet1Xcf pmadd<Packet1Xcf>(const Packet1Xcf& a, const Packet1Xcf& b, const Packet1Xcf& c) {
  Packet2Xf real, imag;
  prealimag2(a, real, imag);
  return Packet1Xcf(pmadd<Packet2Xf>(imag, pcplxflip<Packet1Xcf>(pconj<Packet1Xcf>(b)).v,
     pmadd<Packet2Xf>(real, b.v, c.v)));
}

int main(int argc, char **argv)
{
  float data[unpacket_traits<Packet2Xf>::size * 10];
  float out[unpacket_traits<Packet2Xf>::size];
  Packet1Xcf packet, packet2;
  int count;

  if (argc < 2) {
    count = 10;
  } else {
    count = atoi(argv[1]);
    if ((count < 0) || (count > 10)) {
      printf("Iterator out of range.\n");
      return 1;
    }
  }

  for (int i = 0; i < unpacket_traits<Packet2Xf>::size * 10; i++) {
    data[i] = static_cast<float>(i);
  }

  packet.v = __riscv_vfmv_v_f_f32m2(0.0f, unpacket_traits<Packet2Xf>::size);

  for (int i = 0; i < count; i++) {
    packet2.v = __riscv_vle32_v_f32m2(data + (i * unpacket_traits<Packet2Xf>::size), unpacket_traits<Packet2Xf>::size);
    packet = pmadd<Packet1Xcf>(packet2, packet2, packet);
  }

  __riscv_vse32_v_f32m2(out, packet.v, unpacket_traits<Packet2Xf>::size);

  for (int i = 0; i < unpacket_traits<Packet2Xf>::size; i++) {
    printf("%6.1f ", (double)(out[i]));
  }
  printf("\n");

  return 0;
}

