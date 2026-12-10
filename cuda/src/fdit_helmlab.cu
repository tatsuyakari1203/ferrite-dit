/*
 * Ferrite-DiT Wave FD-W14b — Helmlab 2026 Spec Rev 1 (arXiv:2646.23849v1, MIT License).
 *
 * Exact IEEE-754 FP64 host implementations of `helmgen` GenSpace (GF1-GF7 / GI1-GI7) and
 * `helmlab-metric` MetricSpace base form (F1-F14 / I1-I14), plus pure-CUDA single-pass FP32
 * kernels for the `ΔE helmlab` distance map (D1-D7) and 26MP GenSpace perceptual color grading.
 *
 * All normative constants are embedded verbatim from the SHA-256-verified gen_params.json /
 * metric_params.json and equations_compact.txt (including the 21-entry P_in/P_out knot LUTs).
 * GPU kernels use grid <= 4096 blocks x 256 threads grid-stride loops with int64_t pixel
 * indexing (idx * 3), zero workspace, STACK:0 LOCAL:0 across sm_8*;86;89;1* architectures.
 * Parameter LUTs live in a __constant__ struct statically initialized at compile time from
 * the constexpr k* constants, which keeps kernel launches CUDA-Graph capture safe.
 */

#include "fdit_helmlab.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace {

/* ================================================================== */
/* Normative constants — exact digits from gen_params.json /           */
/* metric_params.json / equations_compact.txt (Helmlab 2026 Rev 1).    */
/* ================================================================== */

/* ---- helmgen GenSpace scalars (gen_params.json) ---- */
constexpr double kGenAlpha = 0.021;
constexpr double kGenAmp = 0.058;
constexpr double kGenSigma = 0.7;
constexpr double kGenLlo = 0.37;
constexpr double kGenLhi = 1.0;
constexpr double kGenCpw = 0.978;

constexpr double kGenM1[] = {
    0.8154374735648701, 0.3603221491264266, -0.12432703417946676,
    0.03298391207546648, 0.9292940788255503, 0.03614494665290377,
    0.048184113668356454, 0.26427748135788043, 0.6336388271114471 };

constexpr double kGenM2[] = {
    0.21193779684470104, 0.7992121834263127, -0.00410075161564345,
    2.4672018828033475, -2.9877348024830788, 0.520532919679731,
    -0.11390787868068575, 1.3932982808117473, -1.279390402131062 };

constexpr double kGenM1Inv[] = {
    1.2326502723725545, -0.5557414732179251, 0.2735612008453706,
    -0.040766587876246804, 1.1122097325799587, -0.0714431447037118,
    -0.07673215022426162, -0.4216188546558442, 1.5871810048801054 };

constexpr double kGenM2Inv[] = {
    0.9930001151336145, 0.32599327253052285, 0.12945085631713896,
    0.9930001151336143, -0.08708353111074632, -0.038613617430049534,
    0.993000115133614, -0.12386097008215027, -0.8351991365871065 };


/* Piecewise-linear lightness-correction knots (equations_compact.txt 5.3.2 table). */
constexpr double kPin[] = {
    0.0, 0.05, 0.1,
    0.15000000000000002, 0.2, 0.25,
    0.30000000000000004, 0.35000000000000003, 0.4,
    0.45, 0.5, 0.55,
    0.6000000000000001, 0.65, 0.7000000000000001,
    0.75, 0.8, 0.8500000000000001,
    0.9, 0.9500000000000001, 1.0 };

constexpr double kPout[] = {
    0.0, 0.009494013522189627, 0.02564569838030986,
    0.055259661658689105, 0.10574901531227408, 0.16055853320726027,
    0.21405964892993756, 0.26786230508811226, 0.3220435246104499,
    0.3739052098520243, 0.43020997780918835, 0.4835465162128873,
    0.5399824670411353, 0.5956710081330342, 0.6542161666450478,
    0.7115380216519989, 0.7702762412711669, 0.8293313467712837,
    0.889406386197059, 0.9462829573474728, 1.0 };


/* ---- helmlab-metric MetricSpace constants (metric_params.json + equations) ---- */
constexpr double kMetHkWeight = 0.2676231133101982;
constexpr double kMetHkPower = 0.8934892185255707;
constexpr double kMetHkHueMod = 0.7173169828841472;
constexpr double kMetHkSin1 = 0.6915224124600773;
constexpr double kMetHkCos2 = 0.48647127559605596;
constexpr double kMetHkSin2 = 0.9853124591201782;
constexpr double kMetLp1 = 0.5385456675962418;
constexpr double kMetLp2 = 0.12508858146241716;
constexpr double kMetLp3 = 0.6768950256217603;
constexpr double kMetLhc1 = -0.4963251525324449;
constexpr double kMetLhs1 = -0.09564696283240552;
constexpr double kMetLpDark = -0.029053748937210654;
constexpr double kMetLpDarkHcos = 1.3346761652952872;
constexpr double kMetLpDarkHsin = -0.1698908144723919;
constexpr double kMetCsCos1 = -0.195370576218515;
constexpr double kMetCsSin1 = 0.5330819227283227;
constexpr double kMetCsCos2 = 0.08863325582067766;
constexpr double kMetCsSin2 = 0.9365540137751136;
constexpr double kMetCsCos3 = 0.13789738139719568;
constexpr double kMetCsSin3 = 0.061650260197979936;
constexpr double kMetCsCos4 = 0.0641970862504494;
constexpr double kMetCsSin4 = -0.027401052793571013;
constexpr double kMetCpCos1 = -0.09900209889026965;
constexpr double kMetCpSin1 = 0.059635520647228726;
constexpr double kMetCpCos2 = -0.013586499967803128;
constexpr double kMetCpSin2 = 0.2253393118474472;
constexpr double kMetLc1 = -1.5239477450767043;
constexpr double kMetLc2 = -1.751157310240011;
constexpr double kMetHlcCos1 = -0.43576378069144767;
constexpr double kMetHlcSin1 = 1.060094063845983;
constexpr double kMetHlcCos2 = 0.47931193034584496;
constexpr double kMetHlcSin2 = -0.2622579649434462;
constexpr double kMetHlCos1 = 0.13610794232685908;
constexpr double kMetHlSin1 = 0.1168702235362288;
constexpr double kMetHlCos2 = -0.01617739641422492;
constexpr double kMetHlSin2 = 0.038145638815030566;
constexpr double kMetHueCos1 = -0.02833024015436984;
constexpr double kMetHueSin1 = -0.21131429516166544;
constexpr double kMetHueCos2 = 0.2189784817615645;
constexpr double kMetHueSin2 = -0.06871898981942523;
constexpr double kMetHueCos3 = 0.005506053349515315;
constexpr double kMetHueSin3 = -0.0641329861299175;
constexpr double kMetHueCos4 = -0.053592461436994296;
constexpr double kMetHueSin4 = -0.00954137464208059;
constexpr double kMetPhiDeg = -28.2;
/* Precomputed sincos(kMetPhiDeg*pi/180) as exact literals so the device constant bank can be
   built at compile time (host libm cos/sin of -28.2 deg, cast to float in the bank below). */
constexpr double kMetPhiCos = 0x1.c33a34c0f12cep-1;   /* cos(-28.2 deg) */
constexpr double kMetPhiSin = -0x1.e3e459033fde9p-2;  /* sin(-28.2 deg) */
constexpr double kDistSl = -0.9155125151657894;
constexpr double kDistSc = 2.9268353744941558;
constexpr double kDistWC = 3.966003089807536;
constexpr double kDistPower = 1.9737081170404969;
constexpr double kDistCompress = 52.473130649294724;
constexpr double kDistPostPower = 0.47897301074925214;

constexpr double kMetM1[] = {
    0.7212986433113499, 0.45344826541531813, -0.19288975751942616,
    -0.788211869495579, 1.795241376757236, 0.0876172451181785,
    -0.0917700599912156, 0.45765588659459255, 1.2922045513917677 };

constexpr double kMetGamma[] = {
    0.47229813098762524, 0.5149184096354483, 0.5113233386366979 };

constexpr double kMetM2[] = {
    -0.26355622180094096, 0.4168322883703174, 0.4926763141656403,
    1.8897570508777322, -3.1212232034205774, 1.0421666921060384,
    0.3585108617962056, 1.7694028193790368, -1.4120626067695372 };

constexpr double kMetM1Inv[] = {
    1.065107295808859, -0.3150044075301121, 0.1803492381741039,
    0.4721107713837796, 0.4271995765962455, 0.04150680489380985,
    -0.09156391926309541, -0.1736709363194979, 0.7719790382558294 };

constexpr double kMetM2Inv[] = {
    0.9183897822815021, 0.5232051237088666, 0.7065804598090856,
    1.0899090574433026, 0.07005324849041904, 0.4319776874787044,
    1.598895729264209, 0.22061850068770233, 0.012506037355220951 };


/* ---- section 5.2 M_sRGB and its exact inverse ---- */
constexpr double kMSrgb[] = {
    0.4124564390896922, 0.3575760776439511, 0.1804374832663989,
    0.2126728514056226, 0.7151521552878178, 0.0721750036064596,
    0.0193338955823293, 0.1191920258813418, 0.9503040785363679 };

constexpr double kMSrgbInv[] = {
    3.240454162995186, -1.537138516028151, -0.49853139281763725,
    -0.9692660315804078, 1.8760108493891046, 0.04155599710188076,
    0.05564343107608852, -0.20402591394558478, 1.0572251904448793 };

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Derived constants (section 5.3.2): s = sqrt(alpha/3), k = 2*s^3, h_c = center_deg*pi/180.
   kGenS/kGenK are bit-exact hex-float literals of the original runtime derivation
   (kGenK evaluated left-to-right as ((2*s)*s)*s), kept constexpr for the compile-time
   __constant__ bank initializer below. */
constexpr double kGenS = 0x1.56b22992ef593p-4;   /* sqrt(0.021 / 3.0) */
constexpr double kGenK = 0x1.330e39baf320dp-10;  /* ((2*kGenS)*kGenS)*kGenS */
constexpr double kGenHc = 264.5 * (M_PI / 180.0);

// END-CONSTANTS-BLOCK

/* ================================================================== */
/* Host FP64 core — exact IEEE-754 implementations of the normative   */
/* GF/GI (helmgen) and F/I (helmlab-metric) step sequences.           */
/* ================================================================== */

static inline double hl_clipd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* Sign-preserving power sign(x)*|x|^g; +-0 maps to +0 deterministically. */
static inline double hl_sgn_pow(double x, double g) {
    if (x == 0.0) return 0.0;
    return (x < 0.0 ? -1.0 : 1.0) * pow(fabs(x), g);
}

static inline void hl_mul3d(const double M[9], double r0, double r1, double r2,
                            double& o0, double& o1, double& o2) {
    o0 = M[0]*r0 + M[1]*r1 + M[2]*r2;
    o1 = M[3]*r0 + M[4]*r1 + M[5]*r2;
    o2 = M[6]*r0 + M[7]*r1 + M[8]*r2;
}

/* GF2 depressed-cubic transfer: real root of y^3 + alpha*y = x via closed form
   plus one Halley refinement step (den guard also covers NaN den). */
static double hl_gen_transfer(double x) {
    const double t = x / kGenK;
    double y = 2.0 * kGenS * sinh(asinh(t) / 3.0);
    const double f   = y*y*y + kGenAlpha*y - x;
    const double fp  = 3.0*y*y + kGenAlpha;
    const double fpp = 6.0*y;
    const double den = 2.0*fp*fp - f*fpp;
    if (fabs(den) > 1e-30) y -= 2.0*f*fp/den;
    return y;
}

/* GF3 / GI5 neutral blend: pull components towards their mean when the
   relative spread is tiny. */
static inline void hl_neutral_blend(double& c0, double& c1, double& c2) {
    const double m = (c0 + c1 + c2) / 3.0;
    const double mx = c0 > c1 ? (c0 > c2 ? c0 : c2) : (c1 > c2 ? c1 : c2);
    const double mn = c0 < c1 ? (c0 < c2 ? c0 : c2) : (c1 < c2 ? c1 : c2);
    const double am = fabs(m) > 1e-30 ? fabs(m) : 1e-30;
    const double r = (mx - mn) / am;
    const double w = exp(-((r / 1e-5) * (r / 1e-5)));
    c0 += w * (m - c0); c1 += w * (m - c1); c2 += w * (m - c2);
}

/* GF5 forward lightness correction (knots P_in -> P_out, search j in 0..19). */
static double hl_gen_Lcorr_fwd(double L) {
    if (!(L >= 0.0 && L <= 1.0)) return L;   /* out-of-range or NaN: unchanged */
    int j = 0;
    for (int i = 19; i >= 0; --i) { if (kPin[i] <= L) { j = i; break; } }
    double d = kPin[j+1] - kPin[j];
    if (d < 1e-30) d = 1e-30;                 /* max(diff, 1e-30) per spec */
    const double t = hl_clipd((L - kPin[j]) / d, 0.0, 1.0);
    return kPout[j] + t * (kPout[j+1] - kPout[j]);
}

/* GI3 inverse lightness correction (knots P_out -> P_in). */
static double hl_gen_Lcorr_inv(double L) {
    if (!(L >= 0.0 && L <= 1.0)) return L;
    int j = 0;
    for (int i = 19; i >= 0; --i) { if (kPout[i] <= L) { j = i; break; } }
    double d = kPout[j+1] - kPout[j];
    if (d < 1e-30) d = 1e-30;
    const double t = hl_clipd((L - kPout[j]) / d, 0.0, 1.0);
    return kPin[j] + t * (kPin[j+1] - kPin[j]);
}

/* GF6 lightness-gated hue rotation of (a,b); C < 1e-12 leaves them unchanged. */
static void hl_gen_hue_gate(double L, double& a, double& b) {
    const double C = sqrt(a*a + b*b);
    if (C < 1e-12) return;
    const double h = atan2(b, a);
    const double u = hl_clipd((L - kGenLlo) / (kGenLhi - kGenLlo), 0.0, 1.0);
    const double g = sin(M_PI * u);
    double d = h - kGenHc;
    double e = fmod(d + M_PI, 2.0 * M_PI);
    if (e < 0.0) e += 2.0 * M_PI;
    d = e - M_PI;
    const double G = exp(-0.5 * (d/kGenSigma) * (d/kGenSigma));
    const double h2 = h + kGenAmp * (g*g) * G;
    a = C * cos(h2); b = C * sin(h2);
}

/* helmgen forward GF1-GF7: XYZ -> (L, a, b). */
static void hl_gen_fwd(const double xyz[3], double lab[3]) {
    double o0, o1, o2;
    hl_mul3d(kGenM1, xyz[0], xyz[1], xyz[2], o0, o1, o2);   /* GF1 */
    const double l0 = o0 > 0.0 ? o0 : 0.0;                  /* clip negatives to 0 */
    const double l1 = o1 > 0.0 ? o1 : 0.0;
    const double l2 = o2 > 0.0 ? o2 : 0.0;
    double c0 = hl_gen_transfer(l0);                        /* GF2 */
    double c1 = hl_gen_transfer(l1);
    double c2 = hl_gen_transfer(l2);
    hl_neutral_blend(c0, c1, c2);                           /* GF3 */
    hl_mul3d(kGenM2, c0, c1, c2, o0, o1, o2);               /* GF4 */
    double L = o0, a = o1, b = o2;
    L = hl_gen_Lcorr_fwd(L);                                /* GF5 */
    hl_gen_hue_gate(L, a, b);                               /* GF6 */
    const double C = sqrt(a*a + b*b + 1e-30);               /* GF7 */
    const double q = pow(C, kGenCpw - 1.0);
    lab[0] = L; lab[1] = a * q; lab[2] = b * q;
}

/* helmgen inverse GI1-GI7: (L, a, b) -> XYZ. */
static void hl_gen_inv(const double lab[3], double xyz[3]) {
    double L = lab[0], a = lab[1], b = lab[2];
    double C = sqrt(a*a + b*b + 1e-30);                     /* GI1 */
    const double Cr = pow(C, 1.0 / kGenCpw);
    const double ratio = Cr / C;                            /* C >= ~1e-15 > 0 */
    a *= ratio; b *= ratio;
    C = sqrt(a*a + b*b);
    if (!(C < 1e-12)) {                                     /* GI2 */
        const double ht = atan2(b, a);
        const double u = hl_clipd((L - kGenLlo) / (kGenLhi - kGenLlo), 0.0, 1.0);
        const double g = sin(M_PI * u);
        const double A = kGenAmp * (g*g);
        const double s2 = kGenSigma * kGenSigma;
        double h = ht;
        for (int it = 0; it < 8; ++it) {                    /* exactly 8 Halley steps */
            double d = h - kGenHc;
            double e = fmod(d + M_PI, 2.0 * M_PI);
            if (e < 0.0) e += 2.0 * M_PI;
            d = e - M_PI;
            const double G = exp(-0.5 * (d/kGenSigma) * (d/kGenSigma));
            const double F   = h + A*G - ht;
            const double Fp  = 1.0 + A*(G*(-d/s2));
            const double Fpp = A*(G*(-1.0/s2 + d*d/(s2*s2)));
            double D = 2.0*Fp*Fp - F*Fpp;
            if (fabs(D) < 1e-30) D = 1.0;
            h -= 2.0*F*Fp/D;
        }
        a = C * cos(h); b = C * sin(h);
    }
    L = hl_gen_Lcorr_inv(L);                                /* GI3 */
    double c0, c1, c2;
    hl_mul3d(kGenM2Inv, L, a, b, c0, c1, c2);               /* GI4 */
    hl_neutral_blend(c0, c1, c2);                           /* GI5 */
    const double m0 = c0*c0*c0 + kGenAlpha*c0;              /* GI6 */
    const double m1 = c1*c1*c1 + kGenAlpha*c1;
    const double m2 = c2*c2*c2 + kGenAlpha*c2;
    hl_mul3d(kGenM1Inv, m0, m1, m2, c0, c1, c2);            /* GI7 */
    xyz[0] = c0; xyz[1] = c1; xyz[2] = c2;
}

/* helmlab-metric forward F1-F14 (base form): XYZ -> (L, a, b). */
static void hl_met_fwd(const double xyz[3], double lab[3]) {
    double o0, o1, o2;
    hl_mul3d(kMetM1, xyz[0], xyz[1], xyz[2], o0, o1, o2);      /* F1 */
    const double l0 = hl_sgn_pow(o0, kMetGamma[0]);             /* F2 */
    const double l1 = hl_sgn_pow(o1, kMetGamma[1]);
    const double l2 = hl_sgn_pow(o2, kMetGamma[2]);
    hl_mul3d(kMetM2, l0, l1, l2, o0, o1, o2);                   /* F3 */
    double L = o0, a = o1, b = o2;

    double h = atan2(b, a);                                     /* F4 hue shift */
    const double delta = kMetHueCos1*cos(h)   + kMetHueSin1*sin(h)
                      + kMetHueCos2*cos(2*h)  + kMetHueSin2*sin(2*h)
                      + kMetHueCos3*cos(3*h)  + kMetHueSin3*sin(3*h)
                      + kMetHueCos4*cos(4*h)  + kMetHueSin4*sin(4*h);
    double C = sqrt(a*a + b*b);
    a = C * cos(h + delta); b = C * sin(h + delta);

    C = sqrt(a*a + b*b); h = atan2(b, a);                        /* F5 chroma-dependent lightness */
    const double P5 = hl_clipd(kMetHkPower, 0.01, 10.0);
    const double F5f = 1.0 + (kMetHkHueMod*cos(h) + kMetHkSin1*sin(h)
                            + kMetHkCos2*cos(2*h) + kMetHkSin2*sin(2*h));
    const double Lhk = L + (kMetHkWeight * pow(C, P5)) * F5f;

    const double t6 = Lhk * (1.0 - Lhk);                         /* F6 lightness correction */
    const double Lhcos = kMetLhc1*cos(h) + kMetLhs1*sin(h);
    const double L1 = Lhk + kMetLp1*t6 + kMetLp2*t6*(0.5 - Lhk)
                     + kMetLp3*t6*t6 + t6*Lhcos;

    const double kk = kMetLpDark + kMetLpDarkHcos*cos(h) + kMetLpDarkHsin*sin(h);  /* F7 */
    double mm = 1.0 - L1; if (mm < 0.0) mm = 0.0;
    const double gg = kk * L1 * mm * mm;
    const double L2 = L1 * exp(hl_clipd(gg, -30.0, 30.0));

    const double S8 = exp(kMetCsCos1*cos(h)   + kMetCsSin1*sin(h)
                       + kMetCsCos2*cos(2*h)  + kMetCsSin2*sin(2*h)
                       + kMetCsCos3*cos(3*h)  + kMetCsSin3*sin(3*h)
                       + kMetCsCos4*cos(4*h)  + kMetCsSin4*sin(4*h));              /* F8 */
    a *= S8; b *= S8;

    h = atan2(b, a); C = sqrt(a*a + b*b);                        /* F9 chroma power */
    const double p9 = 1.0 + (kMetCpCos1*cos(h) + kMetCpSin1*sin(h)
                           + kMetCpCos2*cos(2*h) + kMetCpSin2*sin(2*h));
    const double D9 = (C > 0.0) ? pow(C, p9) : 0.0;
    a = D9 * cos(h); b = D9 * sin(h);

    const double u10 = L2 - 0.5;                                 /* F10 */
    const double T10 = exp(hl_clipd(kMetLc1*u10 + kMetLc2*u10*u10, -30.0, 30.0));
    a *= T10; b *= T10;

    h = atan2(b, a);                                             /* F11 */
    const double q11 = kMetHlcCos1*cos(h) + kMetHlcSin1*sin(h)
                    + kMetHlcCos2*cos(2*h) + kMetHlcSin2*sin(2*h);
    const double H11 = exp(hl_clipd((L2 - 0.5) * q11, -30.0, 30.0));
    a *= H11; b *= H11;

    h = atan2(b, a);                                             /* F12 */
    const double G12 = exp(kMetHlCos1*cos(h) + kMetHlSin1*sin(h)
                        + kMetHlCos2*cos(2*h) + kMetHlSin2*sin(2*h));
    L = L2 * G12;

    /* F13: stage 9 skipped (L_S_offset == 0), stage 10 neutral correction off in base form. */
    const double phi = kMetPhiDeg * (M_PI / 180.0);              /* F14 rotation */
    const double cr = cos(phi), sr = sin(phi);
    lab[0] = L; lab[1] = a*cr - b*sr; lab[2] = a*sr + b*cr;
}

/* helmlab-metric inverse I1-I14 (base form): (L, a, b) -> XYZ.
   Part 1: I1 rotation undo through I8 dark-lightness Newton solve. */
static void hl_met_inv(const double lab[3], double xyz[3]) {
    const double phi = kMetPhiDeg * (M_PI / 180.0);
    const double cr = cos(phi), sr = sin(phi);
    double L3 = lab[0];
    double a5 = lab[1]*cr + lab[2]*sr;                 /* I1 */
    double b5 = -lab[1]*sr + lab[2]*cr;
    /* I2: stages 9/10 are no-ops in the base form. */

    double h = atan2(b5, a5);                          /* I3 */
    const double G12 = exp(kMetHlCos1*cos(h) + kMetHlSin1*sin(h)
                        + kMetHlCos2*cos(2*h) + kMetHlSin2*sin(2*h));
    const double L2 = L3 / G12;

    const double q11 = kMetHlcCos1*cos(h) + kMetHlcSin1*sin(h)   /* I4 */
                    + kMetHlcCos2*cos(2*h) + kMetHlcSin2*sin(2*h);
    const double H11 = exp(hl_clipd((L2 - 0.5) * q11, -30.0, 30.0));
    double a4 = a5 / H11, b4 = b5 / H11;

    const double u = L2 - 0.5;                         /* I5 */
    const double T10 = exp(hl_clipd(kMetLc1*u + kMetLc2*u*u, -30.0, 30.0));
    double a3 = a4 / T10, b3 = b4 / T10;

    double h9 = atan2(b3, a3);                         /* I6 */
    double C = sqrt(a3*a3 + b3*b3);
    const double p9 = 1.0 + (kMetCpCos1*cos(h9) + kMetCpSin1*sin(h9)
                           + kMetCpCos2*cos(2*h9) + kMetCpSin2*sin(2*h9));
    const double D6 = (C > 0.0) ? pow(C, 1.0 / p9) : 0.0;
    double a2 = D6 * cos(h9), b2 = D6 * sin(h9);

    double h8 = atan2(b2, a2);                         /* I7 */
    const double S8 = exp(kMetCsCos1*cos(h8)   + kMetCsSin1*sin(h8)
                       + kMetCsCos2*cos(2*h8)  + kMetCsSin2*sin(2*h8)
                       + kMetCsCos3*cos(3*h8)  + kMetCsSin3*sin(3*h8)
                       + kMetCsCos4*cos(4*h8)  + kMetCsSin4*sin(4*h8));
    double a1 = a2 / S8, b1 = b2 / S8;

    const double h5 = atan2(b1, a1);                   /* I8 Newton x*exp(g(x)) = L2 */
    const double kk = kMetLpDark + kMetLpDarkHcos*cos(h5) + kMetLpDarkHsin*sin(h5);
    double x = L2;
    for (int it = 0; it < 12; ++it) {
        double m = 1.0 - x; if (m < 0.0) m = 0.0;
        const double g = kk * x * m * m;
        const double e = exp(hl_clipd(g, -30.0, 30.0));
        const double f = x*e - L2;
        const double gd = kk * m * (1.0 - 3.0*x);
        double fd = e * (1.0 + x*gd);
        if (fabs(fd) < 1e-10) fd = 1.0;
        x -= f / fd;
    }
    const double L1 = x;

    const double Lhcos5 = kMetLhc1*cos(h5) + kMetLhs1*sin(h5);   /* I9 Newton */
    x = L1;
    for (int it = 0; it < 15; ++it) {
        const double t = x * (1.0 - x);
        const double dt = 1.0 - 2.0*x;
        const double f = x + kMetLp1*t + kMetLp2*t*(0.5 - x) + kMetLp3*t*t + t*Lhcos5 - L1;
        double fd = 1.0 + (kMetLp1 + Lhcos5)*dt + kMetLp2*(dt*(0.5 - x) - t) + kMetLp3*2.0*t*dt;
        if (fabs(fd) < 1e-10) fd = 1.0;
        x -= f / fd;
    }
    const double Lhk = x;

    C = sqrt(a1*a1 + b1*b1);                                    /* I10 */
    const double P5i = hl_clipd(kMetHkPower, 0.01, 10.0);
    const double F5i = 1.0 + (kMetHkHueMod*cos(h5) + kMetHkSin1*sin(h5)
                            + kMetHkCos2*cos(2*h5) + kMetHkSin2*sin(2*h5));
    const double L0 = Lhk - (kMetHkWeight * pow(C, P5i)) * F5i;

    const double C1i = sqrt(a1*a1 + b1*b1);                     /* I11 Newton on x+delta(x)=h5 */
    x = h5;
    for (int it = 0; it < 8; ++it) {
        const double dx = x;
        const double delta = kMetHueCos1*cos(dx)   + kMetHueSin1*sin(dx)
                           + kMetHueCos2*cos(2*dx)  + kMetHueSin2*sin(2*dx)
                           + kMetHueCos3*cos(3*dx)  + kMetHueSin3*sin(3*dx)
                           + kMetHueCos4*cos(4*dx)  + kMetHueSin4*sin(4*dx);
        const double ddelta = -kMetHueCos1*sin(dx) + kMetHueSin1*cos(dx)
                            - 2.0*kMetHueCos2*sin(2*dx) + 2.0*kMetHueSin2*cos(2*dx)
                            - 3.0*kMetHueCos3*sin(3*dx) + 3.0*kMetHueSin3*cos(3*dx)
                            - 4.0*kMetHueCos4*sin(4*dx) + 4.0*kMetHueSin4*cos(4*dx);
        const double f = dx + delta - h5;
        double fd = 1.0 + ddelta;
        if (fabs(fd) < 1e-10) fd = 1.0;
        x -= f / fd;
    }
    const double a0 = C1i * cos(x), b0 = C1i * sin(x);

    double c0, c1v, c2v;                                         /* I12 */
    hl_mul3d(kMetM2Inv, L0, a0, b0, c0, c1v, c2v);
    const double m0 = hl_sgn_pow(c0,   1.0 / kMetGamma[0]);      /* I13 */
    const double m1 = hl_sgn_pow(c1v,  1.0 / kMetGamma[1]);
    const double m2 = hl_sgn_pow(c2v,  1.0 / kMetGamma[2]);
    hl_mul3d(kMetM1Inv, m0, m1, m2, c0, c1v, c2v);               /* I14 */
    xyz[0] = c0; xyz[1] = c1v; xyz[2] = c2v;
}

} /* namespace (host FP64 core closed) */

/* ================================================================== */
/* CPU FP64 API wrappers — strict error codes:                         */
/*   NULL required pointer            -> -1                            */
/*   n <= 0 / partial overlap         -> -2                            */
/* Exact in-place (src == dst) is allowed and safe (read-then-write).  */
/* ================================================================== */

static inline uintptr_t hl_range_end(uintptr_t base, size_t n) {
    uintptr_t e = base + n;
    if (e < base) e = ~(uintptr_t)0;   /* saturate on wrap: wrap-free ranges */
    return e;
}

static inline bool hl_overlap(const void* pa, size_t na, const void* pb, size_t nb) {
    const uintptr_t a = (uintptr_t)pa, b = (uintptr_t)pb;
    return a < hl_range_end(b, nb) && b < hl_range_end(a, na);
}

FDIT_API int32_t fdit_helmlab_metric_xyz_to_lab_f64(const double* host_xyz, double* host_lab, int64_t n) {
    if (!host_xyz || !host_lab) return -1;
    if (n <= 0) return -2;
    const size_t bytes = (size_t)n * 3 * sizeof(double);
    if (host_xyz != host_lab && hl_overlap(host_xyz, bytes, host_lab, bytes)) return -2;
    for (int64_t i = 0; i < n; ++i) {
        const double* s = host_xyz + i*3;
        double o[3];
        hl_met_fwd(s, o);
        double* d = host_lab + i*3;
        d[0] = o[0]; d[1] = o[1]; d[2] = o[2];
    }
    return 0;
}

FDIT_API int32_t fdit_helmlab_metric_lab_to_xyz_f64(const double* host_lab, double* host_xyz, int64_t n) {
    if (!host_lab || !host_xyz) return -1;
    if (n <= 0) return -2;
    const size_t bytes = (size_t)n * 3 * sizeof(double);
    if (host_lab != host_xyz && hl_overlap(host_lab, bytes, host_xyz, bytes)) return -2;
    for (int64_t i = 0; i < n; ++i) {
        const double* s = host_lab + i*3;
        double o[3];
        hl_met_inv(s, o);
        double* d = host_xyz + i*3;
        d[0] = o[0]; d[1] = o[1]; d[2] = o[2];
    }
    return 0;
}

FDIT_API int32_t fdit_helmlab_gen_xyz_to_lab_f64(const double* host_xyz, double* host_lab, int64_t n) {
    if (!host_xyz || !host_lab) return -1;
    if (n <= 0) return -2;
    const size_t bytes = (size_t)n * 3 * sizeof(double);
    if (host_xyz != host_lab && hl_overlap(host_xyz, bytes, host_lab, bytes)) return -2;
    for (int64_t i = 0; i < n; ++i) {
        const double* s = host_xyz + i*3;
        double o[3];
        hl_gen_fwd(s, o);
        double* d = host_lab + i*3;
        d[0] = o[0]; d[1] = o[1]; d[2] = o[2];
    }
    return 0;
}

FDIT_API int32_t fdit_helmlab_gen_lab_to_xyz_f64(const double* host_lab, double* host_xyz, int64_t n) {
    if (!host_lab || !host_xyz) return -1;
    if (n <= 0) return -2;
    const size_t bytes = (size_t)n * 3 * sizeof(double);
    if (host_lab != host_xyz && hl_overlap(host_lab, bytes, host_xyz, bytes)) return -2;
    for (int64_t i = 0; i < n; ++i) {
        const double* s = host_lab + i*3;
        double o[3];
        hl_gen_inv(s, o);
        double* d = host_xyz + i*3;
        d[0] = o[0]; d[1] = o[1]; d[2] = o[2];
    }
    return 0;
}

FDIT_API void fdit_helmlab_grade_default_config(FditHelmlabGradeConfig* out_cfg) {
    if (!out_cfg) return;   /* NULL-safe */
    out_cfg->lightness_shift = 0.0f;
    out_cfg->contrast         = 1.0f;
    out_cfg->chroma_scale     = 1.0f;
    out_cfg->hue_rotate_deg   = 0.0f;
    out_cfg->shadow_lift      = 0.0f;
    out_cfg->highlight_roll   = 0.0f;
    out_cfg->input_is_linear  = 0;
    out_cfg->strength         = 1.0f;
}
// ================================================================== */
/* Pure-CUDA FP32 single-pass kernels (ΔE map + GenSpace grading).      */
/* All normative constants live in a __constant__ struct statically      */
/* initialized at compile time from the constexpr k* constants           */
/* (zero workspace, CUDA-Graph capture safe),                            */
/* grid <= 4096 x block 256 grid-stride with int64_t idx*3 pixel       */
/* indexing, scalar-only device state (STACK:0 LOCAL:0).               */
/* ================================================================== */

struct FditHelmlabGpuConst {
    float genM1[9], genM2[9], genM1Inv[9], genM2Inv[9];
    float pin[21], pout[21];
    float metM1[9], metGamma[3], metM2[9];
    float msrgb[9], msrgbInv[9];
    float genAlpha, genS, genK, genHc, genAmp, genSigma, genLlo, genLhi, genCpw;
    float hkWeight, hkPower, hkHueMod, hkSin1, hkCos2, hkSin2;
    float lp1, lp2, lp3, lhc1, lhs1;
    float lpDark, lpDarkHcos, lpDarkHsin;
    float csCos1, csSin1, csCos2, csSin2, csCos3, csSin3, csCos4, csSin4;
    float cpCos1, cpSin1, cpCos2, cpSin2;
    float lc1, lc2;
    float hlcCos1, hlcSin1, hlcCos2, hlcSin2;
    float hlCos1, hlSin1, hlCos2, hlSin2;
    float hueCos1, hueSin1, hueCos2, hueSin2;
    float hueCos3, hueSin3, hueCos4, hueSin4;
    float phiRad;
    float phiCos, phiSin;   /* precomputed sincos(phiRad): constant per launch */
    float distSl, distSc, distWC, distPower, distCompress, distPostPower;
};

/* Compile-time construction of the FP32 device constant bank from the constexpr k*
   constants above (phiCos/phiSin use precomputed literal constants; no runtime trig). */
constexpr FditHelmlabGpuConst hl_build_gpu_const() {
    FditHelmlabGpuConst c{};
    for (int i = 0; i < 9; ++i) {
        c.genM1[i] = (float)kGenM1[i];   c.genM2[i] = (float)kGenM2[i];
        c.genM1Inv[i] = (float)kGenM1Inv[i]; c.genM2Inv[i] = (float)kGenM2Inv[i];
        c.metM1[i] = (float)kMetM1[i];   c.metM2[i] = (float)kMetM2[i];
        c.msrgb[i] = (float)kMSrgb[i];   c.msrgbInv[i] = (float)kMSrgbInv[i];
    }
    for (int i = 0; i < 3; ++i) c.metGamma[i] = (float)kMetGamma[i];
    for (int i = 0; i < 21; ++i) { c.pin[i] = (float)kPin[i]; c.pout[i] = (float)kPout[i]; }
    c.genAlpha = (float)kGenAlpha; c.genS = (float)kGenS; c.genK = (float)kGenK;
    c.genHc = (float)kGenHc; c.genAmp = (float)kGenAmp; c.genSigma = (float)kGenSigma;
    c.genLlo = (float)kGenLlo; c.genLhi = (float)kGenLhi; c.genCpw = (float)kGenCpw;
    c.hkWeight = (float)kMetHkWeight; c.hkPower = (float)kMetHkPower;
    c.hkHueMod = (float)kMetHkHueMod; c.hkSin1 = (float)kMetHkSin1;
    c.hkCos2 = (float)kMetHkCos2; c.hkSin2 = (float)kMetHkSin2;
    c.lp1 = (float)kMetLp1; c.lp2 = (float)kMetLp2; c.lp3 = (float)kMetLp3;
    c.lhc1 = (float)kMetLhc1; c.lhs1 = (float)kMetLhs1;
    c.lpDark = (float)kMetLpDark; c.lpDarkHcos = (float)kMetLpDarkHcos; c.lpDarkHsin = (float)kMetLpDarkHsin;
    c.csCos1 = (float)kMetCsCos1; c.csSin1 = (float)kMetCsSin1;
    c.csCos2 = (float)kMetCsCos2; c.csSin2 = (float)kMetCsSin2;
    c.csCos3 = (float)kMetCsCos3; c.csSin3 = (float)kMetCsSin3;
    c.csCos4 = (float)kMetCsCos4; c.csSin4 = (float)kMetCsSin4;
    c.cpCos1 = (float)kMetCpCos1; c.cpSin1 = (float)kMetCpSin1;
    c.cpCos2 = (float)kMetCpCos2; c.cpSin2 = (float)kMetCpSin2;
    c.lc1 = (float)kMetLc1; c.lc2 = (float)kMetLc2;
    c.hlcCos1 = (float)kMetHlcCos1; c.hlcSin1 = (float)kMetHlcSin1;
    c.hlcCos2 = (float)kMetHlcCos2; c.hlcSin2 = (float)kMetHlcSin2;
    c.hlCos1 = (float)kMetHlCos1; c.hlSin1 = (float)kMetHlSin1;
    c.hlCos2 = (float)kMetHlCos2; c.hlSin2 = (float)kMetHlSin2;
    c.hueCos1 = (float)kMetHueCos1; c.hueSin1 = (float)kMetHueSin1;
    c.hueCos2 = (float)kMetHueCos2; c.hueSin2 = (float)kMetHueSin2;
    c.hueCos3 = (float)kMetHueCos3; c.hueSin3 = (float)kMetHueSin3;
    c.hueCos4 = (float)kMetHueCos4; c.hueSin4 = (float)kMetHueSin4;
    c.phiRad = (float)(kMetPhiDeg * ((double)M_PI / 180.0));
    c.phiCos = (float)kMetPhiCos;
    c.phiSin = (float)kMetPhiSin;
    c.distSl = (float)kDistSl; c.distSc = (float)kDistSc; c.distWC = (float)kDistWC;
    c.distPower = (float)kDistPower; c.distCompress = (float)kDistCompress;
    c.distPostPower = (float)kDistPostPower;
    return c;
}

/* Device-side normative constant bank — statically initialized at compile time from the
   constexpr k* constants (no cudaMemcpyToSymbol upload path; CUDA-Graph capture safe). */
__constant__ FditHelmlabGpuConst g_hl_dev_const = hl_build_gpu_const();

__device__ __forceinline__ float hl_clipf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
__device__ __forceinline__ float hl_srgb_decode_f(float v) {
    /* Exact IEC 61966-2-1 sRGB EOTF. */
    return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f);
}
__device__ __forceinline__ float hl_srgb_encode_f(float v) {
    return v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}
__device__ __forceinline__ float hl_sgn_pow_f(float x, float g) {
    if (x == 0.0f) return 0.0f;
    return copysignf(powf(fabsf(x), g), x);
}
/* Bit pattern with signed zero normalized to +0 (for identity comparisons). */
__device__ __forceinline__ uint32_t hl_znorm_bits(float v) {
    return (v == 0.0f) ? 0u : __float_as_uint(v);
}
__device__ __forceinline__ void hl_mul3_f(const float M[9], float r0, float r1, float r2,
                                          float& o0, float& o1, float& o2) {
    o0 = M[0]*r0 + M[1]*r1 + M[2]*r2;
    o1 = M[3]*r0 + M[4]*r1 + M[5]*r2;
    o2 = M[6]*r0 + M[7]*r1 + M[8]*r2;
}

/* GF2 depressed-cubic transfer (closed form + one Halley step). */
static __device__ float hl_gen_transfer_f(float x, const FditHelmlabGpuConst& c) {
    const float t = x / c.genK;
    float y = 2.0f * c.genS * sinhf(asinhf(t) / 3.0f);
    const float f   = y*y*y + c.genAlpha*y - x;
    const float fp  = 3.0f*y*y + c.genAlpha;
    const float fpp = 6.0f*y;
    const float den = 2.0f*fp*fp - f*fpp;
    if (fabsf(den) > 1e-30f) y -= 2.0f*f*fp/den;
    return y;
}

static __device__ void hl_neutral_blend_f(float& c0, float& c1, float& c2) {
    const float m = (c0 + c1 + c2) / 3.0f;
    const float mx = c0 > c1 ? (c0 > c2 ? c0 : c2) : (c1 > c2 ? c1 : c2);
    const float mn = c0 < c1 ? (c0 < c2 ? c0 : c2) : (c1 < c2 ? c1 : c2);
    const float am = fabsf(m) > 1e-30f ? fabsf(m) : 1e-30f;
    const float r = (mx - mn) / am;
    const float w = expf(-((r / 1e-5f) * (r / 1e-5f)));
    c0 += w * (m - c0); c1 += w * (m - c1); c2 += w * (m - c2);
}

static __device__ float hl_gen_Lcorr_fwd_f(float L, const FditHelmlabGpuConst& c) {
    if (!(L >= 0.0f && L <= 1.0f)) return L;
    int j = 0;
    for (int i = 19; i >= 0; --i) { if (c.pin[i] <= L) { j = i; break; } }
    float d = c.pin[j+1] - c.pin[j];
    if (d < 1e-30f) d = 1e-30f;
    const float t = hl_clipf((L - c.pin[j]) / d, 0.0f, 1.0f);
    return c.pout[j] + t * (c.pout[j+1] - c.pout[j]);
}
static __device__ float hl_gen_Lcorr_inv_f(float L, const FditHelmlabGpuConst& c) {
    if (!(L >= 0.0f && L <= 1.0f)) return L;
    int j = 0;
    for (int i = 19; i >= 0; --i) { if (c.pout[i] <= L) { j = i; break; } }
    float d = c.pout[j+1] - c.pout[j];
    if (d < 1e-30f) d = 1e-30f;
    const float t = hl_clipf((L - c.pout[j]) / d, 0.0f, 1.0f);
    return c.pin[j] + t * (c.pin[j+1] - c.pin[j]);
}

/* helmgen forward GF1-GF7 in FP32. */
static __device__ void hl_gen_fwd_f(float x, float y_in, float z, const FditHelmlabGpuConst& c,
                             float& L, float& a, float& b) {
    float o0, o1, o2;
    hl_mul3_f(c.genM1, x, y_in, z, o0, o1, o2);
    o0 = o0 > 0.0f ? o0 : 0.0f; o1 = o1 > 0.0f ? o1 : 0.0f; o2 = o2 > 0.0f ? o2 : 0.0f;
    float c0 = hl_gen_transfer_f(o0, c), c1 = hl_gen_transfer_f(o1, c), c2 = hl_gen_transfer_f(o2, c);
    hl_neutral_blend_f(c0, c1, c2);
    hl_mul3_f(c.genM2, c0, c1, c2, o0, o1, o2);
    L = o0; a = o1; b = o2;
    L = hl_gen_Lcorr_fwd_f(L, c);
    /* GF6 hue gate */
    float C = sqrtf(a*a + b*b);
    if (!(C < 1e-12f)) {
        const float h = atan2f(b, a);
        const float u = hl_clipf((L - c.genLlo) / (c.genLhi - c.genLlo), 0.0f, 1.0f);
        const float g = sinf(3.14159265358979f * u);
        float d = h - c.genHc;
        float e = fmodf(d + 3.14159265358979f, 6.28318530717958f);
        if (e < 0.0f) e += 6.28318530717958f;
        d = e - 3.14159265358979f;
        const float G = expf(-0.5f * (d/c.genSigma) * (d/c.genSigma));
        const float h2 = h + c.genAmp * (g*g) * G;
        a = C * cosf(h2); b = C * sinf(h2);
    }
    /* GF7 chroma compression */
    C = sqrtf(a*a + b*b + 1e-30f);
    const float q = powf(C, c.genCpw - 1.0f);
    a *= q; b *= q;
}

/* helmgen inverse GI1-GI7 in FP32. */
static __device__ void hl_gen_inv_f(float L, float a, float b, const FditHelmlabGpuConst& c,
                             float& x_out, float& y_out, float& z_out) {
    float C = sqrtf(a*a + b*b + 1e-30f);
    const float Cr = powf(C, 1.0f / c.genCpw);
    const float ratio = Cr / C;
    a *= ratio; b *= ratio;
    C = sqrtf(a*a + b*b);
    if (!(C < 1e-12f)) {
        const float ht = atan2f(b, a);
        const float u = hl_clipf((L - c.genLlo) / (c.genLhi - c.genLlo), 0.0f, 1.0f);
        const float g = sinf(3.14159265358979f * u);
        const float A = c.genAmp * (g*g);
        const float s2 = c.genSigma * c.genSigma;
        float h = ht;
        for (int it = 0; it < 8; ++it) {
            float d = h - c.genHc;
            float e = fmodf(d + 3.14159265358979f, 6.28318530717958f);
            if (e < 0.0f) e += 6.28318530717958f;
            d = e - 3.14159265358979f;
            const float G = expf(-0.5f * (d/c.genSigma) * (d/c.genSigma));
            const float F   = h + A*G - ht;
            const float Fp  = 1.0f + A*(G*(-d/s2));
            const float Fpp = A*(G*(-1.0f/s2 + d*d/(s2*s2)));
            float D = 2.0f*Fp*Fp - F*Fpp;
            if (fabsf(D) < 1e-30f) D = 1.0f;
            h -= 2.0f*F*Fp/D;
        }
        a = C * cosf(h); b = C * sinf(h);
    }
    L = hl_gen_Lcorr_inv_f(L, c);
    float c0, c1v, c2v;
    hl_mul3_f(c.genM2Inv, L, a, b, c0, c1v, c2v);
    hl_neutral_blend_f(c0, c1v, c2v);
    const float m0 = c0*c0*c0 + c.genAlpha*c0;
    const float m1 = c1v*c1v*c1v + c.genAlpha*c1v;
    const float m2 = c2v*c2v*c2v + c.genAlpha*c2v;
    hl_mul3_f(c.genM1Inv, m0, m1, m2, c0, c1v, c2v);
    x_out = c0; y_out = c1v; z_out = c2v;
}

/* helmlab-metric forward F1-F14 in FP32 (base form).
 * Hue is invariant across F5-F12 (every chroma op in that span is a positive
 * scalar multiply), so exactly two sincosf evaluations seed all harmonics and
 * the remaining harmonics come from angle-add recurrences — no per-step
 * transcendentals (was ~33 trig calls/pixel; deltaE 26MP budget). */
static __device__ void hl_met_fwd_f(float x, float y_in, float z, const FditHelmlabGpuConst& c,
                             float& L, float& a, float& b) {
    float o0, o1, o2;
    hl_mul3_f(c.metM1, x, y_in, z, o0, o1, o2);
    const float l0 = hl_sgn_pow_f(o0, c.metGamma[0]);
    const float l1 = hl_sgn_pow_f(o1, c.metGamma[1]);
    const float l2 = hl_sgn_pow_f(o2, c.metGamma[2]);
    hl_mul3_f(c.metM2, l0, l1, l2, o0, o1, o2);
    L = o0; a = o1; b = o2;
    /* F4 hue shift: harmonic ladder of h via angle-add recurrence (sincosf #1). */
    const float h = atan2f(b, a);
    float hc, hs;
    sincosf(h, &hs, &hc);
    const float h2c = hc*hc - hs*hs;       const float h2s = 2.0f*hs*hc;
    const float h3c = h2c*hc - h2s*hs;     const float h3s = h2s*hc + h2c*hs;
    const float h4c = h3c*hc - h3s*hs;     const float h4s = h3s*hc + h3c*hs;
    const float delta = c.hueCos1*hc   + c.hueSin1*hs
                      + c.hueCos2*h2c  + c.hueSin2*h2s
                      + c.hueCos3*h3c  + c.hueSin3*h3s
                      + c.hueCos4*h4c  + c.hueSin4*h4s;
    float C = sqrtf(a*a + b*b);
    const float H = h + delta;             /* hue invariant across F5-F12 */
    sincosf(H, &hs, &hc);                  /* sincosf #2 */
    a = C * hc; b = C * hs;
    const float k2c = hc*hc - hs*hs;       const float k2s = 2.0f*hs*hc;
    const float k3c = k2c*hc - k2s*hs;     const float k3s = k2s*hc + k2c*hs;
    const float k4c = k3c*hc - k3s*hs;     const float k4s = k3s*hc + k3c*hs;
    /* F5 */
    C = sqrtf(a*a + b*b);
    const float P5 = hl_clipf(c.hkPower, 0.01f, 10.0f);
    const float F5f = 1.0f + (c.hkHueMod*hc + c.hkSin1*hs
                            + c.hkCos2*k2c + c.hkSin2*k2s);
    const float Lhk = L + (c.hkWeight * powf(C, P5)) * F5f;
    /* F6 */
    const float t6 = Lhk * (1.0f - Lhk);
    const float Lhcos = c.lhc1*hc + c.lhs1*hs;
    const float L1 = Lhk + c.lp1*t6 + c.lp2*t6*(0.5f - Lhk) + c.lp3*t6*t6 + t6*Lhcos;
    /* F7 */
    const float kk = c.lpDark + c.lpDarkHcos*hc + c.lpDarkHsin*hs;
    float mm = 1.0f - L1; if (mm < 0.0f) mm = 0.0f;
    const float gg = kk * L1 * mm * mm;
    const float L2 = L1 * expf(hl_clipf(gg, -30.0f, 30.0f));
    /* F8 */
    const float S8 = expf(c.csCos1*hc   + c.csSin1*hs
                        + c.csCos2*k2c  + c.csSin2*k2s
                        + c.csCos3*k3c  + c.csSin3*k3s
                        + c.csCos4*k4c  + c.csSin4*k4s);
    a *= S8; b *= S8;
    /* F9 (positive scaling preserves hue H) */
    C = sqrtf(a*a + b*b);
    const float p9 = 1.0f + (c.cpCos1*hc + c.cpSin1*hs
                           + c.cpCos2*k2c + c.cpSin2*k2s);
    const float D9 = (C > 0.0f) ? powf(C, p9) : 0.0f;
    a = D9 * hc; b = D9 * hs;
    /* F10 */
    const float u10 = L2 - 0.5f;
    const float T10 = expf(hl_clipf(c.lc1*u10 + c.lc2*u10*u10, -30.0f, 30.0f));
    a *= T10; b *= T10;
    /* F11 */
    const float q11 = c.hlcCos1*hc + c.hlcSin1*hs
                    + c.hlcCos2*k2c + c.hlcSin2*k2s;
    const float H11 = expf(hl_clipf((L2 - 0.5f) * q11, -30.0f, 30.0f));
    a *= H11; b *= H11;
    /* F12 */
    const float G12 = expf(c.hlCos1*hc + c.hlSin1*hs
                        + c.hlCos2*k2c + c.hlSin2*k2s);
    L = L2 * G12;
    /* F14 rotation (F13 no-op in base form); phi sincos precomputed host-side */
    const float na = a*c.phiCos - b*c.phiSin, nb = a*c.phiSin + b*c.phiCos;
    a = na; b = nb;
}

/* ΔE helmlab D1-D7 in FP32 with SL guard so out-of-domain pixels stay finite. */
static __device__ float hl_delta_e_f(float L1, float a1, float b1,
                              float L2, float a2, float b2,
                              const FditHelmlabGpuConst& c) {
    const float dL2 = (L1 - L2) * (L1 - L2);
    const float da = a1 - a2, db = b1 - b2;
    const float dab2 = da*da + db*db;
    const float Lm = (L1 + L2) * 0.5f;
    const float Cm = (sqrtf(a1*a1 + b1*b1) + sqrtf(a2*a2 + b2*b2)) * 0.5f;
    float SL = 1.0f + c.distSl * (Lm - 0.5f) * (Lm - 0.5f);
    if (fabsf(SL) < 1e-6f) SL = 1e-6f;                 /* documented SL guard */
    float SC = 1.0f + c.distSc * Cm;
    if (fabsf(SC) < 1e-6f) SC = 1e-6f;
    const float E0 = powf(dL2/(SL*SL) + c.distWC * dab2/(SC*SC), c.distPower * 0.5f);
    const float E1 = E0 / (1.0f + c.distCompress * E0);
    return powf(E1, c.distPostPower);
}

static __global__ void fdit_helmlab_k_delta_e(const float* __restrict__ A,
                                              const float* __restrict__ B,
                                              float* __restrict__ out,
                                              int64_t npx, int lin) {
    const FditHelmlabGpuConst& c = g_hl_dev_const;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        float r0 = A[o], r1 = A[o+1], r2 = A[o+2];
        float g0 = B[o], g1 = B[o+1], g2 = B[o+2];
        if (!isfinite(r0)) r0 = 0.0f; if (!isfinite(r1)) r1 = 0.0f; if (!isfinite(r2)) r2 = 0.0f;
        if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; if (!isfinite(g2)) g2 = 0.0f;
        /* ΔE(x,x) ≡ 0 is an exact identity of D1-D7 (every term is a difference).
           Two independent FP32 evaluation chains are not guaranteed to agree
           bit-for-bit on device, so bit-identical inputs (signed zero folded)
           emit the exact mathematical result +zero instead of recomputing. */
        if (hl_znorm_bits(r0) == hl_znorm_bits(g0)
            && hl_znorm_bits(r1) == hl_znorm_bits(g1)
            && hl_znorm_bits(r2) == hl_znorm_bits(g2)) {
            out[i] = 0.0f;
            continue;
        }
        if (!lin) {
            r0 = hl_srgb_decode_f(r0); r1 = hl_srgb_decode_f(r1); r2 = hl_srgb_decode_f(r2);
            g0 = hl_srgb_decode_f(g0); g1 = hl_srgb_decode_f(g1); g2 = hl_srgb_decode_f(g2);
            /* out-of-domain values (e.g. negative bases under pow) stay finite */
            if (!isfinite(r0)) r0 = 0.0f; if (!isfinite(r1)) r1 = 0.0f; if (!isfinite(r2)) r2 = 0.0f;
            if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; if (!isfinite(g2)) g2 = 0.0f;
        }
        float Xa, Ya, Za, Xb, Yb, Zb;
        hl_mul3_f(c.msrgb, r0, r1, r2, Xa, Ya, Za);
        hl_mul3_f(c.msrgb, g0, g1, g2, Xb, Yb, Zb);
        float La, Aa, Ba, Lb, Ab, Bb;
        hl_met_fwd_f(Xa, Ya, Za, c, La, Aa, Ba);
        hl_met_fwd_f(Xb, Yb, Zb, c, Lb, Ab, Bb);
        out[i] = hl_delta_e_f(La, Aa, Ba, Lb, Ab, Bb, c);
    }
}

static __global__ void fdit_helmlab_k_grade(const float* __restrict__ in,
                                            float* __restrict__ out,
                                            const float* __restrict__ skin,
                                            int64_t npx,
                                            FditHelmlabGradeConfig cfg) {
    const FditHelmlabGpuConst& c = g_hl_dev_const;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        const float raw0 = in[o], raw1 = in[o+1], raw2 = in[o+2];
        float eff = cfg.strength;
        if (skin != nullptr) {
            float s = skin[i];
            s = s < 0.0f ? 0.0f : (s > 1.0f ? 1.0f : s);
            eff *= (1.0f - s);
        }
        if (!(eff > 0.0f)) {                    /* exact 0-ULP bitwise copy path */
            out[o] = raw0; out[o+1] = raw1; out[o+2] = raw2;
            continue;
        }
        float r0 = raw0, r1 = raw1, r2 = raw2;
        if (!isfinite(r0)) r0 = 0.0f; if (!isfinite(r1)) r1 = 0.0f; if (!isfinite(r2)) r2 = 0.0f;
        if (cfg.input_is_linear == 0) {
            r0 = hl_srgb_decode_f(r0); r1 = hl_srgb_decode_f(r1); r2 = hl_srgb_decode_f(r2);
            if (!isfinite(r0)) r0 = 0.0f; if (!isfinite(r1)) r1 = 0.0f; if (!isfinite(r2)) r2 = 0.0f;
        }
        float X, Y, Z;
        hl_mul3_f(c.msrgb, r0, r1, r2, X, Y, Z);
        float L, a, b;
        hl_gen_fwd_f(X, Y, Z, c, L, a, b);
        /* Grade: shadow lift -> contrast/lightness shift -> highlight knee -> hue/chroma */
        float cl = hl_clipf(L, 0.0f, 1.0f);
        float om = 1.0f - cl;
        float L1v = L + cfg.shadow_lift * (om * om);
        float L2v = 0.5f + (L1v - 0.5f) * cfg.contrast + cfg.lightness_shift;
        if (cfg.highlight_roll > 0.0f && L2v > 0.75f) {
            const float t = (L2v - 0.75f) / 0.25f;
            L2v = 0.75f + 0.25f * (t / (1.0f + cfg.highlight_roll * t));
        }
        if (!(a == 0.0f && b == 0.0f)) {         /* grey axis stays strictly neutral */
            const float ang = cfg.hue_rotate_deg * ((float)(M_PI) / 180.0f);
            const float cr = cosf(ang), sr = sinf(ang);
            const float na = a*cr - b*sr, nb = a*sr + b*cr;
            a = na * cfg.chroma_scale; b = nb * cfg.chroma_scale;
        }
        float Xo, Yo, Zo;
        hl_gen_inv_f(L2v, a, b, c, Xo, Yo, Zo);
        float lr0, lr1, lr2;
        hl_mul3_f(c.msrgbInv, Xo, Yo, Zo, lr0, lr1, lr2);
        lr0 = hl_clipf(lr0, 0.0f, 1.0f); lr1 = hl_clipf(lr1, 0.0f, 1.0f); lr2 = hl_clipf(lr2, 0.0f, 1.0f);
        if (cfg.input_is_linear == 0) {
            lr0 = hl_srgb_encode_f(lr0); lr1 = hl_srgb_encode_f(lr1); lr2 = hl_srgb_encode_f(lr2);
        }
        const float w = eff < 1.0f ? eff : 1.0f;
        if (w >= 1.0f) {                   /* full strength: bypass raw blend so Inf/NaN
                                              cannot poison the output via *(1-w) = *0 */
            out[o] = lr0; out[o+1] = lr1; out[o+2] = lr2;
        } else {                           /* sanitize raw for 0 < w < 1 blends */
            float s0 = raw0, s1 = raw1, s2 = raw2;
            if (!isfinite(s0)) s0 = 0.0f; if (!isfinite(s1)) s1 = 0.0f; if (!isfinite(s2)) s2 = 0.0f;
            out[o]   = s0 * (1.0f - w) + lr0 * w;
            out[o+1] = s1 * (1.0f - w) + lr1 * w;
            out[o+2] = s2 * (1.0f - w) + lr2 * w;
        }
    }
}

/* ================================================================== */
/* Wave FD-W30q — Zero-Stack-Frame, SFU-Accelerated Speed-of-Light     */
/* kernels. Every SoL device helper is static __device__ __forceinline__ */
/* and reads g_hl_dev_const DIRECTLY (no pointers/references to local   */
/* arrays, no non-inlined call boundaries, no pointer-taking device     */
/* math such as sincosf) so ptxas reports EXACTLY 0 bytes stack frame   */
/* and 0 bytes spill stores/loads on BOTH sm_80 and sm_120.             */
/* ================================================================== */

constexpr float kHlLog2eSol   = 1.4426950408889634f;   /* LOG2E */
constexpr float kHlInv2PiSol  = 0.15915494309189535f;  /* 1 / (2 pi) */
constexpr float kHlTwoPiSol   = 6.283185307179586f;    /* 2 pi */

/* ---- SFU math primitives (exp2f/log2f = 1-3 SFU insns vs 15-25 insn libm) ---- */
__device__ __forceinline__ float hl_exp_sol(float x) {
    return exp2f(x * kHlLog2eSol);
}
__device__ __forceinline__ float hl_pow_pos_sol(float v, float e) {
    return v > 0.0f ? exp2f(e * log2f(v)) : 0.0f;
}
__device__ __forceinline__ float hl_sgn_pow_sol(float x, float g) {
    return x == 0.0f ? 0.0f : copysignf(exp2f(g * log2f(fabsf(x))), x);
}
__device__ __forceinline__ float hl_srgb_dec_sol(float v) {
    /* Exact IEC 61966-2-1 sRGB EOTF; out-of-domain negatives stay finite (0.0f).
       t^2.4 is evaluated as t*t * exp2f(0.4*log2f(t)): the log2f approximation
       error enters the exponent with weight 0.4 instead of 2.4, cutting the
       effective error ~6x versus exp2f(2.4*log2f(t)). */
    if (v <= 0.04045f) return v * (1.0f / 12.92f);
    if (!(v > -0.055f)) return 0.0f;
    const float t = (v + 0.055f) * (1.0f / 1.055f);
    return t * t * exp2f(0.4f * log2f(t));
}
__device__ __forceinline__ float hl_srgb_enc_sol(float v) {
    /* v^(1/2.4) is evaluated as sqrtf(v) * exp2f((-1/12)*log2f(v)): the log2f
       approximation error enters the exponent with weight 1/12 instead of
       1/2.4, cutting the effective error ~5x versus exp2f((1/2.4)*log2f(v)). */
    return v <= 0.0031308f ? 12.92f * v
                           : 1.055f * sqrtf(v) * exp2f((-1.0f / 12.0f) * log2f(v)) - 0.055f;
}

/* GF2 depressed-cubic transfer: real root of y^3 + alpha*y = x via closed form
   (exp2/log2/sqrt instead of sinhf(asinhf(t)/3)) plus one exact Halley step. */
static __device__ __forceinline__ float hl_gen_transfer_sol(float x) {
    const FditHelmlabGpuConst& c = g_hl_dev_const;
    if (!(x > 0.0f)) return 0.0f;                    /* x <= 0 (and NaN) -> 0 */
    const float t = x * (1.0f / c.genK);
    float y;
    if (t < 1e-3f) {
        y = x * (1.0f / c.genAlpha);                 /* small-x linear guess */
    } else {
        const float u = exp2f((1.0f / 3.0f) * log2f(t + sqrtf(t * t + 1.0f)));
        y = c.genS * (u - 1.0f / u);
    }
    const float f   = y * (y * y + c.genAlpha) - x;
    const float fp  = 3.0f * y * y + c.genAlpha;
    const float den = 2.0f * fp * fp - 6.0f * y * f;
    if (fabsf(den) > 1e-30f) y -= 2.0f * f * fp / den;   /* exact to full FP32 */
    return y;
}

/* GF3 / GI5 neutral blend with early guard: for r >= 1e-4 the exponent is
   <= -100 so exp(-100) ~= 0 and the components are unchanged (skip exp). */
static __device__ __forceinline__ void hl_neutral_blend_sol(float& c0, float& c1, float& c2) {
    const float m = (c0 + c1 + c2) / 3.0f;
    const float mx = c0 > c1 ? (c0 > c2 ? c0 : c2) : (c1 > c2 ? c1 : c2);
    const float mn = c0 < c1 ? (c0 < c2 ? c0 : c2) : (c1 < c2 ? c1 : c2);
    const float am = fabsf(m) > 1e-30f ? fabsf(m) : 1e-30f;
    const float r = (mx - mn) / am;
    if (!(r < 1e-4f)) return;
    const float q = r * 1e5f;
    const float w = hl_exp_sol(-(q * q));
    c0 += w * (m - c0); c1 += w * (m - c1); c2 += w * (m - c2);
}

/* GF5 lightness-correction forward: pin knots are uniform (spacing 0.05,
   i = 0..20) so the segment index is O(1) — ZERO loop. */
static __device__ __forceinline__ float hl_gen_Lcorr_fwd_sol(float L) {
    const FditHelmlabGpuConst& c = g_hl_dev_const;
    if (!(L >= 0.0f && L <= 1.0f)) return L;
    int j = (int)(L * 20.0f);
    if (j > 19) j = 19;
    if (j < 0) j = 0;
    if (j < 19 && L >= c.pin[j+1]) ++j;
    if (j > 0 && L < c.pin[j]) --j;
    float d = c.pin[j+1] - c.pin[j];
    if (d < 1e-30f) d = 1e-30f;
    const float t = hl_clipf((L - c.pin[j]) / d, 0.0f, 1.0f);
    return c.pout[j] + t * (c.pout[j+1] - c.pout[j]);
}

/* GI3 lightness-correction inverse: 5-step branchless binary search over
   pout[0..19] — ZERO loop. */
static __device__ __forceinline__ float hl_gen_Lcorr_inv_sol(float L) {
    const FditHelmlabGpuConst& c = g_hl_dev_const;
    if (!(L >= 0.0f && L <= 1.0f)) return L;
    int lo = 0, hi = 20;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int mid = (lo + hi) >> 1;
        if (c.pout[mid] <= L) lo = mid + 1; else hi = mid;
    }
    int j = lo - 1;
    if (j < 0) j = 0;
    if (j > 19) j = 19;
    float d = c.pout[j+1] - c.pout[j];
    if (d < 1e-30f) d = 1e-30f;
    const float t = hl_clipf((L - c.pout[j]) / d, 0.0f, 1.0f);
    return c.pin[j] + t * (c.pin[j+1] - c.pin[j]);
}

/* helmgen forward GF1-GF7 in FP32 (SoL). */
static __device__ __forceinline__ void hl_gen_fwd_sol(float x, float y_in, float z,
                                                      float& L, float& a, float& b) {
    const FditHelmlabGpuConst& c = g_hl_dev_const;
    float o0, o1, o2;
    hl_mul3_f(c.genM1, x, y_in, z, o0, o1, o2);
    o0 = o0 > 0.0f ? o0 : 0.0f; o1 = o1 > 0.0f ? o1 : 0.0f; o2 = o2 > 0.0f ? o2 : 0.0f;
    float c0 = hl_gen_transfer_sol(o0), c1 = hl_gen_transfer_sol(o1), c2 = hl_gen_transfer_sol(o2);
    hl_neutral_blend_sol(c0, c1, c2);
    hl_mul3_f(c.genM2, c0, c1, c2, o0, o1, o2);
    L = o0; a = o1; b = o2;
    L = hl_gen_Lcorr_fwd_sol(L);
    /* GF6 hue gate — early skip when u == 0 || u == 1 (sin(pi*u) == 0 so
       h2 == h and (a, b) is UNCHANGED). */
    float C = sqrtf(a*a + b*b);
    if (!(C < 1e-12f)) {
        const float u = hl_clipf((L - c.genLlo) / (c.genLhi - c.genLlo), 0.0f, 1.0f);
        if (u > 0.0f && u < 1.0f) {
            const float h = atan2f(b, a);
            const float g = __sinf(3.14159265358979f * u);
            float d = h - c.genHc;
            d -= kHlTwoPiSol * rintf(d * kHlInv2PiSol);          /* exact principal value */
            const float inv_s2 = 1.0f / (c.genSigma * c.genSigma);
            const float G = hl_exp_sol(-0.5f * inv_s2 * d * d);
            const float h2 = h + c.genAmp * (g*g) * G;
            a = C * __cosf(h2); b = C * __sinf(h2);
        }
    }
    /* GF7 chroma compression */
    C = sqrtf(a*a + b*b + 1e-30f);
    const float q = hl_pow_pos_sol(C, c.genCpw - 1.0f);
    a *= q; b *= q;
}

/* helmgen inverse GI1-GI7 in FP32 (SoL). */
static __device__ __forceinline__ void hl_gen_inv_sol(float L, float a, float b,
                                                      float& x_out, float& y_out, float& z_out) {
    const FditHelmlabGpuConst& c = g_hl_dev_const;
    const float genInvCpwM1 = 1.0f / c.genCpw - 1.0f;
    /* GI1: q = C^(1/cpw - 1) scales (a,b) without Cr/C division or sqrt recompute */
    float C = sqrtf(a*a + b*b + 1e-30f);
    const float q = hl_pow_pos_sol(C, genInvCpwM1);
    a *= q; b *= q;
    C *= q;                                      /* positive scalar: new norm == C*q */
    /* GI2 hue-gate inverse — early skip when u == 0 || u == 1 ((a,b) unchanged) */
    if (!(C < 1e-12f)) {
        const float u = hl_clipf((L - c.genLlo) / (c.genLhi - c.genLlo), 0.0f, 1.0f);
        if (u > 0.0f && u < 1.0f) {
            const float ht = atan2f(b, a);
            const float g = __sinf(3.14159265358979f * u);
            const float A = c.genAmp * g * g;                 /* A <= 0.058 */
            const float inv_s2 = 1.0f / (c.genSigma * c.genSigma);
            float h = ht;
            #pragma unroll 1
            for (int it = 0; it < 6; ++it) {                  /* converges in ~2 iters */
                float d = h - c.genHc;
                d -= kHlTwoPiSol * rintf(d * kHlInv2PiSol);
                const float G = hl_exp_sol(-0.5f * inv_s2 * d * d);
                const float F   = h + A*G - ht;
                const float Fp  = 1.0f + A*(G*(-d*inv_s2));
                const float Fpp = A*(G*(-inv_s2 + d*d*inv_s2*inv_s2));
                float D = 2.0f*Fp*Fp - F*Fpp;
                if (fabsf(D) < 1e-30f) D = 1.0f;
                const float step = 2.0f*F*Fp/D;
                h -= step;
                if (fabsf(step) <= 1e-7f) break;
            }
            a = C * __cosf(h); b = C * __sinf(h);
        }
    }
    L = hl_gen_Lcorr_inv_sol(L);
    float c0, c1v, c2v;
    hl_mul3_f(c.genM2Inv, L, a, b, c0, c1v, c2v);
    hl_neutral_blend_sol(c0, c1v, c2v);
    const float m0 = c0*c0*c0 + c.genAlpha*c0;
    const float m1 = c1v*c1v*c1v + c.genAlpha*c1v;
    const float m2 = c2v*c2v*c2v + c.genAlpha*c2v;
    hl_mul3_f(c.genM1Inv, m0, m1, m2, c0, c1v, c2v);
    x_out = c0; y_out = c1v; z_out = c2v;
}

/* helmlab-metric forward F1-F14 in FP32 (SoL). Hue is invariant across
   F5-F12 (every chroma op in that span is a positive scalar multiply), so
   exactly two trig evaluations seed all harmonics via angle-add recurrences.
   C_after_F4 == C_before_F4 (rotating by H does NOT change the norm) and
   C_after_F8 == C * S8 (S8 > 0), avoiding redundant sqrtf calls. */
static __device__ __forceinline__ void hl_met_fwd_sol(float x, float y_in, float z,
                                                      float& L, float& a, float& b) {
    const FditHelmlabGpuConst& c = g_hl_dev_const;
    float o0, o1, o2;
    hl_mul3_f(c.metM1, x, y_in, z, o0, o1, o2);
    const float l0 = hl_sgn_pow_sol(o0, c.metGamma[0]);
    const float l1 = hl_sgn_pow_sol(o1, c.metGamma[1]);
    const float l2 = hl_sgn_pow_sol(o2, c.metGamma[2]);
    hl_mul3_f(c.metM2, l0, l1, l2, o0, o1, o2);
    L = o0; a = o1; b = o2;
    /* F4 hue shift: harmonic ladder of h via angle-add recurrence (trig #1). */
    const float h = atan2f(b, a);
    float hc = __cosf(h), hs = __sinf(h);
    const float h2c = hc*hc - hs*hs;       const float h2s = 2.0f*hs*hc;
    const float h3c = h2c*hc - h2s*hs;     const float h3s = h2s*hc + h2c*hs;
    const float h4c = h3c*hc - h3s*hs;     const float h4s = h3s*hc + h3c*hs;
    const float delta = c.hueCos1*hc   + c.hueSin1*hs
                      + c.hueCos2*h2c  + c.hueSin2*h2s
                      + c.hueCos3*h3c  + c.hueSin3*h3s
                      + c.hueCos4*h4c  + c.hueSin4*h4s;
    float C = sqrtf(a*a + b*b);
    const float H = h + delta;             /* hue invariant across F5-F12 */
    hc = __cosf(H); hs = __sinf(H);            /* trig #2 */
    a = C * hc; b = C * hs;
    const float k2c = hc*hc - hs*hs;       const float k2s = 2.0f*hs*hc;
    const float k3c = k2c*hc - k2s*hs;     const float k3s = k2s*hc + k2c*hs;
    const float k4c = k3c*hc - k3s*hs;     const float k4s = k3s*hc + k3c*hs;
    /* F5 — norm preserved by the F4 rotation: reuse C (no sqrtf). */
    const float P5 = hl_clipf(c.hkPower, 0.01f, 10.0f);
    const float F5f = 1.0f + (c.hkHueMod*hc + c.hkSin1*hs
                            + c.hkCos2*k2c + c.hkSin2*k2s);
    const float Lhk = L + (c.hkWeight * hl_pow_pos_sol(C, P5)) * F5f;
    /* F6 */
    const float t6 = Lhk * (1.0f - Lhk);
    const float Lhcos = c.lhc1*hc + c.lhs1*hs;
    const float L1 = Lhk + c.lp1*t6 + c.lp2*t6*(0.5f - Lhk) + c.lp3*t6*t6 + t6*Lhcos;
    /* F7 */
    const float kk = c.lpDark + c.lpDarkHcos*hc + c.lpDarkHsin*hs;
    float mm = 1.0f - L1; if (mm < 0.0f) mm = 0.0f;
    const float gg = kk * L1 * mm * mm;
    const float L2 = L1 * hl_exp_sol(hl_clipf(gg, -30.0f, 30.0f));
    /* F8 — S8 > 0 positive scalar: C_after_F8 == C * S8 (no sqrtf). */
    const float S8 = hl_exp_sol(c.csCos1*hc   + c.csSin1*hs
                                + c.csCos2*k2c  + c.csSin2*k2s
                                + c.csCos3*k3c  + c.csSin3*k3s
                                + c.csCos4*k4c  + c.csSin4*k4s);
    a *= S8; b *= S8;
    /* F9 — positive scaling preserves hue H. */
    const float C9 = C * S8;
    const float p9 = 1.0f + (c.cpCos1*hc + c.cpSin1*hs
                            + c.cpCos2*k2c + c.cpSin2*k2s);
    const float D9 = hl_pow_pos_sol(C9, p9);
    a = D9 * hc; b = D9 * hs;
    /* F10 */
    const float u10 = L2 - 0.5f;
    const float T10 = hl_exp_sol(hl_clipf(c.lc1*u10 + c.lc2*u10*u10, -30.0f, 30.0f));
    a *= T10; b *= T10;
    /* F11 */
    const float q11 = c.hlcCos1*hc + c.hlcSin1*hs
                    + c.hlcCos2*k2c + c.hlcSin2*k2s;
    const float H11 = hl_exp_sol(hl_clipf((L2 - 0.5f) * q11, -30.0f, 30.0f));
    a *= H11; b *= H11;
    /* F12 */
    const float G12 = hl_exp_sol(c.hlCos1*hc + c.hlSin1*hs
                                + c.hlCos2*k2c + c.hlSin2*k2s);
    L = L2 * G12;
    /* F14 rotation (F13 no-op in base form); phi sincos precomputed host-side */
    const float na = a*c.phiCos - b*c.phiSin, nb = a*c.phiSin + b*c.phiCos;
    a = na; b = nb;
}

/* ΔE helmlab D1-D7 in FP32 (SoL) with SL guard so out-of-domain pixels stay finite. */
static __device__ __forceinline__ float hl_delta_e_sol(float L1, float a1, float b1,
                                                       float L2, float a2, float b2) {
    const FditHelmlabGpuConst& c = g_hl_dev_const;
    const float dL2 = (L1 - L2) * (L1 - L2);
    const float da = a1 - a2, db = b1 - b2;
    const float dab2 = da*da + db*db;
    const float Lm = (L1 + L2) * 0.5f;
    const float Cm = (sqrtf(a1*a1 + b1*b1) + sqrtf(a2*a2 + b2*b2)) * 0.5f;
    float SL = 1.0f + c.distSl * (Lm - 0.5f) * (Lm - 0.5f);
    if (fabsf(SL) < 1e-6f) SL = 1e-6f;                 /* documented SL guard */
    float SC = 1.0f + c.distSc * Cm;
    if (fabsf(SC) < 1e-6f) SC = 1e-6f;
    const float E0b = dL2/(SL*SL) + c.distWC * dab2/(SC*SC);
    const float E0 = hl_pow_pos_sol(E0b, c.distPower * 0.5f);
    const float E1 = E0 / (1.0f + c.distCompress * E0);
    return hl_pow_pos_sol(E1, c.distPostPower);
}

/* SoL delta-e kernel: static __global__ at file scope (outside any anonymous
   namespace); nm -g --defined-only exports ONLY the 7 FDIT_API symbols. */
static __global__ void fdit_helmlab_k_delta_e_sol(const float* __restrict__ A,
                                                  const float* __restrict__ B,
                                                  float* __restrict__ out,
                                                  int64_t npx, int lin) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        float r0 = A[o], r1 = A[o+1], r2 = A[o+2];
        float g0 = B[o], g1 = B[o+1], g2 = B[o+2];
        if (!isfinite(r0)) r0 = 0.0f; if (!isfinite(r1)) r1 = 0.0f; if (!isfinite(r2)) r2 = 0.0f;
        if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; if (!isfinite(g2)) g2 = 0.0f;
        /* ΔE(x,x) ≡ 0 exact identity (signed zero folded) — bit check. */
        if (hl_znorm_bits(r0) == hl_znorm_bits(g0)
            && hl_znorm_bits(r1) == hl_znorm_bits(g1)
            && hl_znorm_bits(r2) == hl_znorm_bits(g2)) {
            out[i] = 0.0f;
            continue;
        }
        if (!lin) {
            r0 = hl_srgb_dec_sol(r0); r1 = hl_srgb_dec_sol(r1); r2 = hl_srgb_dec_sol(r2);
            g0 = hl_srgb_dec_sol(g0); g1 = hl_srgb_dec_sol(g1); g2 = hl_srgb_dec_sol(g2);
            if (!isfinite(r0)) r0 = 0.0f; if (!isfinite(r1)) r1 = 0.0f; if (!isfinite(r2)) r2 = 0.0f;
            if (!isfinite(g0)) g0 = 0.0f; if (!isfinite(g1)) g1 = 0.0f; if (!isfinite(g2)) g2 = 0.0f;
        }
        float Xa, Ya, Za, Xb, Yb, Zb;
        hl_mul3_f(g_hl_dev_const.msrgb, r0, r1, r2, Xa, Ya, Za);
        hl_mul3_f(g_hl_dev_const.msrgb, g0, g1, g2, Xb, Yb, Zb);
        float La, Aa, Ba, Lb, Ab, Bb;
        hl_met_fwd_sol(Xa, Ya, Za, La, Aa, Ba);
        hl_met_fwd_sol(Xb, Yb, Zb, Lb, Ab, Bb);
        out[i] = hl_delta_e_sol(La, Aa, Ba, Lb, Ab, Bb);
    }
}

/* SoL grade kernel: NO __restrict__ on in/out so exact in-place d_in == d_out
   is 100% UB-free. hue_cr/hue_sr are precomputed host-side cosf/sinf of the
   rotation angle (eliminating 26M per-pixel cosf+sinf calls). */
static __global__ void fdit_helmlab_k_grade_sol(const float* in,
                                                float* out,
                                                const float* __restrict__ skin,
                                                int64_t npx,
                                                FditHelmlabGradeConfig cfg,
                                                float hue_cr, float hue_sr) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        const float raw0 = in[o], raw1 = in[o+1], raw2 = in[o+2];
        float eff = cfg.strength;
        if (skin != nullptr) {
            float s = skin[i];
            s = s < 0.0f ? 0.0f : (s > 1.0f ? 1.0f : s);
            eff *= (1.0f - s);
        }
        if (!(eff > 0.0f)) {                    /* exact 0-ULP bitwise copy path */
            out[o] = raw0; out[o+1] = raw1; out[o+2] = raw2;
            continue;
        }
        float r0 = raw0, r1 = raw1, r2 = raw2;
        if (!isfinite(r0)) r0 = 0.0f; if (!isfinite(r1)) r1 = 0.0f; if (!isfinite(r2)) r2 = 0.0f;
        if (cfg.input_is_linear == 0) {
            r0 = hl_srgb_dec_sol(r0); r1 = hl_srgb_dec_sol(r1); r2 = hl_srgb_dec_sol(r2);
            if (!isfinite(r0)) r0 = 0.0f; if (!isfinite(r1)) r1 = 0.0f; if (!isfinite(r2)) r2 = 0.0f;
        }
        float X, Y, Z;
        hl_mul3_f(g_hl_dev_const.msrgb, r0, r1, r2, X, Y, Z);
        float L, a, b;
        hl_gen_fwd_sol(X, Y, Z, L, a, b);
        /* Grade: shadow lift -> contrast/lightness shift -> highlight knee -> hue/chroma */
        float cl = hl_clipf(L, 0.0f, 1.0f);
        float om = 1.0f - cl;
        float L1v = L + cfg.shadow_lift * (om * om);
        float L2v = 0.5f + (L1v - 0.5f) * cfg.contrast + cfg.lightness_shift;
        if (cfg.highlight_roll > 0.0f && L2v > 0.75f) {
            const float t = (L2v - 0.75f) / 0.25f;
            L2v = 0.75f + 0.25f * (t / (1.0f + cfg.highlight_roll * t));
        }
        if (!(a == 0.0f && b == 0.0f)) {         /* grey axis stays strictly neutral */
            const float na = a*hue_cr - b*hue_sr, nb = a*hue_sr + b*hue_cr;
            a = na * cfg.chroma_scale; b = nb * cfg.chroma_scale;
        }
        float Xo, Yo, Zo;
        hl_gen_inv_sol(L2v, a, b, Xo, Yo, Zo);
        float lr0, lr1, lr2;
        hl_mul3_f(g_hl_dev_const.msrgbInv, Xo, Yo, Zo, lr0, lr1, lr2);
        lr0 = hl_clipf(lr0, 0.0f, 1.0f); lr1 = hl_clipf(lr1, 0.0f, 1.0f); lr2 = hl_clipf(lr2, 0.0f, 1.0f);
        if (cfg.input_is_linear == 0) {
            lr0 = hl_srgb_enc_sol(lr0); lr1 = hl_srgb_enc_sol(lr1); lr2 = hl_srgb_enc_sol(lr2);
        }
        const float w = eff < 1.0f ? eff : 1.0f;
        if (w >= 1.0f) {                   /* full strength: bypass raw blend so Inf/NaN
                                              cannot poison the output via *(1-w) = *0 */
            out[o] = lr0; out[o+1] = lr1; out[o+2] = lr2;
        } else {                           /* sanitize raw for 0 < w < 1 blends */
            float s0 = raw0, s1 = raw1, s2 = raw2;
            if (!isfinite(s0)) s0 = 0.0f; if (!isfinite(s1)) s1 = 0.0f; if (!isfinite(s2)) s2 = 0.0f;
            out[o]   = s0 * (1.0f - w) + lr0 * w;
            out[o+1] = s1 * (1.0f - w) + lr1 * w;
            out[o+2] = s2 * (1.0f - w) + lr2 * w;
        }
    }
}

static inline bool hl_legacy_enabled() {
    const char* e = getenv("FDIT_HELMLAB_LEGACY");   /* read on EVERY call, never cached */
    return e != nullptr && strcmp(e, "1") == 0;
}

static inline bool hl_ptr_aligned4(const void* p) {
    return ((uintptr_t)p & (uintptr_t)3u) == 0u;
}

static inline int64_t hl_launch_grid(int64_t npx) {
    int64_t g = (npx + 255) / 256;
    return g < 4096 ? g : 4096;                  /* grid <= 4096 per contract */
}

FDIT_API int32_t fdit_helmlab_delta_e_rgb_f32(const float* d_rgb_a_hwc, const float* d_rgb_b_hwc,
                                              float* d_out_de_hw, int32_t width, int32_t height,
                                              int32_t input_is_linear, cudaStream_t stream) {
    if (!d_rgb_a_hwc || !d_rgb_b_hwc || !d_out_de_hw) return -1;
    if (width <= 0 || height <= 0) return -2;
    if (input_is_linear != 0 && input_is_linear != 1) return -2;
    if (!hl_ptr_aligned4(d_rgb_a_hwc) || !hl_ptr_aligned4(d_rgb_b_hwc) || !hl_ptr_aligned4(d_out_de_hw)) return -2;
    const int64_t npx = (int64_t)width * (int64_t)height;
    const size_t rgb_bytes = (size_t)npx * 3 * sizeof(float);
    const size_t out_bytes = (size_t)npx * sizeof(float);
    /* const-const A==B aliasing allowed; any partial A/B overlap rejected. */
    if (d_rgb_a_hwc != d_rgb_b_hwc && hl_overlap(d_rgb_a_hwc, rgb_bytes, d_rgb_b_hwc, rgb_bytes)) return -2;
    if (hl_overlap(d_out_de_hw, out_bytes, d_rgb_a_hwc, rgb_bytes)) return -2;
    if (hl_overlap(d_out_de_hw, out_bytes, d_rgb_b_hwc, rgb_bytes)) return -2;
    if (hl_legacy_enabled()) {
        fdit_helmlab_k_delta_e<<<(unsigned)hl_launch_grid(npx), 256, 0, stream>>>(
            d_rgb_a_hwc, d_rgb_b_hwc, d_out_de_hw, npx, (int)input_is_linear);
    } else {
        fdit_helmlab_k_delta_e_sol<<<(unsigned)hl_launch_grid(npx), 256, 0, stream>>>(
            d_rgb_a_hwc, d_rgb_b_hwc, d_out_de_hw, npx, (int)input_is_linear);
    }
    return 0;
}

FDIT_API int32_t fdit_helmlab_gen_grade_rgb_f32(const float* d_in_rgb_hwc, float* d_out_rgb_hwc,
                                                int32_t width, int32_t height,
                                                const float* d_skin_protect_hw_opt,
                                                const FditHelmlabGradeConfig* cfg, cudaStream_t stream) {
    if (!d_in_rgb_hwc || !d_out_rgb_hwc || !cfg) return -1;
    if (width <= 0 || height <= 0) return -2;
    if (!hl_ptr_aligned4(d_in_rgb_hwc) || !hl_ptr_aligned4(d_out_rgb_hwc)) return -2;
    if (d_skin_protect_hw_opt && !hl_ptr_aligned4(d_skin_protect_hw_opt)) return -2;
    /* cfg validation: finite and inside documented ranges. */
    const float ls = cfg->lightness_shift, ct = cfg->contrast, cs = cfg->chroma_scale;
    const float hr = cfg->hue_rotate_deg, sl = cfg->shadow_lift, hroll = cfg->highlight_roll;
    const float st = cfg->strength;
    if (!isfinite(ls) || !isfinite(ct) || !isfinite(cs) || !isfinite(hr)
        || !isfinite(sl) || !isfinite(hroll) || !isfinite(st)) return -2;
    if (ls < -1.0f || ls > 1.0f || ct < 0.1f || ct > 4.0f || cs < 0.0f || cs > 4.0f
        || hr < -180.0f || hr > 180.0f || sl < -0.5f || sl > 0.5f
        || hroll < 0.0f || hroll > 1.0f || st < 0.0f || st > 1.0f) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;
    const int64_t npx = (int64_t)width * (int64_t)height;
    const size_t rgb_bytes = (size_t)npx * 3 * sizeof(float);
    const size_t skin_bytes = (size_t)npx * sizeof(float);
    /* exact in-place allowed; partial overlap rejected. */
    if (d_in_rgb_hwc != d_out_rgb_hwc
        && hl_overlap(d_in_rgb_hwc, rgb_bytes, d_out_rgb_hwc, rgb_bytes)) return -2;
    if (d_skin_protect_hw_opt) {
        if (hl_overlap(d_skin_protect_hw_opt, skin_bytes, d_in_rgb_hwc, rgb_bytes)) return -2;
        if (hl_overlap(d_skin_protect_hw_opt, skin_bytes, d_out_rgb_hwc, rgb_bytes)) return -2;
    }
    if (!hl_legacy_enabled() && st == 0.0f) {
        /* Neutral fast path: strength == 0 is an exact 0-ULP bitwise copy of the
           input (identical to the kernel's eff <= 0 passthrough for every input,
           including NaN/Inf raw pixels). Exact in-place d_out == d_in needs no
           copy at all (the output already IS the input bits). */
        if (d_out_rgb_hwc != d_in_rgb_hwc) {
            cudaMemcpyAsync(d_out_rgb_hwc, d_in_rgb_hwc, rgb_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        return 0;
    }
    if (hl_legacy_enabled()) {
        fdit_helmlab_k_grade<<<(unsigned)hl_launch_grid(npx), 256, 0, stream>>>(
            d_in_rgb_hwc, d_out_rgb_hwc, d_skin_protect_hw_opt, npx, *cfg);
    } else {
        /* Precompute hue rotation sincos ONCE per launch (host FP32 cosf/sinf of the
           exact same expression the legacy kernel evaluates per pixel). */
        const float ang = cfg->hue_rotate_deg * ((float)(M_PI) / 180.0f);
        const float hue_cr = cosf(ang), hue_sr = sinf(ang);
        fdit_helmlab_k_grade_sol<<<(unsigned)hl_launch_grid(npx), 256, 0, stream>>>(
            d_in_rgb_hwc, d_out_rgb_hwc, d_skin_protect_hw_opt, npx, *cfg, hue_cr, hue_sr);
    }
    return 0;
}
