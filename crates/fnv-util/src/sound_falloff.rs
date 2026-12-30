//! Physical outdoor sound attenuation model (ISO 9613-1 & ISO 9613-2).
//!
//! Shared between `fnv-game` (code-mod / session override storage), `fnv-combat`
//! (`fx::Sound`), and `nvf-play` (`sfx::distance_gain`).

/// Bethesda Gamebryo / Creation Engine unit scale: 128 game units = 6 ft = 1.8288 m
/// (`geckwiki.com/index.php/Units`).
pub const DEFAULT_UNITS_PER_METER: f32 = 128.0 / 1.8288;

/// Standard 1/1-octave band center frequencies (Hz) used by ISO 9613-2.
pub const OCTAVE_BANDS_HZ: [f32; 8] = [63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];

/// Fraction of `[ref_distance, max_distance]` over which a smooth raised-cosine
/// taper fades gain to zero at `max_distance` so distant cutoffs do not click.
pub const DEFAULT_TAIL_FADE_FRACTION: f32 = 0.10;

/// Safety cap on acoustic propagation delay (seconds) so bad coordinates never wedge
/// queued sounds indefinitely (~2.0 km at 344 m/s).
pub const MAX_PROPAGATION_DELAY_SECS: f32 = 6.0;

/// Atmospheric absorption loss (dB) that defines the derived low-pass corner frequency.
const LOWPASS_CORNER_DB: f32 = 3.0;
/// Minimum active cutoff frequency (Hz), matching `nvf_play::sfx::MIN_LOWPASS_HZ`.
const MIN_LOWPASS_HZ: f32 = 100.0;
/// Maximum active cutoff frequency (Hz), matching `nvf_play::sfx::MAX_LOWPASS_HZ`.
const MAX_LOWPASS_HZ: f32 = 20_000.0;
/// Above this corner frequency a 1-pole low-pass is effectively transparent, so bypass it.
const BYPASS_LOWPASS_HZ: f32 = 18_000.0;
/// Minimum high-frequency atmospheric attenuation (dB) worth running the biquad cascade.
const BYPASS_AIR_LOSS_DB: f32 = 0.05;
/// Maximum attenuation (dB) baked into the cepstral target before Steiglitz-McBride fitting.
const MAX_AIR_TARGET_DB: f64 = 65.0;
/// Maximum pole radius permitted after unwarping (guarantees stability and bounded decay).
const MAX_POLE_RADIUS: f64 = 0.995;
/// Maximum zero radius permitted after unwarping (keeps cascade minimum-phase).
const MAX_ZERO_RADIUS: f64 = 0.9999;
/// Classical viscosity + thermal conduction absorption factor in ISO 9613-1 (`dB / m / Hz^2`).
/// `8.686 * 1.84e-11 ≈ 1.5982e-10` at reference temperature/pressure.
const ISO_CLASSICAL_DB_PER_M_HZ2: f64 = 8.686 * 1.84e-11;
/// Number of frequency-domain points used by the Bark-warped real-cepstrum fitter.
const FIT_FFT_N: usize = 64;
/// Order of the fitted IIR filter (`3` cascaded second-order sections).
const FIT_ORDER: usize = 6;
/// Number of Steiglitz-McBride iterations.
const SM_ITERS: usize = 3;

/// Normalized second-order IIR section (Transposed Direct Form II, `a0 = 1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiquadCoeffs {
    pub b: [f32; 3],
    pub a: [f32; 2],
}

impl BiquadCoeffs {
    /// Unity pass-through section.
    pub const IDENTITY: Self = Self {
        b: [1.0, 0.0, 0.0],
        a: [0.0, 0.0],
    };

    /// Jury stability check with finite-value guard.
    pub fn is_stable(&self) -> bool {
        self.b.iter().all(|v| v.is_finite())
            && self.a.iter().all(|v| v.is_finite())
            && self.a[1].abs() < 1.0
            && self.a[0].abs() < 1.0 + self.a[1]
    }
}

/// Generic 3-biquad spectral filter cascade (`15` coefficients, zero-alloc on audio thread).
///
/// Used today for ISO 9613-1 atmospheric absorption; kept intentionally generic so material
/// absorption, occlusion, or directional reflection taps can reuse the same audio-thread slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterCascadeCoeffs {
    pub sections: [BiquadCoeffs; 3],
}

impl FilterCascadeCoeffs {
    /// True when all 3 sections are finite and Jury-stable.
    pub fn is_stable(&self) -> bool {
        self.sections.iter().all(BiquadCoeffs::is_stable)
    }

    /// Pack the 15 `f32` coefficients as `[s0.b0, s0.b1, s0.b2, s0.a1, s0.a2, s1..., s2...]`.
    pub fn to_array(&self) -> [f32; 15] {
        let mut out = [0.0f32; 15];
        for (i, s) in self.sections.iter().enumerate() {
            let base = i * 5;
            out[base] = s.b[0];
            out[base + 1] = s.b[1];
            out[base + 2] = s.b[2];
            out[base + 3] = s.a[0];
            out[base + 4] = s.a[1];
        }
        out
    }

    /// Unpack from `[s0.b0, s0.b1, s0.b2, s0.a1, s0.a2, s1..., s2...]`.
    pub fn from_array(v: [f32; 15]) -> Self {
        let mut sections = [BiquadCoeffs::IDENTITY; 3];
        for (i, s) in sections.iter_mut().enumerate() {
            let base = i * 5;
            s.b = [v[base], v[base + 1], v[base + 2]];
            s.a = [v[base + 3], v[base + 4]];
        }
        Self { sections }
    }

    /// Evaluate the cascade magnitude response (dB) at `freq_hz` for `sample_rate_hz`.
    pub fn magnitude_db(&self, freq_hz: f32, sample_rate_hz: f32) -> f32 {
        let fs = sample_rate_hz.max(1.0) as f64;
        let w = std::f64::consts::TAU * (freq_hz.max(0.0) as f64) / fs;
        let e1 = C64::from_polar(1.0, -w);
        let e2 = e1.mul(e1);
        let mut mag2 = 1.0f64;
        for s in &self.sections {
            let num = C64::new(s.b[0] as f64, 0.0)
                .add(e1.scale(s.b[1] as f64))
                .add(e2.scale(s.b[2] as f64));
            let den = C64::new(1.0, 0.0)
                .add(e1.scale(s.a[0] as f64))
                .add(e2.scale(s.a[1] as f64));
            mag2 *= num.norm_sq() / den.norm_sq().max(1e-30);
        }
        (10.0 * mag2.max(1e-30).log10()) as f32
    }
}

#[derive(Clone, Copy, Debug)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
    const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn from_polar(r: f64, theta: f64) -> Self {
        let (sin, cos) = theta.sin_cos();
        Self { re: r * cos, im: r * sin }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self { re: self.re - o.re, im: self.im - o.im }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        if d <= 1e-30 {
            Self::ZERO
        } else {
            Self {
                re: (self.re * o.re + self.im * o.im) / d,
                im: (self.im * o.re - self.re * o.im) / d,
            }
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self { re: self.re * s, im: self.im * s }
    }

    #[inline]
    fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    fn exp(self) -> Self {
        Self::from_polar(self.re.exp(), self.im)
    }
}

/// Stack-only radix-2 Cooley-Tukey FFT (`N = 64`).
fn fft64(buf: &mut [C64; FIT_FFT_N], invert: bool) {
    let mut j = 0usize;
    for i in 1..FIT_FFT_N {
        let mut bit = FIT_FFT_N >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if invert { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= FIT_FFT_N {
        let ang = sign * std::f64::consts::TAU / (len as f64);
        let wlen = C64::from_polar(1.0, ang);
        let half = len >> 1;
        let mut i = 0usize;
        while i < FIT_FFT_N {
            let mut w = C64::ONE;
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half].mul(w);
                buf[i + k] = u.add(v);
                buf[i + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            i += len;
        }
        len <<= 1;
    }
    if invert {
        let inv = 1.0 / (FIT_FFT_N as f64);
        for v in buf.iter_mut() {
            *v = v.scale(inv);
        }
    }
}

/// Solve `n x n` linear system (`n <= 13`) via Gaussian elimination with partial pivoting.
fn solve_linear_13(mut a: [[f64; 13]; 13], mut b: [f64; 13], n: usize) -> Option<[f64; 13]> {
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..n {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best <= 1e-18 || !best.is_finite() {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for c in (col + 1)..n {
                a[row][c] -= factor * a[col][c];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; 13];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for c in (i + 1)..n {
            sum -= a[i][c] * x[c];
        }
        let v = sum / a[i][i];
        if !v.is_finite() {
            return None;
        }
        x[i] = v;
    }
    Some(x)
}

/// Apply causal IIR `1 / A(z^-1)` (`a[0] = 1.0`, length `FIT_ORDER + 1`) to a signal of length `L`.
fn filter_all_pole(x: &[f64; 32], a: &[f64; FIT_ORDER + 1], out: &mut [f64; 32]) {
    for n in 0..32 {
        let mut y = x[n];
        for k in 1..=FIT_ORDER {
            if n >= k {
                y -= a[k] * out[n - k];
            }
        }
        out[n] = y;
    }
}

/// Find the 6 roots of monic polynomial `p[0]*z^6 + p[1]*z^5 + ... + p[6]` via Durand-Kerner.
fn poly_roots_6(coeffs: &[f64; FIT_ORDER + 1]) -> Option<[C64; FIT_ORDER]> {
    let lead = coeffs[0];
    if !lead.is_finite() || lead.abs() <= 1e-18 {
        return None;
    }
    let mut p = [0.0f64; FIT_ORDER + 1];
    for i in 0..=FIT_ORDER {
        let v = coeffs[i] / lead;
        if !v.is_finite() {
            return None;
        }
        p[i] = v;
    }
    // Cauchy bound gives a safe initial ring radius.
    let mut radius = 1.0f64;
    for &c in &p[1..] {
        radius = radius.max(c.abs());
    }
    radius = (1.0 + radius).min(4.0);
    let mut roots = [C64::ZERO; FIT_ORDER];
    for (k, r) in roots.iter_mut().enumerate() {
        let ang = 0.37 + std::f64::consts::TAU * (k as f64) / (FIT_ORDER as f64);
        *r = C64::from_polar(radius * 0.65, ang);
    }
    for _iter in 0..80 {
        let mut max_step = 0.0f64;
        for i in 0..FIT_ORDER {
            let ri = roots[i];
            // Horner evaluation
            let mut val = C64::new(p[0], 0.0);
            for &c in &p[1..] {
                val = val.mul(ri).add(C64::new(c, 0.0));
            }
            let mut denom = C64::ONE;
            for j in 0..FIT_ORDER {
                if i != j {
                    denom = denom.mul(ri.sub(roots[j]));
                }
            }
            if denom.norm_sq() <= 1e-30 {
                continue;
            }
            let delta = val.div(denom);
            roots[i] = ri.sub(delta);
            max_step = max_step.max(delta.norm());
        }
        if !roots.iter().all(|r| r.re.is_finite() && r.im.is_finite()) {
            return None;
        }
        if max_step < 1e-11 {
            break;
        }
    }
    Some(roots)
}

/// Unwarp roots from the Bark-warped plane back to the physical z-plane and reflect any
/// root outside `max_radius` inside via all-pass reflection (`max_radius^2 / conj(r)`).
fn unwarp_and_reflect_roots(roots_w: &[C64; FIT_ORDER], lambda: f64, max_radius: f64) -> Option<[C64; FIT_ORDER]> {
    let mut out = [C64::ZERO; FIT_ORDER];
    for (dst, &rw) in out.iter_mut().zip(roots_w.iter()) {
        let denom = C64::new(1.0 + lambda * rw.re, lambda * rw.im);
        if denom.norm_sq() <= 1e-18 {
            return None;
        }
        let mut r = C64::new(rw.re + lambda, rw.im).div(denom);
        if r.im.abs() < 1e-7 {
            r.im = 0.0;
        }
        let mag = r.norm();
        if !mag.is_finite() {
            return None;
        }
        if mag > max_radius {
            let scale = (max_radius * max_radius) / (mag * mag);
            r = r.conj().scale(scale);
        }
        *dst = r;
    }
    Some(out)
}

/// Group 6 roots (conjugate pairs + remaining reals) into 3 monic quadratics `[1.0, c1, c2]`,
/// sorted by `c1` ascending (highest corner frequency first) so poles and zeros pair smoothly.
fn group_roots_into_quadratics(roots: &[C64; FIT_ORDER]) -> [[f64; 3]; 3] {
    let mut used = [false; FIT_ORDER];
    let mut quads = [[1.0f64, 0.0, 0.0]; 3];
    let mut qi = 0usize;
    let mut reals = [0.0f64; FIT_ORDER];
    let mut n_real = 0usize;

    // Pair complex conjugates first.
    for i in 0..FIT_ORDER {
        if used[i] {
            continue;
        }
        if roots[i].im.abs() <= 1e-6 {
            reals[n_real] = roots[i].re;
            n_real += 1;
            used[i] = true;
            continue;
        }
        let mut best_j = None;
        let mut best_err = f64::INFINITY;
        for j in (i + 1)..FIT_ORDER {
            if used[j] || roots[j].im.abs() <= 1e-6 {
                continue;
            }
            let err = roots[j].sub(roots[i].conj()).norm();
            if err < best_err {
                best_err = err;
                best_j = Some(j);
            }
        }
        if let Some(j) = best_j {
            used[i] = true;
            used[j] = true;
            let r1 = roots[i];
            let r2 = roots[j];
            if qi < 3 {
                quads[qi] = [1.0, -(r1.re + r2.re), r1.re * r2.re - r1.im * r2.im];
                qi += 1;
            }
        } else {
            reals[n_real] = roots[i].re;
            n_real += 1;
            used[i] = true;
        }
    }

    // Sort remaining reals and pair adjacent ones for balanced dynamic range.
    let real_slice = &mut reals[..n_real];
    real_slice.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut ri = 0usize;
    while ri + 1 < n_real && qi < 3 {
        let r1 = real_slice[ri];
        let r2 = real_slice[ri + 1];
        quads[qi] = [1.0, -(r1 + r2), r1 * r2];
        qi += 1;
        ri += 2;
    }
    if ri < n_real && qi < 3 {
        quads[qi] = [1.0, -real_slice[ri], 0.0];
    }

    // Sort ascending by c1 (higher corner frequency -> lower c1 for real/low-Q sections).
    quads.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal));
    quads
}

/// Parameters for a per-sound physical outdoor attenuation curve.
///
/// Gain relative to `distance <= ref_distance`:
/// - Spherical (or generalized) divergence: `(r0 / r)^spread_exponent`
/// - Multi-band ISO 9613-1 atmospheric absorption across [`OCTAVE_BANDS_HZ`]:
///   `sqrt(sum_k w_k * 10^(-2 * alpha_k * (r - r0) / 20))`
/// - Optional excess ground attenuation in dB per decade of `r / r0`:
///   `10^(-ground_db_per_decade * log10(r / r0) / 20)`
/// - Smooth raised-cosine fade to zero over the final `tail_fade_fraction` of
///   `[ref_distance, max_distance]` (when `max_distance > ref_distance`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicalFalloff {
    /// Full-volume reference radius `r0` in game units (`> 0`).
    pub ref_distance: f32,
    /// Audible cutoff radius in game units. When `<= ref_distance`, no cutoff is applied.
    pub max_distance: f32,
    /// Game units per meter (default [`DEFAULT_UNITS_PER_METER`]).
    pub units_per_meter: f32,
    /// Pressure spreading exponent (`1.0` = exact inverse-distance law, -6.02 dB / doubling).
    pub spread_exponent: f32,
    /// Normalized octave-band energy weights (`sum == 1.0`, non-negative).
    pub band_weights: [f32; 8],
    /// Pure-tone atmospheric absorption coefficients (dB/m) for [`OCTAVE_BANDS_HZ`].
    pub band_alpha_db_per_m: [f32; 8],
    /// Optional excess ground attenuation (dB per decade of distance ratio `r / r0`).
    pub ground_db_per_decade: f32,
    /// Optional exact static attenuation override in positive dB (avoids integer truncation).
    pub static_attenuation_db: Option<f32>,
    /// Raised-cosine end fade fraction of `[ref_distance, max_distance]` (`0.0..=0.5`).
    pub tail_fade_fraction: f32,
    /// Speed of sound in air (m/s) for acoustic propagation delay (`0.0` = disabled).
    pub speed_of_sound_m_s: f32,
    /// When `true`, `sync_script_sounds` leaves the authored `SOUN` `max_distance`
    /// untouched (preserving weapon `shoot_3d` -> `shoot_dist` handoff radii).
    pub preserve_max_distance: bool,
}

impl Default for PhysicalFalloff {
    fn default() -> Self {
        Self {
            ref_distance: 2.0 * DEFAULT_UNITS_PER_METER,
            max_distance: 200.0 * DEFAULT_UNITS_PER_METER,
            units_per_meter: DEFAULT_UNITS_PER_METER,
            spread_exponent: 1.0,
            band_weights: [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            band_alpha_db_per_m: [0.0; 8],
            ground_db_per_decade: 0.0,
            static_attenuation_db: None,
            tail_fade_fraction: DEFAULT_TAIL_FADE_FRACTION,
            speed_of_sound_m_s: 0.0,
            preserve_max_distance: false,
        }
    }
}

impl PhysicalFalloff {
    /// Normalize non-negative band weights to sum to `1.0`. Falls back to 1 kHz unit weight
    /// if all entries are zero or non-finite.
    pub fn normalize_weights(raw: [f32; 8]) -> [f32; 8] {
        let mut clean = [0.0f32; 8];
        let mut sum = 0.0f32;
        for (i, &w) in raw.iter().enumerate() {
            if w.is_finite() && w > 0.0 {
                clean[i] = w;
                sum += w;
            }
        }
        if sum <= 0.0 {
            return [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        }
        for w in &mut clean {
            *w /= sum;
        }
        clean
    }

    /// Evaluate linear pressure gain in `[0.0, 1.0]` at `distance_units` from the listener,
    /// including broadband ISO 9613-1 atmospheric absorption across [`OCTAVE_BANDS_HZ`].
    pub fn gain(&self, distance_units: f32) -> f32 {
        self.gain_inner(distance_units, true)
    }

    /// Evaluate linear pressure gain in `[0.0, 1.0]` excluding atmospheric absorption
    /// (`spread * ground * tail`). Use when the voice already applies per-frequency air
    /// absorption via [`Self::air_absorption_filter`] so air loss is not double-counted.
    pub fn gain_without_atm(&self, distance_units: f32) -> f32 {
        self.gain_inner(distance_units, false)
    }

    fn gain_inner(&self, distance_units: f32, include_atm: bool) -> f32 {
        if !distance_units.is_finite() {
            return 0.0;
        }
        let r0_u = self.ref_distance.max(1.0);
        if self.preserve_max_distance && self.max_distance > 0.0 && distance_units >= self.max_distance {
            return 0.0;
        }
        if distance_units <= r0_u {
            return 1.0;
        }
        let has_cutoff = self.max_distance.is_finite() && self.max_distance > r0_u;
        if has_cutoff && distance_units >= self.max_distance {
            return 0.0;
        }

        let upm = if self.units_per_meter.is_finite() && self.units_per_meter > 0.0 {
            self.units_per_meter
        } else {
            DEFAULT_UNITS_PER_METER
        };
        let r0_m = r0_u / upm;
        let r_m = distance_units / upm;
        let dr_m = (r_m - r0_m).max(0.0);
        let ratio = r_m / r0_m;

        // Geometric spreading: (r0 / r)^spread_exponent
        let exp = if self.spread_exponent.is_finite() && self.spread_exponent >= 0.0 {
            self.spread_exponent
        } else {
            1.0
        };
        let spread = ratio.powf(-exp);

        // Multi-band ISO 9613-1 atmospheric absorption (energy-integrated across 8 octave bands)
        let atm = if include_atm {
            let mut energy = 0.0f64;
            let mut weight_sum = 0.0f64;
            for i in 0..8 {
                let w = self.band_weights[i];
                if !w.is_finite() || w <= 0.0 {
                    continue;
                }
                let a = if self.band_alpha_db_per_m[i].is_finite() && self.band_alpha_db_per_m[i] > 0.0 {
                    self.band_alpha_db_per_m[i]
                } else {
                    0.0
                };
                let db_loss = (a * dr_m) as f64;
                // Energy decays as 10^(-db_loss / 10)
                let band_energy = 10.0f64.powf(-db_loss / 10.0);
                energy += (w as f64) * band_energy;
                weight_sum += w as f64;
            }
            if weight_sum > 0.0 {
                (energy / weight_sum).sqrt() as f32
            } else {
                1.0
            }
        } else {
            1.0
        };

        // Optional excess ground attenuation in dB/decade
        let ground = if self.ground_db_per_decade.is_finite() && self.ground_db_per_decade > 0.0 {
            let db_gr = self.ground_db_per_decade * ratio.log10().max(0.0);
            10.0f32.powf(-db_gr / 20.0)
        } else {
            1.0
        };

        // Smooth raised-cosine fade to zero over the tail of [r0, max_distance]
        let tail = if has_cutoff && self.tail_fade_fraction.is_finite() && self.tail_fade_fraction > 0.0 {
            let frac = self.tail_fade_fraction.clamp(0.0, 0.5);
            let span = self.max_distance - r0_u;
            let fade_start = self.max_distance - span * frac;
            if distance_units > fade_start && self.max_distance > fade_start {
                let u = ((distance_units - fade_start) / (self.max_distance - fade_start)).clamp(0.0, 1.0);
                0.5 * (1.0 + (std::f32::consts::PI * u).cos())
            } else {
                1.0
            }
        } else {
            1.0
        };

        (spread * atm * ground * tail).clamp(0.0, 1.0)
    }

    /// Continuous atmospheric absorption coefficient (dB/m) reconstructed from the 8 stored
    /// octave bands (`63 Hz..8 kHz`):
    /// - `f <= 63 Hz`: quadratic taper `alpha_0 * (f / 63)^2`.
    /// - `63..=8000 Hz`: log-frequency / log-alpha interpolation (linear fallback at zeros).
    /// - `f > 8000 Hz`: classical `f^2` floor plus a closed-form 3-point O2 relaxation
    ///   Lorentzian fitted to `(2, 4, 8 kHz)`, falling back to power-law scaling if ill-conditioned.
    pub fn alpha_at_hz(&self, freq_hz: f32) -> f32 {
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return 0.0;
        }
        let clean = |v: f32| if v.is_finite() && v > 0.0 { v as f64 } else { 0.0 };
        let f = freq_hz as f64;
        if f <= OCTAVE_BANDS_HZ[0] as f64 {
            let ratio = f / (OCTAVE_BANDS_HZ[0] as f64);
            return (clean(self.band_alpha_db_per_m[0]) * ratio * ratio) as f32;
        }
        for i in 1..8 {
            let f_hi = OCTAVE_BANDS_HZ[i] as f64;
            if f <= f_hi {
                let f_lo = OCTAVE_BANDS_HZ[i - 1] as f64;
                let a_lo = clean(self.band_alpha_db_per_m[i - 1]);
                let a_hi = clean(self.band_alpha_db_per_m[i]);
                let t = (f / f_lo).ln() / (f_hi / f_lo).ln();
                let a = if a_lo > 0.0 && a_hi > 0.0 {
                    (a_lo.ln() + t * (a_hi.ln() - a_lo.ln())).exp()
                } else {
                    a_lo + t * (a_hi - a_lo)
                };
                return a.max(0.0) as f32;
            }
        }
        // Extrapolate above 8 kHz using classical f^2 + 3-point O2 relaxation Lorentzian.
        let a2 = clean(self.band_alpha_db_per_m[5]);
        let a4 = clean(self.band_alpha_db_per_m[6]);
        let a8 = clean(self.band_alpha_db_per_m[7]);
        let r2 = a2 - ISO_CLASSICAL_DB_PER_M_HZ2 * 2000.0 * 2000.0;
        let r4 = a4 - ISO_CLASSICAL_DB_PER_M_HZ2 * 4000.0 * 4000.0;
        let r8 = a8 - ISO_CLASSICAL_DB_PER_M_HZ2 * 8000.0 * 8000.0;
        let d1 = r4 - r2;
        let d2 = r8 - r4;
        if d1 > 0.0 && d2 > 0.0 {
            let ratio = d2 / d1;
            if ratio > 0.30 && ratio < 3.95 {
                let u = (4.0 * ratio - 1.0) / (4.0 - ratio);
                if u > 0.0 {
                    let b = d1 * (u + 0.25) * (u + 1.0) / (0.75 * u);
                    let c = r4 - b / (u + 1.0);
                    let x = (f / 4000.0) * (f / 4000.0);
                    let relax = c + b * x / (u + x);
                    let total = relax + ISO_CLASSICAL_DB_PER_M_HZ2 * f * f;
                    if total.is_finite() && total > 0.0 {
                        return total as f32;
                    }
                }
            }
        }
        // Power-law fallback.
        if a8 > 0.0 && a4 > 0.0 {
            let slope = ((a8 / a4).ln() / std::f64::consts::LN_2).clamp(0.2, 2.0);
            let total = a8 * (f / 8000.0).powf(slope);
            if total.is_finite() && total > 0.0 {
                return total as f32;
            }
        }
        a8.max(0.0) as f32
    }

    /// Fit a zero-alloc, zero-latency 3-biquad TDF-II filter cascade approximating the exact
    /// ISO 9613-1 atmospheric spectral absorption curve at `distance_units` and `sample_rate_hz`.
    ///
    /// Method: Bark-warped `N = 64` real-cepstrum minimum-phase IR -> order-6 Steiglitz-McBride
    /// (3 iterations) -> Durand-Kerner root unwarp with all-pass pole/zero reflection ->
    /// exact DC-gain `1.0` normalization (applied here inside the ISO producer, not in the
    /// generic audio-thread cascade) -> Jury stability gate.
    ///
    /// Returns `None` (bit-for-bit bypass) when disabled, non-finite, within `ref_distance`,
    /// or when max audible loss is below `0.05 dB`.
    pub fn air_absorption_filter(
        &self,
        distance_units: f32,
        sample_rate_hz: u32,
    ) -> Option<FilterCascadeCoeffs> {
        if !distance_units.is_finite() || sample_rate_hz < 1000 {
            return None;
        }
        let r0_u = self.ref_distance.max(1.0);
        if distance_units <= r0_u {
            return None;
        }
        let upm = if self.units_per_meter.is_finite() && self.units_per_meter > 0.0 {
            self.units_per_meter
        } else {
            DEFAULT_UNITS_PER_METER
        };
        let dr_m = ((distance_units - r0_u) / upm) as f64;
        if dr_m <= 0.0 || !dr_m.is_finite() {
            return None;
        }
        if !self.band_alpha_db_per_m.iter().any(|&a| a.is_finite() && a > 0.0) {
            return None;
        }
        let fs = sample_rate_hz as f64;
        let check_hz = 16_000.0_f64.min(0.45 * fs) as f32;
        if (self.alpha_at_hz(check_hz) as f64) * dr_m < BYPASS_AIR_LOSS_DB as f64 {
            return None;
        }

        // Bark-scale warping parameter adapted to sample rate (Smith & Abel 1999).
        let fs_khz = fs * 0.001;
        let lambda = (1.0674 * ((2.0 / std::f64::consts::PI) * (0.06583 * fs_khz).atan()).sqrt()
            - 0.1916)
            .clamp(0.35, 0.85);

        // 1. Evaluate warped log-magnitude spectrum and compute minimum-phase IR via real cepstrum.
        let mut cep = [C64::ZERO; FIT_FFT_N];
        let ln10_20 = std::f64::consts::LN_10 / 20.0;
        for k in 0..=(FIT_FFT_N / 2) {
            let ww = std::f64::consts::TAU * (k as f64) / (FIT_FFT_N as f64);
            let z_w_inv = C64::from_polar(1.0, -ww);
            let z_inv = z_w_inv
                .add(C64::new(lambda, 0.0))
                .div(C64::ONE.add(z_w_inv.scale(lambda)));
            let w_phys = (-z_inv.im).atan2(z_inv.re).abs();
            let f_phys = w_phys * fs / std::f64::consts::TAU;
            let loss_db = ((self.alpha_at_hz(f_phys as f32) as f64) * dr_m).min(MAX_AIR_TARGET_DB);
            let log_mag = -loss_db * ln10_20;
            cep[k] = C64::new(log_mag, 0.0);
            if k > 0 && k < FIT_FFT_N / 2 {
                cep[FIT_FFT_N - k] = C64::new(log_mag, 0.0);
            }
        }
        fft64(&mut cep, true);
        // Causal minimum-phase liftering: double positive quefrencies, zero negative ones.
        for k in 1..(FIT_FFT_N / 2) {
            cep[k] = cep[k].scale(2.0);
            cep[FIT_FFT_N - k] = C64::ZERO;
        }
        fft64(&mut cep, false);
        for v in &mut cep {
            *v = v.exp();
        }
        fft64(&mut cep, true);
        let mut h = [0.0f64; 32];
        for n in 0..32 {
            h[n] = cep[n].re;
        }
        // Unit impulse input for system identification.
        let mut imp = [0.0f64; 32];
        imp[0] = 1.0;

        // 2. Order-6 Steiglitz-McBride iteration in the warped domain (stack-only 13x13 solve).
        let mut a_w = [0.0f64; FIT_ORDER + 1];
        a_w[0] = 1.0;
        let mut b_w = [0.0f64; FIT_ORDER + 1];
        b_w[0] = h[0];
        let mut h_f = [0.0f64; 32];
        let mut x_f = [0.0f64; 32];
        let n_unknown = 2 * FIT_ORDER + 1; // 6 a's + 7 b's = 13

        for _sm in 0..SM_ITERS {
            filter_all_pole(&h, &a_w, &mut h_f);
            filter_all_pole(&imp, &a_w, &mut x_f);
            let mut ata = [[0.0f64; 13]; 13];
            let mut aty = [0.0f64; 13];
            let mut row = [0.0f64; 13];
            for n in 0..32 {
                // Unknowns: [a1..a6, b0..b6]
                for k in 1..=FIT_ORDER {
                    row[k - 1] = if n >= k { -h_f[n - k] } else { 0.0 };
                }
                for k in 0..=FIT_ORDER {
                    row[FIT_ORDER + k] = if n >= k { x_f[n - k] } else { 0.0 };
                }
                let yn = h_f[n];
                for i in 0..n_unknown {
                    aty[i] += row[i] * yn;
                    for j in i..n_unknown {
                        ata[i][j] += row[i] * row[j];
                    }
                }
            }
            for i in 0..n_unknown {
                ata[i][i] += 1e-10;
                for j in 0..i {
                    ata[i][j] = ata[j][i];
                }
            }
            let sol = solve_linear_13(ata, aty, n_unknown)?;
            a_w[0] = 1.0;
            for k in 1..=FIT_ORDER {
                a_w[k] = sol[k - 1];
            }
            for k in 0..=FIT_ORDER {
                b_w[k] = sol[FIT_ORDER + k];
            }
        }

        // 3. Unwarp poles & zeros analytically to the physical z-plane and reflect inside stable circles.
        let p_roots_w = poly_roots_6(&a_w)?;
        let z_roots_w = poly_roots_6(&b_w)?;
        let p_roots = unwarp_and_reflect_roots(&p_roots_w, lambda, MAX_POLE_RADIUS)?;
        let z_roots = unwarp_and_reflect_roots(&z_roots_w, lambda, MAX_ZERO_RADIUS)?;

        let p_quads = group_roots_into_quadratics(&p_roots);
        let z_quads = group_roots_into_quadratics(&z_roots);

        let mut sections = [BiquadCoeffs::IDENTITY; 3];
        for i in 0..3 {
            let a1 = p_quads[i][1];
            let a2 = p_quads[i][2];
            let b0 = z_quads[i][0];
            let b1 = z_quads[i][1];
            let b2 = z_quads[i][2];
            let num_dc = b0 + b1 + b2;
            let den_dc = 1.0 + a1 + a2;
            if !num_dc.is_finite() || !den_dc.is_finite() || num_dc.abs() <= 1e-12 || den_dc.abs() <= 1e-12 {
                return None;
            }
            let g = den_dc / num_dc;
            sections[i] = BiquadCoeffs {
                b: [(b0 * g) as f32, (b1 * g) as f32, (b2 * g) as f32],
                a: [a1 as f32, a2 as f32],
            };
        }

        let cascade = FilterCascadeCoeffs { sections };
        cascade.is_stable().then_some(cascade)
    }

    /// Acoustic propagation delay in seconds at `distance_units` from the listener
    /// (`0.0` when disabled, non-finite, or within `ref_distance`).
    pub fn delay_secs(&self, distance_units: f32) -> f32 {
        if !distance_units.is_finite()
            || !self.speed_of_sound_m_s.is_finite()
            || self.speed_of_sound_m_s <= 0.0
        {
            return 0.0;
        }
        let r0_u = self.ref_distance.max(1.0);
        if distance_units <= r0_u {
            return 0.0;
        }
        let upm = if self.units_per_meter.is_finite() && self.units_per_meter > 0.0 {
            self.units_per_meter
        } else {
            DEFAULT_UNITS_PER_METER
        };
        let dr_m = (distance_units - r0_u) / upm;
        (dr_m / self.speed_of_sound_m_s).clamp(0.0, MAX_PROPAGATION_DELAY_SECS)
    }

    /// Physically derived ISO 9613-1 spectral roll-off corner frequency (Hz) at
    /// `distance_units` from the listener: the `-3 dB` frequency where pure-tone
    /// atmospheric absorption `alpha(f) * (r - r0)` reaches 3 dB, interpolated (or
    /// power-law extrapolated above 8 kHz) in log-frequency / log-loss space across
    /// [`OCTAVE_BANDS_HZ`].
    ///
    /// Returns `None` (bit-for-bit bypass) when disabled, non-finite, within
    /// `ref_distance`, when all absorption coefficients are zero, or when the derived
    /// cutoff is at or above 18 kHz.
    pub fn lowpass_hz(&self, distance_units: f32) -> Option<f32> {
        if !distance_units.is_finite() {
            return None;
        }
        let r0_u = self.ref_distance.max(1.0);
        if distance_units <= r0_u {
            return None;
        }
        let upm = if self.units_per_meter.is_finite() && self.units_per_meter > 0.0 {
            self.units_per_meter
        } else {
            DEFAULT_UNITS_PER_METER
        };
        let dr_m = (distance_units - r0_u) / upm;
        if dr_m <= 0.0 {
            return None;
        }

        let mut loss = [0.0f32; 8];
        let mut any_pos = false;
        for i in 0..8 {
            let a = self.band_alpha_db_per_m[i];
            if a.is_finite() && a > 0.0 {
                loss[i] = a * dr_m;
                any_pos = true;
            }
        }
        if !any_pos {
            return None;
        }

        let fc = if loss[0] >= LOWPASS_CORNER_DB {
            // Below 63 Hz: extrapolate gently using sqrt scaling and clamp to MIN_LOWPASS_HZ.
            OCTAVE_BANDS_HZ[0] * (LOWPASS_CORNER_DB / loss[0]).sqrt()
        } else if let Some(i) = (1..8).find(|&i| loss[i] >= LOWPASS_CORNER_DB) {
            let lo_l = loss[i - 1];
            let hi_l = loss[i];
            let t = if lo_l > 0.0 && hi_l > lo_l {
                (LOWPASS_CORNER_DB.ln() - lo_l.ln()) / (hi_l.ln() - lo_l.ln())
            } else {
                (LOWPASS_CORNER_DB - lo_l) / (hi_l - lo_l).max(1e-9)
            };
            OCTAVE_BANDS_HZ[i - 1]
                * (OCTAVE_BANDS_HZ[i] / OCTAVE_BANDS_HZ[i - 1]).powf(t.clamp(0.0, 1.0))
        } else if loss[7] > 0.0 && loss[6] > 0.0 && loss[7] > loss[6] {
            // Smooth power-law extrapolation above 8 kHz so close-range filtering fades in
            // naturally rather than snapping straight to 8 kHz.
            let slope = ((loss[7] / loss[6]).ln() / (OCTAVE_BANDS_HZ[7] / OCTAVE_BANDS_HZ[6]).ln())
                .clamp(1.0, 2.0);
            OCTAVE_BANDS_HZ[7] * (LOWPASS_CORNER_DB / loss[7]).powf(1.0 / slope)
        } else {
            return None;
        };

        if !fc.is_finite() || fc >= BYPASS_LOWPASS_HZ {
            None
        } else {
            Some(fc.clamp(MIN_LOWPASS_HZ, MAX_LOWPASS_HZ))
        }
    }
}

/// Classify a `SOUN` editor ID into a modlist-agnostic acoustic class for gunshots and
/// explosions. Works across vanilla FNV, DLCs, TTW, JSRS Sound Mod, and MNTL EWSP.
pub fn classify_sound_edid(edid: &str, is_2d: bool, is_loop: bool) -> Option<&'static str> {
    if is_2d || is_loop {
        return None;
    }
    let e = edid.to_ascii_lowercase();
    // Skip UI, footsteps, mechanics, loops, dry fires, reloads, and 2D-named records.
    if e.starts_with("ui")
        || e.starts_with("fst")
        || e.starts_with("amb")
        || e.contains("2d")
        || e.contains("lpm")
        || e.contains("loop")
        || e.contains("dryfire")
        || e.contains("reload")
        || e.contains("equip")
        || e.contains("cache")
        || e.contains("incoming")
        || e.contains("noammo")
        || e.contains("jam")
        || e.contains("click")
        || e.contains("idle")
        || e.contains("block")
        || e.contains("holster")
    {
        return None;
    }

    // Explosions
    if e.contains("explosion") {
        return Some(if e.contains("nuke") {
            "explosion_nuke"
        } else if e.contains("artillery") || e.contains("helios") || e.contains("thermite") {
            "explosion_artillery"
        } else if e.contains("missile") {
            "explosion_missile"
        } else if e.contains("grenade")
            || e.contains("mine")
            || e.contains("collar")
            || e.contains("molotov")
            || e.contains("geck")
        {
            "explosion_grenade"
        } else if e.contains("robot") {
            "explosion_robot"
        } else {
            "explosion_small"
        });
    }

    // Gunshots (vanilla WPN*, JSRS2wpn*, MNTL*, and standard *Fire3D*/*Shot3D* naming)
    if e.contains("fire3d") || e.contains("shot3d") {
        if e.contains("dist") {
            return Some("gunshot_distant");
        }
        if e.contains("missile") {
            return None;
        }
        if e.contains("sil") || e.contains("sup") {
            return Some("gunshot_suppressed");
        }
        if e.contains("laser")
            || e.contains("plasma")
            || e.contains("gauss")
            || e.contains("tesla")
            || e.contains("holo")
            || e.contains("alien")
            || e.contains("sonic")
            || e.contains("multiplas")
            || e.contains("tribeam")
            || e.contains("arc")
        {
            return Some("gunshot_energy");
        }
        if e.contains("shotgun") || e.contains("caravan") {
            return Some("gunshot_shotgun");
        }
        if e.contains("smg")
            || e.contains("minigun")
            || e.contains("lmg")
            || e.contains("auto")
            || e.contains("gatling")
        {
            return Some("gunshot_smg");
        }
        if e.contains("rifle")
            || e.contains("sniper")
            || e.contains("carbine")
            || e.contains("repeat")
            || e.contains("hunting")
            || e.contains("amr")
            || e.contains("brush")
            || e.contains("varmint")
            || e.contains("service")
            || e.contains("marksman")
            || e.contains("cowboy")
            || e.contains("trail")
            || e.contains("ranger")
        {
            return Some("gunshot_rifle");
        }
        return Some("gunshot_pistol");
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserved_maximum_applies_inside_the_reference_radius() {
        for ref_distance in [100.0, 200.0] {
            let pf = PhysicalFalloff { ref_distance, max_distance: 100.0, preserve_max_distance: true, ..Default::default() };
            assert_eq!(pf.gain(99.0), 1.0);
            assert_eq!(pf.gain(100.0), 0.0);
            assert_eq!(pf.gain(250.0), 0.0);
        }
    }

    #[test]
    fn pure_spherical_spreading_matches_inverse_distance_law() {
        let pf = PhysicalFalloff {
            ref_distance: 2.0 * DEFAULT_UNITS_PER_METER,
            max_distance: 0.0, // no cutoff
            band_alpha_db_per_m: [0.0; 8],
            ..Default::default()
        };
        assert_eq!(pf.gain(0.0), 1.0);
        assert_eq!(pf.gain(pf.ref_distance), 1.0);
        // Doubling distance drops pressure by exactly 0.5 (-6.0206 dB)
        assert!((pf.gain(pf.ref_distance * 2.0) - 0.5).abs() < 1e-6);
        assert!((pf.gain(pf.ref_distance * 4.0) - 0.25).abs() < 1e-6);
        assert!((pf.gain(pf.ref_distance * 10.0) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn atmospheric_absorption_matches_single_band_decibels() {
        let mut alphas = [0.0f32; 8];
        alphas[4] = 0.01; // 10 dB/km at 1 kHz
        let pf = PhysicalFalloff {
            ref_distance: DEFAULT_UNITS_PER_METER, // 1 m
            max_distance: 0.0,
            band_weights: [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            band_alpha_db_per_m: alphas,
            ..Default::default()
        };
        let d_m = 101.0; // dr = 100 m -> 1.0 dB air absorption loss
        let expected = (1.0 / d_m) * 10.0f32.powf(-1.0 / 20.0);
        assert!((pf.gain(d_m * DEFAULT_UNITS_PER_METER) - expected).abs() < 1e-6);
    }

    #[test]
    fn cutoff_tail_tapers_smoothly_to_zero_and_handles_non_finite() {
        let pf = PhysicalFalloff {
            ref_distance: 140.0,
            max_distance: 10_000.0,
            tail_fade_fraction: 0.10,
            ..Default::default()
        };
        assert_eq!(pf.gain(10_000.0), 0.0);
        assert_eq!(pf.gain(20_000.0), 0.0);
        assert_eq!(pf.gain(f32::NAN), 0.0);
        assert_eq!(pf.gain(f32::INFINITY), 0.0);
        // Inside fade window (span = 9860, fade_start = 9014; 9507 u is halfway), taper is 0.5
        let no_fade = PhysicalFalloff { tail_fade_fraction: 0.0, ..pf };
        assert!((pf.gain(9_507.0) - 0.5 * no_fade.gain(9_507.0)).abs() < 1e-6);
    }

    #[test]
    fn normalize_weights_falls_back_when_empty() {
        let w = PhysicalFalloff::normalize_weights([0.0; 8]);
        assert_eq!(w, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        let w2 = PhysicalFalloff::normalize_weights([1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((w2[0] - 0.25).abs() < 1e-6);
        assert!((w2[1] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn delay_secs_matches_distance_over_speed_of_sound() {
        let off = PhysicalFalloff::default();
        assert_eq!(off.delay_secs(10_000.0), 0.0);

        let pf = PhysicalFalloff {
            ref_distance: 2.0 * DEFAULT_UNITS_PER_METER,
            speed_of_sound_m_s: 344.2,
            ..Default::default()
        };
        assert_eq!(pf.delay_secs(pf.ref_distance), 0.0);
        // At 346.2 m (344.2 m past r0), delay is exactly 1.0 s.
        let d_u = 346.2 * DEFAULT_UNITS_PER_METER;
        assert!((pf.delay_secs(d_u) - 1.0).abs() < 1e-4);
        assert_eq!(pf.delay_secs(f32::NAN), 0.0);
        assert_eq!(pf.delay_secs(1_000_000.0), MAX_PROPAGATION_DELAY_SECS);
    }

    #[test]
    fn lowpass_hz_tracks_iso_9613_1_spectral_absorption() {
        let mojave_alphas = [0.00019, 0.00062, 0.00146, 0.00259, 0.00500, 0.01371, 0.04708, 0.16416];
        let capital_alphas = [0.00011, 0.00041, 0.00116, 0.00234, 0.00408, 0.00923, 0.02898, 0.10394];

        let off = PhysicalFalloff::default();
        assert_eq!(off.lowpass_hz(10_000.0), None);

        let moj = PhysicalFalloff {
            ref_distance: 2.0 * DEFAULT_UNITS_PER_METER,
            band_alpha_db_per_m: mojave_alphas,
            ..Default::default()
        };
        let cap = PhysicalFalloff {
            band_alpha_db_per_m: capital_alphas,
            ..moj
        };

        assert_eq!(moj.lowpass_hz(f32::NAN), None);
        assert_eq!(moj.lowpass_hz(moj.ref_distance), None);
        assert_eq!(moj.lowpass_hz(3.0 * DEFAULT_UNITS_PER_METER), None);

        let fc_40 = moj.lowpass_hz(42.0 * DEFAULT_UNITS_PER_METER).unwrap();
        let fc_120 = moj.lowpass_hz(122.0 * DEFAULT_UNITS_PER_METER).unwrap();
        let fc_220 = moj.lowpass_hz(222.0 * DEFAULT_UNITS_PER_METER).unwrap();
        let fc_690 = moj.lowpass_hz(692.0 * DEFAULT_UNITS_PER_METER).unwrap();
        let fc_1000 = moj.lowpass_hz(1002.0 * DEFAULT_UNITS_PER_METER).unwrap();

        assert!(fc_40 > fc_120 && fc_120 > fc_220 && fc_220 > fc_690 && fc_690 > fc_1000);
        assert!((fc_220 - 1993.0).abs() < 40.0, "220 m mojave={fc_220}");
        assert!((fc_690 - 863.0).abs() < 30.0, "690 m mojave={fc_690}");
        assert!((fc_1000 - 584.0).abs() < 30.0, "1000 m mojave={fc_1000}");

        // Humid Capital Wasteland absorbs less high-frequency energy -> higher cutoff.
        let cap_220 = cap.lowpass_hz(222.0 * DEFAULT_UNITS_PER_METER).unwrap();
        assert!(cap_220 > fc_220 + 400.0, "capital {cap_220} should exceed mojave {fc_220}");

        // Extreme distance clamps cleanly to MIN_LOWPASS_HZ.
        assert_eq!(moj.lowpass_hz(50_000.0 * DEFAULT_UNITS_PER_METER), Some(MIN_LOWPASS_HZ));
    }

    #[test]
    fn gain_without_atm_excludes_only_atmospheric_absorption() {
        let mojave_alphas = [0.00019, 0.00062, 0.00146, 0.00259, 0.00500, 0.01371, 0.04708, 0.16416];
        let pf_zero = PhysicalFalloff {
            ref_distance: 2.0 * DEFAULT_UNITS_PER_METER,
            max_distance: 1000.0 * DEFAULT_UNITS_PER_METER,
            band_weights: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            band_alpha_db_per_m: [0.0; 8],
            ground_db_per_decade: 2.0,
            tail_fade_fraction: 0.10,
            ..Default::default()
        };
        let pf_moj = PhysicalFalloff {
            band_alpha_db_per_m: mojave_alphas,
            ..pf_zero
        };
        let d = 222.0 * DEFAULT_UNITS_PER_METER;
        assert!((pf_zero.gain(d) - pf_zero.gain_without_atm(d)).abs() < 1e-7);
        assert!((pf_moj.gain_without_atm(d) - pf_zero.gain_without_atm(d)).abs() < 1e-7);
        assert!(pf_moj.gain_without_atm(d) > pf_moj.gain(d) * 10.0, "HF-only band should lose huge air energy");
    }

    #[test]
    fn air_absorption_filter_bypasses_and_matches_iso_across_climates_and_rates() {
        // Exact ISO 9613-1 octave-band alphas (dB/m) for 63..8000 Hz.
        let mojave = [0.00019, 0.00062, 0.00146, 0.00259, 0.00500, 0.01371, 0.04708, 0.16416];
        let capital = [0.00011, 0.00041, 0.00116, 0.00234, 0.00408, 0.00923, 0.02898, 0.10394];
        let cold_dry = [0.00024, 0.00068, 0.00125, 0.00199, 0.00426, 0.01451, 0.05543, 0.20079];

        let off = PhysicalFalloff::default();
        assert_eq!(off.air_absorption_filter(10_000.0, 48_000), None);

        for (name, alphas) in [("mojave", mojave), ("capital", capital), ("cold_dry", cold_dry)] {
            let pf = PhysicalFalloff {
                ref_distance: 2.0 * DEFAULT_UNITS_PER_METER,
                max_distance: 2000.0 * DEFAULT_UNITS_PER_METER,
                band_alpha_db_per_m: alphas,
                ..Default::default()
            };
            assert_eq!(pf.air_absorption_filter(f32::NAN, 48_000), None);
            assert_eq!(pf.air_absorption_filter(pf.ref_distance, 48_000), None);
            assert_eq!(pf.air_absorption_filter(2.01 * DEFAULT_UNITS_PER_METER, 48_000), None);

            for &fs in &[22_050u32, 44_100u32, 48_000u32] {
                for &dist_m in &[20.0f32, 100.0, 182.9, 274.3, 457.2, 800.0] {
                    let d_u = (2.0 + dist_m) * DEFAULT_UNITS_PER_METER;
                    let c = pf
                        .air_absorption_filter(d_u, fs)
                        .unwrap_or_else(|| panic!("{name} fs={fs} dist={dist_m}: expected filter"));
                    assert!(c.is_stable(), "{name} fs={fs} dist={dist_m}: unstable");
                    // DC gain is normalized to 1.0 (0.0 dB) by the ISO producer.
                    let dc_db = c.magnitude_db(0.0, fs as f32);
                    assert!(dc_db.abs() < 0.02, "{name} fs={fs} dist={dist_m}: dc={dc_db} dB");

                    let max_f = 16_000.0_f32.min(0.45 * fs as f32);
                    let mut f = 63.0_f32;
                    while f <= max_f {
                        let target_db = -pf.alpha_at_hz(f) * dist_m;
                        let got_db = c.magnitude_db(f, fs as f32);
                        let err = (got_db - target_db).abs();
                        if target_db >= -20.0 {
                            assert!(
                                err <= 0.75,
                                "{name} fs={fs} dist={dist_m}m f={f:.0}Hz: got={got_db:.2} target={target_db:.2} err={err:.2}"
                            );
                        } else if target_db >= -35.0 {
                            assert!(
                                err <= 2.0,
                                "{name} fs={fs} dist={dist_m}m f={f:.0}Hz: got={got_db:.2} target={target_db:.2} err={err:.2}"
                            );
                        }
                        // Passivity guard: no resonant overshoot above +0.3 dB.
                        assert!(got_db <= 0.3, "{name} fs={fs} dist={dist_m}m f={f:.0}Hz: boost={got_db:.2}");
                        f *= 1.15;
                    }
                }
            }
        }
    }

    #[test]
    fn air_absorption_filter_stays_stable_on_pathological_inputs() {
        let cases = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.1, 0.0, 0.2, 0.0, 0.4],
            [0.05, 0.02, 0.08, 0.01, 0.15, 0.03, 0.4, 1.2],
        ];
        for alphas in cases {
            let pf = PhysicalFalloff {
                ref_distance: 2.0 * DEFAULT_UNITS_PER_METER,
                band_alpha_db_per_m: alphas,
                ..Default::default()
            };
            for &dist_m in &[5.0f32, 50.0, 500.0, 5000.0] {
                if let Some(c) = pf.air_absorption_filter((2.0 + dist_m) * DEFAULT_UNITS_PER_METER, 48_000) {
                    assert!(c.is_stable());
                    assert!(c.to_array().iter().all(|v| v.is_finite()));
                }
            }
        }
    }

    #[test]
    fn classifies_vanilla_jsrs_mntl_and_explosion_edids() {
        assert_eq!(classify_sound_edid("WPNMissileLauncherFire3D", false, false), None);
        assert_eq!(classify_sound_edid("WPN9mmFire3D", false, false), Some("gunshot_pistol"));
        assert_eq!(classify_sound_edid("JSRS2wpn10mmPistolFire3DDIST", false, false), Some("gunshot_distant"));
        assert_eq!(classify_sound_edid("JSRS2wpn10mmsilFire3D", false, false), Some("gunshot_suppressed"));
        assert_eq!(classify_sound_edid("WPNRifleLaserFire3D", false, false), Some("gunshot_energy"));
        assert_eq!(classify_sound_edid("JSRS2wpnHuntingShotgunFire3D", false, false), Some("gunshot_shotgun"));
        assert_eq!(classify_sound_edid("WPN10mmSMGFire3D", false, false), Some("gunshot_smg"));
        assert_eq!(classify_sound_edid("WPNCowRepeatFire3D", false, false), Some("gunshot_rifle"));
        assert_eq!(classify_sound_edid("WPN9mmFire2D", false, false), None);
        assert_eq!(classify_sound_edid("JSRS2wpn10mmPistolDryFire", false, false), None);
        assert_eq!(classify_sound_edid("FXExplosionGrenadeFrag", false, false), Some("explosion_grenade"));
        assert_eq!(classify_sound_edid("FXExplosionArtilleryMortar", false, false), Some("explosion_artillery"));
        assert_eq!(classify_sound_edid("FXExplosionNukeSmall3D", false, false), Some("explosion_nuke"));
        assert_eq!(classify_sound_edid("FXExplosionNukeSmall2D", true, false), None);
        assert_eq!(classify_sound_edid("FXExplosionMissileFragHigh", false, false), Some("explosion_missile"));
        assert_eq!(classify_sound_edid("FXExplosionRobotDeath", false, false), Some("explosion_robot"));
        assert_eq!(classify_sound_edid("FXBulletImpactMetalH", false, false), None);
    }
}
