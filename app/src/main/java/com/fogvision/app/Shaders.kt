package com.fogvision.app

/**
 * Exact GLSL ES 1.00 shaders for the Fog Vision GPU pipeline and Cartoon abstraction mode.
 * Compatible with OpenGL ES 2.0 RGBA8 textures on virtually all Android devices.
 */
object Shaders {

    const val VS_QUAD = """
        attribute vec2 p;
        varying vec2 v;
        void main() {
            v = p * 0.5 + 0.5;
            gl_Position = vec4(p, 0.0, 1.0);
        }
    """

    const val VS_OES = """
        attribute vec2 p;
        uniform mat4 uTexMatrix;
        uniform float uExtraRot;
        varying vec2 v;
        void main() {
            vec2 uv = p * 0.5 + 0.5;
            vec2 r = uv;
            if (uExtraRot > 225.0) {
                // ROTATION_270 (landscape right)
                r = vec2(1.0 - uv.y, uv.x);
            } else if (uExtraRot > 135.0) {
                // ROTATION_180 (upside-down portrait)
                r = vec2(1.0 - uv.x, 1.0 - uv.y);
            } else if (uExtraRot > 45.0) {
                // ROTATION_90 (landscape left - movie/dashboard mode)
                r = vec2(uv.y, 1.0 - uv.x);
            }
            v = (uTexMatrix * vec4(r, 0.0, 1.0)).xy;
            gl_Position = vec4(p, 0.0, 1.0);
        }
    """

    const val VS_DISPLAY = """
        attribute vec2 p;
        uniform vec2 uScale;
        uniform vec2 uOffset;
        varying vec2 v;
        void main() {
            v = p * 0.5 + 0.5;
            gl_Position = vec4(p * uScale + uOffset, 0.0, 1.0);
        }
    """

    private const val HEAD = """
        #ifdef GL_FRAGMENT_PRECISION_HIGH
        precision highp float;
        #else
        precision mediump float;
        #endif
        varying vec2 v;
        float lum(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
    """

    const val FS_OES_COPY = """
        #extension GL_OES_EGL_image_external : require
        #ifdef GL_FRAGMENT_PRECISION_HIGH
        precision highp float;
        #else
        precision mediump float;
        #endif
        varying vec2 v;
        uniform samplerExternalOES uOes;
        void main() {
            gl_FragColor = vec4(texture2D(uOes, v).rgb, 1.0);
        }
    """

    const val FS_PHOTO_COPY = HEAD + """
        uniform sampler2D uSrc;
        uniform float uFlipY;
        void main() {
            vec2 uv = vec2(v.x, uFlipY > 0.5 ? (1.0 - v.y) : v.y);
            gl_FragColor = vec4(texture2D(uSrc, uv).rgb, 1.0);
        }
    """

    const val FS_COPY = HEAD + """
        uniform sampler2D uSrc;
        void main() {
            gl_FragColor = vec4(texture2D(uSrc, v).rgb, 1.0);
        }
    """

    // 1. Temporal denoise
    const val FS_ACC = HEAD + """
        uniform sampler2D uFrame, uPrev;
        uniform float uK;
        void main() {
            vec3 f = texture2D(uFrame, v).rgb;
            vec3 a = texture2D(uPrev, v).rgb;
            gl_FragColor = vec4(mix(a, f, uK), 1.0);
        }
    """

    // 2. 1/8-res local dark channel (R) + mean luminance (G)
    const val FS_DOWN1 = HEAD + """
        uniform sampler2D uSrc;
        uniform vec2 uTs;
        void main() {
            float d = 0.0, l = 0.0;
            for (int j = 0; j < 4; j++) {
                for (int i = 0; i < 4; i++) {
                    vec2 o = (vec2(float(i), float(j)) - 1.5) * 2.0;
                    vec3 c = texture2D(uSrc, v + o * uTs).rgb;
                    d += min(c.r, min(c.g, c.b));
                    l += lum(c);
                }
            }
            gl_FragColor = vec4(d / 16.0, l / 16.0, 0.0, 1.0);
        }
    """

    // 3. 1/8-res local mean absolute deviation * 4
    const val FS_DOWN2 = HEAD + """
        uniform sampler2D uSrc, uMean;
        uniform vec2 uTs;
        void main() {
            float s = 0.0;
            for (int j = 0; j < 4; j++) {
                for (int i = 0; i < 4; i++) {
                    vec2 uv = v + (vec2(float(i), float(j)) - 1.5) * 2.0 * uTs;
                    s += abs(lum(texture2D(uSrc, uv).rgb) - texture2D(uMean, uv).g);
                }
            }
            gl_FragColor = vec4(clamp(s / 16.0 * 4.0, 0.0, 1.0), 0.0, 0.0, 1.0);
        }
    """

    // Separable 9-tap Gaussian blur (via linear sampling)
    const val FS_BLUR = HEAD + """
        uniform sampler2D uSrc;
        uniform vec2 uDir;
        void main() {
            vec4 c = texture2D(uSrc, v) * 0.2270270;
            c += texture2D(uSrc, v + uDir * 1.3846) * 0.3162162;
            c += texture2D(uSrc, v - uDir * 1.3846) * 0.3162162;
            c += texture2D(uSrc, v + uDir * 3.2308) * 0.0702703;
            c += texture2D(uSrc, v - uDir * 3.2308) * 0.0702703;
            gl_FragColor = c;
        }
    """

    // 5. Final dehaze + adaptive local contrast + tone + lane highlight + compare split
    const val FS_FINAL = HEAD + """
        uniform sampler2D uAcc, uRaw, uMean, uDev;
        uniform vec2 uTs;
        uniform float uA;
        uniform float p_omega, p_cgain, p_flat, p_expo, p_gam, p_dn, p_edge, p_mono;
        uniform float uCompare, uSplit, uLineW;
        float L(vec2 o) { return lum(texture2D(uAcc, v + o * uTs).rgb); }
        void main() {
            if (uCompare > 0.5) {
                if (abs(v.x - uSplit) < uLineW) { gl_FragColor = vec4(1.0); return; }
                if (v.x < uSplit) { gl_FragColor = vec4(texture2D(uRaw, v).rgb, 1.0); return; }
            }
            vec3 c = texture2D(uAcc, v).rgb;
            vec3 I = c;
            if (p_dn > 0.001) {
                vec3 n = texture2D(uAcc, v + vec2( 2.0,  0.0) * uTs).rgb
                       + texture2D(uAcc, v + vec2(-2.0,  0.0) * uTs).rgb
                       + texture2D(uAcc, v + vec2( 0.0,  2.0) * uTs).rgb
                       + texture2D(uAcc, v + vec2( 0.0, -2.0) * uTs).rgb
                       + texture2D(uAcc, v + vec2( 1.0,  1.0) * uTs).rgb
                       + texture2D(uAcc, v + vec2(-1.0,  1.0) * uTs).rgb
                       + texture2D(uAcc, v + vec2( 1.0, -1.0) * uTs).rgb
                       + texture2D(uAcc, v + vec2(-1.0, -1.0) * uTs).rgb;
                I = mix(c, n / 8.0, p_dn * 0.7);
            }
            float Y = lum(I);
            vec3 chroma = clamp(I / max(Y, 0.02), 0.0, 2.0);
            vec4 m = texture2D(uMean, v);
            float dark = m.r, mean = m.g;
            float dev = texture2D(uDev, v).r / 4.0;
            float t = clamp(1.0 - p_omega * dark / uA, 0.12, 1.0);
            float J = (Y - uA) / t + uA;
            float mJ = (mean - uA) / t + uA;
            float dJ = dev / t;
            float lit = smoothstep(0.025, 0.12, mean);
            float g = mix(1.0, clamp(0.075 / (dJ + 0.004), 1.0, p_cgain), lit);
            float mOut = mix(mJ, 0.42, p_flat * lit);
            float Yo = mOut + (J - mJ) * g;
            vec3 K = Yo * mix(vec3(1.0), chroma, 0.45 * (1.0 - p_mono));
            K = pow(clamp(K * p_expo, 0.0, 1.0), vec3(p_gam));
            if (p_edge > 0.001) {
                float s = 1.5;
                float tl = L(vec2(-s,  s)), tc = L(vec2(0.0,  s)), tr = L(vec2(s,  s));
                float ml = L(vec2(-s, 0.0)),                        mr = L(vec2(s, 0.0));
                float bl = L(vec2(-s, -s)), bc = L(vec2(0.0, -s)), br = L(vec2(s, -s));
                float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
                float gy = (tl + 2.0 * tc + tr) - (bl + 2.0 * bc + br);
                float mag = length(vec2(gx, gy)) * g;
                float e = smoothstep(0.16, 0.45, mag) * lit;
                K = mix(K, vec3(1.0, 0.82, 0.15), e * p_edge);
            }
            gl_FragColor = vec4(K, 1.0);
        }
    """

    private const val TOON_HEAD = HEAD + """
        vec2 gradDir(vec4 t) {
            float E = t.r, F = t.g * 2.0 - 1.0, G = t.b;
            float d = sqrt((E - G) * (E - G) + 4.0 * F * F);
            float l1 = 0.5 * (E + G + d);
            vec2 g = vec2(l1 - G, F);
            float n = length(g);
            if (n < 1e-4) return E >= G ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
            return g / n;
        }
    """

    const val FS_ST = HEAD + """
        uniform sampler2D uSrc;
        uniform vec2 uTs;
        float L(vec2 o) { return lum(texture2D(uSrc, v + o * uTs).rgb); }
        void main() {
            float tl = L(vec2(-1.0,  1.0)), tc = L(vec2(0.0,  1.0)), tr = L(vec2(1.0,  1.0));
            float ml = L(vec2(-1.0,  0.0)),                          mr = L(vec2(1.0,  0.0));
            float bl = L(vec2(-1.0, -1.0)), bc = L(vec2(0.0, -1.0)), br = L(vec2(1.0, -1.0));
            vec2 g = vec2((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl),
                          (tl + 2.0 * tc + tr) - (bl + 2.0 * bc + br));
            float m = length(g);
            vec2 u = m > 1e-5 ? g / m * sqrt(clamp(m * 4.0, 0.0, 1.0)) : vec2(0.0);
            gl_FragColor = vec4(u.x * u.x, u.x * u.y * 0.5 + 0.5, u.y * u.y, 1.0);
        }
    """

    const val FS_BILAT = TOON_HEAD + """
        uniform sampler2D uSrc, uST;
        uniform vec2 uTs;
        uniform float uAlong, uSr;
        void main() {
            vec2 g = gradDir(texture2D(uST, v));
            vec2 d = uAlong > 0.5 ? vec2(-g.y, g.x) : g;
            float st = uAlong > 0.5 ? 1.5 : 1.0;
            float sig = uAlong > 0.5 ? 4.0 : 2.0;
            float k = 1.0 / (2.0 * uSr * uSr);
            vec3 c = texture2D(uSrc, v).rgb, s = c;
            float ws = 1.0;
            for (int i = 1; i <= 5; i++) {
                float x = float(i) * st;
                float wsp = exp(-x * x / (2.0 * sig * sig));
                vec3 a = texture2D(uSrc, v + d * x * uTs).rgb;
                vec3 b = texture2D(uSrc, v - d * x * uTs).rgb;
                vec3 da = a - c, db = b - c;
                float wa = wsp * exp(-dot(da, da) * k);
                float wb = wsp * exp(-dot(db, db) * k);
                s += a * wa + b * wb;
                ws += wa + wb;
            }
            gl_FragColor = vec4(s / ws, 1.0);
        }
    """

    const val FS_DOG = TOON_HEAD + """
        uniform sampler2D uSrc, uST;
        uniform vec2 uTs;
        float Ls(vec2 o) { return lum(texture2D(uSrc, v + o * uTs).rgb); }
        void main() {
            vec2 g = gradDir(texture2D(uST, v));
            float s1 = 0.0, w1 = 0.0, s2 = 0.0, w2 = 0.0;
            for (int i = -5; i <= 5; i++) {
                float x = float(i);
                float l = Ls(g * x);
                float a = exp(-x * x * 0.5);
                float b = exp(-x * x / 5.12);
                s1 += l * a; w1 += a;
                s2 += l * b; w2 += b;
            }
            float D = s1 / w1 - s2 / w2;
            float L0 = Ls(vec2(0.0));
            float r1 = min(L0 - Ls(g * 2.5), L0 - Ls(-g * 2.5));
            float r2 = min(L0 - Ls(g * 6.0), L0 - Ls(-g * 6.0));
            gl_FragColor = vec4(clamp(D * 3.0 + 0.5, 0.0, 1.0), clamp(max(r1, r2) * 2.0, 0.0, 1.0), 0.0, 1.0);
        }
    """

    const val FS_FLOW = TOON_HEAD + """
        uniform sampler2D uSrc, uST;
        uniform vec2 uTs;
        void main() {
            vec4 acc = texture2D(uSrc, v);
            float ws = 1.0;
            vec2 g0 = gradDir(texture2D(uST, v));
            vec2 t0 = vec2(-g0.y, g0.x);
            for (int s = 0; s < 2; s++) {
                vec2 p = v;
                vec2 t = s == 0 ? t0 : -t0;
                for (int i = 1; i <= 8; i++) {
                    vec2 g = gradDir(texture2D(uST, p));
                    vec2 t2 = vec2(-g.y, g.x);
                    t = dot(t2, t) < 0.0 ? -t2 : t2;
                    p += t * uTs;
                    float x = float(i);
                    float w = exp(-x * x / 18.0);
                    acc += texture2D(uSrc, p) * w;
                    ws += w;
                }
            }
            gl_FragColor = acc / ws;
        }
    """

    const val FS_TOON = HEAD + """
        uniform sampler2D uBase, uEdge, uRaw;
        uniform float p_levels, p_ink, p_edge, p_mono, uCompare, uSplit, uLineW;
        void main() {
            if (uCompare > 0.5) {
                if (abs(v.x - uSplit) < uLineW) { gl_FragColor = vec4(1.0); return; }
                if (v.x < uSplit) { gl_FragColor = vec4(texture2D(uRaw, v).rgb, 1.0); return; }
            }
            vec3 c = texture2D(uBase, v).rgb;
            float L = lum(c);
            vec3 ch = clamp(c / max(L, 0.02), 0.0, 2.0);
            float f = L * p_levels;
            float Lq = (floor(f) + smoothstep(0.3, 0.7, fract(f))) / p_levels;
            vec3 col = Lq * mix(vec3(1.0), ch, 0.85 * (1.0 - p_mono));
            vec4 e = texture2D(uEdge, v);
            float D = (e.r - 0.5) / 3.0;
            float R = e.g * 0.5;
            float ink = 1.0 - smoothstep(-0.025, -0.006, D);
            col = mix(col, vec3(0.02, 0.02, 0.03), ink * p_ink);
            float lane = smoothstep(0.03, 0.08, R);
            col = mix(col, vec3(1.0, 0.85, 0.2), lane * p_edge);
            gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
        }
    """
}
