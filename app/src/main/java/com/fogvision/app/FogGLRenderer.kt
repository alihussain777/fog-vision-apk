package com.fogvision.app

import android.graphics.Bitmap
import android.graphics.RectF
import android.graphics.SurfaceTexture
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Native OpenGL ES 2.0 multi-pass renderer porting the complete Fog Vision dehazing
 * and Cartoon abstraction pipeline. Supports live CameraX SurfaceTexture OR static Bitmap photos.
 */
class FogGLRenderer(
    private val onSurfaceReady: (SurfaceTexture) -> Unit,
    private val onFps: (Int) -> Unit,
    private val onFrameGeometry: (imgW: Int, imgH: Int, viewW: Int, viewH: Int) -> Unit
) : GLSurfaceView.Renderer {

    private class Program(val id: Int, val uniforms: Map<String, Int>) {
        fun u(name: String): Int = uniforms[name] ?: -1
    }

    private class Target(val tex: Int, val fbo: Int, val w: Int, val h: Int)

    @Volatile var params: FogParams = FogParams.preset("dense")
    @Volatile var compare: Boolean = false
    @Volatile var split: Float = 0.5f
    @Volatile var zoom: Float = 1f
    @Volatile var panX: Float = 0f
    @Volatile var panY: Float = 0f
    @Volatile var fillScreen: Boolean = true   // centerCrop for live camera (full screen), fitCenter for photos
    @Volatile var extraRotDeg: Float = 0f      // 0, 90, 180, 270 matching Surface.ROTATION_*

    private var viewW = 1
    private var viewH = 1

    private var imgW = 0
    private var imgH = 0
    private var sw = 0
    private var sh = 0
    private var hw = 0
    private var hh = 0

    // Source modes
    private var usingPhoto = false
    private var pendingPhoto: Bitmap? = null
    private var photoTexId = 0
    private var photoSrcW = 0
    private var photoSrcH = 0

    private var oesTexId = 0
    private var surfaceTexture: SurfaceTexture? = null
    private val hasNewCamFrame = AtomicBoolean(false)
    private val texMatrix = FloatArray(16)
    private var camSrcW = 0
    private var camSrcH = 0

    // Shader programs
    private lateinit var pOesCopy: Program
    private lateinit var pPhotoCopy: Program
    private lateinit var pCopy: Program
    private lateinit var pDisplay: Program
    private lateinit var pAcc: Program
    private lateinit var pDown1: Program
    private lateinit var pDown2: Program
    private lateinit var pBlur: Program
    private lateinit var pFinal: Program
    private lateinit var pSt: Program
    private lateinit var pBilat: Program
    private lateinit var pDog: Program
    private lateinit var pFlow: Program
    private lateinit var pToon: Program

    // Buffers
    private var raw: Target? = null
    private var accA: Target? = null
    private var accB: Target? = null
    private var mean: Target? = null
    private var meanT: Target? = null
    private var dev: Target? = null
    private var devT: Target? = null
    private var enh: Target? = null
    private var out: Target? = null
    private var hA: Target? = null
    private var hB: Target? = null
    private var st: Target? = null
    private var stT: Target? = null
    private var e1: Target? = null
    private var e2: Target? = null

    private var quadBuf: FloatBuffer = ByteBuffer.allocateDirect(8 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
            put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
            position(0)
        }

    private var pixBuf: ByteBuffer? = null
    private var resetAcc = true
    private var airA = -1f
    private var frameNo = 0
    private var glReady = false

    private var fpsCount = 0
    private var fpsStartNs = System.nanoTime()

    fun setCameraSourceSize(w: Int, h: Int) {
        camSrcW = w
        camSrcH = h
        usingPhoto = false
        fillScreen = true
        resetAcc = true
        airA = -1f
    }

    fun setPhoto(bitmap: Bitmap) {
        synchronized(this) {
            pendingPhoto = bitmap
            usingPhoto = true
            fillScreen = false
            resetAcc = true
            airA = -1f
        }
    }

    fun clearPhotoMode() {
        synchronized(this) {
            usingPhoto = false
            fillScreen = true
            resetAcc = true
            airA = -1f
        }
    }

    fun currentImageSize(): Pair<Int, Int> = Pair(imgW, imgH)
    fun currentViewSize(): Pair<Int, Int> = Pair(viewW, viewH)

    fun resetAccumulation() {
        resetAcc = true
        airA = -1f
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glClearColor(0f, 0f, 0f, 1f)

        Matrix.setIdentityM(texMatrix, 0)

        pOesCopy = buildProgram(Shaders.VS_OES, Shaders.FS_OES_COPY)
        pPhotoCopy = buildProgram(Shaders.VS_QUAD, Shaders.FS_PHOTO_COPY)
        pCopy = buildProgram(Shaders.VS_QUAD, Shaders.FS_COPY)
        pDisplay = buildProgram(Shaders.VS_DISPLAY, Shaders.FS_COPY)
        pAcc = buildProgram(Shaders.VS_QUAD, Shaders.FS_ACC)
        pDown1 = buildProgram(Shaders.VS_QUAD, Shaders.FS_DOWN1)
        pDown2 = buildProgram(Shaders.VS_QUAD, Shaders.FS_DOWN2)
        pBlur = buildProgram(Shaders.VS_QUAD, Shaders.FS_BLUR)
        pFinal = buildProgram(Shaders.VS_QUAD, Shaders.FS_FINAL)
        pSt = buildProgram(Shaders.VS_QUAD, Shaders.FS_ST)
        pBilat = buildProgram(Shaders.VS_QUAD, Shaders.FS_BILAT)
        pDog = buildProgram(Shaders.VS_QUAD, Shaders.FS_DOG)
        pFlow = buildProgram(Shaders.VS_QUAD, Shaders.FS_FLOW)
        pToon = buildProgram(Shaders.VS_QUAD, Shaders.FS_TOON)

        // Reset FBO pointers since EGL context may be brand new
        clearTargetRefs()

        // Create external OES texture for CameraX Preview
        val tex = IntArray(2)
        GLES20.glGenTextures(2, tex, 0)
        oesTexId = tex[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

        photoTexId = tex[1]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, photoTexId)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

        val stObj = SurfaceTexture(oesTexId)
        stObj.setOnFrameAvailableListener {
            hasNewCamFrame.set(true)
        }
        surfaceTexture = stObj
        glReady = true
        onSurfaceReady(stObj)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewW = max(1, width)
        viewH = max(1, height)
        if (imgW > 0 && imgH > 0) {
            onFrameGeometry(imgW, imgH, viewW, viewH)
        }
    }

    override fun onDrawFrame(gl: GL10?) {
        if (!glReady) return

        var photoToUpload: Bitmap? = null
        val isPhoto: Boolean
        synchronized(this) {
            isPhoto = usingPhoto
            if (pendingPhoto != null) {
                photoToUpload = pendingPhoto
                pendingPhoto = null
            }
        }

        if (isPhoto) {
            photoToUpload?.let { bmp ->
                photoSrcW = bmp.width
                photoSrcH = bmp.height
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, photoTexId)
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bmp, 0)
                val (tw, th) = capSize(photoSrcW, photoSrcH, 1280)
                ensureBuffers(tw, th)
                resetAcc = true
                airA = -1f
            }
            if (imgW == 0 || imgH == 0 || raw == null) {
                GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
                return
            }
            // Copy upright photo into raw FBO (flip Y once)
            GLES20.glUseProgram(pPhotoCopy.id)
            bindTarget(raw)
            bindTex(0, photoTexId, pPhotoCopy.u("uSrc"))
            GLES20.glUniform1f(pPhotoCopy.u("uFlipY"), 1f)
            drawQuad()
        } else {
            val stObj = surfaceTexture ?: return
            if (hasNewCamFrame.compareAndSet(true, false)) {
                try {
                    stObj.updateTexImage()
                    stObj.getTransformMatrix(texMatrix)
                } catch (e: Exception) {
                    Log.w(TAG, "updateTexImage failed", e)
                }
            }
            val srcW = camSrcW
            val srcH = camSrcH
            if (srcW <= 0 || srcH <= 0) {
                GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
                return
            }
            val (tw, th) = capSize(srcW, srcH, 1280)
            ensureBuffers(tw, th)
            // Copy OES camera frame into standard RGBA raw FBO with exact orientation compensation
            GLES20.glUseProgram(pOesCopy.id)
            bindTarget(raw)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId)
            GLES20.glUniform1i(pOesCopy.u("uOes"), 0)
            GLES20.glUniformMatrix4fv(pOesCopy.u("uTexMatrix"), 1, false, texMatrix, 0)
            GLES20.glUniform1f(pOesCopy.u("uExtraRot"), extraRotDeg)
            drawQuad()
        }

        val rawT = raw ?: return
        val accAT = accA ?: return
        val accBT = accB ?: return
        val meanTgt = mean ?: return
        val meanTmp = meanT ?: return
        val devTgt = dev ?: return
        val devTmp = devT ?: return
        val enhTgt = enh ?: return
        val outTgt = out ?: return

        val p = params
        val useToon = p.toon > 0.5f

        // 1. Temporal denoise (ping-pong)
        GLES20.glUseProgram(pAcc.id)
        bindTarget(accBT)
        bindTex(0, rawT.tex, pAcc.u("uFrame"))
        bindTex(1, accAT.tex, pAcc.u("uPrev"))
        GLES20.glUniform1f(pAcc.u("uK"), if (resetAcc || isPhoto) 1f else (1f - p.nr))
        drawQuad()
        // Swap accA / accB
        accA = accBT
        accB = accAT
        resetAcc = false
        val accCur = accA!!

        // 2. Local dark channel + mean luminance at 1/8 res, blurred
        GLES20.glUseProgram(pDown1.id)
        bindTarget(meanTgt)
        bindTex(0, accCur.tex, pDown1.u("uSrc"))
        GLES20.glUniform2f(pDown1.u("uTs"), 1f / imgW, 1f / imgH)
        drawQuad()
        blur2(meanTgt, meanTmp, 2)

        // 3. Local mean absolute deviation at 1/8 res, blurred
        GLES20.glUseProgram(pDown2.id)
        bindTarget(devTgt)
        bindTex(0, accCur.tex, pDown2.u("uSrc"))
        bindTex(1, meanTgt.tex, pDown2.u("uMean"))
        GLES20.glUniform2f(pDown2.u("uTs"), 1f / imgW, 1f / imgH)
        drawQuad()
        blur2(devTgt, devTmp, 2)

        // 4. Airlight estimate (99.5th percentile) every 6 frames
        if (airA < 0f || frameNo % 6 == 0) {
            estimateAirlight(meanTgt)
        }
        frameNo++

        // 5. Final dehaze pass
        val finalTarget = if (useToon) enhTgt else outTgt
        GLES20.glUseProgram(pFinal.id)
        bindTarget(finalTarget)
        bindTex(0, accCur.tex, pFinal.u("uAcc"))
        bindTex(1, rawT.tex, pFinal.u("uRaw"))
        bindTex(2, meanTgt.tex, pFinal.u("uMean"))
        bindTex(3, devTgt.tex, pFinal.u("uDev"))
        GLES20.glUniform2f(pFinal.u("uTs"), 1f / imgW, 1f / imgH)
        GLES20.glUniform1f(pFinal.u("uA"), airA.coerceAtLeast(0.25f))
        GLES20.glUniform1f(pFinal.u("p_omega"), p.omega)
        GLES20.glUniform1f(pFinal.u("p_cgain"), p.cgain)
        GLES20.glUniform1f(pFinal.u("p_flat"), p.flat)
        GLES20.glUniform1f(pFinal.u("p_expo"), p.expo)
        GLES20.glUniform1f(pFinal.u("p_gam"), p.gam)
        GLES20.glUniform1f(pFinal.u("p_dn"), p.dn)
        GLES20.glUniform1f(pFinal.u("p_edge"), if (useToon) 0f else p.edge)
        GLES20.glUniform1f(pFinal.u("p_mono"), p.mono)
        GLES20.glUniform1f(pFinal.u("uCompare"), if (compare && !useToon) 1f else 0f)
        GLES20.glUniform1f(pFinal.u("uSplit"), split)
        GLES20.glUniform1f(pFinal.u("uLineW"), computeLineWidth())
        drawQuad()

        if (useToon) {
            renderToon(p, enhTgt, rawT, outTgt)
        }

        // 6. Display outTgt onto screen with exact fitCenter + zoom + pan
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glViewport(0, 0, viewW, viewH)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)

        val rect = computeDisplayRect(viewW.toFloat(), viewH.toFloat(), imgW.toFloat(), imgH.toFloat(), zoom, panX, panY, fillScreen)
        val scaleX = rect.width() / viewW.toFloat()
        val scaleY = rect.height() / viewH.toFloat()
        val centerNdcX = (rect.centerX() / viewW.toFloat()) * 2f - 1f
        val centerNdcY = 1f - (rect.centerY() / viewH.toFloat()) * 2f

        GLES20.glUseProgram(pDisplay.id)
        bindTex(0, outTgt.tex, pDisplay.u("uSrc"))
        GLES20.glUniform2f(pDisplay.u("uScale"), scaleX, scaleY)
        GLES20.glUniform2f(pDisplay.u("uOffset"), centerNdcX, centerNdcY)
        drawQuad()

        // FPS reporting
        fpsCount++
        val now = System.nanoTime()
        if (now - fpsStartNs >= 1_000_000_000L) {
            val fps = ((fpsCount * 1_000_000_000.0) / (now - fpsStartNs)).roundToInt()
            fpsCount = 0
            fpsStartNs = now
            onFps(fps)
        }
    }

    private fun renderToon(p: FogParams, enhTgt: Target, rawT: Target, outTgt: Target) {
        val hAT = hA ?: return
        val hBT = hB ?: return
        val stTgt = st ?: return
        val stTmp = stT ?: return
        val e1T = e1 ?: return
        val e2T = e2 ?: return

        GLES20.glUseProgram(pCopy.id)
        bindTarget(hAT)
        bindTex(0, enhTgt.tex, pCopy.u("uSrc"))
        drawQuad()

        GLES20.glUseProgram(pSt.id)
        bindTarget(stTgt)
        bindTex(0, hAT.tex, pSt.u("uSrc"))
        GLES20.glUniform2f(pSt.u("uTs"), 1f / hw, 1f / hh)
        drawQuad()
        blur2(stTgt, stTmp, 1)

        GLES20.glUseProgram(pBilat.id)
        GLES20.glUniform2f(pBilat.u("uTs"), 1f / hw, 1f / hh)
        GLES20.glUniform1f(pBilat.u("uSr"), 0.03f + 0.22f * p.abst)
        repeat(3) {
            bindTarget(hBT)
            bindTex(0, hAT.tex, pBilat.u("uSrc"))
            bindTex(1, stTgt.tex, pBilat.u("uST"))
            GLES20.glUniform1f(pBilat.u("uAlong"), 0f)
            drawQuad()

            bindTarget(hAT)
            bindTex(0, hBT.tex, pBilat.u("uSrc"))
            bindTex(1, stTgt.tex, pBilat.u("uST"))
            GLES20.glUniform1f(pBilat.u("uAlong"), 1f)
            drawQuad()
        }

        GLES20.glUseProgram(pDog.id)
        bindTarget(e1T)
        bindTex(0, hAT.tex, pDog.u("uSrc"))
        bindTex(1, stTgt.tex, pDog.u("uST"))
        GLES20.glUniform2f(pDog.u("uTs"), 1f / hw, 1f / hh)
        drawQuad()

        GLES20.glUseProgram(pFlow.id)
        bindTarget(e2T)
        bindTex(0, e1T.tex, pFlow.u("uSrc"))
        bindTex(1, stTgt.tex, pFlow.u("uST"))
        GLES20.glUniform2f(pFlow.u("uTs"), 1f / hw, 1f / hh)
        drawQuad()

        GLES20.glUseProgram(pToon.id)
        bindTarget(outTgt)
        bindTex(0, hAT.tex, pToon.u("uBase"))
        bindTex(1, e2T.tex, pToon.u("uEdge"))
        bindTex(2, rawT.tex, pToon.u("uRaw"))
        GLES20.glUniform1f(pToon.u("p_levels"), max(2f, p.levels.roundToInt().toFloat()))
        GLES20.glUniform1f(pToon.u("p_ink"), p.ink)
        GLES20.glUniform1f(pToon.u("p_edge"), p.edge)
        GLES20.glUniform1f(pToon.u("p_mono"), p.mono)
        GLES20.glUniform1f(pToon.u("uCompare"), if (compare) 1f else 0f)
        GLES20.glUniform1f(pToon.u("uSplit"), split)
        GLES20.glUniform1f(pToon.u("uLineW"), computeLineWidth())
        drawQuad()
    }

    private fun blur2(a: Target, tmp: Target, passes: Int) {
        GLES20.glUseProgram(pBlur.id)
        repeat(passes) {
            bindTarget(tmp)
            bindTex(0, a.tex, pBlur.u("uSrc"))
            GLES20.glUniform2f(pBlur.u("uDir"), 1f / a.w, 0f)
            drawQuad()

            bindTarget(a)
            bindTex(0, tmp.tex, pBlur.u("uSrc"))
            GLES20.glUniform2f(pBlur.u("uDir"), 0f, 1f / a.h)
            drawQuad()
        }
    }

    private fun estimateAirlight(meanTgt: Target) {
        val buf = pixBuf ?: return
        buf.position(0)
        bindTarget(meanTgt)
        GLES20.glReadPixels(0, 0, sw, sh, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
        val hist = IntArray(256)
        val n = sw * sh
        for (i in 0 until n) {
            val g = buf.get(i * 4 + 1).toInt() and 0xFF
            hist[g]++
        }
        val want = (n * 0.995f).toInt()
        var acc = 0
        var v = 255
        for (k in 0..255) {
            acc += hist[k]
            if (acc >= want) {
                v = k
                break
            }
        }
        val est = max(0.25f, v / 255f)
        airA = if (airA < 0f) est else 0.8f * airA + 0.2f * est
    }

    private fun computeLineWidth(): Float {
        if (imgW <= 0 || imgH <= 0) return 0.002f
        val dispScale = min(viewW.toFloat() / imgW, viewH.toFloat() / imgH).coerceAtLeast(0.01f)
        return max(1f, 2f / dispScale) / imgW.toFloat()
    }

    private fun ensureBuffers(w: Int, h: Int) {
        if (raw != null && imgW == w && imgH == h) return
        freeBuffers()
        imgW = w
        imgH = h
        sw = max(1, ceil(w / 8.0).toInt())
        sh = max(1, ceil(h / 8.0).toInt())
        hw = max(1, ceil(w / 2.0).toInt())
        hh = max(1, ceil(h / 2.0).toInt())

        raw = newTarget(w, h)
        accA = newTarget(w, h)
        accB = newTarget(w, h)
        mean = newTarget(sw, sh)
        meanT = newTarget(sw, sh)
        dev = newTarget(sw, sh)
        devT = newTarget(sw, sh)
        enh = newTarget(w, h)
        out = newTarget(w, h)
        hA = newTarget(hw, hh)
        hB = newTarget(hw, hh)
        st = newTarget(hw, hh)
        stT = newTarget(hw, hh)
        e1 = newTarget(hw, hh)
        e2 = newTarget(hw, hh)

        pixBuf = ByteBuffer.allocateDirect(sw * sh * 4).order(ByteOrder.nativeOrder())
        resetAcc = true
        onFrameGeometry(imgW, imgH, viewW, viewH)
    }

    private fun freeBuffers() {
        listOf(raw, accA, accB, mean, meanT, dev, devT, enh, out, hA, hB, st, stT, e1, e2).forEach { t ->
            if (t != null) {
                GLES20.glDeleteTextures(1, intArrayOf(t.tex), 0)
                GLES20.glDeleteFramebuffers(1, intArrayOf(t.fbo), 0)
            }
        }
        clearTargetRefs()
    }

    private fun clearTargetRefs() {
        raw = null; accA = null; accB = null
        mean = null; meanT = null; dev = null; devT = null
        enh = null; out = null
        hA = null; hB = null; st = null; stT = null; e1 = null; e2 = null
    }

    private fun newTarget(w: Int, h: Int): Target {
        val texArr = IntArray(1)
        GLES20.glGenTextures(1, texArr, 0)
        val tex = texArr[0]
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null)

        val fboArr = IntArray(1)
        GLES20.glGenFramebuffers(1, fboArr, 0)
        val fbo = fboArr[0]
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, tex, 0)
        return Target(tex, fbo, w, h)
    }

    private fun bindTarget(t: Target?) {
        if (t != null) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, t.fbo)
            GLES20.glViewport(0, 0, t.w, t.h)
        } else {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
            GLES20.glViewport(0, 0, viewW, viewH)
        }
    }

    private fun bindTex(unit: Int, tex: Int, loc: Int) {
        if (loc < 0) return
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
        GLES20.glUniform1i(loc, unit)
    }

    private fun drawQuad() {
        quadBuf.position(0)
        GLES20.glEnableVertexAttribArray(0)
        GLES20.glVertexAttribPointer(0, 2, GLES20.GL_FLOAT, false, 0, quadBuf)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
    }

    private fun compileShader(type: Int, src: String): Int {
        val id = GLES20.glCreateShader(type)
        GLES20.glShaderSource(id, src)
        GLES20.glCompileShader(id)
        val ok = IntArray(1)
        GLES20.glGetShaderiv(id, GLES20.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES20.glGetShaderInfoLog(id)
            GLES20.glDeleteShader(id)
            throw RuntimeException("GLSL compile error: $log")
        }
        return id
    }

    private fun buildProgram(vs: String, fs: String): Program {
        val prog = GLES20.glCreateProgram()
        val vsh = compileShader(GLES20.GL_VERTEX_SHADER, vs)
        val fsh = compileShader(GLES20.GL_FRAGMENT_SHADER, fs)
        GLES20.glAttachShader(prog, vsh)
        GLES20.glAttachShader(prog, fsh)
        GLES20.glBindAttribLocation(prog, 0, "p")
        GLES20.glLinkProgram(prog)
        val ok = IntArray(1)
        GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES20.glGetProgramInfoLog(prog)
            GLES20.glDeleteProgram(prog)
            throw RuntimeException("GLSL link error: $log")
        }
        GLES20.glDeleteShader(vsh)
        GLES20.glDeleteShader(fsh)

        val countArr = IntArray(1)
        GLES20.glGetProgramiv(prog, GLES20.GL_ACTIVE_UNIFORMS, countArr, 0)
        val uniforms = HashMap<String, Int>(countArr[0])
        val sizeArr = IntArray(1)
        val typeArr = IntArray(1)
        for (i in 0 until countArr[0]) {
            val name = GLES20.glGetActiveUniform(prog, i, sizeArr, 0, typeArr, 0)
            uniforms[name] = GLES20.glGetUniformLocation(prog, name)
        }
        return Program(prog, uniforms)
    }

    fun release() {
        try {
            surfaceTexture?.release()
        } catch (_: Exception) {}
        surfaceTexture = null
    }

    companion object {
        private const val TAG = "FogGLRenderer"

        fun capSize(w: Int, h: Int, maxLongSide: Int): Pair<Int, Int> {
            if (w <= 0 || h <= 0) return Pair(8, 8)
            val s = min(1f, maxLongSide.toFloat() / max(w, h).toFloat())
            return Pair(max(8, (w * s).roundToInt()), max(8, (h * s).roundToInt()))
        }

        /**
         * Shared display rect calculation used by OpenGL display pass, FogSurfaceView,
         * and DetectionOverlayView so Red/Green boxes stay pixel-locked to cars.
         * Uses centerCrop (max scale) when fillScreen=true for true edge-to-edge full-screen camera,
         * and fitCenter (min scale) when fillScreen=false for full uploaded photos.
         */
        fun computeDisplayRect(
            viewW: Float,
            viewH: Float,
            imgW: Float,
            imgH: Float,
            zoom: Float,
            panX: Float,
            panY: Float,
            fillScreen: Boolean = true
        ): RectF {
            if (imgW <= 0f || imgH <= 0f || viewW <= 0f || viewH <= 0f) {
                return RectF(0f, 0f, viewW, viewH)
            }
            val scale = if (fillScreen) {
                max(viewW / imgW, viewH / imgH)
            } else {
                min(viewW / imgW, viewH / imgH)
            }
            val dw = imgW * scale * zoom
            val dh = imgH * scale * zoom
            val maxPanX = max(0f, (dw - viewW) * 0.5f)
            val maxPanY = max(0f, (dh - viewH) * 0.5f)
            val cx = panX.coerceIn(-maxPanX, maxPanX)
            val cy = panY.coerceIn(-maxPanY, maxPanY)
            val left = (viewW - dw) * 0.5f + cx
            val top = (viewH - dh) * 0.5f + cy
            return RectF(left, top, left + dw, top + dh)
        }
    }
}
