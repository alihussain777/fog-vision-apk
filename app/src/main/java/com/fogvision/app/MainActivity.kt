package com.fogvision.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCharacteristics
import android.hardware.display.DisplayManager
import android.net.Uri
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.util.Size
import android.view.MotionEvent
import android.view.Surface
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.CheckBox
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.atan
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {

    private lateinit var glView: FogSurfaceView
    private lateinit var overlayView: DetectionOverlayView
    private lateinit var startScreen: ScrollView
    private lateinit var topBar: HorizontalScrollView
    private lateinit var tunePanel: ScrollView
    private lateinit var tuneContainer: LinearLayout
    private lateinit var hudPill: LinearLayout
    private lateinit var txtHudStatus: TextView
    private lateinit var txtFps: TextView
    private lateinit var txtStartError: TextView
    private lateinit var btnZoomReset: TextView
    private lateinit var btnCarDetect: TextView
    private lateinit var btnCompare: TextView
    private lateinit var btnTune: TextView

    private lateinit var presetButtons: Map<String, TextView>
    private val sliderWidgets = HashMap<String, Pair<SeekBar, TextView>>()

    private lateinit var renderer: FogGLRenderer
    private lateinit var detector: VehicleDetector
    private val aiExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val aiBusy = AtomicBoolean(false)
    private val mainHandler = Handler(Looper.getMainLooper())

    private var cameraProvider: ProcessCameraProvider? = null
    private var previewSurfaceTexture: SurfaceTexture? = null
    private var previewSurface: Surface? = null
    private var lastDisplayRotation = -1
    private var displayManager: DisplayManager? = null

    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) {}
        override fun onDisplayRemoved(displayId: Int) {}
        override fun onDisplayChanged(displayId: Int) {
            if (!inLiveMode || photoMode) return
            val curRot = windowManager.defaultDisplay.rotation
            if (curRot != lastDisplayRotation) {
                lastDisplayRotation = curRot
                applyRotationToRenderer(curRot)
                glView.resetZoom()
                if (ContextCompat.checkSelfPermission(this@MainActivity, Manifest.permission.CAMERA)
                    == PackageManager.PERMISSION_GRANTED
                ) {
                    bindCamera()
                }
            }
        }
    }

    private var currentPreset = "dense"
    private var fogParams = FogParams.preset("dense")
    private var detConfig = DetectorConfig()
    private var compareOn = false
    private var splitPos = 0.5f
    private var uiVisible = true
    private var inLiveMode = false
    private var photoMode = false
    private var dialogOpen = false
    private var activePhoto: Bitmap? = null

    private val idleHideRunnable = Runnable {
        if (inLiveMode && !dialogOpen && tunePanel.visibility != View.VISIBLE) {
            setUiVisible(false)
        }
    }

    private val cameraPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            txtStartError.visibility = View.GONE
            enterCameraMode()
        } else {
            txtStartError.text = getString(R.string.camera_permission_denied)
            txtStartError.visibility = View.VISIBLE
        }
    }

    private val pickPhotoLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            openPhoto(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            window.attributes = window.attributes.apply {
                layoutInDisplayCutoutMode =
                    WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
        setContentView(R.layout.activity_main)

        currentPreset = AppPrefs.loadPreset(this)
        fogParams = AppPrefs.loadParams(this)
        splitPos = AppPrefs.loadSplit(this)
        detConfig = AppPrefs.loadDetector(this)

        detector = VehicleDetector(this).apply { config = detConfig }
        displayManager = getSystemService(DISPLAY_SERVICE) as? DisplayManager

        bindViews()
        setupEdgeToEdgeInsets()
        setupGL()
        buildTuneSliders()
        wireControls()
        refreshPresetUi()
        refreshDetectorUi()
    }

    private fun bindViews() {
        glView = findViewById(R.id.glView)
        overlayView = findViewById(R.id.overlayView)
        startScreen = findViewById(R.id.startScreen)
        topBar = findViewById(R.id.topBar)
        tunePanel = findViewById(R.id.tunePanel)
        tuneContainer = findViewById(R.id.tuneContainer)
        hudPill = findViewById(R.id.hudPill)
        txtHudStatus = findViewById(R.id.txtHudStatus)
        txtFps = findViewById(R.id.txtFps)
        txtStartError = findViewById(R.id.txtStartError)
        btnZoomReset = findViewById(R.id.btnZoomReset)
        btnCarDetect = findViewById(R.id.btnCarDetect)
        btnCompare = findViewById(R.id.btnCompare)
        btnTune = findViewById(R.id.btnTune)

        presetButtons = mapOf(
            "dense" to findViewById(R.id.pDense),
            "light" to findViewById(R.id.pLight),
            "lane" to findViewById(R.id.pLane),
            "night" to findViewById(R.id.pNight),
            "toon" to findViewById(R.id.pToon),
            "off" to findViewById(R.id.pOff)
        )
    }

    private fun setupEdgeToEdgeInsets() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        ViewCompat.setOnApplyWindowInsetsListener(topBar) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            val d = resources.displayMetrics.density
            v.setPadding(
                (10 * d).toInt() + sys.left,
                (8 * d).toInt() + sys.top,
                (10 * d).toInt() + sys.right,
                (8 * d).toInt()
            )
            insets
        }
        ViewCompat.setOnApplyWindowInsetsListener(hudPill) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val lp = v.layoutParams as android.widget.FrameLayout.LayoutParams
            lp.bottomMargin = (14 * resources.displayMetrics.density).toInt() + sys.bottom
            v.layoutParams = lp
            insets
        }
    }

    private fun setupGL() {
        renderer = FogGLRenderer(
            onSurfaceReady = { st ->
                previewSurfaceTexture = st
                mainHandler.post {
                    if (inLiveMode && !photoMode) {
                        bindCamera()
                    }
                }
            },
            onFps = { fps ->
                mainHandler.post {
                    txtFps.text = "$fps fps"
                }
            },
            onFrameGeometry = { imgW, imgH, _, _ ->
                mainHandler.post {
                    overlayView.setDisplayTransform(imgW, imgH, glView.zoom, glView.panX, glView.panY, renderer.fillScreen)
                }
            }
        )
        renderer.params = fogParams
        renderer.split = splitPos
        renderer.compare = compareOn

        glView.fogRenderer = renderer
        glView.setRenderer(renderer)
        glView.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY

        glView.onSingleTap = {
            if (inLiveMode) {
                setUiVisible(!uiVisible)
            }
        }
        glView.onZoomChanged = { z ->
            if (z > 1.02f) {
                btnZoomReset.visibility = if (uiVisible) View.VISIBLE else View.GONE
                btnZoomReset.text = String.format("%.1fx  \u2715", z)
            } else {
                btnZoomReset.visibility = View.GONE
            }
        }
        glView.onTransformChanged = { z, px, py ->
            val (iw, ih) = renderer.currentImageSize()
            overlayView.setDisplayTransform(iw, ih, z, px, py, renderer.fillScreen)
            scheduleIdleHide()
        }
        glView.onSplitChanged = { s ->
            splitPos = s
            AppPrefs.saveFog(this, currentPreset, fogParams, splitPos)
            scheduleIdleHide()
        }
    }

    private fun wireControls() {
        findViewById<View>(R.id.btnStart).setOnClickListener {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED
            ) {
                enterCameraMode()
            } else {
                cameraPermLauncher.launch(Manifest.permission.CAMERA)
            }
        }

        findViewById<View>(R.id.btnStartPhoto).setOnClickListener {
            pickPhotoLauncher.launch("image/*")
        }
        findViewById<View>(R.id.btnPhoto).setOnClickListener {
            pickPhotoLauncher.launch("image/*")
            scheduleIdleHide()
        }

        findViewById<View>(R.id.btnStartFeedback).setOnClickListener { showFeedbackDialog() }
        findViewById<View>(R.id.btnFeedbackLive).setOnClickListener {
            showFeedbackDialog()
            scheduleIdleHide()
        }

        findViewById<View>(R.id.btnHome).setOnClickListener { returnToStartScreen() }

        btnZoomReset.setOnClickListener { glView.resetZoom() }

        btnCarDetect.setOnClickListener {
            detConfig.enabled = !detConfig.enabled
            detector.config = detConfig
            AppPrefs.saveDetector(this, detConfig)
            if (!detConfig.enabled) {
                overlayView.clear()
            } else if (photoMode && activePhoto != null) {
                runPhotoDetection(activePhoto!!)
            }
            refreshDetectorUi()
            scheduleIdleHide()
        }

        findViewById<View>(R.id.btnDetSettings).setOnClickListener {
            showDetectorSettingsDialog()
            scheduleIdleHide()
        }

        for ((id, view) in presetButtons) {
            view.setOnClickListener {
                currentPreset = id
                fogParams = FogParams.preset(id)
                renderer.params = fogParams
                syncTuneSliders()
                refreshPresetUi()
                AppPrefs.saveFog(this, currentPreset, fogParams, splitPos)
                scheduleIdleHide()
            }
        }

        btnCompare.setOnClickListener {
            compareOn = !compareOn
            renderer.compare = compareOn
            refreshPresetUi()
            scheduleIdleHide()
        }

        btnTune.setOnClickListener {
            val open = tunePanel.visibility != View.VISIBLE
            tunePanel.visibility = if (open) View.VISIBLE else View.GONE
            refreshPresetUi()
            scheduleIdleHide()
        }

        findViewById<View>(R.id.btnCloseTune).setOnClickListener {
            tunePanel.visibility = View.GONE
            refreshPresetUi()
            scheduleIdleHide()
        }
    }

    private fun buildTuneSliders() {
        val d = resources.displayMetrics.density
        for (spec in FogParams.SPECS) {
            val header = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, (6 * d).toInt(), 0, 0)
            }
            val label = TextView(this).apply {
                text = spec.label
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_primary))
                textSize = 12.5f
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }
            val valTxt = TextView(this).apply {
                setTextColor(ContextCompat.getColor(this@MainActivity, R.color.amber))
                textSize = 12.5f
            }
            header.addView(label)
            header.addView(valTxt)

            val steps = ((spec.max - spec.min) / spec.step).roundToInt().coerceAtLeast(1)
            val seek = SeekBar(this).apply {
                max = steps
                setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                        if (!fromUser) return
                        val v = spec.min + progress * spec.step
                        fogParams.set(spec.key, v)
                        valTxt.text = formatVal(v, spec.step)
                        currentPreset = "custom"
                        renderer.params = fogParams
                        refreshPresetUi()
                        AppPrefs.saveFog(this@MainActivity, currentPreset, fogParams, splitPos)
                    }
                    override fun onStartTrackingTouch(sb: SeekBar?) {
                        mainHandler.removeCallbacks(idleHideRunnable)
                    }
                    override fun onStopTrackingTouch(sb: SeekBar?) {
                        scheduleIdleHide()
                    }
                })
            }

            tuneContainer.addView(header)
            tuneContainer.addView(seek)
            sliderWidgets[spec.key] = Pair(seek, valTxt)
        }
        syncTuneSliders()
    }

    private fun syncTuneSliders() {
        for (spec in FogParams.SPECS) {
            val pair = sliderWidgets[spec.key] ?: continue
            val v = fogParams.get(spec.key).coerceIn(spec.min, spec.max)
            pair.first.progress = ((v - spec.min) / spec.step).roundToInt()
            pair.second.text = formatVal(v, spec.step)
        }
    }

    private fun formatVal(v: Float, step: Float): String =
        if (step >= 1f) v.roundToInt().toString() else String.format("%.2f", v)

    private fun refreshPresetUi() {
        for ((id, tv) in presetButtons) {
            val active = id == currentPreset
            tv.setBackgroundResource(if (active) R.drawable.bg_chip_active else R.drawable.bg_chip)
            tv.setTextColor(
                ContextCompat.getColor(this, if (active) R.color.black else R.color.text_primary)
            )
        }
        btnCompare.setBackgroundResource(if (compareOn) R.drawable.bg_chip_active else R.drawable.bg_chip)
        btnCompare.setTextColor(
            ContextCompat.getColor(this, if (compareOn) R.color.black else R.color.text_primary)
        )
        val tuneOpen = tunePanel.visibility == View.VISIBLE
        btnTune.setBackgroundResource(if (tuneOpen) R.drawable.bg_chip_active else R.drawable.bg_chip)
        btnTune.setTextColor(
            ContextCompat.getColor(this, if (tuneOpen) R.color.black else R.color.text_primary)
        )
    }

    private fun refreshDetectorUi() {
        if (detConfig.enabled) {
            btnCarDetect.text = "Car Detect: ON"
            btnCarDetect.setBackgroundResource(R.drawable.bg_chip_green)
            btnCarDetect.setTextColor(Color.rgb(4, 24, 12))
            if (inLiveMode) hudPill.visibility = View.VISIBLE
        } else {
            btnCarDetect.text = "Car Detect: OFF"
            btnCarDetect.setBackgroundResource(R.drawable.bg_chip)
            btnCarDetect.setTextColor(ContextCompat.getColor(this, R.color.text_primary))
            hudPill.visibility = View.GONE
        }
        overlayView.updateSettings(detConfig.enabled, detConfig.showDistanceLabel, detConfig.dangerDistanceMeters)
    }

    private fun enterCameraMode() {
        photoMode = false
        inLiveMode = true
        activePhoto = null
        detector.resetTracking()
        overlayView.clear()
        renderer.clearPhotoMode()
        startScreen.visibility = View.GONE
        setFullscreenBars(true)
        setUiVisible(true)
        refreshDetectorUi()
        glView.resetZoom()
        if (previewSurfaceTexture != null) {
            bindCamera()
        }
    }

    private fun returnToStartScreen() {
        inLiveMode = false
        photoMode = false
        mainHandler.removeCallbacks(idleHideRunnable)
        unbindCamera()
        overlayView.clear()
        topBar.visibility = View.GONE
        tunePanel.visibility = View.GONE
        hudPill.visibility = View.GONE
        btnZoomReset.visibility = View.GONE
        startScreen.visibility = View.VISIBLE
        setFullscreenBars(false)
    }

    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        if (inLiveMode && uiVisible && !dialogOpen) {
            scheduleIdleHide()
        }
        return super.dispatchTouchEvent(ev)
    }

    private fun setUiVisible(visible: Boolean) {
        uiVisible = visible
        if (visible) {
            topBar.animate().cancel()
            topBar.visibility = View.VISIBLE
            topBar.animate().alpha(1f).setDuration(200L).start()

            if (glView.zoom > 1.02f) {
                btnZoomReset.animate().cancel()
                btnZoomReset.visibility = View.VISIBLE
                btnZoomReset.animate().alpha(1f).setDuration(200L).start()
            }
            if (detConfig.enabled && inLiveMode) {
                hudPill.animate().cancel()
                hudPill.visibility = View.VISIBLE
                hudPill.animate().alpha(1f).setDuration(200L).start()
            }
            scheduleIdleHide()
        } else {
            mainHandler.removeCallbacks(idleHideRunnable)
            topBar.animate().cancel()
            topBar.animate().alpha(0f).setDuration(280L).withEndAction {
                if (!uiVisible) topBar.visibility = View.GONE
            }.start()

            if (tunePanel.visibility == View.VISIBLE) {
                tunePanel.animate().cancel()
                tunePanel.animate().alpha(0f).setDuration(220L).withEndAction {
                    if (!uiVisible) {
                        tunePanel.visibility = View.GONE
                        tunePanel.alpha = 1f
                    }
                }.start()
            }

            if (btnZoomReset.visibility == View.VISIBLE) {
                btnZoomReset.animate().cancel()
                btnZoomReset.animate().alpha(0f).setDuration(240L).withEndAction {
                    if (!uiVisible) btnZoomReset.visibility = View.GONE
                }.start()
            }
            // Hide HUD pill too if detector is OFF; keep clean translucent readout when ON
            if (!detConfig.enabled) {
                hudPill.visibility = View.GONE
            } else {
                hudPill.animate().alpha(0.75f).setDuration(280L).start()
            }
        }
    }

    private fun scheduleIdleHide() {
        mainHandler.removeCallbacks(idleHideRunnable)
        if (inLiveMode && uiVisible && !dialogOpen) {
            mainHandler.postDelayed(idleHideRunnable, 8000L)
        }
    }

    private fun setFullscreenBars(on: Boolean) {
        val ctrl = WindowInsetsControllerCompat(window, window.decorView)
        if (on) {
            ctrl.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            ctrl.hide(WindowInsetsCompat.Type.systemBars())
        } else {
            ctrl.show(WindowInsetsCompat.Type.systemBars())
        }
    }

    private fun applyRotationToRenderer(rot: Int) {
        renderer.extraRotDeg = when (rot) {
            Surface.ROTATION_90 -> 90f
            Surface.ROTATION_180 -> 180f
            Surface.ROTATION_270 -> 270f
            else -> 0f
        }
    }

    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    private fun bindCamera() {
        val st = previewSurfaceTexture ?: return
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                cameraProvider = provider
                provider.unbindAll()

                val rot = windowManager.defaultDisplay.rotation
                lastDisplayRotation = rot
                applyRotationToRenderer(rot)
                val isPortrait = rot == Surface.ROTATION_0 || rot == Surface.ROTATION_180

                val preview = Preview.Builder()
                    .setTargetAspectRatio(AspectRatio.RATIO_16_9)
                    .setTargetRotation(rot)
                    .build()

                preview.setSurfaceProvider { req ->
                    val res = req.resolution
                    st.setDefaultBufferSize(res.width, res.height)
                    // Match upright raw FBO orientation to current screen orientation
                    val curRot = windowManager.defaultDisplay.rotation
                    applyRotationToRenderer(curRot)
                    val curPortrait = curRot == Surface.ROTATION_0 || curRot == Surface.ROTATION_180
                    if (curPortrait && res.width > res.height) {
                        renderer.setCameraSourceSize(res.height, res.width)
                    } else if (!curPortrait && res.height > res.width) {
                        renderer.setCameraSourceSize(res.height, res.width)
                    } else {
                        renderer.setCameraSourceSize(res.width, res.height)
                    }
                    previewSurface?.release()
                    val surf = Surface(st)
                    previewSurface = surf
                    req.provideSurface(surf, ContextCompat.getMainExecutor(this)) {
                        surf.release()
                    }
                }

                val analysis = ImageAnalysis.Builder()
                    .setTargetAspectRatio(AspectRatio.RATIO_16_9)
                    .setTargetRotation(rot)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()

                analysis.setAnalyzer(aiExecutor) { proxy ->
                    processAnalysisFrame(proxy)
                }

                val camera = provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analysis
                )

                // Extract real sensor FOV for accurate distance-in-meters calculation
                try {
                    val info = Camera2CameraInfo.from(camera.cameraInfo)
                    val sensorSize = info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                    val focalLengths = info.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                    if (sensorSize != null && focalLengths != null && focalLengths.isNotEmpty()) {
                        val fl = focalLengths[0]
                        val longFov = (2.0 * atan((sensorSize.width / (2.0 * fl))) * 180.0 / Math.PI).toFloat()
                        val shortFov = (2.0 * atan((sensorSize.height / (2.0 * fl))) * 180.0 / Math.PI).toFloat()
                        val rot = windowManager.defaultDisplay.rotation
                        val isPortrait = rot == Surface.ROTATION_0 || rot == Surface.ROTATION_180
                        detector.hFovDeg = if (isPortrait) shortFov else longFov
                        detector.vFovDeg = if (isPortrait) longFov else shortFov
                    }
                } catch (e: Exception) {
                    Log.w(TAG, "Using default FOV", e)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Camera bind failed", e)
                txtStartError.text = "Could not start camera: ${e.message}"
                txtStartError.visibility = View.VISIBLE
                returnToStartScreen()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun unbindCamera() {
        try {
            cameraProvider?.unbindAll()
        } catch (_: Exception) {}
        previewSurface?.release()
        previewSurface = null
    }

    private fun processAnalysisFrame(proxy: ImageProxy) {
        if (!detConfig.enabled || photoMode || !inLiveMode) {
            proxy.close()
            return
        }
        if (!aiBusy.compareAndSet(false, true)) {
            proxy.close()
            return
        }
        try {
            val rawBmp = proxy.toBitmap()
            val rotDeg = proxy.imageInfo.rotationDegrees
            proxy.close()

            val upright = VehicleDetector.rotateBitmapIfNeeded(rawBmp, rotDeg)
            val result = detector.detectLive(upright)
            upright.recycle()

            mainHandler.post {
                if (inLiveMode && !photoMode && detConfig.enabled) {
                    overlayView.setDetectionFrame(result, isPhoto = false)
                    updateHudSummary(result)
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Analysis error", e)
            mainHandler.post {
                if (inLiveMode && detConfig.enabled) {
                    txtHudStatus.text = "Detector err: ${e.javaClass.simpleName}"
                    txtHudStatus.setTextColor(Color.rgb(255, 140, 90))
                }
            }
            try { proxy.close() } catch (_: Exception) {}
        } finally {
            aiBusy.set(false)
        }
    }

    private fun openPhoto(uri: Uri) {
        try {
            val stream = contentResolver.openInputStream(uri) ?: return
            val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
            val decoded = BitmapFactory.decodeStream(stream, null, opts)
            stream.close()
            if (decoded == null) {
                Toast.makeText(this, "Could not open image.", Toast.LENGTH_SHORT).show()
                return
            }
            val capped = VehicleDetector.fitCenterBitmap(decoded, 1280)
            if (capped !== decoded) decoded.recycle()

            unbindCamera()
            photoMode = true
            inLiveMode = true
            activePhoto = capped
            detector.hFovDeg = 62f
            detector.vFovDeg = 46f

            startScreen.visibility = View.GONE
            setFullscreenBars(true)
            setUiVisible(true)
            glView.resetZoom()
            renderer.setPhoto(capped)
            overlayView.clear()
            refreshDetectorUi()

            if (detConfig.enabled) {
                runPhotoDetection(capped)
            }
        } catch (e: Exception) {
            Toast.makeText(this, "Error reading photo: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun runPhotoDetection(bmp: Bitmap) {
        txtHudStatus.text = "Scanning vehicles..."
        txtHudStatus.setTextColor(ContextCompat.getColor(this, R.color.amber))
        hudPill.visibility = View.VISIBLE
        aiExecutor.execute {
            val res = detector.detectPhoto(bmp)
            mainHandler.post {
                if (photoMode && inLiveMode && detConfig.enabled) {
                    overlayView.setDetectionFrame(res, isPhoto = true)
                    updateHudSummary(res)
                }
            }
        }
    }

    private fun updateHudSummary(df: DetectionFrame) {
        if (df.vehicles.isEmpty()) {
            txtHudStatus.text = "No vehicles  \u00B7  ${df.modelName} ${df.inferenceMs}ms"
            txtHudStatus.setTextColor(ContextCompat.getColor(this, R.color.text_secondary))
            return
        }
        val redCount = df.vehicles.count { it.isDanger || it.distanceMeters < detConfig.dangerDistanceMeters }
        val greenCount = df.vehicles.size - redCount
        val nearest = df.vehicles.minByOrNull { it.distanceMeters }!!
        val distStr = String.format("%.1fm", nearest.distanceMeters)
        val alert = if (nearest.isDanger || nearest.distanceMeters < detConfig.dangerDistanceMeters) " \u25B2" else ""
        txtHudStatus.text = "Nearest: $distStr (${nearest.kind.label})$alert  \u00B7  R:$redCount G:$greenCount  \u00B7  ${df.modelName} ${df.inferenceMs}ms"
        txtHudStatus.setTextColor(
            if (redCount > 0) Color.rgb(255, 90, 90) else Color.rgb(42, 240, 128)
        )
    }

    private fun showDetectorSettingsDialog() {
        val view = layoutInflater.inflate(R.layout.dialog_detector_settings, null)
        val switchEnabled = view.findViewById<SwitchCompat>(R.id.switchDetEnabled)
        val txtToggleLabel = view.findViewById<TextView>(R.id.txtDetToggleLabel)
        val seekDanger = view.findViewById<SeekBar>(R.id.seekDangerDist)
        val txtDanger = view.findViewById<TextView>(R.id.txtDangerDistVal)
        val seekCalib = view.findViewById<SeekBar>(R.id.seekCalib)
        val txtCalib = view.findViewById<TextView>(R.id.txtCalibVal)
        val seekConf = view.findViewById<SeekBar>(R.id.seekConf)
        val txtConf = view.findViewById<TextView>(R.id.txtConfVal)
        val chkLite2 = view.findViewById<CheckBox>(R.id.chkLite2)
        val chkDehazeAi = view.findViewById<CheckBox>(R.id.chkDehazeAi)
        val chkZoomScan = view.findViewById<CheckBox>(R.id.chkZoomScan)
        val chkOthers = view.findViewById<CheckBox>(R.id.chkOthers)
        val chkShowMeters = view.findViewById<CheckBox>(R.id.chkShowMeters)
        val btnApply = view.findViewById<View>(R.id.btnDetDone)

        fun updateToggleLabel(on: Boolean) {
            txtToggleLabel.text = if (on) "Car Detector: ON" else "Car Detector: OFF"
            txtToggleLabel.setTextColor(
                if (on) Color.rgb(42, 240, 128) else ContextCompat.getColor(this, R.color.text_secondary)
            )
        }
        switchEnabled.isChecked = detConfig.enabled
        updateToggleLabel(detConfig.enabled)
        switchEnabled.setOnCheckedChangeListener { _, isChecked -> updateToggleLabel(isChecked) }

        seekDanger.progress = (detConfig.dangerDistanceMeters - 8f).roundToInt().coerceIn(0, 37)
        txtDanger.text = String.format("%.1f m", 8f + seekDanger.progress)
        seekDanger.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                txtDanger.text = String.format("%.1f m", 8f + p)
            }
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })

        seekCalib.progress = ((detConfig.distanceCalibration - 0.6f) * 100f).roundToInt().coerceIn(0, 100)
        txtCalib.text = String.format("%.2fx", 0.6f + seekCalib.progress / 100f)
        seekCalib.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                txtCalib.text = String.format("%.2fx", 0.6f + p / 100f)
            }
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })

        seekConf.progress = ((detConfig.minConfidence - 0.15f) * 100f).roundToInt().coerceIn(0, 50)
        txtConf.text = String.format("%.2f", 0.15f + seekConf.progress / 100f)
        seekConf.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                txtConf.text = String.format("%.2f", 0.15f + p / 100f)
            }
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })

        chkLite2.isChecked = detConfig.highAccuracyModel
        chkDehazeAi.isChecked = detConfig.dehazeBeforeAi
        chkZoomScan.isChecked = detConfig.zoomScanEnabled
        chkOthers.isChecked = detConfig.detectNonVehicles
        chkShowMeters.isChecked = detConfig.showDistanceLabel

        val dlg = AlertDialog.Builder(this)
            .setView(view)
            .create()
        dlg.window?.setBackgroundDrawableResource(android.R.color.transparent)

        dialogOpen = true
        mainHandler.removeCallbacks(idleHideRunnable)
        dlg.setOnDismissListener {
            dialogOpen = false
            scheduleIdleHide()
        }

        btnApply.setOnClickListener {
            detConfig.enabled = switchEnabled.isChecked
            detConfig.dangerDistanceMeters = 8f + seekDanger.progress
            detConfig.distanceCalibration = 0.6f + seekCalib.progress / 100f
            detConfig.minConfidence = 0.15f + seekConf.progress / 100f
            detConfig.highAccuracyModel = chkLite2.isChecked
            detConfig.dehazeBeforeAi = chkDehazeAi.isChecked
            detConfig.zoomScanEnabled = chkZoomScan.isChecked
            detConfig.detectNonVehicles = chkOthers.isChecked
            detConfig.showDistanceLabel = chkShowMeters.isChecked

            detector.config = detConfig
            AppPrefs.saveDetector(this, detConfig)
            if (!detConfig.enabled) {
                overlayView.clear()
            }
            refreshDetectorUi()
            if (photoMode && activePhoto != null && detConfig.enabled) {
                runPhotoDetection(activePhoto!!)
            }
            dlg.dismiss()
        }
        dlg.show()
    }

    private fun showFeedbackDialog() {
        val view = layoutInflater.inflate(R.layout.dialog_feedback, null)
        val stars = listOf(
            view.findViewById<ImageView>(R.id.star1),
            view.findViewById<ImageView>(R.id.star2),
            view.findViewById<ImageView>(R.id.star3),
            view.findViewById<ImageView>(R.id.star4),
            view.findViewById<ImageView>(R.id.star5)
        )
        var rating = 5
        fun renderStars() {
            stars.forEachIndexed { idx, iv ->
                iv.setImageResource(if (idx < rating) R.drawable.ic_star_filled else R.drawable.ic_star_outline)
            }
        }
        stars.forEachIndexed { idx, iv ->
            iv.setOnClickListener {
                rating = idx + 1
                renderStars()
            }
        }
        renderStars()

        val categories = arrayOf("Car Detector", "Distance Accuracy", "Fog Clarity", "Bug Report", "Suggestion")
        val spinner = view.findViewById<Spinner>(R.id.spinnerCategory)
        spinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, categories)

        val editMsg = view.findViewById<EditText>(R.id.editFeedbackMessage)
        val editContact = view.findViewById<EditText>(R.id.editFeedbackContact)
        val txtCount = view.findViewById<TextView>(R.id.txtSavedCount)
        val count = FeedbackStore.count(this)
        txtCount.text = if (count > 0) "$count feedback note(s) saved offline on this device." else "Stored privately on this device (100% offline)."

        val dlg = AlertDialog.Builder(this)
            .setView(view)
            .create()
        dlg.window?.setBackgroundDrawableResource(android.R.color.transparent)
        dialogOpen = true
        mainHandler.removeCallbacks(idleHideRunnable)
        dlg.setOnDismissListener {
            dialogOpen = false
            scheduleIdleHide()
        }

        view.findViewById<View>(R.id.btnFeedbackSave).setOnClickListener {
            val msg = editMsg.text.toString().trim()
            if (msg.isEmpty()) {
                Toast.makeText(this, "Please write a short message first.", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            FeedbackStore.save(this, rating, spinner.selectedItem.toString(), msg, editContact.text.toString())
            Toast.makeText(this, "Feedback saved offline. Thank you!", Toast.LENGTH_SHORT).show()
            dlg.dismiss()
        }

        view.findViewById<View>(R.id.btnFeedbackShare).setOnClickListener {
            val msg = editMsg.text.toString().trim()
            if (msg.isEmpty()) {
                Toast.makeText(this, "Please write a short message first.", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            val entry = FeedbackStore.save(this, rating, spinner.selectedItem.toString(), msg, editContact.text.toString())
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_SUBJECT, "Fog Vision Feedback (${entry.category})")
                putExtra(Intent.EXTRA_TEXT, FeedbackStore.formatForShare(entry))
            }
            startActivity(Intent.createChooser(intent, "Share Feedback"))
            dlg.dismiss()
        }

        dlg.show()
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        glView.resetZoom()
        if (inLiveMode && !photoMode &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        ) {
            bindCamera()
        }
    }

    override fun onResume() {
        super.onResume()
        displayManager?.registerDisplayListener(displayListener, mainHandler)
        glView.onResume()
        if (inLiveMode && !photoMode &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        ) {
            bindCamera()
        }
    }

    override fun onPause() {
        super.onPause()
        displayManager?.unregisterDisplayListener(displayListener)
        mainHandler.removeCallbacks(idleHideRunnable)
        unbindCamera()
        glView.onPause()
    }

    override fun onDestroy() {
        super.onDestroy()
        unbindCamera()
        renderer.release()
        aiExecutor.execute { detector.close() }
        aiExecutor.shutdown()
    }

    companion object {
        private const val TAG = "FogVisionMain"
    }
}
