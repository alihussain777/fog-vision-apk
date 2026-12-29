package com.fogvision.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Rect
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.tan

enum class VehicleKind(val label: String, val isBig: Boolean, val widthM: Float, val heightM: Float) {
    SMALL_CAR("SMALL CAR", false, 1.72f, 1.46f),
    BIG_CAR("BIG CAR", true, 2.02f, 1.88f),
    TRUCK("TRUCK", true, 2.45f, 3.05f),
    BUS("BUS", true, 2.55f, 3.15f),
    MOTORCYCLE("BIKE", false, 0.80f, 1.25f),
    BICYCLE("CYCLE", false, 0.65f, 1.15f),
    PERSON("PERSON", false, 0.50f, 1.70f)
}

data class DetectedVehicle(
    val id: Int,
    val x: Float,              // normalized [0..1]
    val y: Float,
    val w: Float,
    val h: Float,
    val kind: VehicleKind,
    val score: Float,
    val distanceMeters: Float,
    val isDanger: Boolean,     // true = RED block, false = GREEN block
    val isApproaching: Boolean,
    val ttcSeconds: Float,     // 0 if not closing
    val vx: Float = 0f,        // normalized velocity per second (for 60fps smooth glide)
    val vy: Float = 0f,
    val vw: Float = 0f,
    val vh: Float = 0f,
    val timestampMs: Long = System.currentTimeMillis()
)

data class DetectionFrame(
    val vehicles: List<DetectedVehicle>,
    val inferenceMs: Long,
    val imgW: Int,
    val imgH: Int,
    val modelName: String
)

/**
 * Offline MediaPipe ObjectDetector (EfficientDet-Lite2 / Lite0) enhanced with:
 * 1) Fast adaptive fog-dehaze luminance stretch before inference
 * 2) Alternating full-frame + 2x center-road zoom crop for distant foggy cars
 * 3) Big Car (SUV/Van/Truck/Bus) vs Small Car (Sedan/Hatchback) classification using
 *    model class + real pixel aspect ratio + upper-box roof fullness cue + vote smoothing
 * 4) Pinhole-camera distance estimation in meters using real CameraX HFOV/VFOV +
 *    angle-weighted width/height fusion + temporal EMA smoothing
 * 5) Approaching/closing speed & TTC detection for Red/Green block safety alerts
 */
class VehicleDetector(private val context: Context) {

    @Volatile var config: DetectorConfig = DetectorConfig()
    @Volatile var hFovDeg: Float = 62f
    @Volatile var vFovDeg: Float = 48f

    private var detector: ObjectDetector? = null
    private var loadedLite2: Boolean? = null
    private var lastThreshold: Float = -1f
    private var lastIncludeOthers: Boolean? = null

    private var scanCounter = 0
    private var fullBoxes: List<RawBox> = emptyList()
    private var nearBoxes: List<RawBox> = emptyList()
    private var fullTimeMs = 0L
    private var nearTimeMs = 0L

    private var nextTrackId = 1
    private val tracks = ArrayList<Track>()

    private data class RawBox(
        val x: Float, val y: Float, val w: Float, val h: Float,
        val rawClass: String,
        val score: Float,
        val boxyScore: Float   // 0..1 roof/corner fullness cue from RGB frame
    )

    private data class HistPoint(val tSec: Double, val distM: Float, val boxH: Float)

    private class Track(
        val id: Int,
        var x: Float, var y: Float, var w: Float, var h: Float,
        var vx: Float = 0f, var vy: Float = 0f, var vw: Float = 0f, var vh: Float = 0f,
        var kind: VehicleKind,
        var score: Float,
        var distM: Float,
        var lastSeenMs: Long,
        var hits: Int = 1,
        var bigVotes: Int = 0,
        var smallVotes: Int = 0,
        var approaching: Boolean = false,
        var ttcSec: Float = 0f,
        val history: ArrayList<HistPoint> = ArrayList()
    )

    fun resetTracking() {
        synchronized(this) {
            tracks.clear()
            fullBoxes = emptyList()
            nearBoxes = emptyList()
            fullTimeMs = 0L
            nearTimeMs = 0L
            scanCounter = 0
        }
    }

    private fun ensureDetector(): ObjectDetector {
        val wantLite2 = config.highAccuracyModel
        val wantThresh = config.minConfidence.coerceIn(0.15f, 0.70f)
        val wantOthers = config.detectNonVehicles

        val cur = detector
        if (cur != null &&
            loadedLite2 == wantLite2 &&
            abs(lastThreshold - wantThresh) < 0.01f &&
            lastIncludeOthers == wantOthers
        ) {
            return cur
        }

        cur?.close()
        val modelAsset = if (wantLite2) "efficientdet_lite2.tflite" else "efficientdet_lite0.tflite"
        val allow = if (wantOthers) {
            listOf("car", "truck", "bus", "train", "motorcycle", "bicycle", "person")
        } else {
            listOf("car", "truck", "bus", "train")
        }

        val baseOptions = BaseOptions.builder()
            .setModelAssetPath(modelAsset)
            .setDelegate(Delegate.CPU)
            .build()

        val options = ObjectDetector.ObjectDetectorOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.IMAGE)
            .setScoreThreshold(wantThresh)
            .setMaxResults(18)
            .setCategoryAllowlist(allow)
            .build()

        val created = ObjectDetector.createFromOptions(context, options)
        detector = created
        loadedLite2 = wantLite2
        lastThreshold = wantThresh
        lastIncludeOthers = wantOthers
        return created
    }

    /**
     * Detect on a live camera frame (alternating full + 2x center zoom when enabled).
     */
    fun detectLive(srcBitmap: Bitmap, nowMs: Long = System.currentTimeMillis()): DetectionFrame {
        return synchronized(this) {
            val t0 = System.nanoTime()
            val det = ensureDetector()
            val origW = srcBitmap.width
            val origH = srcBitmap.height

            val workBitmap = if (config.dehazeBeforeAi) fastFogStretch(srcBitmap) else srcBitmap
            val workW = workBitmap.width
            val workH = workBitmap.height
            // Run full-frame scan 2 out of 3 frames for snappy tracking on moving cars;
            // run 2x center zoom crop every 3rd frame to catch distant cars in fog.
            val useZoom = config.zoomScanEnabled && (scanCounter % 3 == 2)
            scanCounter++

            if (useZoom && workW >= 120 && workH >= 120) {
                val zx = 0.22f
                val zy = 0.20f
                val zw = 0.56f
                val zh = 0.56f
                val cropX = (zx * workW).toInt().coerceIn(0, workW - 2)
                val cropY = (zy * workH).toInt().coerceIn(0, workH - 2)
                val cropW = (zw * workW).toInt().coerceIn(2, workW - cropX)
                val cropH = (zh * workH).toInt().coerceIn(2, workH - cropY)
                val cropBmp = Bitmap.createBitmap(workBitmap, cropX, cropY, cropW, cropH)
                val found = runSingle(det, cropBmp, cropW, cropH)
                cropBmp.recycle()

                nearBoxes = found
                    .filter { it.x > 0.02f && it.y > 0.02f && it.x + it.w < 0.98f && it.y + it.h < 0.98f }
                    .map { b ->
                        val gx = zx + b.x * zw
                        val gy = zy + b.y * zh
                        val gw = b.w * zw
                        val gh = b.h * zh
                        b.copy(
                            x = gx, y = gy, w = gw, h = gh,
                            boxyScore = measureBoxyUpperFill(workBitmap, gx, gy, gw, gh)
                        )
                    }
                nearTimeMs = nowMs
            } else {
                fullBoxes = runSingle(det, workBitmap, workW, workH)
                fullTimeMs = nowMs
            }

            if (workBitmap !== srcBitmap) workBitmap.recycle()

            val merged = ArrayList<RawBox>()
            if (nowMs - fullTimeMs < 1100L) merged.addAll(fullBoxes)
            if (config.zoomScanEnabled && nowMs - nearTimeMs < 1100L) merged.addAll(nearBoxes)

            val vehicles = updateTracks(merged, origW, origH, nowMs, isPhoto = false)
            val ms = (System.nanoTime() - t0) / 1_000_000L
            DetectionFrame(
                vehicles = vehicles,
                inferenceMs = ms,
                imgW = origW,
                imgH = origH,
                modelName = if (config.highAccuracyModel) "Lite2" else "Lite0"
            )
        }
    }

    /**
     * Thorough 2-pass detection on a static gallery photo (runs both full + center crop immediately).
     */
    fun detectPhoto(srcBitmap: Bitmap): DetectionFrame {
        return synchronized(this) {
            resetTracking()
            val t0 = System.nanoTime()
            val det = ensureDetector()
            val origW = srcBitmap.width
            val origH = srcBitmap.height

            val workBitmap = if (config.dehazeBeforeAi) fastFogStretch(srcBitmap) else srcBitmap
            val workW = workBitmap.width
            val workH = workBitmap.height
            val merged = ArrayList<RawBox>()

            // Pass 1: full image
            merged.addAll(runSingle(det, workBitmap, workW, workH))

            // Pass 2: center zoom crop for small/distant cars
            if (config.zoomScanEnabled && workW >= 160 && workH >= 160) {
                val zx = 0.22f
                val zy = 0.20f
                val zw = 0.56f
                val zh = 0.56f
                val cx = (zx * workW).toInt().coerceIn(0, workW - 2)
                val cy = (zy * workH).toInt().coerceIn(0, workH - 2)
                val cw = (zw * workW).toInt().coerceIn(2, workW - cx)
                val ch = (zh * workH).toInt().coerceIn(2, workH - cy)
                val cropBmp = Bitmap.createBitmap(workBitmap, cx, cy, cw, ch)
                val found = runSingle(det, cropBmp, cw, ch)
                cropBmp.recycle()
                for (b in found) {
                    if (b.x > 0.02f && b.y > 0.02f && b.x + b.w < 0.98f && b.y + b.h < 0.98f) {
                        val gx = zx + b.x * zw
                        val gy = zy + b.y * zh
                        val gw = b.w * zw
                        val gh = b.h * zh
                        merged.add(
                            b.copy(
                                x = gx, y = gy, w = gw, h = gh,
                                boxyScore = measureBoxyUpperFill(workBitmap, gx, gy, gw, gh)
                            )
                        )
                    }
                }
            }

            if (workBitmap !== srcBitmap) workBitmap.recycle()

            val nowMs = System.currentTimeMillis()
            val vehicles = updateTracks(merged, origW, origH, nowMs, isPhoto = true)
            val ms = (System.nanoTime() - t0) / 1_000_000L
            DetectionFrame(
                vehicles = vehicles,
                inferenceMs = ms,
                imgW = origW,
                imgH = origH,
                modelName = if (config.highAccuracyModel) "Lite2" else "Lite0"
            )
        }
    }

    private fun runSingle(det: ObjectDetector, bmp: Bitmap, w: Int, h: Int): List<RawBox> {
        return try {
            val mpImage = BitmapImageBuilder(bmp).build()
            val res = det.detect(mpImage)
            val fw = w.toFloat().coerceAtLeast(1f)
            val fh = h.toFloat().coerceAtLeast(1f)
            res.detections().mapNotNull { d ->
                val cat = d.categories().firstOrNull() ?: return@mapNotNull null
                val bb = d.boundingBox()
                val bx = (bb.left / fw).coerceIn(0f, 1f)
                val by = (bb.top / fh).coerceIn(0f, 1f)
                val bw = (bb.width() / fw).coerceIn(0.01f, 1f - bx)
                val bh = (bb.height() / fh).coerceIn(0.01f, 1f - by)
                RawBox(
                    x = bx, y = by, w = bw, h = bh,
                    rawClass = cat.categoryName().lowercase(),
                    score = cat.score(),
                    boxyScore = measureBoxyUpperFill(bmp, bx, by, bw, bh)
                )
            }
        } catch (e: Exception) {
            Log.e(TAG, "Detection error", e)
            emptyList()
        }
    }

    /**
     * Classifies whether a "car" detection is BIG (SUV/Van/Jeep/Pickup) vs SMALL (Sedan/Hatchback/Compact),
     * combining real pixel aspect ratio with roof/upper-corner visual fullness.
     */
    private fun classifyKind(b: RawBox, imgW: Int, imgH: Int): VehicleKind {
        return when (b.rawClass) {
            "truck", "train" -> VehicleKind.TRUCK
            "bus" -> VehicleKind.BUS
            "motorcycle" -> VehicleKind.MOTORCYCLE
            "bicycle" -> VehicleKind.BICYCLE
            "person" -> VehicleKind.PERSON
            else -> {
                val pw = (b.w * imgW).coerceAtLeast(1f)
                val ph = (b.h * imgH).coerceAtLeast(1f)
                val hOverW = ph / pw
                val wOverH = pw / ph

                // Rear / front view (roughly square-ish box)
                if (wOverH < 1.55f) {
                    // Tall box OR moderately tall + boxy upper corners (SUV/Van/MPV)
                    if (hOverW >= 0.90f || (hOverW >= 0.78f && b.boxyScore >= 0.56f)) {
                        VehicleKind.BIG_CAR
                    } else {
                        VehicleKind.SMALL_CAR
                    }
                } else {
                    // Side / angled view: sedans are long & sleek (hOverW ~0.32-0.44);
                    // SUVs/vans/pickups are taller relative to length (hOverW >= 0.46)
                    if (hOverW >= 0.47f || (hOverW >= 0.43f && b.boxyScore >= 0.58f)) {
                        VehicleKind.BIG_CAR
                    } else {
                        VehicleKind.SMALL_CAR
                    }
                }
            }
        }
    }

    /**
     * Samples upper-left / upper-right roof corners vs center body inside the bounding box.
     * Boxy SUVs/vans/trucks fill the upper corners strongly; sloped sedans leave more background.
     */
    private fun measureBoxyUpperFill(bmp: Bitmap, nx: Float, ny: Float, nw: Float, nh: Float): Float {
        val bw = bmp.width
        val bh = bmp.height
        val x0 = (nx * bw).toInt().coerceIn(0, bw - 1)
        val y0 = (ny * bh).toInt().coerceIn(0, bh - 1)
        val x1 = ((nx + nw) * bw).toInt().coerceIn(x0, bw - 1)
        val y1 = ((ny + nh) * bh).toInt().coerceIn(y0, bh - 1)
        val boxW = x1 - x0
        val boxH = y1 - y0
        if (boxW < 18 || boxH < 18) return 0.5f

        return try {
            fun avgRgb(px: Int, py: Int): FloatArray {
                val c = bmp.getPixel(px.coerceIn(0, bw - 1), py.coerceIn(0, bh - 1))
                return floatArrayOf(Color.red(c).toFloat(), Color.green(c).toFloat(), Color.blue(c).toFloat())
            }
            fun diff(a: FloatArray, b: FloatArray): Float =
                (abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])) / (3f * 255f)

            val center = avgRgb(x0 + boxW / 2, y0 + (boxH * 0.55f).toInt())
            val skyLeft = avgRgb(max(0, x0 - 4), max(0, y0 + (boxH * 0.08f).toInt()))
            val skyRight = avgRgb(min(bw - 1, x1 + 4), max(0, y0 + (boxH * 0.08f).toInt()))

            val cLeft = avgRgb(x0 + (boxW * 0.14f).toInt(), y0 + (boxH * 0.16f).toInt())
            val cRight = avgRgb(x0 + (boxW * 0.86f).toInt(), y0 + (boxH * 0.16f).toInt())

            // How much closer the upper corners are to the car body vs adjacent outside background
            val lBody = 1f - diff(cLeft, center).coerceIn(0f, 1f)
            val lBg = diff(cLeft, skyLeft).coerceIn(0f, 1f)
            val rBody = 1f - diff(cRight, center).coerceIn(0f, 1f)
            val rBg = diff(cRight, skyRight).coerceIn(0f, 1f)

            ((lBody * 0.55f + lBg * 0.45f) + (rBody * 0.55f + rBg * 0.45f)) * 0.5f
        } catch (_: Exception) {
            0.5f
        }
    }

    /**
     * Pinhole camera distance estimate in meters using real FOV & view-angle weighting.
     */
    private fun estimateDistanceMeters(
        b: RawBox,
        kind: VehicleKind,
        imgW: Int,
        imgH: Int
    ): Float {
        val hRad = (hFovDeg.coerceIn(35f, 100f) * PI / 180.0).toFloat()
        val vRad = (vFovDeg.coerceIn(28f, 90f) * PI / 180.0).toFloat()
        val fx = (imgW * 0.5f) / tan(hRad * 0.5f)
        val fy = (imgH * 0.5f) / tan(vRad * 0.5f)

        val pw = (b.w * imgW).coerceAtLeast(4f)
        val ph = (b.h * imgH).coerceAtLeast(4f)

        val dWidth = (kind.widthM * fx) / pw
        val dHeight = (kind.heightM * fy) / ph

        val croppedLR = b.x < 0.015f || (b.x + b.w) > 0.985f
        val croppedBT = b.y < 0.015f || (b.y + b.h) > 0.985f
        val wOverH = pw / ph

        val rawDist = when {
            croppedLR && !croppedBT -> dHeight
            croppedBT && !croppedLR -> dWidth
            wOverH >= 1.55f -> dHeight * 0.85f + dWidth * 0.15f   // Side/angled view: height is far more reliable
            else -> dWidth * 0.60f + dHeight * 0.40f              // Rear/front view: width is slightly more consistent
        }

        return (rawDist * config.distanceCalibration).coerceIn(1.5f, 160f)
    }

    private fun updateTracks(
        rawBoxes: List<RawBox>,
        imgW: Int,
        imgH: Int,
        nowMs: Long,
        isPhoto: Boolean
    ): List<DetectedVehicle> {
        // Non-Maximum Suppression to remove duplicate detections (e.g. car + truck overlap)
        val sorted = rawBoxes.sortedByDescending { it.score }
        val kept = ArrayList<RawBox>()
        for (b in sorted) {
            val dup = kept.any { iou(it.x, it.y, it.w, it.h, b.x, b.y, b.w, b.h) > 0.50f }
            if (!dup) kept.add(b)
        }

        if (isPhoto) {
            return kept.mapIndexed { idx, b ->
                val kind = classifyKind(b, imgW, imgH)
                val dist = estimateDistanceMeters(b, kind, imgW, imgH)
                DetectedVehicle(
                    id = idx + 1,
                    x = b.x, y = b.y, w = b.w, h = b.h,
                    kind = kind,
                    score = b.score,
                    distanceMeters = dist,
                    isDanger = dist < config.dangerDistanceMeters,
                    isApproaching = false,
                    ttcSeconds = 0f
                )
            }
        }

        val used = HashSet<Int>()
        for (tr in tracks) {
            val dtSec = ((nowMs - tr.lastSeenMs).coerceIn(1L, 600L)) / 1000f
            // Predict where this moving car should be RIGHT NOW
            val predX = (tr.x + tr.vx * dtSec).coerceIn(0f, 1f)
            val predY = (tr.y + tr.vy * dtSec).coerceIn(0f, 1f)
            val predCx = predX + tr.w * 0.5f
            val predCy = predY + tr.h * 0.5f

            var bestIdx = -1
            var bestScore = 0.16f
            for (i in kept.indices) {
                if (used.contains(i)) continue
                val b = kept[i]
                val ov = iou(predX, predY, tr.w, tr.h, b.x, b.y, b.w, b.h)
                // Center-distance fallback keeps fast-moving cars locked to the SAME box
                val bcx = b.x + b.w * 0.5f
                val bcy = b.y + b.h * 0.5f
                val cDist = kotlin.math.hypot((bcx - predCx).toDouble(), (bcy - predCy).toDouble()).toFloat()
                val sizeRef = max(0.08f, max(tr.w, tr.h) * 1.15f)
                val centerMatch = if (cDist < sizeRef) (1f - cDist / sizeRef) * 0.45f else 0f
                val matchScore = max(ov, centerMatch)
                if (matchScore > bestScore) {
                    bestScore = matchScore
                    bestIdx = i
                }
            }
            if (bestIdx >= 0) {
                used.add(bestIdx)
                val b = kept[bestIdx]
                val prevX = tr.x
                val prevY = tr.y
                val prevW = tr.w
                val prevH = tr.h

                // Smooth velocity-adaptive position lock
                val shift = abs(b.x - tr.x) + abs(b.y - tr.y)
                val a = if (shift > 0.05f) 0.72f else 0.52f
                tr.x = tr.x * (1f - a) + b.x * a
                tr.y = tr.y * (1f - a) + b.y * a
                tr.w = tr.w * (1f - a) + b.w * a
                tr.h = tr.h * (1f - a) + b.h * a

                // Update smoothed normalized velocity (units: screen-fraction / second)
                if (dtSec in 0.02f..0.8f) {
                    val instVx = ((tr.x - prevX) / dtSec).coerceIn(-1.2f, 1.2f)
                    val instVy = ((tr.y - prevY) / dtSec).coerceIn(-1.0f, 1.0f)
                    val instVw = ((tr.w - prevW) / dtSec).coerceIn(-0.8f, 0.8f)
                    val instVh = ((tr.h - prevH) / dtSec).coerceIn(-0.8f, 0.8f)
                    val va = 0.45f
                    tr.vx = tr.vx * (1f - va) + instVx * va
                    tr.vy = tr.vy * (1f - va) + instVy * va
                    tr.vw = tr.vw * (1f - va) + instVw * va
                    tr.vh = tr.vh * (1f - va) + instVh * va
                }
                tr.score = b.score
                tr.hits++
                tr.lastSeenMs = nowMs

                val instantKind = classifyKind(b, imgW, imgH)
                if (instantKind == VehicleKind.SMALL_CAR || instantKind == VehicleKind.BIG_CAR) {
                    if (instantKind.isBig) tr.bigVotes++ else tr.smallVotes++
                    tr.kind = if (tr.bigVotes > tr.smallVotes) VehicleKind.BIG_CAR else VehicleKind.SMALL_CAR
                } else {
                    tr.kind = instantKind
                }

                val instantDist = estimateDistanceMeters(b, tr.kind, imgW, imgH)
                tr.distM = tr.distM * 0.55f + instantDist * 0.45f

                val tSec = nowMs / 1000.0
                tr.history.add(HistPoint(tSec, tr.distM, tr.h))
                tr.history.removeAll { tSec - it.tSec > 1.4 }

                // Closing speed / collision check
                tr.approaching = false
                tr.ttcSec = 0f
                if (tr.history.size >= 4) {
                    val span = tSec - tr.history.first().tSec
                    if (span > 0.45) {
                        val dSlope = linearSlope(tr.history.map { it.tSec to it.distM.toDouble() })
                        // Negative distance slope means approaching closer
                        if (dSlope < -2.2) {
                            tr.approaching = true
                            val ttc = (tr.distM / abs(dSlope)).toFloat()
                            tr.ttcSec = ttc
                        }
                    }
                }
            }
        }

        // Spawn new tracks
        for (i in kept.indices) {
            if (used.contains(i)) continue
            val b = kept[i]
            if (b.score < config.minConfidence) continue
            val kind = classifyKind(b, imgW, imgH)
            val dist = estimateDistanceMeters(b, kind, imgW, imgH)
            val t = Track(
                id = nextTrackId++,
                x = b.x, y = b.y, w = b.w, h = b.h,
                kind = kind,
                score = b.score,
                distM = dist,
                lastSeenMs = nowMs,
                bigVotes = if (kind == VehicleKind.BIG_CAR) 1 else 0,
                smallVotes = if (kind == VehicleKind.SMALL_CAR) 1 else 0
            )
            t.history.add(HistPoint(nowMs / 1000.0, dist, b.h))
            tracks.add(t)
        }

        tracks.removeAll { nowMs - it.lastSeenMs > 900L }

        return tracks
            .filter { it.hits >= 2 || it.score >= 0.34f }
            .map { tr ->
                val danger = tr.distM < config.dangerDistanceMeters ||
                    (tr.approaching && tr.ttcSec > 0f && tr.ttcSec < 3.5f)
                DetectedVehicle(
                    id = tr.id,
                    x = tr.x, y = tr.y, w = tr.w, h = tr.h,
                    kind = tr.kind,
                    score = tr.score,
                    distanceMeters = tr.distM,
                    isDanger = danger,
                    isApproaching = tr.approaching,
                    ttcSeconds = tr.ttcSec,
                    vx = tr.vx,
                    vy = tr.vy,
                    vw = tr.vw,
                    vh = tr.vh,
                    timestampMs = nowMs
                )
            }
            .sortedBy { it.distanceMeters }
    }

    /**
     * Ultra-fast percentile contrast stretch + mild gamma lift for foggy frames before AI inference.
     * Operates on a downsampled copy (max 512 px) so CPU cost is tiny (~2-4 ms).
     */
    private fun fastFogStretch(src: Bitmap): Bitmap {
        val maxSide = 640
        val scale = min(1f, maxSide.toFloat() / max(src.width, src.height))
        val dw = max(16, (src.width * scale).toInt())
        val dh = max(16, (src.height * scale).toInt())
        val small = Bitmap.createScaledBitmap(src, dw, dh, true)
        val n = dw * dh
        val pixels = IntArray(n)
        small.getPixels(pixels, 0, dw, 0, 0, dw, dh)

        // Histogram (stride 2 for speed + accuracy)
        val hist = IntArray(256)
        var samples = 0
        var i = 0
        while (i < n) {
            val c = pixels[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            val lum = (77 * r + 150 * g + 29 * b) shr 8
            hist[lum]++
            samples++
            i += 2
        }

        val lowTarget = (samples * 0.025f).toInt()
        val highTarget = (samples * 0.985f).toInt()
        var acc = 0
        var lowV = 0
        var highV = 255
        var foundLow = false
        for (v in 0..255) {
            acc += hist[v]
            if (!foundLow && acc >= lowTarget) {
                lowV = v
                foundLow = true
            }
            if (acc >= highTarget) {
                highV = v
                break
            }
        }
        val span = (highV - lowV).coerceAtLeast(1)
        // Only stretch when contrast is actually reduced by fog/haze/darkness
        if (span > 205) return small

        val lut = IntArray(256)
        for (v in 0..255) {
            val norm = ((v - lowV).toFloat() / span).coerceIn(0f, 1f)
            // Slight S-curve / contrast lift
            val boosted = Math.pow(norm.toDouble(), 0.90).toFloat()
            lut[v] = (boosted * 255f).toInt().coerceIn(0, 255)
        }

        for (p in 0 until n) {
            val c = pixels[p]
            val r = lut[(c shr 16) and 0xFF]
            val g = lut[(c shr 8) and 0xFF]
            val b = lut[c and 0xFF]
            pixels[p] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        small.setPixels(pixels, 0, dw, 0, 0, dw, dh)
        return small
    }

    private fun linearSlope(pts: List<Pair<Double, Double>>): Double {
        val n = pts.size
        if (n < 2) return 0.0
        var sx = 0.0
        var sy = 0.0
        for ((x, y) in pts) { sx += x; sy += y }
        val mx = sx / n
        val my = sy / n
        var num = 0.0
        var den = 0.0
        for ((x, y) in pts) {
            val dx = x - mx
            num += dx * (y - my)
            den += dx * dx
        }
        return if (den > 1e-6) num / den else 0.0
    }

    private fun iou(ax: Float, ay: Float, aw: Float, ah: Float, bx: Float, by: Float, bw: Float, bh: Float): Float {
        val ix = min(ax + aw, bx + bw) - max(ax, bx)
        val iy = min(ay + ah, by + bh) - max(ay, by)
        if (ix <= 0f || iy <= 0f) return 0f
        val inter = ix * iy
        val union = aw * ah + bw * bh - inter
        return if (union > 0f) inter / union else 0f
    }

    fun close() {
        synchronized(this) {
            detector?.close()
            detector = null
        }
    }

    companion object {
        private const val TAG = "VehicleDetector"

        fun rotateBitmapIfNeeded(src: Bitmap, degrees: Int): Bitmap {
            if (degrees == 0) return src
            val m = Matrix().apply { postRotate(degrees.toFloat()) }
            val rotated = Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
            if (rotated !== src) src.recycle()
            return rotated
        }

        fun fitCenterBitmap(src: Bitmap, maxLongSide: Int): Bitmap {
            val scale = min(1f, maxLongSide.toFloat() / max(src.width, src.height))
            if (scale >= 0.99f) return src
            val w = max(1, (src.width * scale).toInt())
            val h = max(1, (src.height * scale).toInt())
            val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(out)
            canvas.drawBitmap(src, null, Rect(0, 0, w, h), null)
            return out
        }
    }
}
