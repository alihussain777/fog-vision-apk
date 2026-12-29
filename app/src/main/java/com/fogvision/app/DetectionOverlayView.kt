package com.fogvision.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.os.SystemClock
import android.util.AttributeSet
import android.view.View
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * 60fps automotive HUD overlay drawing RED (close/danger) and GREEN (safe/far)
 * bounding blocks, corner brackets, BIG/SMALL vehicle labels, distance in meters,
 * and approaching warnings. Uses velocity prediction + frame-rate-independent
 * exponential smoothing so boxes smoothly glide directly on top of moving cars.
 */
class DetectionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var frame: DetectionFrame? = null
    private var showOverlay = true
    private var showDistance = true
    private var dangerThresholdM = 20f
    private var snapInstant = false   // true for static gallery photos

    private var imgW = 0
    private var imgH = 0
    private var zoom = 1f
    private var panX = 0f
    private var panY = 0f
    private var fillScreen = true

    private class SmoothBox(
        var x: Float,
        var y: Float,
        var w: Float,
        var h: Float,
        var distM: Float,
        var alpha: Float = 1f,
        var lastSeenWallMs: Long = 0L,
        var lastVehicle: DetectedVehicle
    )

    private val smoothBoxes = HashMap<Int, SmoothBox>()
    private var lastDrawNs = 0L

    private val density = resources.displayMetrics.density

    private val boxFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val boxStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.6f * density
    }
    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4.4f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val outlineStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = Color.argb(145, 0, 0, 0)
        strokeWidth = 5.2f * density
    }
    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        textSize = 12f * density
    }
    private val tmpRect = RectF()
    private val badgeRect = RectF()

    private val dangerRed = Color.rgb(255, 45, 45)
    private val safeGreen = Color.rgb(24, 224, 104)

    fun setDisplayTransform(imgW: Int, imgH: Int, zoom: Float, panX: Float, panY: Float, fillScreen: Boolean = true) {
        this.imgW = imgW
        this.imgH = imgH
        this.zoom = zoom
        this.panX = panX
        this.panY = panY
        this.fillScreen = fillScreen
        postInvalidateOnAnimation()
    }

    fun updateSettings(enabled: Boolean, showDist: Boolean, dangerMeters: Float) {
        showOverlay = enabled
        showDistance = showDist
        dangerThresholdM = dangerMeters
        postInvalidateOnAnimation()
    }

    fun setDetectionFrame(df: DetectionFrame?, isPhoto: Boolean = false) {
        frame = df
        snapInstant = isPhoto
        if (df == null || isPhoto) {
            smoothBoxes.clear()
        }
        postInvalidateOnAnimation()
    }

    fun clear() {
        frame = null
        smoothBoxes.clear()
        lastDrawNs = 0L
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (!showOverlay) return
        val df = frame ?: return

        val nowWallMs = System.currentTimeMillis()
        val nowNs = SystemClock.elapsedRealtimeNanos()
        val dtSec = if (lastDrawNs == 0L) 0.016f
        else ((nowNs - lastDrawNs) / 1_000_000_000f).coerceIn(0.004f, 0.06f)
        lastDrawNs = nowNs

        val refW = if (imgW > 0) imgW.toFloat() else df.imgW.toFloat()
        val refH = if (imgH > 0) imgH.toFloat() else df.imgH.toFloat()
        val disp = FogGLRenderer.computeDisplayRect(
            width.toFloat(), height.toFloat(),
            refW, refH,
            zoom, panX, panY,
            fillScreen
        )

        val dw = disp.width()
        val dh = disp.height()
        val radius = 7f * density

        val toDraw = ArrayList<SmoothBox>()

        if (snapInstant) {
            for (v in df.vehicles) {
                toDraw.add(SmoothBox(v.x, v.y, v.w, v.h, v.distanceMeters, 1f, nowWallMs, v))
            }
        } else {
            // Frame-rate-independent glide factors
            val posLerp = (1f - exp((-15.0 * dtSec).toDouble())).toFloat()
            val sizeLerp = (1f - exp((-12.0 * dtSec).toDouble())).toFloat()
            val distLerp = (1f - exp((-8.0 * dtSec).toDouble())).toFloat()
            val activeIds = HashSet<Int>(df.vehicles.size)

            for (v in df.vehicles) {
                activeIds.add(v.id)
                // Velocity-predicted target right at this display frame's timestamp
                val predSec = ((nowWallMs - v.timestampMs).coerceIn(0L, 280L)) / 1000f
                val tx = (v.x + v.vx * predSec).coerceIn(0f, 0.99f)
                val ty = (v.y + v.vy * predSec).coerceIn(0f, 0.99f)
                val tw = (v.w + v.vw * predSec).coerceIn(0.02f, 1f - tx)
                val th = (v.h + v.vh * predSec).coerceIn(0.02f, 1f - ty)

                val existing = smoothBoxes[v.id]
                if (existing == null) {
                    smoothBoxes[v.id] = SmoothBox(tx, ty, tw, th, v.distanceMeters, 0.25f, nowWallMs, v)
                } else {
                    existing.x += (tx - existing.x) * posLerp
                    existing.y += (ty - existing.y) * posLerp
                    existing.w += (tw - existing.w) * sizeLerp
                    existing.h += (th - existing.h) * sizeLerp
                    existing.distM += (v.distanceMeters - existing.distM) * distLerp
                    existing.alpha = min(1f, existing.alpha + dtSec * 8f)
                    existing.lastSeenWallMs = nowWallMs
                    existing.lastVehicle = v
                }
            }

            // Smoothly fade out tracks that just disappeared (prevents flicker)
            val it = smoothBoxes.entries.iterator()
            while (it.hasNext()) {
                val entry = it.next()
                val sb = entry.value
                if (!activeIds.contains(entry.key)) {
                    sb.alpha -= dtSec * 5.5f
                    if (sb.alpha <= 0.02f) {
                        it.remove()
                        continue
                    }
                }
                toDraw.add(sb)
            }
        }

        for (sb in toDraw) {
            val v = sb.lastVehicle
            val left = disp.left + sb.x * dw
            val top = disp.top + sb.y * dh
            val right = left + sb.w * dw
            val bottom = top + sb.h * dh
            tmpRect.set(left, top, right, bottom)

            val isRed = v.isDanger || sb.distM < dangerThresholdM
            val baseColor = if (isRed) dangerRed else safeGreen
            val alpha255 = (sb.alpha * 255f).toInt().coerceIn(0, 255)
            val color = Color.argb(alpha255, Color.red(baseColor), Color.green(baseColor), Color.blue(baseColor))

            // Subtle translucent block fill
            val fillA = ((if (isRed) 40 else 28) * sb.alpha).toInt().coerceIn(0, 255)
            boxFillPaint.color = Color.argb(fillA, Color.red(baseColor), Color.green(baseColor), Color.blue(baseColor))
            canvas.drawRoundRect(tmpRect, radius, radius, boxFillPaint)

            // Contrast shadow + main colored border
            outlineStrokePaint.alpha = (145 * sb.alpha).toInt().coerceIn(0, 255)
            canvas.drawRoundRect(tmpRect, radius, radius, outlineStrokePaint)
            boxStrokePaint.color = color
            boxStrokePaint.strokeWidth = (if (isRed) 2.9f else 2.3f) * density
            canvas.drawRoundRect(tmpRect, radius, radius, boxStrokePaint)

            // Bold HUD corner brackets
            val cLen = min(tmpRect.width(), tmpRect.height()) * 0.22f
            val clampedLen = cLen.coerceIn(8f * density, 28f * density)
            cornerPaint.color = color
            canvas.drawLine(left, top + clampedLen, left, top, cornerPaint)
            canvas.drawLine(left, top, left + clampedLen, top, cornerPaint)
            canvas.drawLine(right - clampedLen, top, right, top, cornerPaint)
            canvas.drawLine(right, top, right, top + clampedLen, cornerPaint)
            canvas.drawLine(left, bottom - clampedLen, left, bottom, cornerPaint)
            canvas.drawLine(left, bottom, left + clampedLen, bottom, cornerPaint)
            canvas.drawLine(right - clampedLen, bottom, right, bottom, cornerPaint)
            canvas.drawLine(right, bottom, right, bottom - clampedLen, cornerPaint)

            // Label badge: e.g. "BIG CAR · 14.2m ▲"
            val distStr = if (showDistance) {
                if (sb.distM >= 100f) "100+m" else String.format("%.1fm", sb.distM)
            } else ""
            val arrow = if (v.isApproaching) " \u25B2" else ""
            val label = if (distStr.isNotEmpty()) "${v.kind.label} \u00B7 $distStr$arrow" else "${v.kind.label}$arrow"

            val padH = 7f * density
            val badgeH = 22f * density
            val tw = badgeTextPaint.measureText(label)
            val bw = tw + padH * 2f

            val bx = left.coerceIn(4f * density, max(4f * density, width - bw - 4f * density))
            val by = if (top > badgeH + 6f * density) top - badgeH - 3f * density else top + 3f * density

            badgeRect.set(bx, by, bx + bw, by + badgeH)
            badgeBgPaint.color = color
            canvas.drawRoundRect(badgeRect, 5f * density, 5f * density, badgeBgPaint)

            val txtCol = if (isRed) Color.WHITE else Color.rgb(6, 20, 12)
            badgeTextPaint.color = Color.argb(alpha255, Color.red(txtCol), Color.green(txtCol), Color.blue(txtCol))
            val fm = badgeTextPaint.fontMetrics
            val textY = badgeRect.centerY() - (fm.ascent + fm.descent) * 0.5f
            canvas.drawText(label, bx + padH, textY, badgeTextPaint)
        }

        // Keep gliding smoothly at display refresh rate while any box is active in live mode
        if (!snapInstant && smoothBoxes.isNotEmpty()) {
            postInvalidateOnAnimation()
        }
    }
}
