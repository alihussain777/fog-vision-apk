package com.fogvision.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import kotlin.math.max
import kotlin.math.min

/**
 * Crisp automotive HUD overlay drawing RED (close/danger) and GREEN (safe/far)
 * bounding blocks, corner brackets, BIG/SMALL vehicle labels, distance in meters,
 * and approaching warnings — pixel-locked to FogGLRenderer's display rect.
 */
class DetectionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var frame: DetectionFrame? = null
    private var showOverlay = true
    private var showDistance = true
    private var dangerThresholdM = 20f

    private var imgW = 0
    private var imgH = 0
    private var zoom = 1f
    private var panX = 0f
    private var panY = 0f
    private var fillScreen = true

    private val density = resources.displayMetrics.density

    private val boxFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val boxStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.4f * density
    }
    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4.2f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val outlineStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = Color.argb(140, 0, 0, 0)
        strokeWidth = 4.8f * density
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

    fun setDetectionFrame(df: DetectionFrame?) {
        frame = df
        postInvalidateOnAnimation()
    }

    fun clear() {
        frame = null
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (!showOverlay) return
        val df = frame ?: return
        if (df.vehicles.isEmpty()) return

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
        val radius = 6f * density

        for (v in df.vehicles) {
            val left = disp.left + v.x * dw
            val top = disp.top + v.y * dh
            val right = left + v.w * dw
            val bottom = top + v.h * dh
            tmpRect.set(left, top, right, bottom)

            val isRed = v.isDanger || v.distanceMeters < dangerThresholdM
            val color = if (isRed) dangerRed else safeGreen

            // Subtle translucent block fill
            boxFillPaint.color = if (isRed) Color.argb(38, 255, 45, 45) else Color.argb(28, 24, 224, 104)
            canvas.drawRoundRect(tmpRect, radius, radius, boxFillPaint)

            // Contrast shadow + main colored border
            canvas.drawRoundRect(tmpRect, radius, radius, outlineStrokePaint)
            boxStrokePaint.color = color
            boxStrokePaint.strokeWidth = (if (isRed) 2.8f else 2.2f) * density
            canvas.drawRoundRect(tmpRect, radius, radius, boxStrokePaint)

            // Bold HUD corner brackets
            val cLen = min(tmpRect.width(), tmpRect.height()) * 0.22f
            val clampedLen = cLen.coerceIn(8f * density, 26f * density)
            cornerPaint.color = color
            // Top-left
            canvas.drawLine(left, top + clampedLen, left, top, cornerPaint)
            canvas.drawLine(left, top, left + clampedLen, top, cornerPaint)
            // Top-right
            canvas.drawLine(right - clampedLen, top, right, top, cornerPaint)
            canvas.drawLine(right, top, right, top + clampedLen, cornerPaint)
            // Bottom-left
            canvas.drawLine(left, bottom - clampedLen, left, bottom, cornerPaint)
            canvas.drawLine(left, bottom, left + clampedLen, bottom, cornerPaint)
            // Bottom-right
            canvas.drawLine(right - clampedLen, bottom, right, bottom, cornerPaint)
            canvas.drawLine(right, bottom, right, bottom - clampedLen, cornerPaint)

            // Label badge: e.g. "BIG CAR · 14.2m ↑"
            val distStr = if (showDistance) {
                if (v.distanceMeters >= 100f) "100+m" else String.format("%.1fm", v.distanceMeters)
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

            badgeTextPaint.color = if (isRed) Color.WHITE else Color.rgb(6, 20, 12)
            val fm = badgeTextPaint.fontMetrics
            val textY = badgeRect.centerY() - (fm.ascent + fm.descent) * 0.5f
            canvas.drawText(label, bx + padH, textY, badgeTextPaint)
        }
    }
}
